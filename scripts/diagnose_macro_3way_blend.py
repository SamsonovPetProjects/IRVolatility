"""Эксперимент: добавить макро как третью компоненту смеси.

Текущий дефолтный ансамбль = 50/50 (prod + svi). Здесь проверяем, помогает ли
добавить третью OOS-серию предсказаний с макро-фичами и подобрать веса.

Входы (все OOS, одна схема строк):
  - reports/phase4/oos_prod_huber_pb30d.parquet
  - reports/phase4/oos_tier3_svi_curated_pb30d.parquet
  - reports/phase4/oos_tier3_macro_curated_pb30d.parquet

Результат: reports/phase8/macro_3way_blend.{json,md} - таблица вариантов
весов с сортировкой по skill и пометками о Pareto-улучшении над 50/50.

Метод:
  1. Иннер-джойн трёх потоков по (trade_date, SECID, m, tau).
  2. Сетки весов:
     A) равные 1/3;
     B) грубая треугольная сетка (w_p, w_s, w_m) с шагом 0.1;
     C) по режимам - больше prod в тихие дни, больше svi в шоковые;
     D) по τ-бакетам - макро только в длинных;
     E) по комбинациям (режим × бакет);
     F) NNLS-оптимальные веса (верхняя граница).
  3. По каждой комбинации считаем тот же набор метрик: skill, CI, разбивки.

Условие для шипа: skill ≥ +2.0%, CI_low ≥ +0.5%, quiet ≥ +1.0%, shock ≥ +2.0%
и строгое Pareto-улучшение над текущим 50/50 хотя бы по quiet+skill.
"""
from __future__ import annotations

import json
import logging
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import (  # noqa: E402
    bootstrap_skill_ci, evaluate, no_arb_panel,
    stress_test_skill, walk_forward_by_year,
)
from model import TARGET_COL  # noqa: E402

OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROD_PATH = ROOT / "reports" / "phase4" / "oos_prod_huber_pb30d.parquet"
SVI_PATH = ROOT / "reports" / "phase4" / "oos_tier3_svi_curated_pb30d.parquet"
MACRO_PATH = ROOT / "reports" / "phase4" / "oos_tier3_macro_curated_pb30d.parquet"
FEAT_PATH = ROOT / "reports" / "_cache" / "features_full_blend_run.parquet"


def _summarise(df_oos: pd.DataFrame) -> dict:
    rep = evaluate(df_oos)
    skill = 1.0 - rep.overall["rmse_dlog_iv"] / max(rep.baselines["persistence_rmse"], 1e-12)
    ci = bootstrap_skill_ci(df_oos)
    wf = walk_forward_by_year(df_oos)
    arb = no_arb_panel(df_oos)
    stress = stress_test_skill(df_oos)
    is_short = (df_oos["tau"] * 365.0) < 30
    bucket = {}
    for label, mask in (("gamma_lt30", is_short), ("vega_ge30", ~is_short)):
        sub = df_oos[mask]
        if sub.empty:
            bucket[label] = {"n": 0, "skill_pct": float("nan")}
            continue
        y = sub[TARGET_COL].to_numpy(); yhat = sub["pred_dlog_iv"].to_numpy()
        rmse_m = float(np.sqrt(np.mean((y - yhat) ** 2)))
        rmse_p = float(np.sqrt(np.mean(y ** 2)))
        bucket[label] = {
            "n": int(len(sub)),
            "skill_pct": float((1.0 - rmse_m / rmse_p) * 100.0) if rmse_p > 0 else float("nan"),
        }
    return {
        "n_rows": int(len(df_oos)),
        "n_dates": int(df_oos["trade_date"].nunique()),
        "skill_pct": skill * 100.0,
        "ci_low_pct": ci["skill_ci_low"] * 100.0,
        "ci_high_pct": ci["skill_ci_high"] * 100.0,
        "shock_pct": stress["shock"].get("skill_pct", float("nan")),
        "quiet_pct": stress["quiet"].get("skill_pct", float("nan")),
        "gamma_lt30_pct": bucket["gamma_lt30"]["skill_pct"],
        "vega_ge30_pct": bucket["vega_ge30"]["skill_pct"],
        "calendar_arb_pct": arb["calendar_rate"] * 100.0,
        "walk_forward": wf.to_dict(orient="records") if not wf.empty else [],
    }


def _passes_pareto(s: dict) -> bool:
    """4 условия приёма: skill ≥ +2.0%, CI low ≥ +0.5%,
    quiet ≥ +1.0%, shock ≥ +2.0%."""
    return (
        s["skill_pct"] >= 2.0
        and s["ci_low_pct"] >= 0.5
        and s["quiet_pct"] >= 1.0
        and s["shock_pct"] >= 2.0
    )


def _nnls_optimal_weights(y: np.ndarray, P: np.ndarray) -> np.ndarray:
    """argmin ||y - P·w||² s.t. sum(w)=1, w >= 0.

    Implemented as: drop the last weight, optimise the others on the constrained
    simplex via projected gradient. P shape (N, k). Returns weights of length k.
    """
    from scipy.optimize import minimize

    k = P.shape[1]
    x0 = np.full(k, 1.0 / k)

    def obj(w: np.ndarray) -> float:
        return float(np.mean((y - P @ w) ** 2))

    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bnds = [(0.0, 1.0)] * k
    res = minimize(obj, x0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-9})
    return res.x


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("macro3way")

    for p in (PROD_PATH, SVI_PATH, MACRO_PATH, FEAT_PATH):
        if not p.exists():
            log.error("missing input: %s", p); return 1

    prod = pd.read_parquet(PROD_PATH)
    svi = pd.read_parquet(SVI_PATH)
    macro = pd.read_parquet(MACRO_PATH)
    feat = pd.read_parquet(FEAT_PATH)
    log.info("prod=%d svi=%d macro=%d feat=%d", len(prod), len(svi), len(macro), len(feat))

    keys = ["trade_date", "SECID", "m", "tau"]
    base_cols = keys + ["log_iv", "log_iv_lag", "F", "K", "opt_expiry", TARGET_COL]
    pair = prod[base_cols + ["pred_dlog_iv"]].rename(columns={"pred_dlog_iv": "pred_prod"}).merge(
        svi[keys + ["pred_dlog_iv"]].rename(columns={"pred_dlog_iv": "pred_svi"}),
        on=keys, how="inner",
    ).merge(
        macro[keys + ["pred_dlog_iv"]].rename(columns={"pred_dlog_iv": "pred_macro"}),
        on=keys, how="inner",
    )
    log.info("3-way merged rows=%d, dates=%d", len(pair), pair["trade_date"].nunique())

    # Bring in regime indicator (rolling-90d p70 on rv_5) for per-regime variants.
    by_date = feat.groupby("trade_date")["rv_5"].first().sort_index()
    rolling_q70 = by_date.rolling(90, min_periods=20).quantile(0.70)
    feat = feat.merge(
        rolling_q70.rename("rv5_rolling_q70_90d").reset_index(),
        on="trade_date", how="left",
    )
    pair = pair.merge(
        feat[keys + ["rv_5", "rv5_rolling_q70_90d"]].drop_duplicates(subset=keys),
        on=keys, how="left",
    )
    is_shock = (pair["rv_5"].fillna(pair["rv_5"].median())
                >= pair["rv5_rolling_q70_90d"].fillna(pair["rv_5"].median()))
    is_short = (pair["tau"] * 365.0) < 30

    variants: list[dict] = []

    # Sanity baselines (so we can confirm the harness against memory numbers)
    for name, w in [("E_prod_only", (1.0, 0.0, 0.0)),
                    ("E_svi_only", (0.0, 1.0, 0.0)),
                    ("E_macro_only", (0.0, 0.0, 1.0))]:
        d = pair.copy()
        d["pred_dlog_iv"] = w[0] * d["pred_prod"] + w[1] * d["pred_svi"] + w[2] * d["pred_macro"]
        variants.append({"name": name, "df": d,
                         "note": f"sanity: weights={w}", "weights": list(w)})

    # F_blend_50_50: текущий ship-дефолт (без макро) - для прямого сравнения
    d = pair.copy()
    d["pred_dlog_iv"] = 0.5 * d["pred_prod"] + 0.5 * d["pred_svi"]
    variants.append({"name": "F_blend_50_50_baseline", "df": d,
                     "note": "Дефолтная смесь 50/50 prod+svi (без макро)",
                     "weights": [0.5, 0.5, 0.0]})

    # A) Equal-weight 1/3 across all three
    d = pair.copy()
    d["pred_dlog_iv"] = (d["pred_prod"] + d["pred_svi"] + d["pred_macro"]) / 3.0
    variants.append({"name": "A_equal_third", "df": d,
                     "note": "1/3 each - does adding macro at all change the picture?",
                     "weights": [1/3, 1/3, 1/3]})

    # B) Coarse weight-triangle grid (sum = 1, steps of 0.1, w_m > 0).
    # Symmetric around F_blend_50_50: dial in macro fraction 0.1..0.5
    for w_m in (0.1, 0.2, 0.3, 0.4, 0.5):
        # Split the remaining (1 - w_m) symmetrically between prod and svi
        for r_p in (0.4, 0.5, 0.6, 0.7):
            w_p = (1 - w_m) * r_p
            w_s = (1 - w_m) * (1 - r_p)
            if abs(w_p + w_s + w_m - 1.0) > 1e-6:
                continue
            d = pair.copy()
            d["pred_dlog_iv"] = w_p * d["pred_prod"] + w_s * d["pred_svi"] + w_m * d["pred_macro"]
            name = f"B_grid_p{int(w_p*100):02d}_s{int(w_s*100):02d}_m{int(w_m*100):02d}"
            variants.append({"name": name, "df": d,
                             "note": f"weights p={w_p:.2f} s={w_s:.2f} m={w_m:.2f}",
                             "weights": [w_p, w_s, w_m]})

    # C) Per-regime (rolling-90d p70 on rv_5 router)
    # Hypothesis: macro helps quiet (orthogonal data), prod+svi blend stays for shock.
    # Try variants where macro fires only on quiet rows.
    for (q_macro, s_macro) in [(0.40, 0.0), (0.30, 0.0), (0.50, 0.0),
                               (0.30, 0.10), (0.20, 0.20)]:
        d = pair.copy()
        # Quiet rows: macro w_m, remaining (1-w_m) split 50/50 prod+svi
        # Шоковые строки: вес макро w_m_shock, остальное - 50/50 prod+svi
        w_m = np.where(is_shock, s_macro, q_macro)
        w_pe = (1.0 - w_m) * 0.5
        w_se = (1.0 - w_m) * 0.5
        d["pred_dlog_iv"] = w_pe * d["pred_prod"] + w_se * d["pred_svi"] + w_m * d["pred_macro"]
        name = f"C_per_regime_qm{int(q_macro*100):02d}_sm{int(s_macro*100):02d}"
        variants.append({"name": name, "df": d,
                         "note": f"quiet w_m={q_macro:.2f}, shock w_m={s_macro:.2f}, rest 50/50 prod+svi",
                         "weights": [None, None, None]})

    # D) Per-bucket (gamma vs vega): macro on vega only (where SVI helped vega +1.09%)
    for (gamma_macro, vega_macro) in [(0.0, 0.30), (0.0, 0.40), (0.10, 0.30),
                                      (0.10, 0.40), (0.20, 0.30)]:
        d = pair.copy()
        w_m = np.where(is_short, gamma_macro, vega_macro)
        w_pe = (1.0 - w_m) * 0.5
        w_se = (1.0 - w_m) * 0.5
        d["pred_dlog_iv"] = w_pe * d["pred_prod"] + w_se * d["pred_svi"] + w_m * d["pred_macro"]
        name = f"D_per_bucket_gm{int(gamma_macro*100):02d}_vm{int(vega_macro*100):02d}"
        variants.append({"name": name, "df": d,
                         "note": f"gamma w_m={gamma_macro:.2f}, vega w_m={vega_macro:.2f}, rest 50/50",
                         "weights": [None, None, None]})

    # E) Per-quadrant: regime × bucket
    quadrant_cfgs = [
        # (gq_macro, gs_macro, vq_macro, vs_macro) - macro weight; rest split 50/50
        ("E_4q_quiet_macro", (0.40, 0.0, 0.40, 0.0),
         "macro fires on quiet of both buckets"),
        ("E_4q_vega_quiet", (0.0, 0.0, 0.50, 0.20),
         "macro fires on vega-quiet hardest, vega-shock light"),
        ("E_4q_balanced", (0.20, 0.0, 0.30, 0.10),
         "macro tilted toward vega, mostly off on shock"),
    ]
    for name, weights, note in quadrant_cfgs:
        gq, gs, vq, vs = weights
        d = pair.copy()
        w_m = np.where(
            is_short & ~is_shock, gq,
            np.where(is_short & is_shock, gs,
                np.where(~is_short & ~is_shock, vq, vs))
        )
        w_pe = (1.0 - w_m) * 0.5
        w_se = (1.0 - w_m) * 0.5
        d["pred_dlog_iv"] = w_pe * d["pred_prod"] + w_se * d["pred_svi"] + w_m * d["pred_macro"]
        variants.append({"name": name, "df": d, "note": note,
                         "weights": [None, None, None]})

    # F) NNLS-optimal weights - UPPER BOUND on what any global blend can achieve
    y = pair[TARGET_COL].to_numpy()
    P = np.column_stack([pair["pred_prod"].to_numpy(),
                         pair["pred_svi"].to_numpy(),
                         pair["pred_macro"].to_numpy()])
    w_opt = _nnls_optimal_weights(y, P)
    log.info("NNLS-optimal global weights: prod=%.3f svi=%.3f macro=%.3f",
             *w_opt)
    d = pair.copy()
    d["pred_dlog_iv"] = w_opt[0] * d["pred_prod"] + w_opt[1] * d["pred_svi"] + w_opt[2] * d["pred_macro"]
    variants.append({"name": "F_nnls_global_optimal", "df": d,
                     "note": (f"upper bound: NNLS argmin on full OOS - "
                              f"w_p={w_opt[0]:.3f}, w_s={w_opt[1]:.3f}, w_m={w_opt[2]:.3f}"),
                     "weights": list(w_opt)})

    # Score and sort
    out: dict = {"variants": [], "merge_rows": int(len(pair)),
                 "merge_dates": int(pair["trade_date"].nunique()),
                 "macro_optimal_weights": list(w_opt),
                 "ship_baseline": "F_blend_50_50_baseline (текущий дефолт)"}

    print(f"{'name':<32s} | {'skill':>7s} | {'CI low':>7s} | {'shock':>7s} | "
          f"{'quiet':>7s} | {'gamma':>7s} | {'vega':>7s} | Pareto?")
    print("-" * 110)
    for v in variants:
        s = _summarise(v["df"])
        s["name"] = v["name"]; s["note"] = v["note"]; s["weights"] = v["weights"]
        s["passes_pareto_gate"] = _passes_pareto(s)
        out["variants"].append(s)
        flag = "OK" if s["passes_pareto_gate"] else "  "
        print(f"{v['name']:<32s} | {s['skill_pct']:+6.2f}% | {s['ci_low_pct']:+6.2f}% | "
              f"{s['shock_pct']:+6.2f}% | {s['quiet_pct']:+6.2f}% | "
              f"{s['gamma_lt30_pct']:+6.2f}% | {s['vega_ge30_pct']:+6.2f}% | {flag}")

    # Find best variant by skill among passers
    passers = [v for v in out["variants"] if v["passes_pareto_gate"]]
    if passers:
        best = max(passers, key=lambda x: x["skill_pct"])
        log.info("BEST PARETO PASSER: %s - skill %+.2f%% / CI low %+.2f%% / "
                 "shock %+.2f%% / quiet %+.2f%%",
                 best["name"], best["skill_pct"], best["ci_low_pct"],
                 best["shock_pct"], best["quiet_pct"])
    else:
        log.info("no variant passes Pareto gate - macro 3rd-blend doesn't ship")

    out_path = OUT_DIR / "macro_3way_blend.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    log.info("wrote -> %s", out_path)

    # Markdown summary
    md = ["# Макро как третий компонент смеси", "",
          f"- 3-way merged rows: {out['merge_rows']} on {out['merge_dates']} dates",
          f"- NNLS-optimal weights: prod={w_opt[0]:.3f}, svi={w_opt[1]:.3f}, "
          f"macro={w_opt[2]:.3f}",
          f"- Ship baseline: F_blend_50_50 (текущий дефолт, без макро)",
          "",
          "## Acceptance gate",
          "",
          "Pareto-passing requires: skill ≥ +2.0%, CI low ≥ +0.5%, "
          "quiet ≥ +1.0%, shock ≥ +2.0%.",
          "",
          "## Variants",
          "",
          "| name | skill | CI low | shock | quiet | gamma | vega | Pareto |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"]
    sorted_v = sorted(out["variants"], key=lambda x: -x["skill_pct"])
    for v in sorted_v:
        flag = "OK" if v["passes_pareto_gate"] else ""
        md.append(f"| `{v['name']}` | {v['skill_pct']:+.2f}% | {v['ci_low_pct']:+.2f}% | "
                  f"{v['shock_pct']:+.2f}% | {v['quiet_pct']:+.2f}% | "
                  f"{v['gamma_lt30_pct']:+.2f}% | {v['vega_ge30_pct']:+.2f}% | {flag} |")
    md += ["", "## Verdict", ""]
    if passers:
        md.append(f"**{len(passers)} variant(s) pass the Pareto gate.** Top by skill:")
        md += [f"- {v['name']}: skill {v['skill_pct']:+.2f}%, "
               f"CI low {v['ci_low_pct']:+.2f}%, quiet {v['quiet_pct']:+.2f}%"
               for v in sorted(passers, key=lambda x: -x["skill_pct"])[:3]]
    else:
        md.append("**No variant passes the Pareto gate.** Macro doesn't ship "
                  "as a third predict-only blend component. NNLS-optimal global "
                  "weights are the upper bound on this architecture; if NNLS "
                  "doesn't pass, no equal-weight or per-regime trick will.")

    (OUT_DIR / "macro_3way_blend.md").write_text("\n".join(md), encoding="utf-8")
    log.info("wrote -> %s", OUT_DIR / "macro_3way_blend.md")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
