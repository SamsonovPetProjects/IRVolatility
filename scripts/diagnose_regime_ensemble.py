"""Маршрутизация по режиму на этапе предсказания (без переобучения).

Идея: взять две закэшированные OOS-серии предсказаний (prod и SVI, обе
обучены на полных данных) и выбирать одну из них для каждой строки по
индикатору режима. Так каждая подмодель сохраняет полный объём обучающей
выборки, а вмешательство - только на стадии predict.

Скрипт перебирает несколько индикаторов и порогов, ища Pareto-улучшение
(skill ≥ +2.0%, CI_low ≥ +0.5%, quiet ≥ +1.0%, shock ≥ +2.0%) - либо
подтверждает, что его нет.

Запуск:
    .venv\\Scripts\\python.exe scripts\\diagnose_regime_ensemble.py
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate import (  # noqa: E402
    bootstrap_skill_ci, evaluate, no_arb_panel,
    stress_test_skill, walk_forward_by_year,
)
from model import TARGET_COL  # noqa: E402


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
            bucket[label] = {"n": 0}; continue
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
        "calendar_arb_pct": arb["calendar_rate"] * 100.0,
        "shock_pct": stress["shock"].get("skill_pct", float("nan")),
        "quiet_pct": stress["quiet"].get("skill_pct", float("nan")),
        "walk_forward": wf.to_dict(orient="records") if not wf.empty else [],
        "gamma_lt30_pct": bucket["gamma_lt30"].get("skill_pct"),
        "vega_ge30_pct": bucket["vega_ge30"].get("skill_pct"),
    }


def _route_blend(prod: pd.DataFrame, svi: pd.DataFrame, df_features: pd.DataFrame, *,
                 indicator: str, threshold: float, soft_scale: float | None = None) -> pd.DataFrame:
    """Pair prod + svi predictions on the same rows, route by indicator >= threshold.

    indicator options:
      - 'rv_5': raw realised vol
      - 'rv_5_above_p70_global': boolean (rv_5 ≥ global p70)
      - 'is_friday': calendar
      - 'is_expiry_week': calendar
      - 'days_to_expiry': numeric
      - 'rv_ratio_5_63': vol-of-vol ratio
    threshold: rows with indicator >= threshold → SVI; else prod.
    soft_scale: if non-None, use sigmoid blend instead of hard route.
    """
    keys = ["trade_date", "SECID", "m", "tau"]
    pair = prod[keys + ["log_iv", "log_iv_lag", "F", "K", "opt_expiry", TARGET_COL, "pred_dlog_iv"]].rename(
        columns={"pred_dlog_iv": "pred_prod"}
    ).merge(
        svi[keys + ["pred_dlog_iv"]].rename(columns={"pred_dlog_iv": "pred_svi"}),
        on=keys, how="inner",
    )
    # Bring in indicator column from features cache
    if indicator not in df_features.columns:
        raise ValueError(f"indicator {indicator!r} missing from features cache")
    feat_cols = ["trade_date", "SECID", "m", "tau", indicator]
    feat = df_features[feat_cols].drop_duplicates(subset=keys)
    pair = pair.merge(feat, on=keys, how="left")

    indicator_vals = pair[indicator].fillna(pair[indicator].median())
    if soft_scale is not None and soft_scale > 0:
        # Sigmoid blend centred at threshold: w = sigmoid((x - threshold) / scale)
        z = (indicator_vals.to_numpy() - threshold) / soft_scale
        w = 1.0 / (1.0 + np.exp(-z))
        pair["pred_dlog_iv"] = w * pair["pred_svi"] + (1 - w) * pair["pred_prod"]
        pair["_route_shock_share"] = float(w.mean())
    else:
        is_shock = indicator_vals >= threshold
        pair["pred_dlog_iv"] = np.where(is_shock, pair["pred_svi"], pair["pred_prod"])
        pair["_route_shock_share"] = float(is_shock.mean())
    return pair


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("ensemble")

    prod = pd.read_parquet(ROOT / "reports" / "phase4" / "oos_prod_huber_pb30d.parquet")
    svi = pd.read_parquet(ROOT / "reports" / "phase4" / "oos_tier3_svi_curated_pb30d.parquet")
    df_feat = pd.read_parquet(ROOT / "reports" / "_cache" / "features_full.parquet")
    log.info("prod=%d svi=%d feat=%d", len(prod), len(svi), len(df_feat))

    # Compute per-date rolling rv_5 quantile (90d window) - lookahead-free.
    by_date = df_feat.groupby("trade_date")["rv_5"].first().sort_index()
    rolling_q70 = by_date.rolling(90, min_periods=20).quantile(0.70)
    rolling_q85 = by_date.rolling(90, min_periods=20).quantile(0.85)
    df_feat = df_feat.merge(
        rolling_q70.rename("rv5_rolling_q70_90d").reset_index(), on="trade_date", how="left"
    ).merge(
        rolling_q85.rename("rv5_rolling_q85_90d").reset_index(), on="trade_date", how="left"
    )

    # Variants to try:
    # A) hard route by rv_5 vs static threshold (mirrors q70 / q85)
    # B) hard route by rv_5 vs trailing-90d quantile (adapts to regime)
    # C) hard route by is_friday / is_expiry_week
    # D) soft sigmoid blend on rv_5
    # E) all-shock (= SVI) and all-quiet (= prod) sanity checks

    variants: list[dict] = []

    # E: sanity baselines (already in published table - confirms script works)
    keep_cols = ["trade_date", "SECID", "m", "tau", "log_iv", "log_iv_lag", "F", "K",
                 "opt_expiry", TARGET_COL, "pred_dlog_iv"]
    df_prod_only = prod[keep_cols].copy()
    variants.append({"name": "E_prod_only", "df": df_prod_only,
                     "note": "sanity: prod predictions unchanged"})
    df_svi_only = svi[keep_cols].copy()
    variants.append({"name": "E_svi_only", "df": df_svi_only,
                     "note": "sanity: SVI predictions unchanged"})

    # A: rv5 static thresholds
    for q in (0.70, 0.85):
        thr = float(np.quantile(df_feat["rv_5"].dropna().to_numpy(), q))
        d = _route_blend(prod, svi, df_feat, indicator="rv_5", threshold=thr, soft_scale=None)
        variants.append({"name": f"A_static_rv5_q{int(q*100)}", "df": d,
                         "note": f"hard route, rv_5 ≥ {thr:.4f} (global p{int(q*100)})"})

    # B: rolling-window quantile (per-date trailing 90d)
    pair_b = prod[["trade_date", "SECID", "m", "tau", "log_iv", "log_iv_lag",
                   "F", "K", "opt_expiry", TARGET_COL, "pred_dlog_iv"]].rename(
        columns={"pred_dlog_iv": "pred_prod"}
    ).merge(
        svi[["trade_date", "SECID", "m", "tau", "pred_dlog_iv"]].rename(
            columns={"pred_dlog_iv": "pred_svi"}
        ), on=["trade_date", "SECID", "m", "tau"], how="inner",
    ).merge(
        df_feat[["trade_date", "SECID", "m", "tau", "rv_5",
                 "rv5_rolling_q70_90d", "rv5_rolling_q85_90d"]].drop_duplicates(
            subset=["trade_date", "SECID", "m", "tau"]
        ),
        on=["trade_date", "SECID", "m", "tau"], how="left",
    )
    for thr_col, label in (("rv5_rolling_q70_90d", "rolling70"),
                           ("rv5_rolling_q85_90d", "rolling85")):
        d = pair_b.copy()
        thr = d[thr_col].fillna(d["rv_5"].median())
        is_shock = d["rv_5"] >= thr
        d["pred_dlog_iv"] = np.where(is_shock, d["pred_svi"], d["pred_prod"])
        d["_route_shock_share"] = float(is_shock.mean())
        variants.append({"name": f"B_{label}", "df": d.copy(),
                         "note": f"hard route by rv_5 ≥ trailing-90d quantile ({thr_col})"})

    # C: calendar-driven routes
    if "is_friday" in df_feat.columns:
        d = _route_blend(prod, svi, df_feat, indicator="is_friday", threshold=0.5, soft_scale=None)
        variants.append({"name": "C_is_friday", "df": d,
                         "note": "SVI on Fridays only (is_friday >= 0.5)"})
    if "is_expiry_week" in df_feat.columns:
        d = _route_blend(prod, svi, df_feat, indicator="is_expiry_week", threshold=0.5, soft_scale=None)
        variants.append({"name": "C_is_expiry_week", "df": d,
                         "note": "SVI on expiry week only"})

    # D: soft sigmoid blend
    if "rv_5" in df_feat.columns:
        thr = float(np.quantile(df_feat["rv_5"].dropna().to_numpy(), 0.50))
        scale = float(df_feat["rv_5"].std() / 4.0)  # gentle slope
        d = _route_blend(prod, svi, df_feat, indicator="rv_5", threshold=thr, soft_scale=scale)
        variants.append({"name": f"D_soft_rv5_centered_p50", "df": d,
                         "note": f"sigmoid blend on rv_5 centred at p50={thr:.4f} scale={scale:.4f}"})

    # F: simple 50/50 blend (no routing)
    pair_f = prod[["trade_date", "SECID", "m", "tau", "log_iv", "log_iv_lag",
                   "F", "K", "opt_expiry", TARGET_COL, "pred_dlog_iv"]].rename(
        columns={"pred_dlog_iv": "pred_prod"}
    ).merge(
        svi[["trade_date", "SECID", "m", "tau", "pred_dlog_iv"]].rename(
            columns={"pred_dlog_iv": "pred_svi"}
        ), on=["trade_date", "SECID", "m", "tau"], how="inner",
    )
    pair_f["pred_dlog_iv"] = 0.5 * pair_f["pred_prod"] + 0.5 * pair_f["pred_svi"]
    variants.append({"name": "F_blend_50_50", "df": pair_f,
                     "note": "naive 50/50 blend prod + SVI"})

    # F2: 70/30 weighted blend (more prod)
    pair_f2 = pair_f.copy()
    pair_f2["pred_dlog_iv"] = 0.7 * pair_f2["pred_prod"] + 0.3 * pair_f2["pred_svi"]
    variants.append({"name": "F_blend_70_30", "df": pair_f2,
                     "note": "70% prod + 30% SVI"})

    # F3: 30/70 blend (more SVI)
    pair_f3 = pair_f.copy()
    pair_f3["pred_dlog_iv"] = 0.3 * pair_f3["pred_prod"] + 0.7 * pair_f3["pred_svi"]
    variants.append({"name": "F_blend_30_70", "df": pair_f3,
                     "note": "30% prod + 70% SVI"})

    # F-grid: finer prod-weight sweep so we can locate the Pareto sweet spot
    for w_prod in (0.40, 0.45, 0.55, 0.60, 0.65):
        d = pair_f.copy()
        d["pred_dlog_iv"] = w_prod * d["pred_prod"] + (1 - w_prod) * d["pred_svi"]
        variants.append({"name": f"F_blend_{int(w_prod*100):02d}_{int((1-w_prod)*100):02d}",
                         "df": d,
                         "note": f"{int(w_prod*100)}% prod + {int((1-w_prod)*100)}% SVI"})

    # G: per-regime calibrated blend - different weight on shock vs quiet rows.
    # Наблюдение: SVI помогает в шок (+0.49pp), вредит в тихом (-1.79pp).
    # So a Pareto-optimal mix uses MORE prod on quiet rows (where SVI is wrong)
    # and MORE SVI on shock rows (where SVI is right).
    # Routing key: rv_5 vs trailing-90d p70 (the 7.2b winning indicator).
    pair_g = pair_b.copy()  # already has rolling thresholds joined
    is_shock = pair_g["rv_5"] >= pair_g["rv5_rolling_q70_90d"].fillna(pair_g["rv_5"].median())
    for (w_prod_quiet, w_prod_shock) in [(0.70, 0.30), (0.80, 0.30), (0.60, 0.40),
                                           (0.70, 0.40), (0.80, 0.40), (0.50, 0.30)]:
        d = pair_g.copy()
        w = np.where(is_shock, w_prod_shock, w_prod_quiet)
        d["pred_dlog_iv"] = w * d["pred_prod"] + (1 - w) * d["pred_svi"]
        d["_route_shock_share"] = float(is_shock.mean())
        name = f"G_per_regime_q{int(w_prod_quiet*100)}_s{int(w_prod_shock*100)}"
        variants.append({
            "name": name, "df": d.copy(),
            "note": f"quiet→{int(w_prod_quiet*100)}% prod, shock→{int(w_prod_shock*100)}% prod (router rv_5≥roll90_p70)",
        })

    # H: per-bucket calibrated blend - gamma vs vega may want different mix.
    # Diagnose 7.1 showed vega bucket benefits more from SVI than gamma; lean
    # vega heavier toward SVI.
    pair_h = pair_f.copy()
    is_short = (pair_h["tau"] * 365.0) < 30
    for (w_prod_gamma, w_prod_vega) in [(0.50, 0.30), (0.50, 0.20), (0.60, 0.30),
                                          (0.50, 0.40), (0.55, 0.30)]:
        d = pair_h.copy()
        w = np.where(is_short, w_prod_gamma, w_prod_vega)
        d["pred_dlog_iv"] = w * d["pred_prod"] + (1 - w) * d["pred_svi"]
        name = f"H_per_bucket_g{int(w_prod_gamma*100)}_v{int(w_prod_vega*100)}"
        variants.append({
            "name": name, "df": d.copy(),
            "note": f"gamma→{int(w_prod_gamma*100)}% prod, vega→{int(w_prod_vega*100)}% prod",
        })

    # I: per-regime × per-bucket blend (4-quadrant) - combines G + H.
    # Use rolling-90d p70 router for regime, 30d for bucket.
    pair_i = pair_b.copy()
    is_shock_i = pair_i["rv_5"] >= pair_i["rv5_rolling_q70_90d"].fillna(pair_i["rv_5"].median())
    is_short_i = (pair_i["tau"] * 365.0) < 30
    # Best guess from G/H findings: heavy prod on quiet/gamma, heavy SVI on shock/vega.
    quadrant_weights = [
        # (gamma_quiet, gamma_shock, vega_quiet, vega_shock) - weight on prod
        ("I_4q_quiet_heavy", (0.80, 0.40, 0.60, 0.20),
         "quadrant: gq80/gs40/vq60/vs20 prod (heavy prod on quiet/gamma)"),
        ("I_4q_balanced", (0.60, 0.30, 0.50, 0.30),
         "quadrant: gq60/gs30/vq50/vs30 prod"),
        ("I_4q_svi_heavy_vega", (0.70, 0.30, 0.40, 0.20),
         "quadrant: gq70/gs30/vq40/vs20 prod (vega→SVI)"),
    ]
    for name, (gq, gs, vq, vs), note in quadrant_weights:
        d = pair_i.copy()
        w = np.where(is_short_i & ~is_shock_i, gq,
              np.where(is_short_i & is_shock_i, gs,
                np.where(~is_short_i & ~is_shock_i, vq, vs)))
        d["pred_dlog_iv"] = w * d["pred_prod"] + (1 - w) * d["pred_svi"]
        variants.append({"name": name, "df": d, "note": note})

    out: dict = {"variants": []}
    print(f"{'name':<28s} | {'skill':>7s} | {'CI low':>7s} | {'CI hi':>7s} | "
          f"{'shock':>7s} | {'quiet':>7s} | {'gamma':>7s} | {'vega':>7s} | route%")
    print("-" * 120)
    for v in variants:
        s = _summarise(v["df"])
        s["name"] = v["name"]; s["note"] = v["note"]
        s["route_shock_share_pct"] = float(v["df"].get("_route_shock_share", pd.Series([0.0])).iloc[0]) * 100 \
            if "_route_shock_share" in v["df"].columns else None
        out["variants"].append(s)
        rs = (f"{s['route_shock_share_pct']:.1f}%" if s.get("route_shock_share_pct") is not None
              else "  -")
        print(f"{v['name']:<28s} | {s['skill_pct']:+6.2f}% | {s['ci_low_pct']:+6.2f}% | "
              f"{s['ci_high_pct']:+6.2f}% | {s['shock_pct']:+6.2f}% | {s['quiet_pct']:+6.2f}% | "
              f"{s['gamma_lt30_pct']:+6.2f}% | {s['vega_ge30_pct']:+6.2f}% | {rs}")

    out_path = ROOT / "reports" / "phase7" / "regime_ensemble_diagnose.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    log.info("wrote -> %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
