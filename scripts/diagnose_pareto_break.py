"""Диагностика причины Pareto-разрушения при добавлении SVI-фичей.

Несколько вариантов модели (порог @20d, кубическая улыбка, SVI) показывают
одинаковый паттерн: общий skill немного растёт, но «тихий» бакет падает.
Этот скрипт пытается найти, где именно в распределении предсказаний и какие
фичи отвечают за просадку, прежде чем строить режимную архитектуру.

Входы (генерируются через `validate_tier3_cv_fit.py --save-preds`):
  reports/phase4/oos_prod_huber_pb30d.parquet
  reports/phase4/oos_tier3_svi_curated_pb30d.parquet

Выходы:
  reports/phase7/pareto_diagnosis.json   - числовые результаты
  reports/phase7/pareto_diagnosis.md     - человеко-читаемое резюме

Что считается:
  1. Калибровка по режимам (mean|pred|, mean|target|, std, skill, hit-rate).
  2. Сдвиг в распределении |pred_svi| vs |pred_prod| внутри каждой
     комбинации (режим × бакет).
  3. Стабильность skill по дням: коррелирует ли разница skill с дневной RV.
  4. Автокорреляция остатков лаг 1..5 - белый шум или ещё есть структура.
  5. Поведение по фолдам: где SVI выигрывает/проигрывает?
  6. SHAP по режимам - переобучаем prod и SVI на полной выборке (через
     fit_fast, ~30 секунд каждая) и считаем mean|SHAP| отдельно на шоковых
     и тихих строках. Видим, какие фичи активны в каком режиме.

Запуск:
    .venv\\Scripts\\python.exe scripts\\diagnose_pareto_break.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate import mean_abs_shap  # noqa: E402
from model import (  # noqa: E402
    BucketIVModel, DEFAULT_FEATURES, SVI_FEATURES, TARGET_COL,
)


SHOCK_THRESHOLD = 0.10  # matches evaluate.stress_test_skill default


def _shock_mask(df: pd.DataFrame) -> pd.Series:
    abs_t = df[TARGET_COL].abs()
    day_max = df.groupby("trade_date").apply(lambda g: g[TARGET_COL].abs().max())
    shock_dates = day_max[day_max >= SHOCK_THRESHOLD].index
    return df["trade_date"].isin(shock_dates)


def _skill(y: np.ndarray, yhat: np.ndarray) -> float:
    rmse_m = float(np.sqrt(np.mean((y - yhat) ** 2)))
    rmse_p = float(np.sqrt(np.mean(y ** 2)))
    return float(1.0 - rmse_m / rmse_p) if rmse_p > 0 else float("nan")


def _per_regime_calibration(df: pd.DataFrame, pred_col: str = "pred_dlog_iv") -> dict:
    """Mean |pred|, mean |target|, std, skill, hit rate, residual stats - per regime × bucket."""
    out: dict = {}
    is_shock = _shock_mask(df)
    is_short = (df["tau"] * 365.0) < 30
    for reg_lab, reg_mask in (("shock", is_shock), ("quiet", ~is_shock)):
        for buck_lab, buck_mask in (("gamma_lt30", is_short), ("vega_ge30", ~is_short), ("all", pd.Series(True, index=df.index))):
            sub = df[reg_mask & buck_mask]
            if sub.empty:
                out[f"{reg_lab}.{buck_lab}"] = {"n": 0}
                continue
            y = sub[TARGET_COL].to_numpy()
            yhat = sub[pred_col].to_numpy()
            res = y - yhat
            sign_match = (np.sign(yhat) == np.sign(y)) & (np.abs(y) > 1e-10)
            out[f"{reg_lab}.{buck_lab}"] = {
                "n": int(len(sub)),
                "dates": int(sub["trade_date"].nunique()),
                "mean_abs_pred": float(np.mean(np.abs(yhat))),
                "mean_abs_target": float(np.mean(np.abs(y))),
                "p90_abs_pred": float(np.quantile(np.abs(yhat), 0.90)),
                "p90_abs_target": float(np.quantile(np.abs(y), 0.90)),
                "std_pred": float(np.std(yhat)),
                "std_target": float(np.std(y)),
                "skill_pct": _skill(y, yhat) * 100.0,
                "hit_rate_pct": float(np.mean(sign_match) * 100.0) if sign_match.size else float("nan"),
                "mean_residual": float(np.mean(res)),
                "std_residual": float(np.std(res)),
            }
    return out


def _pred_magnitude_shift(prod: pd.DataFrame, svi: pd.DataFrame) -> dict:
    """Compare |pred_svi| vs |pred_prod| on the same (date, SECID, m, tau) rows."""
    keys = ["trade_date", "SECID", "m", "tau"]
    merged = prod[keys + ["pred_dlog_iv", TARGET_COL]].rename(
        columns={"pred_dlog_iv": "pred_prod"}
    ).merge(
        svi[keys + ["pred_dlog_iv"]].rename(columns={"pred_dlog_iv": "pred_svi"}),
        on=keys, how="inner",
    )
    if merged.empty:
        return {"matched_rows": 0, "warning": "no overlap on join keys"}

    is_shock = _shock_mask(merged)
    out = {"matched_rows": int(len(merged))}
    for reg_lab, reg_mask in (("shock", is_shock), ("quiet", ~is_shock)):
        sub = merged[reg_mask]
        if sub.empty:
            out[reg_lab] = {"n": 0}
            continue
        ap_prod = np.abs(sub["pred_prod"].to_numpy())
        ap_svi = np.abs(sub["pred_svi"].to_numpy())
        ratio = np.where(ap_prod > 1e-8, ap_svi / np.maximum(ap_prod, 1e-8), np.nan)
        ratio = ratio[np.isfinite(ratio)]
        out[reg_lab] = {
            "n": int(len(sub)),
            "mean_abs_prod": float(ap_prod.mean()),
            "mean_abs_svi": float(ap_svi.mean()),
            "delta_mean_abs": float(ap_svi.mean() - ap_prod.mean()),
            "p90_abs_prod": float(np.quantile(ap_prod, 0.90)),
            "p90_abs_svi": float(np.quantile(ap_svi, 0.90)),
            "delta_p90_abs": float(np.quantile(ap_svi, 0.90) - np.quantile(ap_prod, 0.90)),
            "ratio_p50": float(np.median(ratio)) if ratio.size else float("nan"),
            "ratio_p90": float(np.quantile(ratio, 0.90)) if ratio.size else float("nan"),
            "share_2x_inflation_pct": float(np.mean(ratio > 2.0) * 100.0) if ratio.size else float("nan"),
        }
    return out


def _per_day_skill_stability(prod: pd.DataFrame, svi: pd.DataFrame) -> dict:
    """For each trade_date compute prod skill and SVI skill, summarise the delta."""
    def _per_day(df: pd.DataFrame, label: str) -> pd.DataFrame:
        records: list[dict] = []
        for d, g in df.groupby("trade_date"):
            y = g[TARGET_COL].to_numpy()
            yhat = g["pred_dlog_iv"].to_numpy()
            rmse_m = float(np.sqrt(np.mean((y - yhat) ** 2)))
            rmse_p = float(np.sqrt(np.mean(y ** 2))) if y.size else float("nan")
            sk = (1.0 - rmse_m / rmse_p) * 100.0 if rmse_p > 0 else float("nan")
            records.append({"trade_date": d, f"skill_{label}": sk,
                            "abs_target_max": float(np.abs(y).max()) if y.size else float("nan"),
                            "n_rows": int(len(g))})
        return pd.DataFrame.from_records(records)

    p = _per_day(prod, "prod")
    s = _per_day(svi, "svi")
    df = p.merge(s[["trade_date", "skill_svi"]], on="trade_date", how="inner")
    df["delta"] = df["skill_svi"] - df["skill_prod"]
    df["is_shock"] = df["abs_target_max"] >= SHOCK_THRESHOLD

    out = {"n_dates": int(len(df))}
    for label, mask in (("shock", df["is_shock"]), ("quiet", ~df["is_shock"])):
        sub = df[mask]
        if sub.empty:
            out[label] = {"n_dates": 0}
            continue
        out[label] = {
            "n_dates": int(len(sub)),
            "mean_skill_prod_pct": float(sub["skill_prod"].mean()),
            "mean_skill_svi_pct": float(sub["skill_svi"].mean()),
            "mean_delta_pct": float(sub["delta"].mean()),
            "median_delta_pct": float(sub["delta"].median()),
            "n_svi_wins": int((sub["delta"] > 0).sum()),
            "n_svi_losses": int((sub["delta"] < 0).sum()),
        }
    out["correlation_delta_with_abs_target_max"] = float(
        df[["delta", "abs_target_max"]].corr().iloc[0, 1]
    )
    return out


def _residual_acf(df: pd.DataFrame, lags: tuple[int, ...] = (1, 2, 5)) -> dict:
    """Per-SECID lag-k ACF of residuals (pred − target), averaged across SECIDs.

    If residuals are white noise inside a regime → model has reached the floor.
    If residual ACF is still strongly positive on quiet days → there's signal
    left to extract, the model just isn't capturing it.
    """
    df = df.sort_values(["SECID", "trade_date"]).copy()
    df["_resid"] = df["pred_dlog_iv"] - df[TARGET_COL]
    is_shock = _shock_mask(df)
    out: dict = {}
    for reg_lab, reg_mask in (("shock", is_shock), ("quiet", ~is_shock)):
        sub = df[reg_mask]
        agg: dict = {f"acf_lag{k}_mean": [] for k in lags}
        for sec, g in sub.groupby("SECID"):
            r = g["_resid"].to_numpy()
            if len(r) < max(lags) + 5:
                continue
            r = r - r.mean()
            denom = (r * r).sum()
            if denom <= 0:
                continue
            for k in lags:
                num = (r[:-k] * r[k:]).sum()
                agg[f"acf_lag{k}_mean"].append(num / denom)
        out[reg_lab] = {k: (float(np.mean(v)) if v else float("nan"))
                        for k, v in agg.items()}
        out[reg_lab]["n_secids_used"] = int(min((len(v) for v in agg.values()), default=0))
    return out


def _per_fold_breakdown(prod: pd.DataFrame, svi: pd.DataFrame) -> dict:
    keys = ["trade_date", "SECID", "m", "tau"]
    merged = prod[keys + ["fold", TARGET_COL, "pred_dlog_iv"]].rename(
        columns={"pred_dlog_iv": "pred_prod"}
    ).merge(
        svi[keys + ["pred_dlog_iv"]].rename(columns={"pred_dlog_iv": "pred_svi"}),
        on=keys, how="inner",
    )
    is_shock = _shock_mask(merged)
    merged["is_shock"] = is_shock.values
    rows: list[dict] = []
    for fold, g in merged.groupby("fold"):
        y = g[TARGET_COL].to_numpy()
        sk_prod = _skill(y, g["pred_prod"].to_numpy()) * 100
        sk_svi = _skill(y, g["pred_svi"].to_numpy()) * 100
        rows.append({
            "fold": int(fold),
            "n_rows": int(len(g)),
            "n_dates": int(g["trade_date"].nunique()),
            "shock_frac_pct": float(g["is_shock"].mean() * 100),
            "skill_prod_pct": sk_prod,
            "skill_svi_pct": sk_svi,
            "delta_pct": sk_svi - sk_prod,
        })
    return {"folds": rows}


def _per_regime_shap(df_features: pd.DataFrame, *, name: str, features: tuple[str, ...]) -> dict:
    """Refit Bucket model on the full window via fit_fast, then SHAP per regime.

    Returns top features sorted by max(mean|SHAP|@shock, mean|SHAP|@quiet) so we
    surface features that fire strongly anywhere - the interesting ones are
    those whose SHAP differs *between* regimes.
    """
    log = logging.getLogger("diagnose")
    feats = tuple(f for f in features if f in df_features.columns)
    log.info("[%s] fit_fast on %d rows / %d features", name, len(df_features), len(feats))
    t0 = time.time()
    m = BucketIVModel(features=feats, loss_function="Huber:delta=0.05",
                      eval_metric="MAE", threshold_days=30)
    m.fit_fast(df_features)
    log.info("[%s] fit_fast done in %.1fs", name, time.time() - t0)

    is_shock = _shock_mask(df_features)
    out: dict = {}
    for reg_lab, reg_mask in (("shock", is_shock), ("quiet", ~is_shock)):
        out[reg_lab] = {}
        for buck_lab, buck_model, sub_mask in (
            ("gamma_lt30", m.short_model, (df_features["tau"] * 365.0) < 30),
            ("vega_ge30", m.long_model, (df_features["tau"] * 365.0) >= 30),
        ):
            if buck_model is None or buck_model.estimator is None:
                out[reg_lab][buck_lab] = {"n": 0, "warning": "no model"}
                continue
            sub_df = df_features[reg_mask & sub_mask]
            if sub_df.empty:
                out[reg_lab][buck_lab] = {"n": 0}
                continue
            # Sample to keep SHAP cheap (CatBoost SHAP is O(rows × trees × leaves))
            sample = sub_df.sample(min(len(sub_df), 4000), random_state=42)
            X = sample[list(buck_model.features)].copy()
            for c in buck_model.cat_features:
                if c in X.columns:
                    X[c] = X[c].fillna(-1).astype("int64")
            try:
                shap = mean_abs_shap(buck_model.estimator, X)
            except Exception as e:
                out[reg_lab][buck_lab] = {"n": int(len(sub_df)), "error": str(e)}
                continue
            top = shap.head(15)
            out[reg_lab][buck_lab] = {
                "n": int(len(sub_df)),
                "n_sampled": int(len(X)),
                "top": [{"feature": f, "mean_abs_shap": float(v)} for f, v in top.items()],
            }
    return out


def _summarise_shap_diff(prod_shap: dict, svi_shap: dict) -> list[dict]:
    """For every (bucket × feature), report SVI's mean|SHAP| on shock vs quiet.

    A feature with much larger mean|SHAP| on shock than on quiet inside SVI but
    near-zero in prod is a candidate "regime-firing feature" - exactly what
    7.2 wants to gate.
    """
    rows: list[dict] = []
    for buck in ("gamma_lt30", "vega_ge30"):
        prod_shock = {x["feature"]: x["mean_abs_shap"]
                      for x in prod_shap.get("shock", {}).get(buck, {}).get("top", [])}
        prod_quiet = {x["feature"]: x["mean_abs_shap"]
                      for x in prod_shap.get("quiet", {}).get(buck, {}).get("top", [])}
        svi_shock = {x["feature"]: x["mean_abs_shap"]
                     for x in svi_shap.get("shock", {}).get(buck, {}).get("top", [])}
        svi_quiet = {x["feature"]: x["mean_abs_shap"]
                     for x in svi_shap.get("quiet", {}).get(buck, {}).get("top", [])}
        all_feats = set(svi_shock) | set(svi_quiet) | set(prod_shock) | set(prod_quiet)
        for f in all_feats:
            rows.append({
                "bucket": buck,
                "feature": f,
                "prod_shock": prod_shock.get(f, 0.0),
                "prod_quiet": prod_quiet.get(f, 0.0),
                "svi_shock": svi_shock.get(f, 0.0),
                "svi_quiet": svi_quiet.get(f, 0.0),
            })
    rows.sort(key=lambda r: max(r["svi_shock"], r["svi_quiet"]), reverse=True)
    return rows[:30]


def _md_report(out: dict) -> str:
    lines: list[str] = []
    lines.append("# Диагностика Pareto-разрушения")
    lines.append("")
    lines.append(f"Window: rows={out['inputs']['n_rows_prod']} prod / {out['inputs']['n_rows_svi']} svi.")
    lines.append("")

    lines.append("## Per-regime calibration")
    lines.append("")
    lines.append("| variant | regime.bucket | n | mean\\|pred\\| | mean\\|target\\| | std(pred) | std(target) | skill % | hit % |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for variant in ("prod", "svi"):
        for k, v in out["per_regime_calibration"][variant].items():
            if v.get("n", 0) == 0:
                continue
            lines.append(
                f"| {variant} | {k} | {v['n']} | {v['mean_abs_pred']:.4f} | "
                f"{v['mean_abs_target']:.4f} | {v['std_pred']:.4f} | "
                f"{v['std_target']:.4f} | {v['skill_pct']:+.2f} | {v['hit_rate_pct']:.1f} |"
            )
    lines.append("")

    lines.append("## Pred-magnitude shift (SVI vs prod, paired rows)")
    lines.append("")
    s = out["pred_magnitude_shift"]
    lines.append(f"Matched rows: {s['matched_rows']}.")
    lines.append("")
    lines.append("| regime | n | mean\\|prod\\| | mean\\|svi\\| | Δmean | p90\\|prod\\| | p90\\|svi\\| | Δp90 | ratio p50 | ratio p90 | %ratio>2× |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for reg in ("shock", "quiet"):
        v = s.get(reg, {})
        if v.get("n", 0) == 0:
            continue
        lines.append(
            f"| {reg} | {v['n']} | {v['mean_abs_prod']:.4f} | {v['mean_abs_svi']:.4f} | "
            f"{v['delta_mean_abs']:+.4f} | {v['p90_abs_prod']:.4f} | {v['p90_abs_svi']:.4f} | "
            f"{v['delta_p90_abs']:+.4f} | {v['ratio_p50']:.2f} | {v['ratio_p90']:.2f} | "
            f"{v['share_2x_inflation_pct']:.1f}% |"
        )
    lines.append("")

    lines.append("## Per-day skill stability")
    lines.append("")
    lines.append(f"Total dates compared: {out['per_day_skill_stability']['n_dates']}.")
    lines.append("")
    lines.append("| regime | dates | mean prod % | mean svi % | mean Δ % | median Δ % | SVI wins | SVI losses |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for reg in ("shock", "quiet"):
        v = out["per_day_skill_stability"].get(reg, {})
        if v.get("n_dates", 0) == 0:
            continue
        lines.append(
            f"| {reg} | {v['n_dates']} | {v['mean_skill_prod_pct']:+.2f} | "
            f"{v['mean_skill_svi_pct']:+.2f} | {v['mean_delta_pct']:+.2f} | "
            f"{v['median_delta_pct']:+.2f} | {v['n_svi_wins']} | {v['n_svi_losses']} |"
        )
    corr = out["per_day_skill_stability"].get("correlation_delta_with_abs_target_max", float("nan"))
    lines.append("")
    lines.append(f"Correlation(SVI−prod skill, day-max |Δlog_iv|) = {corr:+.3f}.")
    lines.append("")

    lines.append("## Residual ACF (lag 1/2/5, per regime, averaged across SECIDs)")
    lines.append("")
    lines.append("| variant | regime | ACF lag1 | ACF lag2 | ACF lag5 | n SECIDs |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for variant in ("prod", "svi"):
        for reg in ("shock", "quiet"):
            v = out["residual_acf"][variant].get(reg, {})
            lines.append(
                f"| {variant} | {reg} | {v.get('acf_lag1_mean', float('nan')):+.3f} | "
                f"{v.get('acf_lag2_mean', float('nan')):+.3f} | "
                f"{v.get('acf_lag5_mean', float('nan')):+.3f} | "
                f"{v.get('n_secids_used', 0)} |"
            )
    lines.append("")

    lines.append("## Per-fold breakdown")
    lines.append("")
    lines.append("| fold | n rows | n dates | shock % | prod skill % | svi skill % | Δ % |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in out["per_fold"]["folds"]:
        lines.append(
            f"| {r['fold']} | {r['n_rows']} | {r['n_dates']} | "
            f"{r['shock_frac_pct']:.1f} | {r['skill_prod_pct']:+.2f} | "
            f"{r['skill_svi_pct']:+.2f} | {r['delta_pct']:+.2f} |"
        )
    lines.append("")

    lines.append("## Per-regime SHAP (top by max(SVI shock, SVI quiet) |SHAP|)")
    lines.append("")
    lines.append("| bucket | feature | prod shock | prod quiet | svi shock | svi quiet | shock-quiet gap (svi) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for r in out["shap_diff"]:
        gap = r["svi_shock"] - r["svi_quiet"]
        lines.append(
            f"| {r['bucket']} | {r['feature']} | {r['prod_shock']:.4f} | "
            f"{r['prod_quiet']:.4f} | {r['svi_shock']:.4f} | {r['svi_quiet']:.4f} | "
            f"{gap:+.4f} |"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--prod", default="reports/phase4/oos_prod_huber_pb30d.parquet")
    parser.add_argument("--svi", default="reports/phase4/oos_tier3_svi_curated_pb30d.parquet")
    parser.add_argument("--features-cache", default="reports/_cache/features_full.parquet")
    parser.add_argument("--out-md", default="reports/phase7/pareto_diagnosis.md")
    parser.add_argument("--out-json", default="reports/phase7/pareto_diagnosis.json")
    parser.add_argument("--skip-shap", action="store_true",
                        help="Skip SHAP refit (faster, drops Section 6).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("diagnose")

    prod_path = ROOT / args.prod
    svi_path = ROOT / args.svi
    if not prod_path.exists() or not svi_path.exists():
        print(f"FAIL: missing OOS preds. Run: validate_tier3_cv_fit.py --save-preds first.\n  prod: {prod_path} (exists={prod_path.exists()})\n  svi:  {svi_path} (exists={svi_path.exists()})",
              file=sys.stderr)
        return 1

    log.info("loading prod=%s svi=%s", prod_path, svi_path)
    prod = pd.read_parquet(prod_path)
    svi = pd.read_parquet(svi_path)

    out: dict = {
        "inputs": {
            "prod_path": str(prod_path),
            "svi_path": str(svi_path),
            "n_rows_prod": int(len(prod)),
            "n_rows_svi": int(len(svi)),
            "n_dates_prod": int(prod["trade_date"].nunique()),
            "n_dates_svi": int(svi["trade_date"].nunique()),
        },
    }

    log.info("section 1/6: per-regime calibration")
    out["per_regime_calibration"] = {
        "prod": _per_regime_calibration(prod),
        "svi": _per_regime_calibration(svi),
    }

    log.info("section 2/6: pred-magnitude shift (paired)")
    out["pred_magnitude_shift"] = _pred_magnitude_shift(prod, svi)

    log.info("section 3/6: per-day skill stability")
    out["per_day_skill_stability"] = _per_day_skill_stability(prod, svi)

    log.info("section 4/6: residual ACF")
    out["residual_acf"] = {
        "prod": _residual_acf(prod),
        "svi": _residual_acf(svi),
    }

    log.info("section 5/6: per-fold breakdown")
    out["per_fold"] = _per_fold_breakdown(prod, svi)

    if args.skip_shap:
        log.info("section 6/6: SHAP - SKIPPED (--skip-shap)")
        out["shap_diff"] = []
    else:
        log.info("section 6/6: per-regime SHAP (refit prod + SVI on full features cache)")
        cache = ROOT / args.features_cache
        if not cache.exists():
            log.error("features cache missing: %s", cache)
            out["shap_diff"] = []
        else:
            df_feat = pd.read_parquet(cache).dropna(subset=[TARGET_COL]).reset_index(drop=True)
            prod_shap = _per_regime_shap(df_feat, name="prod", features=tuple(DEFAULT_FEATURES))
            svi_shap = _per_regime_shap(df_feat, name="svi",
                                        features=tuple(DEFAULT_FEATURES) + SVI_FEATURES)
            out["per_regime_shap_full"] = {"prod": prod_shap, "svi": svi_shap}
            out["shap_diff"] = _summarise_shap_diff(prod_shap, svi_shap)

    out_md = ROOT / args.out_md
    out_json = ROOT / args.out_json
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    out_md.write_text(_md_report(out), encoding="utf-8")
    log.info("wrote -> %s", out_json)
    log.info("wrote -> %s", out_md)
    print(f"diagnosis written to {out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
