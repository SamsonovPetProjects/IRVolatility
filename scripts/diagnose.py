"""Расширенная диагностика после прогона pipeline.py.

Запускается на сохранённой модели и OOS-предсказаниях. Считает:

  - бутстрэп CI 95% на skill (дублирует pipeline.py, для перекрёстной проверки);
  - walk-forward skill по годам;
  - стресс-разбивка: skill на шоковых днях (|Δlog_iv| ≥ 0.10) vs тихих;
  - панель no-arb (бабочка / календарь / крылья), если в parquet есть F/K/expiry;
  - среднее |SHAP| на сэмпле, отсортированное по убыванию.

Артефакты:
  reports/diagnose.md  - Markdown-сводка
  reports/diagnose.json - машинно-читаемый JSON

Скрипт независим от pipeline.py - можно гонять с разными порогами и размером
сэмпла без повторного обучения модели.

Запуск:
    .venv/Scripts/python.exe scripts/diagnose.py
    .venv/Scripts/python.exe scripts/diagnose.py --shock-threshold 0.05 --shap-rows 30000
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from catboost import CatBoostRegressor

from config import CFG
from data_loader import load_futures, load_options_chain
from evaluate import (
    bootstrap_skill_ci,
    mean_abs_shap,
    no_arb_panel,
    stress_test_skill,
    walk_forward_by_year,
)
from features import build_dataset
from model import DEFAULT_FEATURES, IVModel, TARGET_COL

log = logging.getLogger("diagnose")

REPORTS = Path("reports") / "current"
MODELS = Path("models")


def _load_oos() -> pd.DataFrame:
    p = REPORTS / "oos_predictions.parquet"
    if not p.exists():
        raise FileNotFoundError(f"missing {p} - run pipeline.py first")
    return pd.read_parquet(p)


def _load_model() -> CatBoostRegressor | dict[str, CatBoostRegressor]:
    """Load the saved CatBoost(s).

    Returns one estimator if the legacy single-model `.cbm` exists, or a
    `{"short", "long"}` для раздельной модели (BucketIVModel).
    """
    short_p = MODELS / "rts_iv_catboost.short.cbm"
    long_p = MODELS / "rts_iv_catboost.long.cbm"
    if short_p.exists() and long_p.exists():
        short_est = CatBoostRegressor()
        short_est.load_model(str(short_p))
        long_est = CatBoostRegressor()
        long_est.load_model(str(long_p))
        return {"short": short_est, "long": long_est}

    p = MODELS / "rts_iv_catboost.cbm"
    if not p.exists():
        raise FileNotFoundError(
            f"missing {p} (or {short_p} / {long_p}) - run pipeline.py first"
        )
    est = CatBoostRegressor()
    est.load_model(str(p))
    return est


FEATURE_CACHE = Path("reports") / "_cache" / "features_full.parquet"


def _load_or_build_features(start, end) -> pd.DataFrame:
    """Use the experiment-harness cached feature frame if it exists, else rebuild.

    Re-running build_dataset on a 2.3-year window takes ~15 min (per-day
    surface fits dominate). Кэш фрейма фичей пишется тем же
    frame to `reports/_features_cache_full.parquet` - reusing it cuts diagnose
    SHAP from a 17-min run to under a minute.
    """
    if FEATURE_CACHE.exists():
        log.info("loading cached feature frame: %s", FEATURE_CACHE)
        df = pd.read_parquet(FEATURE_CACHE)
        d = pd.to_datetime(df["trade_date"])
        df = df[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].reset_index(drop=True)
        return df.dropna(subset=[TARGET_COL])
    log.info("rebuilding dataset (no cache) - start=%s end=%s", start, end)
    options, _ = load_options_chain(start, end)
    futures, _ = load_futures(start, end)
    return build_dataset(options, futures).dropna(subset=[TARGET_COL])


def _build_X_for_shap(start, end, n_sample: int, seed: int) -> pd.DataFrame:
    """Sample-down feature matrix the (single) model expects - used in legacy path."""
    df = _load_or_build_features(start, end)
    helper = IVModel()
    X, _ = helper._select_xy(df)
    if len(X) > n_sample:
        X = X.sample(n=n_sample, random_state=seed).reset_index(drop=True)
    return X


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--shock-threshold", type=float, default=0.10,
                   help="|Δlog_iv| cutoff for shock-day stress-test")
    p.add_argument("--shap-rows", type=int, default=20000,
                   help="max rows used for SHAP - 20k is enough for stable means")
    p.add_argument("--bootstrap-resamples", type=int, default=1000)
    p.add_argument("--start", type=str, default=None,
                   help="optional override for SHAP feature build window")
    p.add_argument("--end", type=str, default=None)
    args = p.parse_args()

    df_oos = _load_oos()
    log.info("oos rows=%d, dates=%d, cols=%s", len(df_oos),
             df_oos["trade_date"].nunique(), list(df_oos.columns))

    summary: dict = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "n_rows": int(len(df_oos)),
        "n_dates": int(df_oos["trade_date"].nunique()),
    }

    # 1. Bootstrap CI (cross-check pipeline.py's number)
    ci = bootstrap_skill_ci(df_oos, n_resamples=args.bootstrap_resamples)
    summary["skill_ci"] = ci
    log.info("skill: %.3f%% CI [%.3f%%, %.3f%%]",
             ci["skill_point"] * 100, ci["skill_ci_low"] * 100, ci["skill_ci_high"] * 100)

    # 2. Walk-forward per year
    wf = walk_forward_by_year(df_oos)
    summary["walk_forward"] = wf.to_dict(orient="records")
    log.info("walk-forward years: %s",
             {r["year"]: f"{r['skill_pct']:+.1f}%" for r in summary["walk_forward"]})

    # 3. Stress test
    stress = stress_test_skill(df_oos, threshold=args.shock_threshold)
    summary["stress"] = stress
    log.info("stress: shock %s, quiet %s",
             stress["shock"], stress["quiet"])

    # 4. No-arb panel (only if surface coords saved)
    if {"F", "K", "opt_expiry"}.issubset(df_oos.columns):
        arb = no_arb_panel(df_oos)
        summary["no_arb"] = arb
        log.info("no-arb: butterfly %.2f%% calendar %.2f%% wing %.2f%%",
                 arb["butterfly_rate"] * 100, arb["calendar_rate"] * 100,
                 arb["wing_rate"] * 100)
    else:
        summary["no_arb"] = None
        log.warning("oos parquet missing F/K/opt_expiry - re-run pipeline.py to enable no-arb panel")

    # 5. SHAP - per-bucket aware. For per-bucket models we report SHAP per
    # sub-model and the bucket-weighted average, since the `m`-importance
    # claim ("vega bucket lets smile signal surface") only shows up in the
    # long-model SHAP - averaged across both, gamma's near-zero `m` drags
    # the headline number down.
    start = pd.Timestamp(args.start).date() if args.start else CFG.data.start_date
    end = pd.Timestamp(args.end).date() if args.end else CFG.data.end_date
    shap = None
    try:
        X = _build_X_for_shap(start, end, n_sample=args.shap_rows, seed=42)
        loaded = _load_model()
        if isinstance(loaded, dict):
            # Need the τ column to split, but _select_xy drops it from X.
            # Re-derive the split mask from the same sample. Note: df_all
            # carries non-contiguous indices from dropna; we keep them
            # consistent across X / tau and only reset at the very end so
            # boolean masking by position is safe.
            df_all = _load_or_build_features(start, end)
            helper = IVModel()
            X_full, _ = helper._select_xy(df_all)
            tau_full = df_all["tau"]
            n_sample = min(len(X_full), args.shap_rows)
            sample_idx = X_full.sample(n=n_sample, random_state=42).index
            X_sampled = X_full.loc[sample_idx]
            tau_sampled = tau_full.loc[sample_idx]
            is_short = (tau_sampled.to_numpy() * 365.0) < CFG.model.bucket_threshold_days

            X_short = X_sampled.iloc[is_short].reset_index(drop=True)
            X_long = X_sampled.iloc[~is_short].reset_index(drop=True)

            shap_short = mean_abs_shap(loaded["short"], X_short) if len(X_short) else pd.Series(dtype=float)
            shap_long = mean_abs_shap(loaded["long"], X_long) if len(X_long) else pd.Series(dtype=float)
            # Weighted average by row counts in the sample
            w_short = float(is_short.sum())
            w_long = float((~is_short).sum())
            combined = pd.concat([shap_short.rename("short"), shap_long.rename("long")], axis=1).fillna(0.0)
            combined["weighted"] = (combined["short"] * w_short + combined["long"] * w_long) / max(w_short + w_long, 1)
            shap = combined.sort_values("weighted", ascending=False)
            summary["shap_per_bucket_top20"] = {
                "short_top20": {k: float(v) for k, v in shap_short.head(20).items()},
                "long_top20": {k: float(v) for k, v in shap_long.head(20).items()},
                "weighted_top20": {k: float(v) for k, v in shap["weighted"].head(20).items()},
            }
            log.info("SHAP short top-5: %s", {k: round(v, 6) for k, v in shap_short.head(5).items()})
            log.info("SHAP long  top-5: %s", {k: round(v, 6) for k, v in shap_long.head(5).items()})
        else:
            shap = mean_abs_shap(loaded, X)
            summary["shap_top20"] = {k: float(v) for k, v in shap.head(20).items()}
            log.info("SHAP top-5: %s",
                     {k: round(v, 5) for k, v in shap.head(5).items()})
    except Exception as e:
        log.warning("SHAP step failed: %s", e)
        summary.setdefault("shap_top20", None)

    # Write outputs
    REPORTS.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS / "diagnose.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    md = []
    md.append("# RTS IV forecast - extended diagnostics")
    md.append("")
    md.append(f"- Generated: {summary['generated']}")
    md.append(f"- OOS rows: **{summary['n_rows']}**, dates: **{summary['n_dates']}**")
    md.append("")
    md.append("## Skill (bootstrap)")
    md.append("")
    md.append(f"- Point estimate: **{ci['skill_point'] * 100:+.2f}%**")
    md.append(f"- 95% CI: [{ci['skill_ci_low'] * 100:+.2f}%, {ci['skill_ci_high'] * 100:+.2f}%]")
    md.append(f"- Bootstrap mean: {ci['skill_mean_bootstrap'] * 100:+.2f}% across "
              f"{ci['n_resamples_used']} resamples over {ci['n_dates']} dates")
    md.append("")
    md.append("## Walk-forward by year")
    md.append("")
    md.append("```")
    md.append(wf.to_string(index=False) if not wf.empty else "(no data)")
    md.append("```")
    md.append("")
    md.append(f"## Stress test (shock threshold |Δlog_iv| ≥ {args.shock_threshold:.2f})")
    md.append("")
    md.append("| bucket | n | dates | RMSE model | RMSE persistence | skill |")
    md.append("| --- | --- | --- | --- | --- | --- |")
    for key in ("shock", "quiet"):
        b = stress[key]
        if b.get("n", 0) == 0:
            md.append(f"| {b.get('label', key)} | 0 | - | - | - | - |")
            continue
        md.append(
            f"| {b['label']} | {b['n']} | {b['dates']} | {b['rmse_model']:.5f} | "
            f"{b['rmse_persistence']:.5f} | {b['skill_pct']:+.2f}% |"
        )
    md.append("")
    if summary.get("no_arb"):
        a = summary["no_arb"]
        md.append("## No-arb violation rates")
        md.append("")
        md.append(f"| check | rate | n |")
        md.append(f"| --- | --- | --- |")
        md.append(f"| butterfly | {a['butterfly_rate'] * 100:.2f}% | {a['butterfly_n']} |")
        md.append(f"| calendar | {a['calendar_rate'] * 100:.2f}% | {a['calendar_n']} |")
        md.append(f"| wing | {a['wing_rate'] * 100:.2f}% | {a['wing_n']} |")
        md.append("")
    if shap is not None:
        md.append("## Top-20 features by mean |SHAP|")
        md.append("")
        if isinstance(shap, pd.DataFrame):
            # Per-bucket: print three blocks side by side.
            md.append("```")
            md.append("WEIGHTED (rows-weighted average of short + long SHAP)")
            md.append(shap["weighted"].head(20).to_string())
            md.append("")
            md.append("SHORT (gamma <30d) bucket")
            md.append(shap["short"].sort_values(ascending=False).head(20).to_string())
            md.append("")
            md.append("LONG (vega ≥30d) bucket")
            md.append(shap["long"].sort_values(ascending=False).head(20).to_string())
            md.append("```")
        else:
            md.append("```")
            md.append(shap.head(20).to_string())
            md.append("```")
        md.append("")

    md_path = REPORTS / "diagnose.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    log.info("wrote %s and %s", md_path, json_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
