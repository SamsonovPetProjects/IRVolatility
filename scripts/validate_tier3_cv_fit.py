"""cv_fit-харнесс для проверки кандидатных наборов фичей.

Быстрые ablation корректно ранжируют по общему skill, но недооценивают
стабильность в тихих режимах - провал quiet-бакета виден только в cv_fit.
Перед тем как менять дефолт CFG, каждый кандидат должен пройти cv_fit
на полном окне.

Этот скрипт прогоняет тот же OOS-протокол, что и `pipeline.oos_predictions`,
сразу для нескольких наборов фичей за один проход по закэшированному фрейму.
Выдаёт один JSON со всеми метриками рядом - сравнение честное, без утечек.

Запуск:
    .venv\\Scripts\\python.exe scripts\\validate_tier3_cv_fit.py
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

from evaluate import (  # noqa: E402
    bootstrap_skill_ci, evaluate, no_arb_panel,
    stress_test_skill, walk_forward_by_year,
)
from model import (  # noqa: E402
    BucketIVModel, CUBIC_SMILE_FEATURES, DEFAULT_FEATURES, DateExpandingSplit,
    IVModel, MACRO_FEATURES, MACRO_FEATURES_FULL, RegimeGatedModel,
    SVI_FEATURES, SVI_FEATURES_FULL, TARGET_COL, TRADESTATS_FEATURES,
)


VARIANTS = [
    {
        "name": "prod_huber_pb30d",
        "features": tuple(DEFAULT_FEATURES),
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "Prod-baseline (Huber + per-bucket@30d) - совпадает с дефолтами CFG.model",
    },
    {
        "name": "tier3_svi_curated_pb30d",
        "features": tuple(DEFAULT_FEATURES) + SVI_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "Prod + кураторский SVI (b/rho/sigma/atm_var/wings/skew/min_var)",
    },
    {
        "name": "tier3_combo_ts_svi_pb30d",
        "features": tuple(DEFAULT_FEATURES) + TRADESTATS_FEATURES + SVI_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "Комбо: prod + tradestats (куратор) + SVI (куратор)",
    },
    {
        "name": "tier3_cubic_smile_pb30d",
        "features": tuple(DEFAULT_FEATURES) + CUBIC_SMILE_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "Prod + кубическая улыбка (m_cubed + m²×atm + m²×term)",
    },
    # Regime-gated SVI: SVI-фичи только на строках, отнесённых к шоку.
    # Three quantile candidates so we can pick the routing rate empirically.
    # rv_5 quantile q corresponds roughly to (1-q) of rows being routed to shock.
    {
        "name": "tier3_svi_regime_gated_q70",
        "kind": "regime_gated",
        "features_quiet": tuple(DEFAULT_FEATURES),
        "features_shock": tuple(DEFAULT_FEATURES) + SVI_FEATURES,
        "regime_quantile": 0.70,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "SVI только на верхних 30% строк по rv5 (порог q=0.70)",
    },
    {
        "name": "tier3_svi_regime_gated_q85",
        "kind": "regime_gated",
        "features_quiet": tuple(DEFAULT_FEATURES),
        "features_shock": tuple(DEFAULT_FEATURES) + SVI_FEATURES,
        "regime_quantile": 0.85,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "SVI только на верхних 15% строк по rv5 (порог q=0.85, ≈ реальная доля шока)",
    },
    # Макро как третий компонент смеси. Нужны OOS-предсказания,
    # preds (not fast-fit) to make the 3-way blend (prod + svi + macro)
    # comparison apples-to-apples with cached prod / svi parquets.
    {
        "name": "tier3_macro_curated_pb30d",
        "features": tuple(DEFAULT_FEATURES) + MACRO_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "Prod-фичи + кураторский макро (USD/MOEX/OFZ/Brent) поверх Huber+pb30d",
    },
    # Макро только на «шоковых» строках. Та же архитектура RegimeGatedModel,
    # что и для SVI. Гипотеза: ограничение макро шоковыми строками может
    # уберечь quiet-бакет. Пробуем два квантиля маршрутизации.
    {
        "name": "tier3_macro_regime_gated_q70",
        "kind": "regime_gated",
        "features_quiet": tuple(DEFAULT_FEATURES),
        "features_shock": tuple(DEFAULT_FEATURES) + MACRO_FEATURES,
        "regime_quantile": 0.70,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "Макро только на верхних 30% по rv5 (q=0.70)",
    },
    {
        "name": "tier3_macro_regime_gated_q85",
        "kind": "regime_gated",
        "features_quiet": tuple(DEFAULT_FEATURES),
        "features_shock": tuple(DEFAULT_FEATURES) + MACRO_FEATURES,
        "regime_quantile": 0.85,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "threshold_days": 30,
        "note": "Макро только на верхних 15% по rv5 (q=0.85, ≈ реальная доля шока)",
    },
]


def _summarise(df_oos: pd.DataFrame) -> dict:
    rep = evaluate(df_oos)
    skill = 1.0 - rep.overall["rmse_dlog_iv"] / max(rep.baselines["persistence_rmse"], 1e-12)
    ci = bootstrap_skill_ci(df_oos)
    wf = walk_forward_by_year(df_oos)
    arb = no_arb_panel(df_oos)
    stress = stress_test_skill(df_oos)

    is_short = (df_oos["tau"] * 365.0) < 30  # diag split - always at 30d
    bucket = {}
    for label, mask in (("gamma_lt30", is_short), ("vega_ge30", ~is_short)):
        sub = df_oos[mask]
        if sub.empty:
            bucket[label] = {"n": 0}
            continue
        y = sub[TARGET_COL].to_numpy()
        yhat = sub["pred_dlog_iv"].to_numpy()
        rmse_m = float(np.sqrt(np.mean((y - yhat) ** 2)))
        rmse_p = float(np.sqrt(np.mean(y ** 2)))
        bucket[label] = {
            "n": int(len(sub)),
            "skill_pct": float((1.0 - rmse_m / rmse_p) * 100.0) if rmse_p > 0 else float("nan"),
        }

    return {
        "n_rows_oos": int(len(df_oos)),
        "n_dates_oos": int(df_oos["trade_date"].nunique()),
        "skill_pct": skill * 100.0,
        "skill_ci_low_pct": ci["skill_ci_low"] * 100.0,
        "skill_ci_high_pct": ci["skill_ci_high"] * 100.0,
        "calendar_arb_pct": arb["calendar_rate"] * 100.0,
        "shock_skill_pct": stress["shock"].get("skill_pct", float("nan")),
        "quiet_skill_pct": stress["quiet"].get("skill_pct", float("nan")),
        "walk_forward": wf.to_dict(orient="records") if not wf.empty else [],
        "per_bucket_at_30d": bucket,
    }


def _oos_cv_fit(
    df: pd.DataFrame,
    *,
    variant: dict,
) -> pd.DataFrame:
    """Run cv_fit per outer fold, gather OOS predictions.

    Honours `variant['kind']`:
      - default (None): single feature set, BucketIVModel or IVModel.
      - 'regime_gated': RegimeGatedModel with separate quiet/shock feature sets.
    """
    kind = variant.get("kind")
    loss = variant["loss"]
    per_bucket = variant["per_bucket"]
    threshold_days = variant["threshold_days"]

    if kind == "regime_gated":
        feats_quiet = tuple(f for f in variant["features_quiet"] if f in df.columns)
        feats_shock = tuple(f for f in variant["features_shock"] if f in df.columns)
        regime_quantile = float(variant.get("regime_quantile", 0.70))
        feats_log = (f"feats_quiet={len(feats_quiet)} feats_shock={len(feats_shock)} "
                     f"regime_q={regime_quantile}")
    else:
        feats = tuple(f for f in variant["features"] if f in df.columns)
        feats_log = f"feats={len(feats)}"
    logging.info("OOS cv_fit start: kind=%s %s per_bucket=%s threshold=%d loss=%s",
                 kind or "single", feats_log, per_bucket, threshold_days, loss)

    splitter = DateExpandingSplit()
    parts: list[pd.DataFrame] = []
    t0 = time.time()
    for fold, (tr, va) in enumerate(splitter.split(df)):
        if kind == "regime_gated":
            m = RegimeGatedModel(
                features_quiet=feats_quiet,
                features_shock=feats_shock,
                threshold_days=threshold_days,
                loss_function=loss,
                eval_metric="MAE",
                regime_kind="rv5_quantile",
                regime_column="rv_5",
                regime_quantile=regime_quantile,
            )
        elif per_bucket:
            m = BucketIVModel(features=feats, loss_function=loss,
                              eval_metric="MAE", threshold_days=threshold_days)
        else:
            m = IVModel(features=feats, loss_function=loss, eval_metric="MAE")
        m.cv_fit(df.iloc[tr].copy())
        pred = m.predict(df.iloc[va])
        sub = df.iloc[va].copy()
        sub["pred_dlog_iv"] = pred
        sub["fold"] = fold
        parts.append(sub)
        logging.info("fold %d: n=%d  elapsed=%.1fs", fold, len(sub), time.time() - t0)
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None,
                        help="Run only the listed variant names (substring-match on variant['name']).")
    parser.add_argument("--out", default=None,
                        help="Output JSON path. Default: reports/phase4/validate_tier3_cv_fit.json")
    parser.add_argument("--save-preds", action="store_true",
                        help="Save per-variant OOS predictions to reports/phase4/oos_<variant>.parquet")
    parser.add_argument("--feature-cache", default=None,
                        help=("Override the feature-cache parquet path. Default: "
                              "reports/_cache/features_full.parquet. Макро "
                              "variants need features_full_blend_run.parquet."))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("validate_tier3")

    cache = (Path(args.feature_cache) if args.feature_cache
             else ROOT / "reports" / "_cache" / "features_full.parquet")
    if not cache.exists():
        print(f"FAIL: {cache} not found; run scripts/experiments.py first", file=sys.stderr)
        return 1
    df = pd.read_parquet(cache).dropna(subset=[TARGET_COL]).reset_index(drop=True)
    log.info("loaded cached features: rows=%d, dates=%d, cols=%d",
             len(df), df["trade_date"].nunique(), len(df.columns))

    out_path = Path(args.out) if args.out else ROOT / "reports" / "phase4" / "validate_tier3_cv_fit.json"

    # Load existing output if present so we can merge new variant runs without losing prior ones.
    existing: dict = {"window": {}, "variants": []}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {"window": {}, "variants": []}
    by_name = {v.get("name"): v for v in existing.get("variants", [])}

    if args.only:
        selected = [v for v in VARIANTS if any(s in v["name"] for s in args.only)]
        if not selected:
            log.error("no VARIANTS matched --only filter: %s", args.only)
            return 1
    else:
        selected = list(VARIANTS)
    log.info("running %d variant(s): %s", len(selected), [v["name"] for v in selected])

    for v in selected:
        log.info("=== %s ===", v["name"])
        df_oos = _oos_cv_fit(df, variant=v)
        s = _summarise(df_oos)
        log.info("  skill=%+.2f%% CI[%+.2f, %+.2f]  shock=%+.2f%% quiet=%+.2f%%",
                 s["skill_pct"], s["skill_ci_low_pct"], s["skill_ci_high_pct"],
                 s["shock_skill_pct"], s["quiet_skill_pct"])
        if args.save_preds:
            preds_path = ROOT / "reports" / "phase4" / f"oos_{v['name']}.parquet"
            keep_cols = [c for c in (
                "trade_date", "SECID", "m", "tau", "log_iv", "log_iv_lag",
                TARGET_COL, "pred_dlog_iv", "fold", "F", "K", "opt_expiry",
            ) if c in df_oos.columns]
            df_oos[keep_cols].to_parquet(preds_path, index=False)
            log.info("  saved oos preds -> %s", preds_path)
        if v.get("kind") == "regime_gated":
            n_feats = len(v.get("features_quiet", ())) + len(v.get("features_shock", ()))
        else:
            n_feats = len(v.get("features", ()))
        by_name[v["name"]] = {"name": v["name"], "note": v["note"], "config": {
            "kind": v.get("kind"),
            "loss": v["loss"], "per_bucket": v["per_bucket"],
            "threshold_days": v["threshold_days"],
            "n_features": n_feats,
            "regime_quantile": v.get("regime_quantile"),
        }, **s}

    out = {
        "window": {
            "trade_date_min": str(df["trade_date"].min()),
            "trade_date_max": str(df["trade_date"].max()),
        },
        "variants": list(by_name.values()),
    }
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    log.info("wrote -> %s", out_path)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
