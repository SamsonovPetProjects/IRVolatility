"""cv_fit с плавным затуханием весов на ближних экспирациях.

Бинарное отсечение «τ<10 = выкинуть» ломает тихий бакет. Гипотеза: дело
в том, что меняется *форма* обучающей выборки. Плавный (taper) понижающий
коэффициент по τ может сохранить форму и не сломать тихий бакет.

Схемы весов:
 - baseline    : w = 1 для всех (контроль)
 - linear_30   : w = min(tau_days, 30) / 30 (5d → 0.17)
 - linear_15   : w = min(tau_days, 15) / 15 (5d → 0.33)
 - quad_30     : w = (min(tau_days, 30) / 30)**2 (5d → 0.028)
 - cap_low_15  : w = 0 при tau<15 иначе 1 (= отрезание на 15, контроль)

Внутри обходим `IVModel` и собираем CatBoost напрямую, чтобы можно было
передавать `sample_weight=`. Гиперпараметры те же, что в `CFG.model`
(Huber:δ=0.05 + per-bucket@30d).

Выход: `reports/phase8/tau_weighted_cv_fit.{json,md}`.

Бюджет времени: ~3 минуты на каждую схему (10 outer-фолдов × 2 inner-бакета).
5 схем ≈ 15 минут.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CFG # noqa: E402
from evaluate import ( # noqa: E402
 bootstrap_skill_ci, evaluate, no_arb_panel,
 stress_test_skill, walk_forward_by_year,
)
from model import DateExpandingSplit, DEFAULT_FEATURES, TARGET_COL # noqa: E402

CAT_FEATURES = ("dow", "is_monday", "is_friday", "is_expiry_week")
THRESHOLD_DAYS = 30 # gamma <30, vega >=30


def _build_estimator() -> CatBoostRegressor:
 return CatBoostRegressor(
 iterations=CFG.model.iterations,
 learning_rate=CFG.model.learning_rate,
 depth=CFG.model.depth,
 l2_leaf_reg=CFG.model.l2_leaf_reg,
 loss_function="Huber:delta=0.05",
 eval_metric="MAE",
 random_seed=CFG.model.random_seed,
 verbose=False,
 allow_writing_files=False,
 )


def _select_xy(df: pd.DataFrame, features: tuple[str, ...]):
 present = [f for f in features if f in df.columns]
 X = df[present].copy()
 for c in CAT_FEATURES:
 if c in X.columns:
 X[c] = X[c].fillna(-1).astype("int64")
 y = df[TARGET_COL]
 cat_idx = [i for i, f in enumerate(present) if f in CAT_FEATURES]
 return X, y, cat_idx


def _compute_weight(df: pd.DataFrame, scheme: str) -> np.ndarray:
 tau_days = (df["tau"].to_numpy() * 365.0)
 if scheme == "baseline":
 return np.ones(len(df))
 if scheme == "linear_30":
 return np.minimum(tau_days, 30.0) / 30.0
 if scheme == "linear_15":
 return np.minimum(tau_days, 15.0) / 15.0
 if scheme == "quad_30":
 x = np.minimum(tau_days, 30.0) / 30.0
 return x * x
 if scheme == "cap_low_15":
 return (tau_days >= 15.0).astype(float)
 raise ValueError(f"unknown scheme {scheme}")


def _fit_bucket_with_weights(
 df_tr: pd.DataFrame,
 df_va: pd.DataFrame | None,
 *,
 features: tuple[str, ...],
 weights_tr: np.ndarray,
) -> CatBoostRegressor:
 """Fit one CatBoost on a bucket-slice, with sample weights, using a single
 date-stratified internal holdout from `df_tr` for early stopping."""
 # Carve last 20% of dates as inner-validation set
 dates = pd.to_datetime(df_tr["trade_date"]).sort_values().unique()
 if len(dates) >= 4:
 cut = dates[max(int(len(dates) * 0.8), 1)]
 ts = pd.to_datetime(df_tr["trade_date"])
 inner_tr_mask = (ts < cut).to_numpy()
 inner_va_mask = (ts >= cut).to_numpy()
 else:
 inner_tr_mask = np.ones(len(df_tr), dtype=bool)
 inner_va_mask = np.zeros(len(df_tr), dtype=bool)

 X, y, cat_idx = _select_xy(df_tr, features)
 train_pool = Pool(X[inner_tr_mask], y[inner_tr_mask],
 weight=weights_tr[inner_tr_mask], cat_features=cat_idx)
 if inner_va_mask.any():
 val_pool = Pool(X[inner_va_mask], y[inner_va_mask],
 weight=weights_tr[inner_va_mask], cat_features=cat_idx)
 est = _build_estimator()
 est.fit(train_pool, eval_set=val_pool,
 early_stopping_rounds=CFG.model.early_stopping_rounds, verbose=False)
 else:
 est = _build_estimator()
 est.fit(train_pool, verbose=False)
 return est


def _predict(est: CatBoostRegressor, df: pd.DataFrame, features: tuple[str, ...]) -> np.ndarray:
 X, _, _ = _select_xy(df, features)
 return est.predict(X)


def _oos_cv_weighted(df: pd.DataFrame, *, scheme: str, features: tuple[str, ...]) -> pd.DataFrame:
 splitter = DateExpandingSplit()
 parts: list[pd.DataFrame] = []
 weights_all = _compute_weight(df, scheme)
 tau_days_all = df["tau"].to_numpy() * 365.0
 is_short_all = tau_days_all < THRESHOLD_DAYS

 t0 = time.time()
 for fold, (tr, va) in enumerate(splitter.split(df)):
 df_tr = df.iloc[tr].copy()
 df_va = df.iloc[va].copy()
 w_tr = weights_all[tr]
 w_va = weights_all[va] # not used, kept for symmetry
 is_short_tr = is_short_all[tr]
 is_short_va = is_short_all[va]

 # Gamma bucket (τ < 30)
 tr_short = df_tr[is_short_tr]
 va_short = df_va[is_short_va]
 # Bias the gamma weight too: drop rows where weight=0 to avoid degenerate fits
 w_short_tr = w_tr[is_short_tr]
 keep_short = w_short_tr > 0.0
 if keep_short.any() and len(va_short) > 0:
 est_short = _fit_bucket_with_weights(
 tr_short[keep_short], None,
 features=features, weights_tr=w_short_tr[keep_short],
 )
 pred_short = _predict(est_short, va_short, features)
 else:
 pred_short = np.zeros(len(va_short))

 # Vega bucket (τ ≥ 30)
 tr_long = df_tr[~is_short_tr]
 va_long = df_va[~is_short_va]
 w_long_tr = w_tr[~is_short_tr]
 keep_long = w_long_tr > 0.0
 if keep_long.any() and len(va_long) > 0:
 est_long = _fit_bucket_with_weights(
 tr_long[keep_long], None,
 features=features, weights_tr=w_long_tr[keep_long],
 )
 pred_long = _predict(est_long, va_long, features)
 else:
 pred_long = np.zeros(len(va_long))

 # Stitch predictions back to val frame in original row order
 df_va_out = df_va.copy()
 df_va_out["pred_dlog_iv"] = np.nan
 df_va_out.loc[is_short_va, "pred_dlog_iv"] = pred_short
 df_va_out.loc[~is_short_va, "pred_dlog_iv"] = pred_long
 df_va_out["fold"] = fold
 parts.append(df_va_out)

 logging.info("scheme=%s fold=%d n_va=%d (short=%d long=%d) elapsed=%.1fs",
 scheme, fold, len(df_va_out),
 int(is_short_va.sum()), int((~is_short_va).sum()),
 time.time() - t0)

 return pd.concat(parts, ignore_index=True)


def _summarise(df_oos: pd.DataFrame) -> dict:
 rep = evaluate(df_oos)
 skill = 1.0 - rep.overall["rmse_dlog_iv"] / max(rep.baselines["persistence_rmse"], 1e-12)
 ci = bootstrap_skill_ci(df_oos)
 wf = walk_forward_by_year(df_oos)
 arb = no_arb_panel(df_oos)
 stress = stress_test_skill(df_oos)

 is_short = (df_oos["tau"] * 365.0) < THRESHOLD_DAYS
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


SCHEMES = ["baseline", "linear_30", "linear_15", "quad_30", "cap_low_15"]


def main() -> int:
 import argparse
 parser = argparse.ArgumentParser()
 parser.add_argument("--feature-cache", default=None)
 parser.add_argument("--out", default=None)
 parser.add_argument("--only", nargs="*", default=None,
 help="Substring-match on scheme name; e.g. --only linear_30")
 args = parser.parse_args()

 logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
 log = logging.getLogger("tau_weighted")

 cache = (Path(args.feature_cache) if args.feature_cache
 else ROOT / "reports" / "_cache" / "features_full.parquet")
 if not cache.exists():
 print(f"FAIL: {cache} not found", file=sys.stderr)
 return 1
 df = pd.read_parquet(cache).dropna(subset=[TARGET_COL]).reset_index(drop=True)
 log.info("loaded cache: rows=%d dates=%d", len(df), df["trade_date"].nunique())

 out_path = Path(args.out) if args.out else ROOT / "reports" / "phase8" / "tau_weighted_cv_fit.json"
 md_path = out_path.with_suffix(".md")

 feats = tuple(f for f in DEFAULT_FEATURES if f in df.columns)
 log.info("features=%d", len(feats))

 schemes = SCHEMES
 if args.only:
 schemes = [s for s in SCHEMES if any(t in s for t in args.only)]
 if not schemes:
 log.error("no schemes matched --only %s", args.only)
 return 1

 existing: dict = {"window": {}, "schemes": []}
 if out_path.exists():
 try:
 existing = json.loads(out_path.read_text(encoding="utf-8"))
 except Exception:
 pass
 by_name = {s.get("name"): s for s in existing.get("schemes", [])}

 for scheme in schemes:
 log.info("=== %s ===", scheme)
 df_oos = _oos_cv_weighted(df, scheme=scheme, features=feats)
 s = _summarise(df_oos)
 log.info(" skill=%+.2f%% CI[%+.2f, %+.2f] shock=%+.2f%% quiet=%+.2f%% gamma=%+.2f%% vega=%+.2f%%",
 s["skill_pct"], s["skill_ci_low_pct"], s["skill_ci_high_pct"],
 s["shock_skill_pct"], s["quiet_skill_pct"],
 s["per_bucket_at_30d"]["gamma_lt30"].get("skill_pct", float("nan")),
 s["per_bucket_at_30d"]["vega_ge30"].get("skill_pct", float("nan")))
 by_name[scheme] = {"name": scheme, **s}

 out = {
 "window": {
 "trade_date_min": str(df["trade_date"].min()),
 "trade_date_max": str(df["trade_date"].max()),
 "n_features": len(feats),
 },
 "schemes": list(by_name.values()),
 }
 out_path.parent.mkdir(parents=True, exist_ok=True)
 out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
 log.info("wrote -> %s", out_path)

 lines = [
 "# cv_fit с плавным затуханием весов по τ",
 "",
 f"Window {out['window']['trade_date_min']} .. {out['window']['trade_date_max']} "
 f"({out['window']['n_features']} prod features). "
 "Each scheme: weight = f(tau_days), passed to CatBoost via Pool(weight=). "
 "Same arch as prod sub-model: Huber:delta=0.05 + per-bucket@30d.",
 "",
 "Schemes:",
 "- `baseline` w = 1 (sanity vs cut_5_270 from tau_cutoff_cv_fit)",
 "- `linear_30` w = min(tau_days, 30) / 30 (5d gets 0.17, 30d gets 1.0)",
 "- `linear_15` w = min(tau_days, 15) / 15 (5d gets 0.33, 15d+ gets 1.0)",
 "- `quad_30` w = (min(tau_days, 30) / 30)^2 (5d gets 0.028)",
 "- `cap_low_15` w = 0 if tau<15 else 1 (sanity vs cut_15_270)",
 "",
 "| scheme | n OOS | dates | skill | CI low | CI high | shock | quiet | gamma <30d | vega >=30d | calendar arb |",
 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
 ]
 for s in out["schemes"]:
 gamma = s["per_bucket_at_30d"].get("gamma_lt30", {}).get("skill_pct", float("nan"))
 vega = s["per_bucket_at_30d"].get("vega_ge30", {}).get("skill_pct", float("nan"))
 lines.append(
 f"| **{s['name']}** | {s['n_rows_oos']} | {s['n_dates_oos']} | "
 f"{s['skill_pct']:+.2f}% | {s['skill_ci_low_pct']:+.2f}% | {s['skill_ci_high_pct']:+.2f}% | "
 f"{s['shock_skill_pct']:+.2f}% | {s['quiet_skill_pct']:+.2f}% | "
 f"{gamma:+.2f}% | {vega:+.2f}% | {s['calendar_arb_pct']:.2f}% |"
 )
 lines.extend([
 "",
 "## Reading",
 "",
 "**baseline** must reproduce `cut_5_270` from `tau_cutoff_cv_fit.md` "
 "(skill +1.77%, CI low +0.31%, quiet +1.64%). If not, the standalone "
 "fit-loop has a bug; numbers below are unreliable.",
 "",
 "**Pareto winner** beats baseline on every regime (shock, quiet, gamma, vega) "
 "while skill or CI low improves. If a tapered scheme reproduces the binary-cut "
 "headline lift WITHOUT collapsing quiet, it ships - `linear_30` would become "
 "the production weight scheme (compatible with current architecture, no model "
 "loader changes).",
 ])
 md_path.write_text("\n".join(lines), encoding="utf-8")
 log.info("wrote -> %s", md_path)
 return 0


if __name__ == "__main__":
 sys.exit(main())
