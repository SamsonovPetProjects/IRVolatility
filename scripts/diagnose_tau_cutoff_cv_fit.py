"""Честная cv_fit-проверка отсечения по τ при обучении.

Если отрезать ближние экспирации перед обучением, модель не будет
учиться на шумных данных. Здесь грузим закэшированный фрейм фичей,
фильтруем строки `tau_days >= cut` ДО тренировки и прогоняем тот же
OOS-протокол, что и `pipeline.oos_predictions`.

Варианты порогов:
 - cut_5_270  : текущий дефолт (контроль)
 - cut_10_270 : отрезать [5,10), сохранить хвост
 - cut_15_270 : отрезать [5,15)
 - cut_10_120 : отрезать и ближние [5,10), и дальние [120,180)

Выход: `reports/phase8/tau_cutoff_cv_fit.{json,md}`.

Бюджет времени: ~3 минуты на каждый порог (per_bucket inner-CV внутри
10 outer-фолдов). 4 порога ≈ 12-15 минут.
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

from evaluate import ( # noqa: E402
 bootstrap_skill_ci, evaluate, no_arb_panel,
 stress_test_skill, walk_forward_by_year,
)
from model import ( # noqa: E402
 BucketIVModel, DEFAULT_FEATURES, DateExpandingSplit, TARGET_COL,
)


CUTS = [
 {"name": "cut_5_270", "min_tau": 5, "max_tau": 270},
 {"name": "cut_10_270", "min_tau": 10, "max_tau": 270},
 {"name": "cut_15_270", "min_tau": 15, "max_tau": 270},
 {"name": "cut_10_120", "min_tau": 10, "max_tau": 120},
]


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


def _oos_cv_fit(df: pd.DataFrame, *, features: tuple[str, ...]) -> pd.DataFrame:
 """Run cv_fit per outer fold, gather OOS predictions on a Huber+pb@30d
 BucketIVModel - same protocol as `pipeline.oos_predictions`.
 """
 splitter = DateExpandingSplit()
 parts: list[pd.DataFrame] = []
 t0 = time.time()
 for fold, (tr, va) in enumerate(splitter.split(df)):
 m = BucketIVModel(
 features=features,
 loss_function="Huber:delta=0.05",
 eval_metric="MAE",
 threshold_days=30,
 )
 m.cv_fit(df.iloc[tr].copy())
 pred = m.predict(df.iloc[va])
 sub = df.iloc[va].copy()
 sub["pred_dlog_iv"] = pred
 sub["fold"] = fold
 parts.append(sub)
 logging.info("fold %d: n=%d elapsed=%.1fs", fold, len(sub), time.time() - t0)
 return pd.concat(parts, ignore_index=True)


def main() -> int:
 import argparse
 parser = argparse.ArgumentParser()
 parser.add_argument("--feature-cache", default=None)
 parser.add_argument("--out", default=None)
 parser.add_argument("--only", nargs="*", default=None,
 help="Substring-match on cut name; e.g. --only cut_10_270")
 args = parser.parse_args()

 logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
 log = logging.getLogger("tau_cutoff")

 cache = (Path(args.feature_cache) if args.feature_cache
 else ROOT / "reports" / "_cache" / "features_full.parquet")
 if not cache.exists():
 print(f"FAIL: {cache} not found", file=sys.stderr)
 return 1
 df = pd.read_parquet(cache).dropna(subset=[TARGET_COL]).reset_index(drop=True)
 log.info("loaded cache: rows=%d dates=%d cols=%d",
 len(df), df["trade_date"].nunique(), len(df.columns))

 out_path = Path(args.out) if args.out else ROOT / "reports" / "phase8" / "tau_cutoff_cv_fit.json"
 md_path = out_path.with_suffix(".md")

 feats = tuple(f for f in DEFAULT_FEATURES if f in df.columns)
 log.info("using %d prod features", len(feats))

 cuts = CUTS
 if args.only:
 cuts = [c for c in CUTS if any(s in c["name"] for s in args.only)]
 if not cuts:
 log.error("no cuts matched --only %s", args.only)
 return 1

 # Try to merge with existing run if present
 existing: dict = {"window": {}, "cuts": []}
 if out_path.exists():
 try:
 existing = json.loads(out_path.read_text(encoding="utf-8"))
 except Exception:
 existing = {"window": {}, "cuts": []}
 by_name = {c.get("name"): c for c in existing.get("cuts", [])}

 df["tau_days"] = df["tau"] * 365.0

 for cut in cuts:
 log.info("=== %s (min=%dd max=%dd) ===", cut["name"], cut["min_tau"], cut["max_tau"])
 sub = df[(df["tau_days"] >= cut["min_tau"]) & (df["tau_days"] <= cut["max_tau"])].reset_index(drop=True)
 log.info("filtered rows=%d (%.1f%% of cache), dates=%d",
 len(sub), 100.0 * len(sub) / len(df), sub["trade_date"].nunique())
 df_oos = _oos_cv_fit(sub, features=feats)
 s = _summarise(df_oos)
 log.info(" skill=%+.2f%% CI[%+.2f, %+.2f] shock=%+.2f%% quiet=%+.2f%% gamma=%+.2f%% vega=%+.2f%%",
 s["skill_pct"], s["skill_ci_low_pct"], s["skill_ci_high_pct"],
 s["shock_skill_pct"], s["quiet_skill_pct"],
 s["per_bucket_at_30d"]["gamma_lt30"].get("skill_pct", float("nan")),
 s["per_bucket_at_30d"]["vega_ge30"].get("skill_pct", float("nan")))
 by_name[cut["name"]] = {
 "name": cut["name"],
 "min_tau_days": cut["min_tau"],
 "max_tau_days": cut["max_tau"],
 **s,
 }

 out = {
 "window": {
 "trade_date_min": str(df["trade_date"].min()),
 "trade_date_max": str(df["trade_date"].max()),
 "n_features": len(feats),
 },
 "cuts": list(by_name.values()),
 }
 out_path.parent.mkdir(parents=True, exist_ok=True)
 out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
 log.info("wrote -> %s", out_path)

 # Render markdown
 lines = [
 "# Честная cv_fit-проверка отсечения по τ",
 "",
 f"Window {out['window']['trade_date_min']} .. {out['window']['trade_date_max']}, "
 f"prod features ({out['window']['n_features']}).",
 "",
 "Each cut: rows with `tau_days < min` or `> max` removed BEFORE cv_fit "
 "(both training and prediction). Model = Huber:delta=0.05 + per-bucket@30d "
 "(= prod sub-model of ship-default BlendedIVModel). No SVI; isolating "
 "the tau-filter intervention.",
 "",
 "| cut | n OOS | dates | skill | CI low | CI high | shock | quiet | gamma <30d | vega >=30d | calendar arb |",
 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
 ]
 for c in out["cuts"]:
 gamma = c["per_bucket_at_30d"].get("gamma_lt30", {}).get("skill_pct", float("nan"))
 vega = c["per_bucket_at_30d"].get("vega_ge30", {}).get("skill_pct", float("nan"))
 lines.append(
 f"| **{c['name']}** ({c['min_tau_days']}-{c['max_tau_days']}d) | "
 f"{c['n_rows_oos']} | {c['n_dates_oos']} | "
 f"{c['skill_pct']:+.2f}% | {c['skill_ci_low_pct']:+.2f}% | {c['skill_ci_high_pct']:+.2f}% | "
 f"{c['shock_skill_pct']:+.2f}% | {c['quiet_skill_pct']:+.2f}% | "
 f"{gamma:+.2f}% | {vega:+.2f}% | {c['calendar_arb_pct']:.2f}% |"
 )
 lines.extend(
 [
 "",
 "## Reading",
 "",
 "**Skill gate**: skill >= +3.0% AND CI low > +1.0%.",
 "**Regime gate**: каждый режим (shock, quiet, gamma, vega) >= +1.0%.",
 "Compare each cut row-wise against `cut_5_270` (default).",
 "",
 "If `cut_10_270` Pareto-improves on `cut_5_270` (every metric >=, "
 "skill-gate проходим), выставить `CFG.filt.min_tau_days = 10` и перезапустить "
 "the production blend pipeline. If only headline lifts but quiet/gamma "
 "drops below +1%, register as fragile and stay at default.",
 ]
 )
 md_path.write_text("\n".join(lines), encoding="utf-8")
 log.info("wrote -> %s", md_path)
 return 0


if __name__ == "__main__":
 sys.exit(main())
