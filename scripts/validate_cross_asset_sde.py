"""cv_fit-проверка кросс-активной SDE-модели.

Сравнивает четыре варианта на закэшированном фрейме фичей с макро-блоком
(reports/_cache/features_full_blend_run.parquet):

 1. prod_huber_pb30d - текущая prod-модель (BucketIVModel);
 2. cross_asset_sde_var1 - отдельный CrossAssetSDEModel;
 3. blend_prod_sde_50_50 - BlendedIVModel(prod, sde), w_a = 0.5;
 4. blend_prod_sde_75_25 - та же смесь, наклон в prod (w_a = 0.75).

Каждый вариант переобучается на каждом train-куске outer-фолда
(DateExpandingSplit), потом выдаются OOS-предсказания. Сводка по skill /
quiet / shock / per-bucket - в том же формате, что и `validate_tier3_cv_fit.py`,
чтобы сравнение было честным «apples-to-apples».

Выходы:
 reports/phase8/cross_asset_sde_cv_fit.json
 reports/phase8/cross_asset_sde_cv_fit.md

Запуск:
 .venv\\Scripts\\python.exe scripts\\validate_cross_asset_sde.py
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
 BucketIVModel, BlendedIVModel, DEFAULT_FEATURES, DateExpandingSplit,
 TARGET_COL, make_sde_blend_model,
)
from sde import CrossAssetSDEModel, DEFAULT_STATE_COLS # noqa: E402


VARIANTS = [
 {
 "name": "prod_huber_pb30d",
 "kind": "bucket",
 "features": tuple(DEFAULT_FEATURES),
 "loss": "Huber:delta=0.05",
 "threshold_days": 30,
 "note": "Prod-baseline (Huber + per-bucket@30d) - совпадает с дефолтами CFG.model",
 },
 {
 "name": "cross_asset_sde_var1",
 "kind": "sde",
 "state_cols": tuple(DEFAULT_STATE_COLS),
 "ridge_lambda": 1e-3,
 "note": "Замкнутая VAR(1) на (atm, term_slope, usd, brent, moex, ofz)",
 },
 {
 "name": "blend_prod_sde_50_50",
 "kind": "blend_sde",
 "weight_a": 0.5,
 "loss": "Huber:delta=0.05",
 "threshold_days": 30,
 "state_cols": tuple(DEFAULT_STATE_COLS),
 "ridge_lambda": 1e-3,
 "note": "Смесь 0.5*prod(Huber+pb30d) + 0.5*CrossAssetSDE",
 },
 {
 "name": "blend_prod_sde_75_25",
 "kind": "blend_sde",
 "weight_a": 0.75,
 "loss": "Huber:delta=0.05",
 "threshold_days": 30,
 "state_cols": tuple(DEFAULT_STATE_COLS),
 "ridge_lambda": 1e-3,
 "note": "Смесь 0.75*prod(Huber+pb30d) + 0.25*CrossAssetSDE",
 },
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


def _make_model(variant: dict, df_train: pd.DataFrame):
 kind = variant["kind"]
 if kind == "bucket":
 feats = tuple(f for f in variant["features"] if f in df_train.columns)
 return BucketIVModel(
 features=feats,
 loss_function=variant["loss"],
 eval_metric="MAE",
 threshold_days=variant["threshold_days"],
 )
 if kind == "sde":
 cols = tuple(c for c in variant["state_cols"] if c in df_train.columns)
 return CrossAssetSDEModel(
 state_cols=cols,
 ridge_lambda=float(variant.get("ridge_lambda", 1e-3)),
 )
 if kind == "blend_sde":
 cols = tuple(c for c in variant["state_cols"] if c in df_train.columns)
 return make_sde_blend_model(
 weight_a=float(variant["weight_a"]),
 features_a=tuple(f for f in DEFAULT_FEATURES if f in df_train.columns),
 state_cols=cols,
 sde_ridge_lambda=float(variant.get("ridge_lambda", 1e-3)),
 threshold_days=int(variant["threshold_days"]),
 loss_function=variant["loss"],
 )
 raise ValueError(f"unknown variant kind: {kind!r}")


def _oos_cv_fit(df: pd.DataFrame, variant: dict) -> pd.DataFrame:
 splitter = DateExpandingSplit()
 parts: list[pd.DataFrame] = []
 t0 = time.time()
 for fold, (tr, va) in enumerate(splitter.split(df)):
 m = _make_model(variant, df.iloc[tr])
 m.cv_fit(df.iloc[tr].copy())
 pred = m.predict(df.iloc[va])
 sub = df.iloc[va].copy()
 sub["pred_dlog_iv"] = pred
 sub["fold"] = fold
 parts.append(sub)
 logging.info("fold %d: n=%d elapsed=%.1fs", fold, len(sub), time.time() - t0)
 return pd.concat(parts, ignore_index=True)


def _md_table(records: list[dict]) -> str:
 cols = ["name", "skill_pct", "skill_ci_low_pct", "skill_ci_high_pct",
 "shock_skill_pct", "quiet_skill_pct",
 "gamma_lt30_skill_pct", "vega_ge30_skill_pct",
 "calendar_arb_pct", "n_rows_oos"]
 head = "| " + " | ".join(cols) + " |\n| " + " | ".join(["---"] * len(cols)) + " |"
 rows = []
 for r in records:
 b = r.get("per_bucket_at_30d", {})
 gamma = b.get("gamma_lt30", {}).get("skill_pct", float("nan"))
 vega = b.get("vega_ge30", {}).get("skill_pct", float("nan"))
 cells = [
 r["name"],
 f"{r.get('skill_pct', float('nan')):+.2f}",
 f"{r.get('skill_ci_low_pct', float('nan')):+.2f}",
 f"{r.get('skill_ci_high_pct', float('nan')):+.2f}",
 f"{r.get('shock_skill_pct', float('nan')):+.2f}",
 f"{r.get('quiet_skill_pct', float('nan')):+.2f}",
 f"{gamma:+.2f}",
 f"{vega:+.2f}",
 f"{r.get('calendar_arb_pct', float('nan')):.2f}",
 f"{int(r.get('n_rows_oos', 0))}",
 ]
 rows.append("| " + " | ".join(cells) + " |")
 return head + "\n" + "\n".join(rows)


def _write_md(out_path: Path, payload: dict) -> None:
 lines = []
 lines.append("# Cross-asset SDE - cv_fit validation")
 lines.append("")
 win = payload.get("window", {})
 lines.append(f"- Window: `{win.get('trade_date_min')}` .. `{win.get('trade_date_max')}`")
 lines.append(f"- Cache: `{payload.get('feature_cache')}`")
 lines.append(f"- Variants: **{len(payload.get('variants', []))}**")
 lines.append("")
 lines.append("## Headline numbers")
 lines.append("")
 lines.append(_md_table(payload.get("variants", [])))
 lines.append("")
 lines.append("## Notes")
 lines.append("")
 for v in payload.get("variants", []):
 lines.append(f"- **{v['name']}** - {v.get('note', '')}")
 out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
 import argparse
 parser = argparse.ArgumentParser()
 parser.add_argument("--only", nargs="*", default=None,
 help="Run only the listed variant names (substring match).")
 parser.add_argument("--feature-cache", default=None,
 help=("Override feature-cache parquet path. Default: "
 "reports/_cache/features_full_blend_run.parquet "
 "(written by the S1 blend prod-run; carries macro cols)."))
 parser.add_argument("--out", default=None,
 help="Output JSON path. Default: reports/phase8/cross_asset_sde_cv_fit.json")
 args = parser.parse_args()

 logging.basicConfig(level=logging.INFO,
 format="%(asctime)s %(levelname)s %(name)s: %(message)s")
 log = logging.getLogger("validate_cross_asset_sde")

 cache = (Path(args.feature_cache) if args.feature_cache
 else ROOT / "reports" / "_cache" / "features_full_blend_run.parquet")
 if not cache.exists():
 print(f"FAIL: {cache} not found; run pipeline.py --blend first", file=sys.stderr)
 return 1
 df = pd.read_parquet(cache).dropna(subset=[TARGET_COL]).reset_index(drop=True)
 log.info("loaded cached features: rows=%d, dates=%d, cols=%d",
 len(df), df["trade_date"].nunique(), len(df.columns))

 needed_state = list(DEFAULT_STATE_COLS)
 missing_state = [c for c in needed_state if c not in df.columns]
 if missing_state:
 log.warning("feature cache missing state cols: %s - SDE variants will skip them",
 missing_state)

 out_path = (Path(args.out) if args.out
 else ROOT / "reports" / "phase8" / "cross_asset_sde_cv_fit.json")
 out_path.parent.mkdir(parents=True, exist_ok=True)

 if args.only:
 selected = [v for v in VARIANTS if any(s in v["name"] for s in args.only)]
 if not selected:
 log.error("no variants matched --only filter: %s", args.only)
 return 1
 else:
 selected = list(VARIANTS)
 log.info("running %d variant(s): %s", len(selected), [v["name"] for v in selected])

 records: list[dict] = []
 for v in selected:
 log.info("=== %s ===", v["name"])
 df_oos = _oos_cv_fit(df, variant=v)
 s = _summarise(df_oos)
 log.info(" skill=%+.2f%% CI[%+.2f, %+.2f] shock=%+.2f%% quiet=%+.2f%%",
 s["skill_pct"], s["skill_ci_low_pct"], s["skill_ci_high_pct"],
 s["shock_skill_pct"], s["quiet_skill_pct"])
 records.append({"name": v["name"], "note": v.get("note", ""),
 "config": {k: v[k] for k in v if k != "note"}, **s})

 out = {
 "window": {
 "trade_date_min": str(df["trade_date"].min()),
 "trade_date_max": str(df["trade_date"].max()),
 },
 "feature_cache": str(cache),
 "variants": records,
 }
 out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
 md_path = out_path.with_suffix(".md")
 _write_md(md_path, out)
 log.info("wrote -> %s", out_path)
 log.info("wrote -> %s", md_path)
 print(json.dumps(out, indent=2, default=str))
 return 0


if __name__ == "__main__":
 sys.exit(main())
