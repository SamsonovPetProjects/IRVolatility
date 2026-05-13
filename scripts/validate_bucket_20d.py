"""Честная cv_fit-проверка порога раздельной модели 20 дней.

Быстрая ablation подсказывала, что порог @20d даёт +0.26pp к общему skill
против дефолтного @30d, но fast-fit систематически недооценивает cv_fit.
Этот скрипт прогоняет OOS-протокол с `BucketIVModel(threshold_days=20)` и
печатает skill, бутстрэп CI, walk-forward по годам, no-arb и стресс-тест -
чтобы сравнить напрямую с published @30d числами.

Читает закэшированный фрейм reports/_cache/features_full.parquet
(пересобрать можно через scripts/experiments.py).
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

from evaluate import (
    bootstrap_skill_ci, evaluate, no_arb_panel,
    stress_test_skill, walk_forward_by_year,
)
from model import BucketIVModel, DateExpandingSplit, TARGET_COL


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("validate_20d")

    cache = ROOT / "reports" / "_cache" / "features_full.parquet"
    if not cache.exists():
        print(f"FAIL: {cache} not found; run scripts/experiments.py first", file=sys.stderr)
        return 1

    df = pd.read_parquet(cache).dropna(subset=[TARGET_COL]).reset_index(drop=True)
    log.info("loaded cached features: rows=%d, dates=%d", len(df), df["trade_date"].nunique())

    splitter = DateExpandingSplit()
    parts: list[pd.DataFrame] = []
    t0 = time.time()
    for fold, (tr, va) in enumerate(splitter.split(df)):
        m = BucketIVModel(threshold_days=20)
        m.cv_fit(df.iloc[tr].copy())
        pred = m.predict(df.iloc[va])
        sub = df.iloc[va].copy()
        sub["pred_dlog_iv"] = pred
        sub["fold"] = fold
        parts.append(sub)
        log.info("fold %d done: n=%d  elapsed=%.1fs", fold, len(sub), time.time() - t0)

    df_oos = pd.concat(parts, ignore_index=True)
    log.info("OOS frame: rows=%d, dates=%d", len(df_oos), df_oos["trade_date"].nunique())

    rep = evaluate(df_oos)
    skill = 1.0 - rep.overall["rmse_dlog_iv"] / max(rep.baselines["persistence_rmse"], 1e-12)
    ci = bootstrap_skill_ci(df_oos)
    wf = walk_forward_by_year(df_oos)
    arb = no_arb_panel(df_oos)
    stress = stress_test_skill(df_oos)

    is_short = (df_oos["tau"] * 365.0) < 30  # fixed 30d for diag (cross-config compare)
    bucket = {}
    for label, mask in (("gamma_lt30", is_short), ("vega_ge30", ~is_short)):
        sub = df_oos[mask]
        y = sub[TARGET_COL].to_numpy()
        yhat = sub["pred_dlog_iv"].to_numpy()
        rmse_m = float(np.sqrt(np.mean((y - yhat) ** 2)))
        rmse_p = float(np.sqrt(np.mean(y ** 2)))
        bucket[label] = {
            "n": int(len(sub)),
            "skill_pct": float((1.0 - rmse_m / rmse_p) * 100.0) if rmse_p > 0 else float("nan"),
        }

    summary = {
        "config": {"bucket_threshold_days": 20, "loss": "Huber:delta=0.05", "fit": "cv_fit"},
        "n_rows_oos": int(len(df_oos)),
        "n_dates_oos": int(df_oos["trade_date"].nunique()),
        "skill_pct": skill * 100.0,
        "skill_ci_low_pct": ci["skill_ci_low"] * 100.0,
        "skill_ci_high_pct": ci["skill_ci_high"] * 100.0,
        "calendar_arb_pct": arb["calendar_rate"] * 100.0,
        "shock_skill_pct": stress["shock"].get("skill_pct", float("nan")),
        "quiet_skill_pct": stress["quiet"].get("skill_pct", float("nan")),
        "walk_forward": wf.to_dict(orient="records") if not wf.empty else [],
        "per_bucket_at_30d_split": bucket,  # диагностика: те же сегменты, что у дефолтной модели
    }

    print(json.dumps(summary, indent=2, default=str))
    out_path = ROOT / "reports" / "phase4" / "validate_20d_cv_fit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("wrote summary -> %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
