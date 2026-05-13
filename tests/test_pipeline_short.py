"""End-to-end тест пайплайна на коротком окне.

Грузит ~3 месяца опционов и фьючерсов RI из MOEX ISS, строит фрейм фичей,
обучает CatBoost с временным CV и печатает метрики + бейзлайны. Кэш
parquet под data/cache, поэтому повторные прогоны быстрые.

Запуск из `-/`:  .venv\\Scripts\\python.exe tests\\test_pipeline_short.py
"""
from __future__ import annotations

import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from data_loader import load_futures, load_options_chain, validate_chronology
    from features import build_dataset
    from model import IVModel, TARGET_COL
    from evaluate import evaluate

    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=120)  # ~80 trading days
    print(f"loading {start}..{end}")

    t0 = time.time()
    options, opt_stats = load_options_chain(start, end)
    futures, fut_stats = load_futures(start, end)
    print(f"loaded options in {time.time()-t0:.1f}s: {opt_stats}")
    print(f"loaded futures: {fut_stats}")

    if options.empty or futures.empty:
        print("FAIL: ISS returned empty options or futures", file=sys.stderr)
        return 1

    validate_chronology(options)
    validate_chronology(futures)

    print(f"option rows {len(options)}, dates {options['trade_date'].nunique()}")
    print(f"futures rows {len(futures)}, dates {futures['trade_date'].nunique()}")
    print(f"options columns: {list(options.columns)}")
    print(f"futures columns: {list(futures.columns)}")

    t0 = time.time()
    df = build_dataset(options, futures)
    print(f"built features in {time.time()-t0:.1f}s: rows={len(df)}, dates={df['trade_date'].nunique()}")
    if df.empty:
        print("FAIL: feature frame empty", file=sys.stderr)
        return 1

    # Show summary of IV distribution to sanity-check Black-76 inversion
    iv = df["iv"].dropna()
    print(f"IV stats: n={len(iv)}, mean={iv.mean():.3f}, p5={iv.quantile(0.05):.3f}, "
          f"p50={iv.quantile(0.50):.3f}, p95={iv.quantile(0.95):.3f}")

    df = df.dropna(subset=[TARGET_COL])
    print(f"after target dropna: rows={len(df)}, dates={df['trade_date'].nunique()}")
    if df.empty:
        print("FAIL: no rows with non-null target", file=sys.stderr)
        return 1

    if df["trade_date"].nunique() < 8:
        print("FAIL: not enough unique dates for 5-fold CV", file=sys.stderr)
        return 1

    t0 = time.time()
    model = IVModel()
    cv_info = model.cv_fit(df)
    print(f"trained in {time.time()-t0:.1f}s: cv_scores={cv_info['cv_scores']}, "
          f"final_iters={cv_info['final_iters']}")

    df["pred_dlog_iv"] = model.predict(df)
    rep = evaluate(df)
    print(f"overall RMSE: {rep.overall}")
    print(f"baselines: {rep.baselines}")
    print("by-bucket (top 10):")
    print(rep.by_bucket.head(10).to_string(index=False))

    fi = model.feature_importances().head(10)
    print("top feature importances:")
    print(fi.to_string())

    print("\nPIPELINE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
