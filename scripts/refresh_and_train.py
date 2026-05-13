"""Точка входа для ночного крона: prefetch → (опционально) retrain → артефакты.

Рассчитан на запуск без присмотра (Windows Task Scheduler или *nix cron).
Идемпотентен:
  - prefetch докачивает только пропуски (пропускает закэшированные даты);
  - retrain запускается только в выбранный день недели (по умолчанию
    понедельник), чтобы не пережимать полное обучение каждую ночь;
  - при retrain пишет models/ + reports/current/ атомарно; прошлые версии
    отчётов хранятся в reports/_history/<run_ts>/ неделю.

Запуск:

    # Dry-run (ничего не запускает, просто показывает план):
    python scripts/refresh_and_train.py --dry-run

    # Обычная ночная итерация:
    python scripts/refresh_and_train.py --prefetch-days 7 --workers 4

    # Принудительный retrain независимо от дня недели:
    python scripts/refresh_and_train.py --force-retrain
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PYTHON = sys.executable

log = logging.getLogger("refresh_and_train")


def _run(cmd: list[str], dry: bool) -> int:
    log.info("$ %s", " ".join(cmd))
    if dry:
        return 0
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    log.info("  exit=%d  elapsed=%.1fs", proc.returncode, time.time() - t0)
    return proc.returncode


def _archive_current_reports() -> Path | None:
    """Move reports/current → reports/_history/<ts>/ before retrain overwrites it."""
    cur = ROOT / "reports" / "current"
    if not cur.exists() or not any(cur.iterdir()):
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = ROOT / "reports" / "_history" / ts
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cur, dst)
    log.info("archived reports/current -> %s", dst)
    return dst


def _prune_history(keep_days: int = 7) -> None:
    """Drop archived runs older than `keep_days`."""
    hist = ROOT / "reports" / "_history"
    if not hist.exists():
        return
    cutoff = datetime.now() - timedelta(days=keep_days)
    for sub in hist.iterdir():
        if not sub.is_dir():
            continue
        try:
            ts = datetime.strptime(sub.name, "%Y%m%d_%H%M%S")
        except ValueError:
            continue
        if ts < cutoff:
            shutil.rmtree(sub, ignore_errors=True)
            log.info("pruned old history: %s", sub.name)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--prefetch-days", type=int, default=7,
                   help="how many trailing days to prefetch (default 7)")
    p.add_argument("--workers", type=int, default=4,
                   help="parallel ISS workers for prefetch (default 4)")
    p.add_argument("--retrain-weekday", type=int, default=0,
                   help="weekday to run full retrain: Mon=0 .. Sun=6 (default Mon)")
    p.add_argument("--force-retrain", action="store_true",
                   help="run retrain regardless of weekday")
    p.add_argument("--no-prefetch", action="store_true")
    p.add_argument("--retrain-start", type=str, default="2024-01-01",
                   help="start date for the full-window retrain")
    p.add_argument("--keep-history-days", type=int, default=7)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--with-backtest", action="store_true",
                   help="after a successful retrain, run scripts/backtest_cli.py "
                        "on the freshly written reports/current/oos_predictions.parquet")
    p.add_argument("--backtest-k", type=int, default=10)
    p.add_argument("--backtest-min-abs-pred", type=float, default=0.02)
    p.add_argument("--backtest-half-spread", type=float, default=0.01)
    args = p.parse_args()

    today = date.today()
    log.info("=== refresh_and_train  %s ===", today.isoformat())

    if not args.no_prefetch:
        rc = _run([
            PYTHON, "scripts/prefetch.py",
            "--days", str(args.prefetch_days),
            "--workers", str(args.workers),
        ], dry=args.dry_run)
        if rc != 0:
            log.warning("prefetch returned non-zero (%d) - continuing to allow stale-data retrain", rc)

    do_retrain = args.force_retrain or (today.weekday() == args.retrain_weekday)
    if not do_retrain:
        log.info("skipping retrain (today=%s, weekday %d, retrain on weekday %d)",
                 today.isoformat(), today.weekday(), args.retrain_weekday)
        return 0

    archived = _archive_current_reports() if not args.dry_run else None
    rc = _run([
        PYTHON, "pipeline.py",
        "--start", args.retrain_start,
        "--end", today.isoformat(),
    ], dry=args.dry_run)
    if rc != 0:
        log.error("retrain failed (rc=%d)", rc)
        # Restore the archived current/ if we have one (best-effort).
        if archived is not None:
            cur = ROOT / "reports" / "current"
            shutil.rmtree(cur, ignore_errors=True)
            shutil.copytree(archived, cur)
            log.info("restored reports/current from archive")
        return rc

    if not args.dry_run:
        _prune_history(args.keep_history_days)

    if args.with_backtest:
        bt_dir = ROOT / "reports" / "backtest" / datetime.now().strftime("%Y%m%d_%H%M%S")
        rc_bt = _run([
            PYTHON, "scripts/backtest_cli.py",
            "--out", str(bt_dir),
            "--k", str(args.backtest_k),
            "--min-abs-pred", str(args.backtest_min_abs_pred),
            "--half-spread", str(args.backtest_half_spread),
        ], dry=args.dry_run)
        if rc_bt != 0:
            log.warning("backtest returned non-zero (%d); training itself was OK", rc_bt)

    log.info("=== refresh_and_train OK ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
