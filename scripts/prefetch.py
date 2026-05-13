"""Параллельный прогрев кэша ISS.

`pipeline.py --days 365` качает данные последовательно с одним RPS, и год
истории занимает больше суток. Этот скрипт делает те же выкачки параллельно
с адаптивным backoff'ом, чтобы длинное окно можно было «прогреть» за вечер.

Идемпотентно: всё, что уже на диске, пропускается, повторные прогоны
докачивают только пропуски. Пустые торговые дни помечаются маркером
`.empty`, чтобы не дёргать ISS на праздничные даты повторно.

Запуск:
    python scripts/prefetch.py --start 2024-01-01 --end 2026-05-02
    python scripts/prefetch.py --days 365 --workers 6

Скрипт пишет в те же parquet-файлы, что читает `load_options_chain` /
`load_futures` на следующем прогоне pipeline. В сеть уходят только дельты.
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

# Allow running from project root: `python scripts/prefetch.py`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CFG
from data_loader import _META_FIELDS, _build_session

log = logging.getLogger("prefetch")


# ---------------------------------------------------------------------------
# Adaptive backoff
# ---------------------------------------------------------------------------
#
# We don't know ISS's exact rate limit, but empirically ≤ 10 RPS across all
# threads is safe and 20+ RPS triggers 429s. Strategy:
#   - Each worker sleeps `delay` seconds between requests.
#   - On 429/503: globally double `delay` (capped at 5s) and sleep extra.
#   - On a long run of 200s without throttling: gradually halve `delay`
#     (capped at 0.05s) so we accelerate when ISS is healthy.
# This is per-process global state shared across workers.

@dataclass
class Throttle:
    delay: float = 0.10            # current per-request sleep (seconds)
    min_delay: float = 0.05
    max_delay: float = 5.0
    success_streak: int = 0
    success_to_speedup: int = 50   # halve delay after this many clean responses

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def before_request(self) -> None:
        with self._lock:
            d = self.delay
        # add a small jitter so threads don't sync up
        time.sleep(d + random.uniform(0, d * 0.5))

    def on_throttled(self, status: int) -> None:
        with self._lock:
            old = self.delay
            self.delay = min(self.delay * 2.0, self.max_delay)
            self.success_streak = 0
        log.warning("HTTP %d → backoff %.2fs → %.2fs", status, old, self.delay)
        # extra cooldown beyond the new baseline
        time.sleep(self.delay)

    def on_success(self) -> None:
        with self._lock:
            self.success_streak += 1
            if self.success_streak >= self.success_to_speedup and self.delay > self.min_delay:
                old = self.delay
                self.delay = max(self.delay / 2.0, self.min_delay)
                self.success_streak = 0
                log.info("clean streak → speedup %.2fs → %.2fs", old, self.delay)


# ---------------------------------------------------------------------------
# HTTP with retry on 429/5xx, honoring throttle
# ---------------------------------------------------------------------------

def _get_with_backoff(
    session: requests.Session,
    url: str,
    params: dict,
    throttle: Throttle,
    max_attempts: int = 6,
) -> requests.Response | None:
    for attempt in range(max_attempts):
        throttle.before_request()
        try:
            resp = session.get(url, params=params, timeout=30)
        except requests.RequestException as e:
            log.warning("request error %s on %s (attempt %d): %s", type(e).__name__, url, attempt + 1, e)
            time.sleep(min(2.0 ** attempt, 30.0))
            continue
        if resp.status_code in (429, 502, 503, 504):
            throttle.on_throttled(resp.status_code)
            continue
        if resp.status_code >= 400:
            log.warning("HTTP %d on %s - giving up", resp.status_code, url)
            return None
        throttle.on_success()
        return resp
    log.error("max attempts exceeded for %s", url)
    return None


# ---------------------------------------------------------------------------
# Cursor-paginated fetch for ISS history endpoints
# ---------------------------------------------------------------------------

def _fetch_paginated_table(
    session: requests.Session,
    url: str,
    params: dict,
    throttle: Throttle,
    table: str = "history",
) -> pd.DataFrame:
    """Same cursor-walking logic as IssClient.fetch but using our backoff GET."""
    params = dict(params or {})
    params.setdefault("iss.meta", "off")

    frames: list[pd.DataFrame] = []
    start = 0
    while True:
        params["start"] = start
        resp = _get_with_backoff(session, url, params, throttle)
        if resp is None:
            break
        payload = resp.json()
        block = _named_block(payload, table)
        df = _block_to_df(block)
        if df.empty:
            break
        frames.append(df)

        cursor_block = _named_block(payload, f"{table}.cursor")
        cdf = _block_to_df(cursor_block)
        if cdf.empty:
            break
        idx = int(cdf.iloc[0]["INDEX"])
        total = int(cdf.iloc[0]["TOTAL"])
        page = int(cdf.iloc[0]["PAGESIZE"])
        next_start = idx + page
        if next_start >= total:
            break
        start = next_start

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _named_block(payload, name):
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and name in item:
                return item[name]
        return {}
    if isinstance(payload, dict):
        return payload.get(name, {})
    return {}


def _block_to_df(block: dict) -> pd.DataFrame:
    if not block or "columns" not in block:
        return pd.DataFrame()
    return pd.DataFrame(block["data"], columns=block["columns"])


# ---------------------------------------------------------------------------
# Per-day prefetch tasks
# ---------------------------------------------------------------------------

@dataclass
class DayResult:
    d: date
    kind: str         # "options" | "futures"
    cached: bool      # True if we wrote/skipped a parquet/empty marker
    rows: int = 0
    error: str | None = None


def _trading_days(start: date, end: date) -> list[date]:
    out: list[date] = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _fetch_options_day(
    d: date,
    session: requests.Session,
    throttle: Throttle,
    asset_root: str,
) -> DayResult:
    cache_dir: Path = CFG.data.cache_dir / "options" / asset_root
    parquet = cache_dir / f"{d.isoformat()}.parquet"
    empty = cache_dir / f"{d.isoformat()}.empty"
    if parquet.exists() or empty.exists():
        return DayResult(d, "options", cached=True, rows=0)

    url = f"{CFG.data.iss_base}/history/engines/futures/markets/options/securities.json"
    df = _fetch_paginated_table(session, url, {"date": d.isoformat()}, throttle)
    if df.empty:
        empty.touch()
        return DayResult(d, "options", cached=True, rows=0)
    if "SECID" in df.columns:
        df = df[df["SECID"].str.startswith(asset_root)].copy()
    if df.empty:
        empty.touch()
        return DayResult(d, "options", cached=True, rows=0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet, index=False)
    return DayResult(d, "options", cached=True, rows=len(df))


def _fetch_futures_day(
    d: date,
    session: requests.Session,
    throttle: Throttle,
    asset_root: str,
) -> DayResult:
    cache_dir: Path = CFG.data.cache_dir / "futures" / asset_root
    parquet = cache_dir / f"{d.isoformat()}.parquet"
    if parquet.exists():
        return DayResult(d, "futures", cached=True, rows=0)

    url = f"{CFG.data.iss_base}/history/engines/futures/markets/forts/securities.json"
    df = _fetch_paginated_table(session, url, {"date": d.isoformat()}, throttle)
    if df.empty:
        # No `.empty` marker for futures (matches load_futures behavior)
        return DayResult(d, "futures", cached=True, rows=0)
    if "SECID" in df.columns:
        df = df[df["SECID"].str.startswith(asset_root)].copy()
    if df.empty:
        return DayResult(d, "futures", cached=True, rows=0)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet, index=False)
    return DayResult(d, "futures", cached=True, rows=len(df))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(
    start: date,
    end: date,
    asset_root: str,
    workers: int,
    skip_meta: bool,
) -> dict:
    log.info("prefetch %s..%s asset=%s workers=%d", start, end, asset_root, workers)

    days = _trading_days(start, end)
    log.info("trading days in window: %d", len(days))

    throttle = Throttle()

    # Reuse a single Session per worker via thread-local - Session is thread-safe
    # for separate connections, but we also want a fresh Retry per thread to
    # avoid coupling our backoff with urllib3's.
    tls = threading.local()

    def _sess() -> requests.Session:
        s = getattr(tls, "session", None)
        if s is None:
            s = _build_session()
            tls.session = s
        return s

    # --- Options + futures, interleaved ---
    tasks: list[tuple[str, date]] = []
    for d in days:
        tasks.append(("options", d))
        tasks.append(("futures", d))

    rows_total = {"options": 0, "futures": 0}
    cached_total = {"options": 0, "futures": 0}
    started = time.time()

    def _do(kind: str, d: date) -> DayResult:
        if kind == "options":
            return _fetch_options_day(d, _sess(), throttle, asset_root)
        return _fetch_futures_day(d, _sess(), throttle, asset_root)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prefetch") as ex:
        futs = [ex.submit(_do, k, d) for k, d in tasks]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                r = fut.result()
            except Exception as e:
                log.warning("task error: %s", e)
                continue
            rows_total[r.kind] += r.rows
            cached_total[r.kind] += int(r.cached)
            if done % 50 == 0:
                rate = done / max(time.time() - started, 1.0)
                log.info(
                    "progress %d/%d (%.1f tasks/s) | options rows=%d futures rows=%d | delay=%.2fs",
                    done, len(futs), rate, rows_total["options"], rows_total["futures"], throttle.delay,
                )

    log.info("options days cached: %d, rows: %d", cached_total["options"], rows_total["options"])
    log.info("futures days cached: %d, rows: %d", cached_total["futures"], rows_total["futures"])

    # --- Security meta: walk all SECIDs we just cached and prime metadata ---
    if not skip_meta:
        log.info("collecting SECIDs from cached option days for metadata prefetch...")
        secids = _collect_option_secids(asset_root, days)
        log.info("unique SECIDs: %d", len(secids))
        # load_security_meta is single-threaded (per-secid 0.03s sleep). Run a
        # parallel fan-out instead.
        _prefetch_security_meta_parallel(secids, workers, throttle)

    elapsed = time.time() - started
    log.info("done in %.1fs", elapsed)
    return {
        "elapsed_s": elapsed,
        "options": rows_total["options"],
        "futures": rows_total["futures"],
        "days": len(days),
    }


def _collect_option_secids(asset_root: str, days: list[date]) -> list[str]:
    """Read every cached option parquet and return the unique SECIDs seen."""
    cache_dir: Path = CFG.data.cache_dir / "options" / asset_root
    seen: set[str] = set()
    for d in days:
        p = cache_dir / f"{d.isoformat()}.parquet"
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p, columns=["SECID"])
        except Exception:
            continue
        seen.update(s for s in df["SECID"].dropna().unique() if isinstance(s, str))
    return sorted(seen)


def _prefetch_security_meta_parallel(secids: list[str], workers: int, throttle: Throttle) -> None:
    cache_dir: Path = CFG.data.cache_dir / "security_meta"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pending: list[str] = []
    for sid in secids:
        if (cache_dir / f"{sid}.json").exists() or (cache_dir / f"{sid}.miss").exists():
            continue
        pending.append(sid)
    log.info("security_meta pending: %d / %d", len(pending), len(secids))
    if not pending:
        return

    tls = threading.local()

    def _sess() -> requests.Session:
        s = getattr(tls, "session", None)
        if s is None:
            s = _build_session()
            tls.session = s
        return s

    def _fetch_one(sid: str) -> tuple[str, bool]:
        cache_file = cache_dir / f"{sid}.json"
        miss_file = cache_dir / f"{sid}.miss"
        if cache_file.exists() or miss_file.exists():
            return sid, True
        url = f"{CFG.data.iss_base}/securities/{sid}.json"
        resp = _get_with_backoff(_sess(), url, {"iss.meta": "off"}, throttle)
        if resp is None:
            return sid, False
        block = _named_block(resp.json(), "description")
        cols = block.get("columns") or []
        rows = block.get("data") or []
        if not cols or not rows:
            miss_file.touch()
            return sid, True
        out: dict = {"SECID": sid}
        for entry in rows:
            d = dict(zip(cols, entry))
            name = d.get("name")
            if name in _META_FIELDS:
                out[name] = d.get("value")
        import json
        cache_file.write_text(json.dumps(out))
        return sid, True

    written = 0
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="prefetch-meta") as ex:
        futs = [ex.submit(_fetch_one, sid) for sid in pending]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                sid, ok = fut.result()
                written += int(ok)
            except Exception as e:
                log.warning("meta task error: %s", e)
            if done % 100 == 0:
                rate = done / max(time.time() - started, 1.0)
                log.info("meta progress %d/%d (%.1f sec/s) delay=%.2fs", done, len(pending), rate, throttle.delay)
    log.info("security_meta done: wrote/marked %d", written)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s [%(threadName)s]: %(message)s",
    )
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--start", type=_parse_date, default=None)
    p.add_argument("--end", type=_parse_date, default=None)
    p.add_argument("--days", type=int, default=None,
                   help="convenience: end - days (overrides --start)")
    p.add_argument("--asset-root", default=CFG.data.underlying_root)
    p.add_argument("--workers", type=int, default=6,
                   help="parallel HTTP workers (4-8 is safe for ISS)")
    p.add_argument("--skip-meta", action="store_true",
                   help="skip the security_meta phase (only options + futures)")
    args = p.parse_args()

    end = args.end or date.today()
    if args.days is not None:
        start = end - timedelta(days=args.days)
    else:
        start = args.start or (end - timedelta(days=int(CFG.data.history_years * 365.25)))

    summary = run(
        start=start,
        end=end,
        asset_root=args.asset_root,
        workers=args.workers,
        skip_meta=args.skip_meta,
    )
    log.info("summary: %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
