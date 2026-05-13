"""Проверка покрытия ISS по макро-тикерам.

Цель: убедиться, что у предложенных макро-инструментов есть дневная история
на публичном ISS на нашем тренировочном окне. По каждому кандидату дёргаем
`/iss/history/<engine>/<market>/securities/<SECID>.json` и репортим:
- покрытие: число строк, первая/последняя дата, пропуски;
- какие числовые ряды есть (CLOSE, WAPRICE, BID/ASK и т.д.);
- медианная ликвидность (объём или число сделок), если есть.

Результат пишется в `reports/phase8/iss_macro_coverage.{json,md}`.

Запуск:
    .venv/Scripts/python.exe scripts/check_macro_iss_coverage.py
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402

OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)
JSON_OUT = OUT_DIR / "iss_macro_coverage.json"
MD_OUT = OUT_DIR / "iss_macro_coverage.md"

START = "2024-01-01"
END = date.today().isoformat()

# (label, engine, market, secid) - кандидаты на макро-инструменты.
# Some need probe-mode discovery (Brent BR is a sliding contract; can't pin one
# SECID across years). For those we flag and propose follow-up.
CANDIDATES: list[tuple[str, str, str, str]] = [
    # USD/RUB - TOM (T+0) is the deepest series.
    ("USD_RUB_TOM",   "currency", "selt", "USD000UTSTOM"),
    # USD/RUB - TOD (T+1) for cross-check.
    ("USD_RUB_TOD",   "currency", "selt", "USD000000TOD"),
    # EUR/RUB - sentiment cross-check.
    ("EUR_RUB_TOM",   "currency", "selt", "EUR_RUB__TOM"),
    # OFZ 10y benchmark.
    ("OFZ_SU26240",   "stock",    "bonds", "SU26240RMFS0"),
    # OFZ 5y benchmark for slope.
    ("OFZ_SU26219",   "stock",    "bonds", "SU26219RMFS4"),
    # MOEX index - risk-on/off proxy. Index endpoint uses markets/index.
    ("MOEX_INDEX",    "stock",    "index", "IMOEX"),
    # RTS index spot - already in pipeline indirectly via futures, here for sanity.
    ("RTS_INDEX",     "stock",    "index", "RTSI"),
    # Sberbank - bellwether single-name vol proxy.
    ("SBER_SHARES",   "stock",    "shares", "SBER"),
    # Brent: Brent on MOEX is sliding contract; probe via /securities/list.
    # See discovery probes below.
]

# Brent-on-MOEX is a sliding front-contract problem. Probe one *active* contract
# to confirm endpoint exists; the *generic-front* time series should be assembled
# in 8.A.1.b just like front_futures() does for RI.
BRENT_PROBES: list[tuple[str, str, str, str]] = [
    ("BR_FRONT_PROBE_M6", "futures", "forts", "BR-5.26"),
    ("BR_FRONT_PROBE_K6", "futures", "forts", "BR-6.26"),
]


def _build_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=5, backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4))
    s.headers.update({"User-Agent": "rts-iv-forecast/0.1 (research-coverage-check)"})
    return s


def _fetch_history(
    sess: requests.Session, engine: str, market: str, secid: str,
    start: str, end: str,
) -> pd.DataFrame:
    url = f"{CFG.data.iss_base}/history/engines/{engine}/markets/{market}/securities/{secid}.json"
    params = {"from": start, "till": end, "iss.meta": "off"}
    frames: list[pd.DataFrame] = []
    cursor = 0
    for _ in range(50):  # hard upper bound
        params["start"] = cursor
        r = sess.get(url, params=params, timeout=30)
        if r.status_code != 200:
            return pd.DataFrame({"_http_status": [r.status_code]})
        payload = r.json()
        # ISS returns {"history": {columns, data}, "history.cursor": {columns, data}, ...}
        hist = payload.get("history") or {}
        cols = hist.get("columns") or []
        data = hist.get("data") or []
        if not cols:
            break
        df = pd.DataFrame(data, columns=cols)
        if df.empty:
            break
        frames.append(df)
        cur = payload.get("history.cursor") or {}
        cur_cols = cur.get("columns") or []
        cur_data = cur.get("data") or []
        if not cur_data:
            break
        c = dict(zip(cur_cols, cur_data[0]))
        idx, total, page = int(c["INDEX"]), int(c["TOTAL"]), int(c["PAGESIZE"])
        nxt = idx + page
        if nxt >= total:
            break
        cursor = nxt
        time.sleep(0.05)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _summarise(df: pd.DataFrame, label: str, secid: str) -> dict:
    if df.empty or "_http_status" in df.columns:
        return {
            "label": label, "secid": secid,
            "rows": 0, "first": None, "last": None,
            "http_status": int(df["_http_status"].iloc[0]) if "_http_status" in df.columns else None,
            "ok": False,
            "err": "empty or non-200",
        }
    # ISS history naming varies per engine: TRADEDATE on bonds/futures/options,
    # currency uses TRADEDATE too. Pick whichever date col is present.
    date_col = None
    for c in ("TRADEDATE", "TRADE_DATE", "BUSINESS_DATE"):
        if c in df.columns:
            date_col = c
            break
    if date_col is None:
        return {"label": label, "secid": secid, "rows": len(df), "ok": False, "err": "no date column"}
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    # Numeric series snapshot
    numeric_cols = [c for c in df.columns
                    if c in ("CLOSE", "WAPRICE", "OPEN", "HIGH", "LOW",
                             "VOLUME", "VOLRUR", "NUMTRADES", "BID", "ASK",
                             "MARKETPRICE3", "MARKETPRICE2", "ADMITTEDQUOTE",
                             "YIELDCLOSE", "YIELDATWAP")
                    and df[c].notna().any()]
    sample = df[[date_col] + numeric_cols].tail(3).to_dict(orient="records")
    out = {
        "label": label, "secid": secid,
        "rows": int(len(df)),
        "first": str(df[date_col].iloc[0].date()),
        "last": str(df[date_col].iloc[-1].date()),
        "available_numeric_cols": numeric_cols,
        "sample_tail3": sample,
        "ok": True,
    }
    # Liquidity proxies
    if "VOLUME" in df.columns:
        out["median_volume"] = float(df["VOLUME"].dropna().median()) if df["VOLUME"].notna().any() else None
    if "NUMTRADES" in df.columns:
        out["median_numtrades"] = float(df["NUMTRADES"].dropna().median()) if df["NUMTRADES"].notna().any() else None
    if "CLOSE" in df.columns:
        close = df["CLOSE"].dropna()
        out["close_nonnull_pct"] = float(close.shape[0] / len(df) * 100)
    return out


def main() -> None:
    sess = _build_session()
    results = []
    print(f"# ISS macro coverage check - {START}..{END}\n")
    for label, engine, market, secid in CANDIDATES + BRENT_PROBES:
        print(f"checking {label} ({engine}/{market}/{secid}) ...", flush=True)
        df = _fetch_history(sess, engine, market, secid, START, END)
        summary = _summarise(df, label, secid)
        summary["engine"] = engine
        summary["market"] = market
        results.append(summary)
        if summary["ok"]:
            print(f"  → rows={summary['rows']} | {summary['first']}..{summary['last']} "
                  f"| cols={summary['available_numeric_cols']}")
        else:
            print(f"  → FAIL ({summary.get('err')}, http={summary.get('http_status')})")
        time.sleep(0.1)

    JSON_OUT.write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"\nwrote {JSON_OUT}")

    md = ["# ISS macro coverage check", "",
          f"- Window: `{START}`..`{END}`",
          f"- Generated: {pd.Timestamp.now().isoformat(timespec='seconds')}",
          "",
          "| label | secid | engine/market | rows | first | last | numeric cols | ok |",
          "| --- | --- | --- | ---: | --- | --- | --- | --- |"]
    for r in results:
        cols = ", ".join(r.get("available_numeric_cols", []) or [])
        md.append(f"| {r['label']} | `{r['secid']}` | {r['engine']}/{r['market']} | "
                  f"{r['rows']} | {r.get('first', '-')} | {r.get('last', '-')} | "
                  f"{cols or '-'} | {'OK' if r['ok'] else 'FAIL'} |")
    MD_OUT.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {MD_OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
