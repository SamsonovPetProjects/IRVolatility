"""Проба эндпоинтов MOEX ISS на orderbook / котировки опционов.

Цель: понять, отдаёт ли публичный ISS внутридневной bid-ask по опционам.
Если да - открывается путь к оценке реальных спрэдов. Если нет - нужно
идти к другим вендорам.

Пробуем разные адреса (документированные и нет):

  - /iss/engines/futures/markets/options/securities.json - список
  - /iss/engines/futures/markets/options/orderbook.json - общий стакан
  - /iss/engines/futures/markets/options/securities/<SECID>/orderbook.json
  - /iss/engines/futures/markets/options/securities/<SECID>/trades.json
  - /iss/engines/futures/markets/options/securities/<SECID>/quotes.json
  - /iss/engines/futures/markets/options/securities/<SECID>.json
  - /iss/history/engines/futures/markets/options/securities/<SECID>.json (контроль)

По каждому ответу пишем: код, content-type, ключи верхнего уровня, имена
колонок таблиц и пример строки. SECID'ы берём из недавнего кэша фичей.

Запуск:
    .venv/Scripts/python.exe scripts/probe_iss_orderbook.py
Результат: reports/phase8/iss_orderbook_probe.{json,md}
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402

OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)
JSON_OUT = OUT_DIR / "iss_orderbook_probe.json"
MD_OUT = OUT_DIR / "iss_orderbook_probe.md"

# Pick a few likely-liquid SECIDs (front-month, ATM-ish call/put on RI).
# RI100000BP6 = RI strike-100000 P (put?) series 6; ATM RTS ≈100000 in 2026.
# The probe is structural - we mostly want to know if endpoints respond, not
# which strike has the deepest book.
TEST_SECIDS = [
    "RI100000BP6",
    "RI105000BP6",
    "RI110000BP6",
    "RI95000BP6",
]


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5,
                  status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4))
    s.headers.update({"User-Agent": "rts-iv-forecast/0.1 (orderbook-probe)"})
    return s


def _probe(sess: requests.Session, label: str, url: str, params: dict | None = None) -> dict:
    out: dict = {"label": label, "url": url, "params": params or {}}
    try:
        r = sess.get(url, params=params or {"iss.meta": "off"}, timeout=30)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    out["status"] = r.status_code
    out["content_type"] = r.headers.get("content-type", "")
    out["bytes"] = len(r.content)
    if r.status_code != 200:
        out["body_head"] = r.text[:300]
        return out
    if "json" not in out["content_type"]:
        out["body_head"] = r.text[:300]
        out["non_json"] = True
        return out
    try:
        payload = r.json()
    except Exception as e:  # noqa: BLE001
        out["error"] = f"JSON parse: {e}"
        out["body_head"] = r.text[:300]
        return out
    out["top_keys"] = list(payload.keys())
    # ISS pattern: top-level keys are table names, each value = {columns, data, ...}
    tables: dict = {}
    for k, v in payload.items():
        if isinstance(v, dict) and "columns" in v and "data" in v:
            cols = v.get("columns") or []
            data = v.get("data") or []
            tables[k] = {
                "columns": cols,
                "n_rows": len(data),
                "sample_row_0": data[0] if data else None,
                "sample_row_1": data[1] if len(data) > 1 else None,
            }
    out["tables"] = tables
    return out


def main() -> int:
    sess = _session()
    base = CFG.data.iss_base.rstrip("/")
    base_no_history = base  # CFG.data.iss_base = ".../iss" already

    results: list[dict] = []

    # 1) Global market endpoints (no SECID).
    for label, path in [
        ("LIST_SECURITIES",
         "/engines/futures/markets/options/securities.json"),
        ("GLOBAL_ORDERBOOK",
         "/engines/futures/markets/options/orderbook.json"),
        ("GLOBAL_TRADES",
         "/engines/futures/markets/options/trades.json"),
        ("MARKETDATA",
         "/engines/futures/markets/options/marketdata.json"),
        ("BOARDS",
         "/engines/futures/markets/options/boards.json"),
    ]:
        url = f"{base}{path}"
        # Limit pages - these endpoints can be huge.
        results.append(_probe(sess, label, url, params={"iss.meta": "off", "limit": 5}))

    # 2) Per-SECID endpoints.
    for secid in TEST_SECIDS:
        for label, path in [
            ("SEC_META_AND_MARKET",
             f"/engines/futures/markets/options/securities/{secid}.json"),
            ("SEC_ORDERBOOK",
             f"/engines/futures/markets/options/securities/{secid}/orderbook.json"),
            ("SEC_TRADES",
             f"/engines/futures/markets/options/securities/{secid}/trades.json"),
            ("SEC_QUOTES_HISTORY",
             f"/engines/futures/markets/options/securities/{secid}/quotes.json"),
            ("SEC_HISTORY_DAILY",
             f"/history/engines/futures/markets/options/securities/{secid}.json"),
        ]:
            url = f"{base}{path}"
            params = {"iss.meta": "off", "limit": 5}
            r = _probe(sess, f"{label}::{secid}", url, params=params)
            results.append(r)

    # Write outputs
    JSON_OUT.write_text(
        json.dumps({"generated": datetime.now().isoformat(timespec="seconds"),
                    "iss_base": base, "n_probes": len(results),
                    "results": results},
                   indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"wrote {JSON_OUT}")

    # Markdown summary - focus on which endpoints returned tables with bid/ask.
    md = ["# Проба ISS на orderbook опционов", "",
          f"- Base: `{base}`",
          f"- Generated: {datetime.now().isoformat(timespec='seconds')}",
          "",
          "## Probes", "",
          "| label | status | content-type | tables (cols → n_rows) |",
          "| --- | ---: | --- | --- |"]
    bidask_hits: list[str] = []
    for r in results:
        tbls = r.get("tables") or {}
        tbl_str_parts: list[str] = []
        for tname, tinfo in tbls.items():
            cols = tinfo.get("columns") or []
            if any(c in ("BID", "BIDDEPTH", "ASK", "OFFER", "OFFERDEPTH",
                         "BIDDEPTHT", "OFFERDEPTHT", "BUYSELL", "BIDQTY",
                         "ASKQTY", "BIDPRICE", "ASKPRICE") for c in cols):
                bidask_hits.append(f"{r['label']} :: {tname} :: cols={cols}")
            tbl_str_parts.append(
                f"{tname}({len(cols)} cols → {tinfo.get('n_rows', 0)})"
            )
        ct = r.get("content_type", "")[:40]
        tbls_str = " ; ".join(tbl_str_parts) if tbl_str_parts else (
            r.get("body_head", "")[:80] if r.get("status") != 200 else "no tables"
        )
        md.append(
            f"| `{r['label']}` | {r.get('status', '-')} | {ct} | {tbls_str[:200]} |"
        )

    md += ["", "## Bid/Ask hits", ""]
    if bidask_hits:
        md += [f"- {h}" for h in bidask_hits]
    else:
        md.append("- _(none - no endpoint returned BID/ASK columns)_")
    md += ["",
           "## Conclusion (auto-template, fill manually)",
           "",
           "- Live OB endpoint: `<endpoint or NONE>`",
           "- History bid-ask: `<endpoint or NONE>`",
           "- 8.B.1 path forward: `<intraday polling | escalate vendor | dead>`"]
    MD_OUT.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {MD_OUT}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
