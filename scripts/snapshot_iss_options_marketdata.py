"""Снимок котировок ISS по опционам и анализ спрэдов.

Эндпоинт `/iss/engines/futures/markets/options/securities.json` возвращает
таблицу `marketdata` c BID / OFFER / SPREAD / BIDDEPTH / OFFERDEPTH /
NUMBIDS / NUMOFFERS по всем опционам. Это именно то, что нужно, чтобы
прикинуть реальную стоимость торговли.

Скрипт:
  1. Делает один снапшот (без авторизации).
  2. Джойнит на таблицу `securities`, чтобы получить STRIKE / OPTIONTYPE /
     LASTTRADEDATE и опознать ликвидные фронт-контракты.
  3. Оставляет только опционы на RTS (SECID `RI*`) на основном борде RFUD.
  4. Считает half-spread = (OFFER − BID) / (2 · mid) для контрактов, где
     обе стороны > 0 и хотя бы по одному заявителю с каждой стороны.
  5. Печатает распределения по перцентилям и отдельно по «очень ликвидной»
     подгруппе (NUMBIDS ≥ 5 и NUMOFFERS ≥ 5 и VOLTODAY > 0).
  6. Пишет parquet, чтобы потом подменять параметрический cost в бектесте.

Главный вопрос: медианный half-spread на ликвидных фронт-страйках < 0.5%?
Если да - параметрический 1% в бектесте был консервативной верхней оценкой.

Запуск:
    .venv/Scripts/python.exe scripts/snapshot_iss_options_marketdata.py
Результаты:
    reports/phase8/iss_options_snapshot_<TS>.parquet  (сырой снапшот)
    reports/phase8/iss_options_spread_summary.{json,md} (последний анализ)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402

OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _session() -> requests.Session:
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=0.5,
                  status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=4))
    s.headers.update({"User-Agent": "rts-iv-forecast/0.1 (snapshot)"})
    return s


def _table_to_df(payload: dict, name: str) -> pd.DataFrame:
    block = payload.get(name) or {}
    cols = block.get("columns") or []
    data = block.get("data") or []
    return pd.DataFrame(data, columns=cols)


def fetch_options_snapshot(sess: requests.Session) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = CFG.data.iss_base.rstrip("/")
    url = f"{base}/engines/futures/markets/options/securities.json"
    # No pagination param - endpoint returns the full list (~34k rows).
    r = sess.get(url, params={"iss.meta": "off"}, timeout=60)
    r.raise_for_status()
    payload = r.json()
    securities = _table_to_df(payload, "securities")
    marketdata = _table_to_df(payload, "marketdata")
    return securities, marketdata


def _percentiles(series: pd.Series) -> dict:
    s = series.dropna()
    if s.empty:
        return {"n": 0}
    return {
        "n": int(len(s)),
        "p05": float(s.quantile(0.05)),
        "p25": float(s.quantile(0.25)),
        "p50": float(s.quantile(0.50)),
        "p75": float(s.quantile(0.75)),
        "p90": float(s.quantile(0.90)),
        "p95": float(s.quantile(0.95)),
        "mean": float(s.mean()),
        "max": float(s.max()),
    }


def _format_percentiles(p: dict, label: str) -> str:
    if not p or p.get("n", 0) == 0:
        return f"- **{label}**: empty"
    return (f"- **{label}**: n={p['n']} | "
            f"p25 {p['p25']*100:.3f}% / p50 {p['p50']*100:.3f}% / "
            f"p75 {p['p75']*100:.3f}% / p90 {p['p90']*100:.3f}% / p95 {p['p95']*100:.3f}% / "
            f"mean {p['mean']*100:.3f}%")


def main() -> int:
    sess = _session()
    print("Fetching ISS options snapshot ...")
    securities, marketdata = fetch_options_snapshot(sess)
    print(f"  securities table: {len(securities)} rows")
    print(f"  marketdata table: {len(marketdata)} rows")

    if marketdata.empty:
        print("FAIL: marketdata empty - likely off-hours or endpoint changed")
        # Still save the empty securities table so we know the shape.
        empty_summary = {
            "fetched_at": datetime.now().isoformat(timespec="seconds"),
            "n_securities": int(len(securities)),
            "n_marketdata": 0,
            "note": "empty marketdata - re-run during MOEX trading hours (10:00-23:50 MSK)",
        }
        (OUT_DIR / "iss_options_spread_summary.json").write_text(
            json.dumps(empty_summary, indent=2), encoding="utf-8")
        return 0

    # Join securities meta (STRIKE / OPTIONTYPE / LASTTRADEDATE / UNDERLYINGASSET)
    # onto marketdata on (SECID, BOARDID).
    sec_keep = [c for c in ("SECID", "BOARDID", "STRIKE", "OPTIONTYPE",
                            "LASTTRADEDATE", "UNDERLYINGASSET", "LASTSETTLEPRICE",
                            "EXERCISESTYLE", "ASSETCODE") if c in securities.columns]
    md_keep = [c for c in ("SECID", "BOARDID", "BID", "OFFER", "SPREAD",
                           "LAST", "QUANTITY", "BIDDEPTH", "BIDDEPTHT", "NUMBIDS",
                           "OFFERDEPTH", "OFFERDEPTHT", "NUMOFFERS",
                           "VOLTODAY", "VALTODAY", "NUMTRADES", "OPENPOSITION",
                           "UPDATETIME", "TIME", "SETTLEPRICE", "SETTLETOPREVSETTLE",
                           "TRADE_SESSION_DATE") if c in marketdata.columns]
    df = marketdata[md_keep].merge(securities[sec_keep], on=["SECID", "BOARDID"], how="left")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    snapshot_path = OUT_DIR / f"iss_options_snapshot_{ts}.parquet"
    df.to_parquet(snapshot_path, index=False)
    print(f"  wrote raw snapshot -> {snapshot_path}")

    # Filter to RI* options (RTS index futures-options) on RFUD board.
    is_ri = df["SECID"].astype(str).str.startswith("RI")
    is_rfud = df["BOARDID"].astype(str).isin(["RFUD"])
    ri_all = df[is_ri & is_rfud].copy()
    print(f"  RI* options on RFUD: {len(ri_all)}")

    # Convert numeric columns explicitly.
    for col in ("BID", "OFFER", "LAST", "BIDDEPTH", "OFFERDEPTH",
                "NUMBIDS", "NUMOFFERS", "VOLTODAY", "VALTODAY", "NUMTRADES",
                "OPENPOSITION", "STRIKE", "SETTLEPRICE", "LASTSETTLEPRICE"):
        if col in ri_all.columns:
            ri_all[col] = pd.to_numeric(ri_all[col], errors="coerce")

    # Compute mid + half-spread.
    has_quote = (ri_all["BID"].fillna(0) > 0) & (ri_all["OFFER"].fillna(0) > 0)
    ri_all.loc[has_quote, "mid"] = 0.5 * (ri_all.loc[has_quote, "BID"] + ri_all.loc[has_quote, "OFFER"])
    ri_all.loc[has_quote, "half_spread_abs"] = 0.5 * (ri_all.loc[has_quote, "OFFER"] - ri_all.loc[has_quote, "BID"])
    ri_all["half_spread_rel"] = ri_all["half_spread_abs"] / ri_all["mid"]

    # Subsets:
    #   QUOTED: any contract with both sides > 0
    #   LIQUID: also requires NUMBIDS ≥ 5, NUMOFFERS ≥ 5, VOLTODAY > 0
    #   VERY_LIQUID: also NUMTRADES ≥ 50 today
    quoted = ri_all[has_quote].copy()
    liquid = quoted[(quoted["NUMBIDS"].fillna(0) >= 5) &
                    (quoted["NUMOFFERS"].fillna(0) >= 5) &
                    (quoted["VOLTODAY"].fillna(0) > 0)].copy()
    very_liquid = liquid[liquid["NUMTRADES"].fillna(0) >= 50].copy()

    # Front-month subset: SECIDs ending in the closest expiry letter.
    # RI option SECIDs follow `RI<STRIKE><PUT_OR_CALL><MONTH-LETTER><YEAR-DIGIT>`,
    # e.g. RI100000BP6, RI95000CP6 → P6 (June 2026), Q6 (July 2026), etc.
    # Identify front-month by maximum NUMTRADES bucket per UNDERLYINGASSET prefix.
    front_month: pd.DataFrame
    if not liquid.empty:
        # Group by month-letter (last two chars of SECID); keep the bucket with
        # most NUMTRADES.
        liquid["expiry_tag"] = liquid["SECID"].astype(str).str[-2:]
        agg = liquid.groupby("expiry_tag")["NUMTRADES"].sum().sort_values(ascending=False)
        if not agg.empty:
            top_tag = agg.index[0]
            front_month = liquid[liquid["expiry_tag"] == top_tag].copy()
        else:
            front_month = liquid.iloc[0:0].copy()
    else:
        front_month = liquid.copy()

    # Summarise.
    summary = {
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "iss_url": f"{CFG.data.iss_base}/engines/futures/markets/options/securities.json",
        "n_securities_total": int(len(securities)),
        "n_marketdata_total": int(len(marketdata)),
        "n_ri_rfud": int(len(ri_all)),
        "n_quoted": int(len(quoted)),
        "n_liquid": int(len(liquid)),
        "n_very_liquid": int(len(very_liquid)),
        "n_front_month_liquid": int(len(front_month)),
        "front_month_tag": str(front_month["expiry_tag"].iloc[0]) if not front_month.empty else None,
        "spread_pct": {
            "all_quoted": _percentiles(quoted["half_spread_rel"]),
            "liquid": _percentiles(liquid["half_spread_rel"]),
            "very_liquid": _percentiles(very_liquid["half_spread_rel"]),
            "front_month_liquid": _percentiles(front_month["half_spread_rel"]),
        },
        "raw_snapshot_path": str(snapshot_path.name),
    }

    (OUT_DIR / "iss_options_spread_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")

    md = ["# ISS options live snapshot - half-spread analysis", "",
          f"- Fetched: {summary['fetched_at']}",
          f"- Source: `{summary['iss_url']}`",
          f"- Total marketdata rows: **{summary['n_marketdata_total']}**, "
          f"RI/RFUD: **{summary['n_ri_rfud']}**",
          f"- Quoted (both sides > 0): **{summary['n_quoted']}**, "
          f"Liquid (NUMBIDS ≥ 5 AND NUMOFFERS ≥ 5 AND VOLTODAY > 0): **{summary['n_liquid']}**, "
          f"Very-liquid (+NUMTRADES ≥ 50 today): **{summary['n_very_liquid']}**",
          f"- Front-month tag: `{summary['front_month_tag']}`, "
          f"front-month liquid contracts: **{summary['n_front_month_liquid']}**",
          "",
          "## Half-spread (relative to mid) distribution", "",
          _format_percentiles(summary["spread_pct"]["all_quoted"], "all quoted"),
          _format_percentiles(summary["spread_pct"]["liquid"], "liquid"),
          _format_percentiles(summary["spread_pct"]["very_liquid"], "very liquid"),
          _format_percentiles(summary["spread_pct"]["front_month_liquid"], "front-month liquid"),
          "",
          "## Интерпретация для ship-gate",
          "",
          "В бектесте использовали параметрический 1% half-spread → стратегия упиралась в costs",
          "(Sharpe -6.25). Break-even half-spread ≈ 0.35%. So:",
          "",
          "- If `liquid p50 < 0.5%`: parametric estimate was conservative; backtest with",
          "  реалистичные costs скорее всего перевели бы ship-gate в OK.",
          "- If `liquid p50 in [0.5%, 1%]`: borderline; per-strike accuracy needed",
          "  (some passes the gate, some don't - strategy filtering becomes the lever).",
          "- Если `liquid p50 > 1%`: параметрика была слишком оптимистичной, ship-gate всё равно не проходит.",
          "",
          "Single snapshot ≠ full picture (intraday variation, time-of-day,",
          "quote staleness). Next step (8.B.1.c): periodic poller every 5-15 min",
          "during trading hours over 1 week → real intraday median by strike."]

    (OUT_DIR / "iss_options_spread_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"  wrote summary -> {OUT_DIR / 'iss_options_spread_summary.md'}")
    print()
    print("\n".join(md[:14]))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
