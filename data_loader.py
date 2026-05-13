"""Загрузка данных: цепочка опционов RTS (MOEX ISS) и фьючерсы (ALGOPACK).

Публичные эндпоинты ISS не требуют авторизации и отдают истории дневных
расчётных цен. Платные ALGOPACK super-candles нуждаются в Bearer-токене
(читается из .env через `config.CFG.data.algopack_token`).

Все сырые ответы кэшируются в parquet под `data/cache`, чтобы повторные
прогоны были быстрыми.

Никакой логики признаков здесь нет - только выкачать, проверить и склеить.
Преобразования (логарифмы IV и т.п.) лежат в `features.py`.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import CFG

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HTTP-сессия
# ---------------------------------------------------------------------------

def _build_session(token: str | None = None) -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=20, pool_maxsize=20))
    s.headers.update({"User-Agent": "rts-iv-forecast/0.1 (research)"})
    if token:
        s.headers["Authorization"] = f"Bearer {token}"
    return s


def _iss_table_to_df(block: dict[str, Any]) -> pd.DataFrame:
    """Конвертация одного блока ISS ({columns, data, ...}) в DataFrame."""
    if not block or "columns" not in block:
        return pd.DataFrame()
    return pd.DataFrame(block["data"], columns=block["columns"])


# ---------------------------------------------------------------------------
# Клиент публичного ISS API (без токена)
# ---------------------------------------------------------------------------

class IssClient:
    """Тонкая обёртка над публичным HTTP-API MOEX ISS.

    ISS отдаёт JSON-словари именованных таблиц; у каждой таблицы есть колонки
    и строки. Большие выборки разбиты на страницы через параметр `start=N`.
    """

    def __init__(self, base: str = CFG.data.iss_base, session: requests.Session | None = None):
        self.base = base.rstrip("/")
        self.session = session or _build_session()

    def fetch(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        table: str = "history",
    ) -> pd.DataFrame:
        """Скачать одну таблицу с пагинацией.

        ISS возвращает блок `{columns, data}` плюс `<table>.cursor` c
        INDEX/TOTAL/PAGESIZE. Курсор - единственный надёжный способ листать,
        потому что сервер сам выбирает размер страницы (обычно 100).
        """
        url = f"{self.base}/{path.lstrip('/')}.json"
        params = dict(params or {})
        params.setdefault("iss.meta", "off")

        frames: list[pd.DataFrame] = []
        start = 0
        while True:
            params["start"] = start
            resp = self.session.get(url, params=params, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            block = _extract_block(payload, table)
            df = _iss_table_to_df(block)
            if df.empty:
                break
            frames.append(df)

            cursor_df = _iss_table_to_df(_extract_block(payload, f"{table}.cursor"))
            if cursor_df.empty:
                break
            idx = int(cursor_df.iloc[0]["INDEX"])
            total = int(cursor_df.iloc[0]["TOTAL"])
            page = int(cursor_df.iloc[0]["PAGESIZE"])
            next_start = idx + page
            if next_start >= total:
                break
            start = next_start
            time.sleep(0.05)  # не молотим ISS подряд

        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # -- конкретные эндпоинты -------------------------------------------------

    def options_history_for_date(self, d: date, asset_root: str = "RI") -> pd.DataFrame:
        """Все расчётные цены опционов за один день, отфильтрованные по asset_root."""
        df = self.fetch(
            "history/engines/futures/markets/options/securities",
            params={"date": d.isoformat()},
        )
        if df.empty:
            return df
        if "SECID" in df.columns:
            df = df[df["SECID"].str.startswith(asset_root)].copy()
        return df

    def futures_history_for_date(self, d: date, asset_root: str = "RI") -> pd.DataFrame:
        """Все расчётные цены фьючерсов FORTS за один день, отфильтрованные по префиксу SECID."""
        df = self.fetch(
            "history/engines/futures/markets/forts/securities",
            params={"date": d.isoformat()},
        )
        if df.empty:
            return df
        if "SECID" in df.columns:
            df = df[df["SECID"].str.startswith(asset_root)].copy()
        return df


def _extract_block(payload: Any, table: str) -> dict[str, Any]:
    """ISS отдаёт либо list-of-dicts, либо один dict - ищем таблицу в обоих форматах."""
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and table in item:
                return item[table]
        return {}
    if isinstance(payload, dict):
        return payload.get(table, {})
    return {}


# ---------------------------------------------------------------------------
# Метаданные контракта (страйк / экспирация / тип / базовый актив)
# ---------------------------------------------------------------------------

# История по эндпоинту /iss/history/.../securities даёт только OHLC цены, без
# спецификации контракта. Страйк, тип, дата экспирации и базовый фьючерс
# лежат в /iss/securities/<SECID>.json в блоке `description`. Кэшируем JSON
# на диск - спецификации не меняются после листинга.

_META_FIELDS: tuple[str, ...] = (
    "STRIKE", "OPTIONTYPE", "LSTTRADE",
    "UNDERLYINGASSET", "ASSETCODE", "SHORTNAME",
)


def _fetch_security_meta(secid: str, session: requests.Session) -> dict[str, Any] | None:
    url = f"{CFG.data.iss_base}/securities/{secid}.json"
    resp = session.get(url, timeout=20)
    if resp.status_code != 200:
        return None
    block = _extract_block(resp.json(), "description")
    cols = block.get("columns") or []
    rows = block.get("data") or []
    if not cols or not rows:
        return None
    out: dict[str, Any] = {"SECID": secid}
    for entry in rows:
        d = dict(zip(cols, entry))
        name = d.get("name")
        if name in _META_FIELDS:
            out[name] = d.get("value")
    return out


def load_security_meta(
    secids: Iterable[str],
    *,
    session: requests.Session | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Получить спецификации для каждого уникального SECID.

    Кэш - один JSON на SECID под data/cache/security_meta. Если контракта
    нет (делистинг, опечатка), ставим маркер .miss, чтобы не лазить за ним
    повторно.
    """
    sess = session or _build_session()
    cache_dir: Path = CFG.data.cache_dir / "security_meta"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for sid in sorted({s for s in secids if isinstance(s, str) and s}):
        cache_file = cache_dir / f"{sid}.json"
        miss_file = cache_dir / f"{sid}.miss"
        if use_cache and cache_file.exists():
            rows.append(json.loads(cache_file.read_text()))
            continue
        if use_cache and miss_file.exists():
            continue
        try:
            meta = _fetch_security_meta(sid, sess)
        except Exception as e:
            log.warning("meta fetch failed for %s: %s", sid, e)
            meta = None
        if meta is None:
            miss_file.touch()
            continue
        cache_file.write_text(json.dumps(meta))
        rows.append(meta)
        time.sleep(0.03)

    if not rows:
        return pd.DataFrame(columns=["SECID", *_META_FIELDS])
    df = pd.DataFrame(rows)
    if "STRIKE" in df.columns:
        df["STRIKE"] = pd.to_numeric(df["STRIKE"], errors="coerce")
    if "LSTTRADE" in df.columns:
        df["LSTTRADE"] = pd.to_datetime(df["LSTTRADE"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# ALGOPACK (платный, для фьючерсных предикторов)
# ---------------------------------------------------------------------------
#
# Эндпоинт `/iss/datashop/algopack/fo/tradestats/<SECID>.json` отдаёт
# 5-минутные «super-candles» по фьючерсу: pr_open/high/low/close, vol,
# val, trades, vol_b/s, val_b/s, disb (знаковый дисбаланс), pr_vwap_b/s,
# oi_open/high/low/close. Бесплатные токены получают HTML 200 вместо
# JSON - проверяем content-type.

class AlgopackClient:
    def __init__(
        self,
        token: str | None = None,
        base: str = CFG.data.algopack_base,
        session: requests.Session | None = None,
    ):
        token = token or CFG.data.algopack_token
        if not token:
            log.warning("ALGOPACK_TOKEN not set - premium endpoints will 401")
        self.token = token
        self.base = base.rstrip("/")
        self.session = session or _build_session(token=token)

    def fo_tradestats(
        self,
        secid: str,
        frm: date,
        till: date,
        sleep: float = 0.05,
    ) -> pd.DataFrame:
        """5-минутные tradestats по одному фьючерсу за диапазон [frm, till].

        Идём по курсору `data.cursor`, собираем все строки. Если сервер
        вернул не JSON (нет подписки) - отдаём пустой фрейм с предупреждением.
        """
        url = f"{self.base}/fo/tradestats/{secid}.json"
        base_params = {"from": frm.isoformat(), "till": till.isoformat()}

        frames: list[pd.DataFrame] = []
        start = 0
        while True:
            params = {**base_params, "start": start}
            resp = self.session.get(url, params=params, timeout=60)
            resp.raise_for_status()
            ct = resp.headers.get("content-type", "")
            if "json" not in ct.lower():
                log.warning(
                    "algopack returned non-JSON (%s) for %s - token likely lacks access",
                    ct, secid,
                )
                return pd.DataFrame()
            try:
                payload = resp.json()
            except ValueError:
                return pd.DataFrame()
            block = _extract_block(payload, "data")
            df = _iss_table_to_df(block)
            if df.empty:
                break
            frames.append(df)
            cursor_df = _iss_table_to_df(_extract_block(payload, "data.cursor"))
            if cursor_df.empty:
                break
            idx = int(cursor_df.iloc[0]["INDEX"])
            total = int(cursor_df.iloc[0]["TOTAL"])
            page = int(cursor_df.iloc[0]["PAGESIZE"])
            next_start = idx + page
            if next_start >= total:
                break
            start = next_start
            if sleep:
                time.sleep(sleep)

        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # Старое имя метода (используется в смоук-тестах и префетче)
    def super_candles(
        self,
        secid: str,
        frm: date,
        till: date,
        market: str = "futures",
    ) -> pd.DataFrame:
        if market not in ("futures", "fo"):
            log.warning("super_candles: market=%s no longer supported by paid endpoint", market)
        return self.fo_tradestats(secid, frm, till)


# ---------------------------------------------------------------------------
# Агрегатор tradestats до дневных фичей + кэш
# ---------------------------------------------------------------------------
#
# В пятиминутках `disb` = знаковый перевес покупателей/продавцов
# (val_b − val_s) / (val_b + val_s); агрегированный за день - это итоговое
# направленное давление. `vol_b`/`vol_s` и `val_b`/`val_s` дают долю покупок;
# pr_vwap_b vs pr_vwap_s - эффективный спрэд. oi_open в начале дня против
# oi_close в конце - динамика открытого интереса. Все колонки начинаются
# на `ts_`, чтобы их легко было включать/выключать в списке фичей.

_TRADESTATS_CACHE_VERSION = 1


def _aggregate_tradestats_day(bars: pd.DataFrame) -> dict:
    """Сжать 5-минутки одного (secid, дата) до ~12 дневных фичей."""
    if bars.empty:
        return {}

    def _f(col: str) -> pd.Series:
        return pd.to_numeric(bars.get(col), errors="coerce") if col in bars.columns else pd.Series(dtype=float)

    vol_b = _f("vol_b").fillna(0.0)
    vol_s = _f("vol_s").fillna(0.0)
    val_b = _f("val_b").fillna(0.0)
    val_s = _f("val_s").fillna(0.0)
    trades_b = _f("trades_b").fillna(0.0)
    trades_s = _f("trades_s").fillna(0.0)
    val = _f("val").fillna(0.0)
    trades = _f("trades").fillna(0.0)
    disb = _f("disb")
    pr_std = _f("pr_std")
    pr_vwap_b = _f("pr_vwap_b")
    pr_vwap_s = _f("pr_vwap_s")
    oi_open = _f("oi_open")
    oi_close = _f("oi_close")
    oi_high = _f("oi_high")
    oi_low = _f("oi_low")

    val_total = float(val.sum())
    vol_total = float((vol_b + vol_s).sum())
    val_buy_total = float(val_b.sum())
    val_sell_total = float(val_s.sum())
    trades_total = float((trades_b + trades_s).sum())

    # Среднее disb, взвешенное по обороту: бары с большим |val| влияют сильнее.
    w = val.replace(0, np.nan)
    disb_w_mean = float((disb * w).sum() / w.sum()) if w.sum() > 0 else float("nan")
    disb_abs_mean = float(disb.abs().mean()) if disb.notna().any() else float("nan")

    # Эффективный спрэд: покупки идут по аску, продажи - по биду,
    # поэтому pr_vwap_b − pr_vwap_s ≈ ширина рынка. В б.п. от середины.
    spread_bps_series = ((pr_vwap_b - pr_vwap_s) / ((pr_vwap_s + pr_vwap_b) / 2.0)) * 10000.0
    vwap_spread_bps_mean = float(spread_bps_series.replace([np.inf, -np.inf], np.nan).mean())

    oi_open_first = float(oi_open.dropna().iloc[0]) if oi_open.notna().any() else float("nan")
    oi_close_last = float(oi_close.dropna().iloc[-1]) if oi_close.notna().any() else float("nan")
    oi_change_pct = (
        (oi_close_last - oi_open_first) / oi_open_first
        if oi_open_first and not np.isnan(oi_open_first) and oi_open_first != 0 else float("nan")
    )
    oi_range_pct = (
        (float(oi_high.max()) - float(oi_low.min())) / oi_open_first
        if oi_open_first and not np.isnan(oi_open_first) and oi_open_first != 0 else float("nan")
    )

    return {
        "ts_disb_w_mean": disb_w_mean,
        "ts_disb_abs_mean": disb_abs_mean,
        "ts_buy_share_vol": vol_b.sum() / vol_total if vol_total > 0 else float("nan"),
        "ts_buy_share_val": val_buy_total / (val_buy_total + val_sell_total) if (val_buy_total + val_sell_total) > 0 else float("nan"),
        "ts_buy_share_trades": (trades_b.sum() / trades_total) if trades_total > 0 else float("nan"),
        "ts_pr_std_mean": float(pr_std.mean()) if pr_std.notna().any() else float("nan"),
        "ts_pr_std_max": float(pr_std.max()) if pr_std.notna().any() else float("nan"),
        "ts_total_val": val_total,
        "ts_total_trades": trades_total,
        "ts_vwap_spread_bps": vwap_spread_bps_mean,
        "ts_oi_change_pct": oi_change_pct,
        "ts_oi_range_pct": oi_range_pct,
        "ts_n_bars": int(len(bars)),
    }


TRADESTATS_FEATURE_COLS: tuple[str, ...] = (
    "ts_disb_w_mean", "ts_disb_abs_mean",
    "ts_buy_share_vol", "ts_buy_share_val", "ts_buy_share_trades",
    "ts_pr_std_mean", "ts_pr_std_max",
    "ts_total_val", "ts_total_trades",
    "ts_vwap_spread_bps",
    "ts_oi_change_pct", "ts_oi_range_pct",
    "ts_n_bars",
)


def load_tradestats_daily(
    secids_per_date: pd.DataFrame,
    *,
    client: AlgopackClient | None = None,
    use_cache: bool = True,
    sleep: float = 0.05,
) -> pd.DataFrame:
    """Дневные агрегаты ALGOPACK по парам (secid, дата).

    `secids_per_date` - фрейм с двумя колонками (`trade_date`, `secid`),
    обычно это фронтовый фьючерс на каждую дату. Каждую пару (secid, дата)
    качаем один раз и сохраняем как parquet под
    `data/cache/tradestats_daily/<SECID>/<date>.parquet`.

    Запрос группируется по SECID широким диапазоном [first, last] - так
    курсор шагает одним блоком и это дешевле, чем дёргать API на каждый день.
    """
    if secids_per_date.empty:
        return pd.DataFrame(columns=["trade_date", "secid", *TRADESTATS_FEATURE_COLS])
    client = client or AlgopackClient()
    if not client.token:
        log.warning("load_tradestats_daily: no ALGOPACK_TOKEN - returning empty frame")
        return pd.DataFrame(columns=["trade_date", "secid", *TRADESTATS_FEATURE_COLS])

    cache_root: Path = CFG.data.cache_dir / "tradestats_daily"
    cache_root.mkdir(parents=True, exist_ok=True)

    # Приведение входного фрейма к чистому виду
    pairs = secids_per_date.dropna(subset=["secid"]).copy()
    pairs["trade_date"] = pd.to_datetime(pairs["trade_date"]).dt.date
    pairs = pairs.drop_duplicates(["trade_date", "secid"])

    by_secid: dict[str, list[date]] = {}
    for sid, grp in pairs.groupby("secid"):
        by_secid[sid] = sorted(grp["trade_date"].tolist())

    out_rows: list[dict] = []
    for sid, dates in by_secid.items():
        sid_dir = cache_root / sid
        sid_dir.mkdir(parents=True, exist_ok=True)

        # Какие даты ещё не закэшированы
        missing: list[date] = []
        for d in dates:
            cache_file = sid_dir / f"{d.isoformat()}.parquet"
            miss_marker = sid_dir / f"{d.isoformat()}.empty"
            if use_cache and (cache_file.exists() or miss_marker.exists()):
                if cache_file.exists():
                    out_rows.append(_read_cached_daily(cache_file, sid, d))
                continue
            missing.append(d)

        if not missing:
            continue

        # Одна выкачка на SECID - курсор листает страницы внутри.
        try:
            bars = client.fo_tradestats(sid, missing[0], missing[-1], sleep=sleep)
        except Exception as exc:
            log.warning("tradestats fetch failed for %s: %s", sid, exc)
            bars = pd.DataFrame()

        if bars.empty or "tradedate" not in bars.columns:
            for d in missing:
                (sid_dir / f"{d.isoformat()}.empty").touch()
            continue

        # Группируем бары по дню и агрегируем
        bars["tradedate"] = pd.to_datetime(bars["tradedate"]).dt.date
        for d in missing:
            day_bars = bars[bars["tradedate"] == d]
            cache_file = sid_dir / f"{d.isoformat()}.parquet"
            miss_marker = sid_dir / f"{d.isoformat()}.empty"
            if day_bars.empty:
                miss_marker.touch()
                continue
            agg = _aggregate_tradestats_day(day_bars)
            agg.update({"trade_date": d, "secid": sid, "_cache_v": _TRADESTATS_CACHE_VERSION})
            row_df = pd.DataFrame([agg])
            row_df.to_parquet(cache_file, index=False)
            out_rows.append({k: v for k, v in agg.items() if k != "_cache_v"})

    if not out_rows:
        return pd.DataFrame(columns=["trade_date", "secid", *TRADESTATS_FEATURE_COLS])

    df = pd.DataFrame(out_rows)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.sort_values(["trade_date", "secid"]).reset_index(drop=True)


def _read_cached_daily(path: Path, secid: str, d: date) -> dict:
    df = pd.read_parquet(path)
    if df.empty:
        return {"trade_date": d, "secid": secid}
    row = df.iloc[0].to_dict()
    row.pop("_cache_v", None)
    row["trade_date"] = d
    row["secid"] = secid
    return row


# ---------------------------------------------------------------------------
# Батч-загрузка с кэшированием
# ---------------------------------------------------------------------------

def _trading_dates(start: date, end: date) -> Iterable[date]:
    """Будни в диапазоне дат. Праздники просто отдадут пустой фрейм дальше."""
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


@dataclass
class LoadStats:
    days_total: int = 0
    days_loaded: int = 0
    days_empty: int = 0
    rows_total: int = 0


def load_options_chain(
    start: date,
    end: date,
    asset_root: str = "RI",
    client: IssClient | None = None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, LoadStats]:
    """Загрузка цепочки опционов по дням; кэш - один parquet на дату."""
    client = client or IssClient()
    cache_root: Path = CFG.data.cache_dir / "options" / asset_root
    cache_root.mkdir(parents=True, exist_ok=True)

    stats = LoadStats()
    frames: list[pd.DataFrame] = []
    for d in _trading_dates(start, end):
        stats.days_total += 1
        cache_file = cache_root / f"{d.isoformat()}.parquet"
        if use_cache and cache_file.exists():
            df = pd.read_parquet(cache_file)
        else:
            df = client.options_history_for_date(d, asset_root=asset_root)
            if not df.empty:
                df.to_parquet(cache_file, index=False)
            else:
                # маркер пустого дня, чтобы не дёргать ISS повторно
                cache_file.with_suffix(".empty").touch()

        if df.empty:
            stats.days_empty += 1
            continue

        df = df.assign(trade_date=pd.Timestamp(d))
        frames.append(df)
        stats.days_loaded += 1
        stats.rows_total += len(df)

    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), stats


def load_futures(
    start: date,
    end: date,
    asset_root: str = "RI",
    client: IssClient | None = None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, LoadStats]:
    """Загрузка дневных закрытий фьючерсов по дням."""
    client = client or IssClient()
    cache_root: Path = CFG.data.cache_dir / "futures" / asset_root
    cache_root.mkdir(parents=True, exist_ok=True)

    stats = LoadStats()
    frames: list[pd.DataFrame] = []
    for d in _trading_dates(start, end):
        stats.days_total += 1
        cache_file = cache_root / f"{d.isoformat()}.parquet"
        if use_cache and cache_file.exists():
            df = pd.read_parquet(cache_file)
        else:
            df = client.futures_history_for_date(d, asset_root=asset_root)
            if not df.empty:
                df.to_parquet(cache_file, index=False)

        if df.empty:
            stats.days_empty += 1
            continue
        df = df.assign(trade_date=pd.Timestamp(d))
        frames.append(df)
        stats.days_loaded += 1
        stats.rows_total += len(df)

    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), stats


# ---------------------------------------------------------------------------
# Загрузка вспомогательных активов (валюта / ставка / индекс / нефть)
# ---------------------------------------------------------------------------
#
# Эндпоинт /iss/history/engines/<engine>/markets/<market>/securities/<SECID>.json
# - основной источник дневных цен по MOEX. USD/RUB лежит под `currency/selt`,
# ОФЗ под `stock/bonds`, индексы под `stock/index`, акции под `stock/shares`,
# фьючерсы под `futures/forts`.
#
# Кэш: один parquet на актив (в отличие от опционов/фьючерсов). Эндпоинт
# принимает `from`/`till` и отдаёт всё разом, поэтому ходить по дням
# незачем - перевыкачиваем только если последняя дата в кэше старше нужной.
#
# Для Brent отдельная функция: собираем сквозную «фронт-серию» по контрактам
# BR_M_Y, ту же логику делаем для USD через FORTS Si - так же, как
# `features.front_futures()`.

_SECONDARY_DATE_CANDIDATES: tuple[str, ...] = ("TRADEDATE", "TRADE_DATE", "BUSINESS_DATE")


def _normalise_secondary(df: pd.DataFrame) -> pd.DataFrame:
    """Выбрать колонку даты, отсортировать, убрать дубликаты (берём активный board).

    На некоторые SECID ISS может вернуть несколько строк за день (по разным
    BOARDID). Если есть `NUMTRADES`, оставляем строку с максимумом - это
    основная торговая площадка.
    """
    if df.empty:
        return df
    date_col = next((c for c in _SECONDARY_DATE_CANDIDATES if c in df.columns), None)
    if date_col is None:
        return pd.DataFrame()
    df = df.copy()
    df["trade_date"] = pd.to_datetime(df[date_col])
    if "BOARDID" in df.columns and df["trade_date"].duplicated().any():
        if "NUMTRADES" in df.columns:
            df["__nt"] = pd.to_numeric(df["NUMTRADES"], errors="coerce").fillna(-1)
            df = df.sort_values(["trade_date", "__nt"], ascending=[True, False])
            df = df.drop_duplicates("trade_date", keep="first").drop(columns=["__nt"])
        else:
            df = df.drop_duplicates("trade_date", keep="first")
    return df.sort_values("trade_date").reset_index(drop=True)


def load_secondary_asset(
    engine: str,
    market: str,
    secid: str,
    start: date,
    end: date,
    *,
    client: IssClient | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Дневная история одного вспомогательного актива.

    Возвращает DataFrame с `trade_date` плюс доступными числовыми колонками
    (CLOSE/OPEN/HIGH/LOW/WAPRICE/NUMTRADES/VOLUME/YIELDCLOSE/...). Если ISS
    ничего не отдал (делистинг, только праздники) - фрейм пустой.

    Логика кэша: если в кэше уже есть данные не старше `end`, возвращаем
    срез. Иначе - перезапрашиваем весь диапазон. Эти таймсерии маленькие
    (<1k строк), поэтому это дешево.
    """
    client = client or IssClient()
    cache_root: Path = CFG.data.cache_dir / "secondary"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"{engine}_{market}_{secid}.parquet"

    cached: pd.DataFrame | None = None
    if use_cache and cache_file.exists():
        cached = pd.read_parquet(cache_file)
        if not cached.empty:
            last = pd.to_datetime(cached["trade_date"]).max().date()
            if last >= end:
                mask = (cached["trade_date"] >= pd.Timestamp(start)) & (cached["trade_date"] <= pd.Timestamp(end))
                return cached.loc[mask].reset_index(drop=True)

    path = f"history/engines/{engine}/markets/{market}/securities/{secid}"
    raw = client.fetch(path, params={"from": start.isoformat(), "till": end.isoformat()})
    df = _normalise_secondary(raw)
    if df.empty:
        log.warning("load_secondary_asset: empty for %s/%s/%s [%s..%s]",
                    engine, market, secid, start, end)
        return df

    # Приведение к числовому типу (ISS иногда отдаёт числа строками)
    for c in df.columns:
        if c in ("trade_date",) or df[c].dtype == "datetime64[ns]":
            continue
        coerced = pd.to_numeric(df[c], errors="coerce")
        if coerced.notna().any():
            df[c] = coerced

    # Объединяем с кэшем, чтобы не терять историю вне [start, end]
    if cached is not None and not cached.empty:
        df = pd.concat([cached, df], ignore_index=True)
        df = df.drop_duplicates("trade_date", keep="last").sort_values("trade_date").reset_index(drop=True)
    if use_cache:
        df.to_parquet(cache_file, index=False)

    mask = (df["trade_date"] >= pd.Timestamp(start)) & (df["trade_date"] <= pd.Timestamp(end))
    return df.loc[mask].reset_index(drop=True)


def _load_forts_front(
    asset_root: str,
    secid_pattern: str,
    start: date,
    end: date,
    client: IssClient | None,
    use_cache: bool,
) -> pd.DataFrame:
    """Общий загрузчик «фронта» FORTS (Brent, USD/RUB Si и т.д.).

    `asset_root` - префикс для `load_futures(asset_root=...)` и для кэша.
    `secid_pattern` - регулярка, оставляющая только основные контракты
    (отсеивает календарные спрэды вроде `BRK6BRM6` или `SiM6SiU6`). По
    каждой дате берём строку с максимумом OPENPOSITION (это фронт).
    """
    futs, _ = load_futures(start, end, asset_root=asset_root, client=client, use_cache=use_cache)
    cols = ["trade_date", "secid", "close", "open", "high", "low", "volume", "openposition"]
    if futs.empty:
        return pd.DataFrame(columns=cols)
    futs = futs.copy()
    for c in ("OPEN", "CLOSE", "HIGH", "LOW", "VOLUME", "OPENPOSITION", "NUMTRADES"):
        if c in futs.columns:
            futs[c] = pd.to_numeric(futs[c], errors="coerce")
    if "OPENPOSITION" not in futs.columns or "SECID" not in futs.columns:
        return pd.DataFrame(columns=cols)
    futs = futs[futs["SECID"].str.match(secid_pattern)]
    futs = futs.dropna(subset=["OPENPOSITION"])
    futs = futs.sort_values(["trade_date", "OPENPOSITION"], ascending=[True, False])
    front = futs.drop_duplicates("trade_date", keep="first").reset_index(drop=True)
    return pd.DataFrame({
        "trade_date": front["trade_date"],
        "secid": front["SECID"],
        "open": front.get("OPEN"),
        "close": front.get("CLOSE"),
        "high": front.get("HIGH"),
        "low": front.get("LOW"),
        "volume": front.get("VOLUME"),
        "openposition": front.get("OPENPOSITION"),
    })


def load_brent_front(
    start: date,
    end: date,
    client: IssClient | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Сквозная фронт-серия Brent по контрактам FORTS BR?."""
    return _load_forts_front("BR", r"^BR[A-Z]\d$", start, end, client, use_cache)


def load_usd_front(
    start: date,
    end: date,
    client: IssClient | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Сквозная фронт-серия USD/RUB через фьючерсы FORTS Si.

    Официальная серия CETS USD000UTSTOM перестала быть надёжной после
    июня 2024 (CLOSE=0 на >70% дней), поэтому используем фронт-контракт Si
    как эквивалентную котировку USD/RUB.

    Регулярка `Si<МесяцГод>` (например, SiM6 = июнь 2026). Календарные
    спрэды типа `SiM6SiU6` исключены.
    """
    return _load_forts_front("Si", r"^Si[A-Z]\d$", start, end, client, use_cache)


# ---------------------------------------------------------------------------
# Валидация
# ---------------------------------------------------------------------------

def validate_chronology(df: pd.DataFrame, date_col: str = "trade_date") -> None:
    """Базовые проверки перед тем как отдавать данные в модель.

    Бросает исключение при битых данных, предупреждает о подозрительных
    разрывах.
    """
    if df.empty:
        raise ValueError("empty frame")
    if date_col not in df.columns:
        raise ValueError(f"missing {date_col} column")
    bad = df[date_col].isna().sum()
    if bad:
        raise ValueError(f"{bad} rows with NaT {date_col}")
    dates = pd.to_datetime(df[date_col]).sort_values().unique()
    gaps = pd.Series(dates).diff().dt.days.dropna()
    long_gaps = gaps[gaps > 5]
    if len(long_gaps) > 0:
        log.warning("found %d gaps > 5 days in %s", len(long_gaps), date_col)


# ---------------------------------------------------------------------------
# CLI смоук-тест
# ---------------------------------------------------------------------------

def _smoke_test() -> None:
    """Прогон за вчерашний день: показывает схему и первые строки.

    Запуск: `python data_loader.py`. Полезно, чтобы быстро убедиться,
    что ISS отвечает и колонки на месте.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=4)
    log.info("smoke test: %s..%s", start, end)

    iss = IssClient()
    opts, opts_stats = load_options_chain(start, end, client=iss)
    futs, futs_stats = load_futures(start, end, client=iss)

    log.info("options stats: %s", opts_stats)
    log.info("futures stats: %s", futs_stats)

    if not opts.empty:
        log.info("options columns: %s", list(opts.columns))
        print(opts.head(3).T)
    if not futs.empty:
        log.info("futures columns: %s", list(futs.columns))
        print(futs.head(3).T)


if __name__ == "__main__":
    _smoke_test()
