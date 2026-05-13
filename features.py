"""Расчёт фичей: от сырых ISS-строк к фрейму, готовому к подаче в модель.

Порядок шагов:

    1. Найти цену базового фьючерса F_t для каждой строки опциона
       (через колонку UNDERLYINGASSET).
    2. Посчитать денежность m = ln(K/F) и время до экспирации τ в годах.
    3. Инвертировать IV по Black-76 (форма для маржируемых FORTS-опционов).
    4. Применить фильтры качества/ликвидности из `CFG.filt`.
    5. Собрать предикторы по реализованной волатильности (RV) на фронте фьючерса.
    6. Собрать лаговые фичи: вчерашняя поверхность в сегодняшних точках (m, τ).
    7. Сформировать целевую переменную Δlog(IV)_{t+1} = log(IV_{t+1}) − log(IV_t).

Имена колонок резолвятся «защитно»: ISS иногда возвращает чуть разные ключи
(SETTLEPRICE vs SETTLEMENTPRICE и т.п.), поэтому ищем по списку кандидатов.
"""
from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd

from black76 import implied_vol_vec
from config import CFG
from data_loader import (
    AlgopackClient,
    TRADESTATS_FEATURE_COLS,
    load_brent_front,
    load_secondary_asset,
    load_security_meta,
    load_tradestats_daily,
    load_usd_front,
)
from surface import fit_daily_surface
from svi import SVI_FEATURE_COLS, add_svi_features

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Резолверы имён колонок
# ---------------------------------------------------------------------------

def _first_col(df: pd.DataFrame, candidates: Iterable[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"none of {list(candidates)} found in columns: {list(df.columns)[:30]}...")


_OPT_PRICE_COLS = ("SETTLEPRICE", "SETTLEMENTPRICE", "LASTSETTLEPRICE", "WAPRICE", "CLOSE")
_OPT_STRIKE_COLS = ("STRIKE",)
_OPT_TYPE_COLS = ("OPTIONTYPE", "OPTION_TYPE", "TYPE")
# Дата экспирации лежит только в спецификации контракта (LSTTRADE),
# в дневной истории её нет. enrich_with_meta() её добавляет.
_OPT_EXPIRY_COLS = ("LSTTRADE", "LASTDELDATE", "LASTDELIVERYDATE", "MATDATE", "EXPIRATION_DATE")
_FUT_PRICE_COLS = ("SETTLEPRICE", "SETTLEMENTPRICE", "WAPRICE", "CLOSE")
_FUT_EXPIRY_COLS = ("LSTTRADE", "LASTDELDATE", "LASTDELIVERYDATE", "MATDATE")
_OPT_UNDERLYING_COLS = ("UNDERLYINGASSET", "UNDERLYING")


def enrich_with_meta(df: pd.DataFrame) -> pd.DataFrame:
    """Дотянуть STRIKE, OPTIONTYPE, LSTTRADE, UNDERLYINGASSET по SECID.

    Идемпотентно: пропускает колонки, которые уже есть и заполнены.
    """
    if df.empty or "SECID" not in df.columns:
        return df
    needed = ("STRIKE", "OPTIONTYPE", "LSTTRADE", "UNDERLYINGASSET")
    have = [c for c in needed if c in df.columns and df[c].notna().any()]
    if len(have) == len(needed):
        return df
    meta = load_security_meta(df["SECID"].dropna().unique())
    if meta.empty:
        return df
    cols = ["SECID"] + [c for c in meta.columns if c != "SECID"]
    out = df.merge(meta[cols], on="SECID", how="left", suffixes=("", "_meta"))
    # Если в исходном фрейме колонка пустая - берём её из меты
    for c in needed:
        meta_c = f"{c}_meta"
        if meta_c in out.columns:
            if c in out.columns:
                out[c] = out[c].where(out[c].notna(), out[meta_c])
            else:
                out[c] = out[meta_c]
            out = out.drop(columns=[meta_c])
    return out


# ---------------------------------------------------------------------------
# Сопоставление с базовым фьючерсом и инверсия IV
# ---------------------------------------------------------------------------

def attach_underlying_price(
    options: pd.DataFrame,
    futures: pd.DataFrame,
) -> pd.DataFrame:
    """Привязать к каждому опциону цену базового фьючерса F.

    У каждого опциона FORTS есть колонка UNDERLYINGASSET - конкретный SECID
    фьючерса, на который выписан опцион (например, RIM6). Поэтому джойн
    делается просто по (trade_date, UNDERLYINGASSET) ↔ (trade_date, SECID)
    без подбора по экспирации. Это корректно даже на квартальных ролах.
    """
    u_col = _first_col(options, _OPT_UNDERLYING_COLS)
    f_px = _first_col(futures, _FUT_PRICE_COLS)

    fut = (
        futures[["trade_date", "SECID", f_px]]
        .rename(columns={"SECID": u_col, f_px: "F"})
        .dropna(subset=["F"])
    )
    out = options.merge(fut, on=["trade_date", u_col], how="inner")
    return out


def compute_iv_table(joined: pd.DataFrame) -> pd.DataFrame:
    """Посчитать m, τ, IV по каждой строке. Строки, не прошедшие no-arb, отбрасываем."""
    o_exp = _first_col(joined, _OPT_EXPIRY_COLS)
    o_px = _first_col(joined, _OPT_PRICE_COLS)
    o_strike = _first_col(joined, _OPT_STRIKE_COLS)
    o_type = _first_col(joined, _OPT_TYPE_COLS)

    df = joined.copy()
    df = df.dropna(subset=[o_px, o_strike, o_type, "F"])
    df = df[(df[o_px] > 0) & (df[o_strike] > 0) & (df["F"] > 0)]

    df["tau"] = (pd.to_datetime(df[o_exp]) - df["trade_date"]).dt.days / 365.0
    df = df[df["tau"] > 0]
    df["m"] = np.log(df[o_strike].astype(float) / df["F"].astype(float))

    df["iv"] = implied_vol_vec(
        market_price=df[o_px].to_numpy(dtype=float),
        F=df["F"].to_numpy(dtype=float),
        K=df[o_strike].to_numpy(dtype=float),
        tau=df["tau"].to_numpy(dtype=float),
        kind=df[o_type].to_numpy(),
    )
    df = df.dropna(subset=["iv"])
    df["log_iv"] = np.log(df["iv"])

    rename = {o_strike: "K", o_type: "opt_type", o_exp: "opt_expiry"}
    return df.rename(columns=rename)


def apply_quality_filters(df: pd.DataFrame) -> pd.DataFrame:
    f = CFG.filt
    out = df.copy()
    out = out[(out["tau"] >= f.min_tau_days / 365.0) & (out["tau"] <= f.max_tau_days / 365.0)]
    out = out[out["m"].abs() <= f.abs_moneyness_cap]
    if "VOLUME" in out.columns:
        out = out[out["VOLUME"].fillna(0) >= f.min_volume]
    if "OPENPOSITION" in out.columns:
        out = out[out["OPENPOSITION"].fillna(0) >= f.min_open_interest]
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Реализованная волатильность по фронту фьючерса
# ---------------------------------------------------------------------------

def realized_volatility(
    front_ohlc: pd.DataFrame,
    window: int,
    estimator: str = "garman_klass",
) -> pd.Series:
    """Годовая RV, индекс - trade_date.

    Ожидает колонки: trade_date, OPEN, HIGH, LOW, CLOSE.
    """
    df = front_ohlc.sort_values("trade_date").copy()
    o, h, l, c = (df[k].astype(float) for k in ("OPEN", "HIGH", "LOW", "CLOSE"))
    if estimator == "close_to_close":
        r = np.log(c / c.shift(1))
        var = r.rolling(window).var()
    elif estimator == "parkinson":
        var = (1.0 / (4.0 * np.log(2.0))) * (np.log(h / l) ** 2).rolling(window).mean()
    elif estimator == "garman_klass":
        term1 = 0.5 * (np.log(h / l) ** 2)
        term2 = (2.0 * np.log(2.0) - 1.0) * (np.log(c / o) ** 2)
        var = (term1 - term2).rolling(window).mean()
    else:
        raise ValueError(f"unknown RV estimator: {estimator}")
    rv = np.sqrt(var * 252.0)
    return pd.Series(rv.values, index=pd.to_datetime(df["trade_date"]).values, name=f"rv_{estimator}_{window}")


def front_futures(futures: pd.DataFrame) -> pd.DataFrame:
    """По каждой дате выбираем самый активный фьючерсный контракт («фронт»).

    Активность меряем открытым интересом - на FORTS у фронта он на порядок
    больше, чем у дальних контрактов. Если OI нет - пробуем объём, потом
    просто первый по SECID.
    """
    df = futures.copy()
    if "OPENPOSITION" in df.columns:
        df["_rank"] = df["OPENPOSITION"].fillna(0)
    elif "VOLUME" in df.columns:
        df["_rank"] = df["VOLUME"].fillna(0)
    else:
        df["_rank"] = 0
    df = df.sort_values(["trade_date", "_rank"], ascending=[True, False])
    return (
        df.groupby("trade_date", as_index=False)
        .first()
        .drop(columns=["_rank"])
    )


def front_futures_flow(futures: pd.DataFrame) -> pd.DataFrame:
    """Дневная статистика по фронту: возвраты, диапазон, прирост OI, активность.

    Это дополнительные сигналы помимо самой улыбки IV. Все колонки -
    из публичного ISS, без подписок.

    Учитываем ролы: когда фронт сменился (другой SECID сегодня), разница
    между контрактами не имеет смысла - ставим NaN.
    """
    front = front_futures(futures).copy()
    front = front.sort_values("trade_date").reset_index(drop=True)
    # На некоторых днях ISS отдаёт числа строками - приводим к числам
    for c in ("OPEN", "HIGH", "LOW", "CLOSE", "SETTLEPRICE", "OPENPOSITION", "VOLUME", "VALUE", "NUMTRADES"):
        if c in front.columns:
            front[c] = pd.to_numeric(front[c], errors="coerce")

    settle = front.get("SETTLEPRICE")
    high = front.get("HIGH")
    low = front.get("LOW")
    open_ = front.get("OPEN")

    # Дневной диапазон, нормированный на расчётную цену
    if high is not None and low is not None and settle is not None:
        front["fut_range"] = (high - low) / settle.replace(0, np.nan)
    else:
        front["fut_range"] = np.nan

    # Внутридневное движение от open до close, со знаком
    if open_ is not None and settle is not None:
        front["fut_ret_oc"] = np.log(settle.replace(0, np.nan) / open_.replace(0, np.nan))
    else:
        front["fut_ret_oc"] = np.nan

    # Разница со вчерашним расчётом - только если контракт тот же (иначе рол)
    front["_secid_prev"] = front["SECID"].shift(1)
    front["_settle_prev"] = front["SETTLEPRICE"].shift(1) if "SETTLEPRICE" in front.columns else np.nan
    front["_oi_prev"] = front["OPENPOSITION"].shift(1) if "OPENPOSITION" in front.columns else np.nan
    same_contract = front["SECID"] == front["_secid_prev"]

    front["fut_ret1"] = np.where(same_contract, np.log(front["SETTLEPRICE"] / front["_settle_prev"]), np.nan)
    front["fut_oi_chg"] = np.where(
        same_contract & (front["_oi_prev"] > 0),
        (front["OPENPOSITION"] - front["_oi_prev"]) / front["_oi_prev"],
        np.nan,
    )

    # Z-скоры активности на 21-дневном окне (на log от счётчиков, чтобы
    # хвосты не доминировали в среднем).
    for src, name in (("VOLUME", "fut_volume_z"), ("NUMTRADES", "fut_numtrades_z")):
        if src in front.columns:
            x = np.log1p(front[src].clip(lower=0))
            mu = x.rolling(21, min_periods=10).mean()
            sd = x.rolling(21, min_periods=10).std(ddof=0)
            front[name] = (x - mu) / sd.replace(0, np.nan)
        else:
            front[name] = np.nan

    out_cols = [
        "trade_date",
        "fut_ret1", "fut_ret_oc", "fut_range",
        "fut_oi_chg", "fut_volume_z", "fut_numtrades_z",
    ]
    return front[out_cols]


# ---------------------------------------------------------------------------
# Платный поток данных: ALGOPACK fo/tradestats
# ---------------------------------------------------------------------------
#
# Платный токен отдаёт 5-минутные «super-candles» с разбивкой на покупки
# и продажи, эффективным спрэдом и динамикой OI. Агрегируем в одну строку
# на (фронт_SECID, trade_date), потом джойним по trade_date - все опционы
# этого дня получают один и тот же набор фичей по потоку.

_TRADESTATS_FRESH_WINDOW = 21


def attach_tradestats_daily(
    futures: pd.DataFrame,
    *,
    client: AlgopackClient | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Дневные tradestats по фронту фьючерса, индекс - trade_date.

    Возвращает `trade_date` + сырые колонки `ts_*` + их 21-дневные z-скоры.
    Если токен не покрывает tradestats - отдаём пустой фрейм; CatBoost
    воспримет колонки как NaN и не будет ими пользоваться.
    """
    if futures.empty:
        return pd.DataFrame(columns=["trade_date", *TRADESTATS_FEATURE_COLS])

    front = front_futures(futures)[["trade_date", "SECID"]].copy()
    front = front.rename(columns={"SECID": "secid"}).dropna(subset=["secid"])
    if front.empty:
        return pd.DataFrame(columns=["trade_date", *TRADESTATS_FEATURE_COLS])

    daily = load_tradestats_daily(front, client=client, use_cache=use_cache)
    if daily.empty:
        return pd.DataFrame(columns=["trade_date", *TRADESTATS_FEATURE_COLS])

    daily["trade_date"] = pd.to_datetime(daily["trade_date"])
    daily = daily.sort_values("trade_date").reset_index(drop=True)

    # Z-скоры считаем сквозь смену контракта - это то, что увидит модель в проде.
    # Ликвидностные метрики предварительно log1p'аем, чтобы среднее не
    # перетягивали недавние всплески; pr_std и disb оставляем «как есть».
    log_cols = ("ts_total_val", "ts_total_trades", "ts_pr_std_mean", "ts_pr_std_max",
                "ts_oi_range_pct", "ts_n_bars")
    linear_cols = ("ts_disb_w_mean", "ts_disb_abs_mean",
                   "ts_buy_share_vol", "ts_buy_share_val", "ts_buy_share_trades",
                   "ts_vwap_spread_bps", "ts_oi_change_pct")

    for c in log_cols:
        if c in daily.columns:
            x = np.log1p(daily[c].clip(lower=0))
            mu = x.rolling(_TRADESTATS_FRESH_WINDOW, min_periods=8).mean()
            sd = x.rolling(_TRADESTATS_FRESH_WINDOW, min_periods=8).std(ddof=0)
            daily[f"{c}_z"] = ((x - mu) / sd.replace(0, np.nan)).astype("float32")
    for c in linear_cols:
        if c in daily.columns:
            x = daily[c]
            mu = x.rolling(_TRADESTATS_FRESH_WINDOW, min_periods=8).mean()
            sd = x.rolling(_TRADESTATS_FRESH_WINDOW, min_periods=8).std(ddof=0)
            daily[f"{c}_z"] = ((x - mu) / sd.replace(0, np.nan)).astype("float32")

    out_cols = ["trade_date", *TRADESTATS_FEATURE_COLS,
                *[f"{c}_z" for c in (*log_cols, *linear_cols) if c in daily.columns]]
    return daily[out_cols].copy()


# ---------------------------------------------------------------------------
# Лаговая IV через вчерашнюю поверхность
# ---------------------------------------------------------------------------

def add_surface_lag(
    df: pd.DataFrame,
    lag_days: int = 1,
    method: str | None = None,
) -> pd.DataFrame:
    """Для каждой строки вычисляем log_iv в точке (m, τ) по поверхности,
    подогнанной `lag_days` назад.

    Для матчинга используем календарные дни (просто и устойчиво); день недели
    модель и так увидит через календарные фичи.
    """
    method = method or CFG.feat.surface_lag_method
    out = df.copy().sort_values("trade_date").reset_index(drop=True)
    out["log_iv_lag"] = np.nan

    by_date = {d: g for d, g in out.groupby("trade_date", sort=True)}
    surfaces = {d: fit_daily_surface(g, method=method) for d, g in by_date.items()}

    dates = sorted(by_date.keys())
    date_idx = {d: i for i, d in enumerate(dates)}
    for d, g in by_date.items():
        i = date_idx[d]
        if i - lag_days < 0:
            continue
        prev_d = dates[i - lag_days]
        surf = surfaces.get(prev_d)
        if surf is None:
            continue
        log_iv_lag = surf.evaluate(g["m"].to_numpy(), g["tau"].to_numpy(), fill_nearest=False)
        out.loc[g.index, "log_iv_lag"] = log_iv_lag
    return out


# ---------------------------------------------------------------------------
# Календарные фичи и срочная структура
# ---------------------------------------------------------------------------

def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = pd.to_datetime(out["trade_date"])
    out["dow"] = d.dt.dayofweek.astype("int8")
    out["is_monday"] = (d.dt.dayofweek == 0).astype("int8")
    out["is_friday"] = (d.dt.dayofweek == 4).astype("int8")
    out["days_to_expiry"] = (out["tau"] * 365.0).round().astype("int32")
    out["is_expiry_week"] = (out["days_to_expiry"] <= 7).astype("int8")

    # Фьючерсы RTS истекают каждый третий четверг месяца. Полезно знать,
    # как далеко мы от него - это объясняет систематические сдвиги IV.
    cycle_days = _days_relative_to_third_thursday(d)
    out["days_since_3rd_thu"] = cycle_days["since"].astype("int16")
    out["days_to_next_3rd_thu"] = cycle_days["to_next"].astype("int16")
    cycle_len = (cycle_days["since"] + cycle_days["to_next"]).clip(lower=1)
    out["cycle_phase"] = (cycle_days["since"] / cycle_len).astype("float32")
    # sin/cos кодирование, чтобы дерево видело: «день 30 ≈ день 0»
    angle = (2.0 * np.pi * out["cycle_phase"]).astype("float32")
    out["cycle_sin"] = np.sin(angle).astype("float32")
    out["cycle_cos"] = np.cos(angle).astype("float32")
    return out


def _third_thursday(year: int, month: int) -> pd.Timestamp:
    """Дата третьего четверга месяца (= день экспирации RTS)."""
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (3 - first.weekday()) % 7
    return first + pd.Timedelta(days=offset + 14)


def _days_relative_to_third_thursday(d: pd.Series) -> pd.DataFrame:
    """Для каждой даты - сколько дней прошло с прошлой экспирации и сколько до следующей.

    Оба числа неотрицательные. В сам день экспирации `since=0`, на следующий - 1.
    Пара (since, to_next) задаёт фазу цикла без привязки к дню недели.
    """
    d = pd.to_datetime(d)
    months = pd.PeriodIndex(d, freq="M")
    # Кэшируем дату 3-го четверга для каждого встретившегося месяца + соседей
    unique_periods = months.unique()
    expiry_map: dict[pd.Period, pd.Timestamp] = {}
    for p in unique_periods:
        expiry_map[p] = _third_thursday(p.year, p.month)
        prev_p = p - 1
        next_p = p + 1
        expiry_map.setdefault(prev_p, _third_thursday(prev_p.year, prev_p.month))
        expiry_map.setdefault(next_p, _third_thursday(next_p.year, next_p.month))

    today = d.dt.normalize().to_numpy()
    months_arr = months.to_numpy()
    since = np.zeros(len(d), dtype="int64")
    to_next = np.zeros(len(d), dtype="int64")
    for i, (t, m) in enumerate(zip(today, months_arr)):
        ts = pd.Timestamp(t)
        this = expiry_map[m]
        prev = expiry_map[m - 1]
        nxt = expiry_map[m + 1]
        if ts >= this:
            since[i] = (ts - this).days
            to_next[i] = (nxt - ts).days
        else:
            since[i] = (ts - prev).days
            to_next[i] = (this - ts).days
    return pd.DataFrame({"since": since, "to_next": to_next}, index=d.index)


def add_term_structure(df: pd.DataFrame) -> pd.DataFrame:
    """ATM-уровень IV и наклон срочной структуры - как фичи на каждый день."""
    out = df.copy()
    near_atm = out[out["m"].abs() < 0.05]
    atm = (
        near_atm.groupby(["trade_date", "opt_expiry"], as_index=False)["log_iv"]
        .mean()
        .rename(columns={"log_iv": "atm_log_iv"})
    )
    out = out.merge(atm, on=["trade_date", "opt_expiry"], how="left")

    # Грубый наклон: разница между ATM IV длинной и короткой экспирации.
    per_day = (
        atm.sort_values(["trade_date", "opt_expiry"])
        .groupby("trade_date")
        .agg(atm_iv_near=("atm_log_iv", "first"), atm_iv_far=("atm_log_iv", "last"))
        .reset_index()
    )
    per_day["term_slope"] = per_day["atm_iv_far"] - per_day["atm_iv_near"]
    out = out.merge(per_day[["trade_date", "term_slope"]], on="trade_date", how="left")
    return out


def add_skew_kurt_proxies(df: pd.DataFrame) -> pd.DataFrame:
    """Прокси для скоса и эксцесса улыбки.

    skew_proxy = log_iv(m≈+0.10) − log_iv(m≈−0.10) по (date, expiry)
    kurt_proxy = 0.5 [log_iv(m≈+0.10) + log_iv(m≈−0.10)] − log_iv_atm
    """
    out = df.copy()

    def _avg_around(g, m_target, half_width=0.03):
        sel = g[(g["m"] >= m_target - half_width) & (g["m"] <= m_target + half_width)]
        return sel["log_iv"].mean()

    rows = []
    for (d, exp), g in out.groupby(["trade_date", "opt_expiry"], sort=False):
        atm = _avg_around(g, 0.0, half_width=0.03)
        right = _avg_around(g, 0.10)
        left = _avg_around(g, -0.10)
        rows.append({
            "trade_date": d, "opt_expiry": exp,
            "skew_proxy": right - left,
            "kurt_proxy": 0.5 * (right + left) - atm,
        })
    proxies = pd.DataFrame(rows)
    out = out.merge(proxies, on=["trade_date", "opt_expiry"], how="left")
    return out


# ---------------------------------------------------------------------------
# Макро-фичи: USD/RUB, MOEX, ОФЗ, Brent
# ---------------------------------------------------------------------------
#
# Берём дневные временные ряды по другим активам и джойним по `trade_date`.
# Логика антиутечки: фичи на конец дня t можно использовать для прогноза
# t → t+1. CLOSE дня t наблюдаемый к концу дня t, никакого сдвига не нужно -
# мы джойним по той же дате, а целевая переменная использует log_iv на день
# вперёд, так что подсматривания нет.
#
# Колонки префиксованы названием актива (`usd_*`, `moex_*`, `ofz10_*`,
# `brent_*`), чтобы не пересекались с другими фичами.

MACRO_FEATURE_COLS: tuple[str, ...] = (
    # USD/RUB
    "usd_logret_1", "usd_logret_5", "usd_logret_21",
    "usd_rv_5", "usd_rv_21",
    # MOEX index
    "moex_logret_1", "moex_logret_5", "moex_logret_21",
    "moex_rv_5", "moex_rv_21",
    # ОФЗ 10y
    "ofz10_yield", "ofz10_dyield_1", "ofz10_dyield_5",
    # Brent (фронт)
    "brent_logret_1", "brent_logret_5", "brent_logret_21",
    "brent_rv_5",
)


def _series_returns(series: pd.Series) -> pd.DataFrame:
    """Лог-возвраты и скользящая RV по ценовому ряду.

    Возвращает колонки `logret_{1,5,21}` и `rv_{5,21}`. Серия сортируется
    по trade_date.
    """
    s = pd.to_numeric(series, errors="coerce")
    out = pd.DataFrame(index=series.index)
    log_p = np.log(s.replace(0, np.nan))
    out["logret_1"] = log_p.diff(1)
    out["logret_5"] = log_p.diff(5)
    out["logret_21"] = log_p.diff(21)
    # Годовая RV: скользящее std логвозвратов × √252
    r1 = out["logret_1"]
    out["rv_5"] = r1.rolling(5, min_periods=3).std() * np.sqrt(252.0)
    out["rv_21"] = r1.rolling(21, min_periods=10).std() * np.sqrt(252.0)
    return out


def _normalise_dates(s: pd.Series) -> pd.Series:
    """Привести колонку дат к `datetime64[ns]`.

    Parquet иногда возвращает microsecond-precision, что молча ломает
    джойны с `datetime64[ns]`. Фиксируем единый формат.
    """
    return pd.to_datetime(s).astype("datetime64[ns]")


def build_macro_frame(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Собрать макро-фрейм по диапазону [start, end] с ключом trade_date.

    Каждая загрузка обёрнута в try-блок: если один эндпоинт лёг, остальные
    данные не теряем - недостающие колонки станут NaN.
    """
    s_d, e_d = start.date(), end.date()
    out = pd.DataFrame({"trade_date": pd.date_range(start, end, freq="D")})
    out["trade_date"] = _normalise_dates(out["trade_date"])

    def _join_series(name_prefix: str, df: pd.DataFrame, value_col: str,
                     full: bool = True) -> None:
        nonlocal out
        if df.empty or value_col not in df.columns:
            return
        df = df.copy()
        df["trade_date"] = _normalise_dates(df["trade_date"])
        s = df.set_index("trade_date")[value_col]
        feats = _series_returns(s)
        rename = {
            "logret_1": f"{name_prefix}_logret_1",
            "logret_5": f"{name_prefix}_logret_5",
            "logret_21": f"{name_prefix}_logret_21",
            "rv_5": f"{name_prefix}_rv_5",
            "rv_21": f"{name_prefix}_rv_21",
        }
        feats = feats.rename(columns=rename).reset_index()
        if not full:
            feats = feats[["trade_date", f"{name_prefix}_logret_1",
                           f"{name_prefix}_logret_5", f"{name_prefix}_logret_21",
                           f"{name_prefix}_rv_5"]]
        out = out.merge(feats, on="trade_date", how="left")

    # USD/RUB - берём из фронта Si: официальная CETS-серия после июня 2024
    # ненадёжна (CLOSE=0 на большинстве дней), а Si торгуется каждый день.
    try:
        usd = load_usd_front(s_d, e_d)
        _join_series("usd", usd, "close", full=True)
    except Exception as exc:
        log.warning("macro: USD (Si front) load failed: %s", exc)

    # MOEX - индекс, аппроксимация общего risk-on/risk-off настроения
    try:
        moex = load_secondary_asset("stock", "index", "IMOEX", s_d, e_d)
        _join_series("moex", moex, "CLOSE", full=True)
    except Exception as exc:
        log.warning("macro: MOEX index load failed: %s", exc)

    # ОФЗ 10y - прокси для ставки. Берём доходность к погашению на закрытие
    try:
        ofz = load_secondary_asset("stock", "bonds", "SU26240RMFS0", s_d, e_d)
        if not ofz.empty and "YIELDCLOSE" in ofz.columns:
            ofz = ofz.copy()
            ofz["trade_date"] = _normalise_dates(ofz["trade_date"])
            yld = pd.to_numeric(ofz["YIELDCLOSE"], errors="coerce")
            ofz_feats = pd.DataFrame({
                "trade_date": ofz["trade_date"].values,
                "ofz10_yield": yld.values,
                "ofz10_dyield_1": yld.diff(1).values,
                "ofz10_dyield_5": yld.diff(5).values,
            })
            out = out.merge(ofz_feats, on="trade_date", how="left")
    except Exception as exc:
        log.warning("macro: OFZ 10y load failed: %s", exc)

    # Brent - фронт через FORTS BR?
    try:
        brent = load_brent_front(s_d, e_d)
        _join_series("brent", brent, "close", full=False)
    except Exception as exc:
        log.warning("macro: Brent load failed: %s", exc)

    # Гарантируем все объявленные колонки (NaN если загрузка не удалась)
    for c in MACRO_FEATURE_COLS:
        if c not in out.columns:
            out[c] = np.nan

    return out[["trade_date", *MACRO_FEATURE_COLS]]


def add_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    """Подмешать макро-фичи к опционному фрейму по trade_date.

    Идемпотентно: сначала удаляем старые макро-колонки, чтобы повторные
    вызовы не плодили суффиксы. На границах окна первые ~21 день будут NaN
    (нечем считать длинные лаги); CatBoost умеет с этим работать.
    """
    if df.empty:
        return df
    if "trade_date" not in df.columns:
        raise RuntimeError("add_macro_features: df missing trade_date column")

    # Чистим прошлые макро-колонки на всякий случай
    out = df.drop(columns=[c for c in MACRO_FEATURE_COLS if c in df.columns], errors="ignore").copy()
    start = pd.to_datetime(df["trade_date"]).min()
    end = pd.to_datetime(df["trade_date"]).max()
    macro = build_macro_frame(start, end)
    out["trade_date"] = pd.to_datetime(out["trade_date"])
    return out.merge(macro, on="trade_date", how="left")


# ---------------------------------------------------------------------------
# Главная сборка фрейма
# ---------------------------------------------------------------------------

def build_dataset(
    options: pd.DataFrame,
    futures: pd.DataFrame,
) -> pd.DataFrame:
    """Полный путь: от сырых ISS-фреймов до фрейма для модели.

    Добавляет целевую колонку `target_dlog_iv`. Сплит на train/val выполняет
    уже `model.py`.
    """
    # В дневной истории нет спецификации контракта (страйк, тип, экспирация,
    # базовый актив). Подтягиваем через /iss/securities/<SECID>.json.
    options = enrich_with_meta(options)
    log.info("enriched options with meta: rows=%d", len(options))
    needed = ("STRIKE", "OPTIONTYPE", "LSTTRADE", "UNDERLYINGASSET")
    missing = [c for c in needed if c not in options.columns]
    if missing:
        raise RuntimeError(f"option meta missing columns: {missing}")
    options = options.dropna(subset=list(needed))

    joined = attach_underlying_price(options, futures)
    if joined.empty:
        log.warning("no rows after attach_underlying_price")
        return joined

    iv_tbl = compute_iv_table(joined)
    iv_tbl = apply_quality_filters(iv_tbl)

    # Лаг поверхности: вчерашняя поверхность в сегодняшних (m, τ) -
    # сугубо историческая фича, никакой утечки.
    iv_tbl = add_surface_lag(iv_tbl, lag_days=1)

    # Лаги Δlog(IV) в тех же точках (m, τ) - «как сильно недавно колбасило»
    iv_tbl = _add_dlog_iv_lags(iv_tbl, lags=CFG.feat.iv_lags)

    iv_tbl = add_calendar(iv_tbl)
    iv_tbl = add_term_structure(iv_tbl)
    iv_tbl = add_skew_kurt_proxies(iv_tbl)

    # Кроссы с m: «где мы на улыбке относительно текущего ATM-уровня / наклона»
    iv_tbl["m_x_atm"] = iv_tbl["m"] * iv_tbl["atm_log_iv"]
    iv_tbl["m_x_term"] = iv_tbl["m"] * iv_tbl["term_slope"]
    iv_tbl["m_squared"] = iv_tbl["m"] ** 2

    # Кубическое расширение улыбки - вычисляем всегда, но в DEFAULT_FEATURES
    # пока не включено (включается экспериментальным флагом).
    iv_tbl["m_cubed"] = iv_tbl["m"] ** 3
    iv_tbl["m_squared_x_atm"] = iv_tbl["m_squared"] * iv_tbl["atm_log_iv"]
    iv_tbl["m_squared_x_term"] = iv_tbl["m_squared"] * iv_tbl["term_slope"]

    # Целевая переменная: log(IV) на следующий день минус сегодняшний log(IV)
    # для того же SECID (страйк/тип/экспирация фиксированы). Так в таргете
    # нет «протечек» из сегодняшних агрегатов по поверхности.
    iv_tbl = _add_forward_target(iv_tbl)

    # RV по фронту фьючерса на разных окнах
    front = front_futures(futures)
    rv_frames = []
    for w in CFG.feat.rv_windows:
        rv_frames.append(realized_volatility(front, w, CFG.feat.rv_estimator).rename(f"rv_{w}"))
    rv = pd.concat(rv_frames, axis=1).reset_index().rename(columns={"index": "trade_date"})
    rv["trade_date"] = pd.to_datetime(rv["trade_date"])
    iv_tbl = iv_tbl.merge(rv, on="trade_date", how="left")

    # Соотношения коротких и длинных RV - индикатор режима волатильности
    if {"rv_5", "rv_63"}.issubset(iv_tbl.columns):
        denom = iv_tbl["rv_63"].replace(0, np.nan)
        iv_tbl["rv_ratio_5_63"] = (iv_tbl["rv_5"] / denom).astype("float32")
        iv_tbl["rv_diff_5_63"] = (iv_tbl["rv_5"] - iv_tbl["rv_63"]).astype("float32")
    if {"rv_5", "rv_21"}.issubset(iv_tbl.columns):
        denom = iv_tbl["rv_21"].replace(0, np.nan)
        iv_tbl["rv_ratio_5_21"] = (iv_tbl["rv_5"] / denom).astype("float32")

    # Поток по фронту фьючерса (из публичного ISS)
    flow = front_futures_flow(futures)
    flow["trade_date"] = pd.to_datetime(flow["trade_date"])
    iv_tbl = iv_tbl.merge(flow, on="trade_date", how="left")

    # Платные tradestats. Колонки считаем всегда; если токен не позволяет -
    # они приходят как NaN, и модель просто их игнорирует.
    try:
        ts_daily = attach_tradestats_daily(futures)
    except Exception as exc:
        log.warning("attach_tradestats_daily failed: %s - skipping ts_* features", exc)
        ts_daily = pd.DataFrame(columns=["trade_date", *TRADESTATS_FEATURE_COLS])
    if not ts_daily.empty:
        iv_tbl = iv_tbl.merge(ts_daily, on="trade_date", how="left")
    else:
        for c in TRADESTATS_FEATURE_COLS:
            iv_tbl[c] = np.nan

    # SVI-параметры улыбки на (дата, экспирация). Опциональны, включаются
    # выбором набора фичей.
    try:
        iv_tbl = add_svi_features(iv_tbl)
    except Exception as exc:
        log.warning("add_svi_features failed: %s - skipping svi_* features", exc)
        for c in SVI_FEATURE_COLS:
            iv_tbl[c] = np.nan

    # Макро-фичи: USD/RUB, MOEX, ОФЗ, Brent. Считаются всегда; в дефолтном
    # наборе фичей выключены, включаются явно.
    try:
        iv_tbl = add_macro_features(iv_tbl)
    except Exception as exc:
        log.warning("add_macro_features failed: %s - skipping macro features", exc)
        for c in MACRO_FEATURE_COLS:
            iv_tbl[c] = np.nan

    return iv_tbl.reset_index(drop=True)


def _add_forward_target(df: pd.DataFrame, max_gap_days: int = 4) -> pd.DataFrame:
    """Цель = log_iv на следующий торговый день того же SECID − сегодняшний log_iv.

    Так как ключ - SECID, изменение IV меряется при фиксированных
    (страйк, тип, экспирация) - никакой интерполяции по поверхности в таргете.
    Если следующего наблюдения по этому SECID нет (длинные праздники,
    контракт перестал торговаться) - таргет NaN и строка отбрасывается.
    """
    out = df.sort_values(["SECID", "trade_date"]).copy()
    grp = out.groupby("SECID", sort=False)
    next_log_iv = grp["log_iv"].shift(-1)
    next_date = grp["trade_date"].shift(-1)
    gap = (next_date - out["trade_date"]).dt.days
    target = (next_log_iv - out["log_iv"]).where(gap.between(1, max_gap_days))
    out["target_dlog_iv"] = target
    return out


def _add_dlog_iv_lags(df: pd.DataFrame, lags: Iterable[int]) -> pd.DataFrame:
    """Лаги изменения log-IV в тех же координатах (m, τ) через интерполяцию поверхности.

    Для каждого лага k берём пару поверхностей на k и k+1 дней назад и
    считаем разницу в текущей точке (m, τ).
    """
    out = df.copy()
    by_date = {d: g for d, g in out.groupby("trade_date", sort=True)}
    surfaces = {d: fit_daily_surface(g) for d, g in by_date.items()}
    dates = sorted(by_date.keys())
    idx = {d: i for i, d in enumerate(dates)}

    for k in lags:
        col = f"dlog_iv_lag{k}"
        out[col] = np.nan
        for d, g in by_date.items():
            i = idx[d]
            if i - k - 1 < 0:
                continue
            d_prev = dates[i - k]
            d_prev2 = dates[i - k - 1]
            s_prev = surfaces.get(d_prev)
            s_prev2 = surfaces.get(d_prev2)
            if s_prev is None or s_prev2 is None:
                continue
            log_iv_at_prev = s_prev.evaluate(g["m"].to_numpy(), g["tau"].to_numpy())
            log_iv_at_prev2 = s_prev2.evaluate(g["m"].to_numpy(), g["tau"].to_numpy())
            out.loc[g.index, col] = log_iv_at_prev - log_iv_at_prev2
    return out
