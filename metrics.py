"""Метрики торговой стратегии: Sharpe / Sortino / edge / drawdown / hit-rate.

Все «годовые» цифры считаются с допущением 252 торговых дней. Дневные
доходности вычисляет `backtest.BacktestEngine` из `net_pnl / equity_{t-1}`.
Разбивка по режимам помечает день как «шок», если реализованный
|target_dlog_iv| хотя бы по одному контракту в этот день превысил порог.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


TRADING_DAYS = 252.0
SHOCK_TARGET_THRESHOLD = 0.10
BUCKET_THRESHOLD_DAYS = 30


def _safe_div(num: float, den: float) -> float:
    if not np.isfinite(den) or abs(den) < 1e-12:
        return float("nan")
    return float(num) / float(den)


def _annualise_ret(daily_ret: np.ndarray) -> float:
    if daily_ret.size == 0:
        return float("nan")
    return float(np.nanmean(daily_ret) * TRADING_DAYS)


def _annualise_vol(daily_ret: np.ndarray) -> float:
    if daily_ret.size < 2:
        return float("nan")
    return float(np.nanstd(daily_ret, ddof=1) * np.sqrt(TRADING_DAYS))


def _sharpe(daily_ret: np.ndarray) -> float:
    return _safe_div(_annualise_ret(daily_ret), _annualise_vol(daily_ret))


def _sortino(daily_ret: np.ndarray) -> float:
    if daily_ret.size < 2:
        return float("nan")
    downside = daily_ret[daily_ret < 0]
    if downside.size < 2:
        return float("nan")
    dvol = float(np.nanstd(downside, ddof=1) * np.sqrt(TRADING_DAYS))
    return _safe_div(_annualise_ret(daily_ret), dvol)


def _max_drawdown(equity: np.ndarray) -> float:
    if equity.size == 0:
        return float("nan")
    peak = np.maximum.accumulate(equity)
    dd = (equity - peak) / peak
    return float(np.min(dd))


def _calmar(ann_ret: float, max_dd: float) -> float:
    if not np.isfinite(max_dd) or max_dd >= 0:
        return float("nan")
    return _safe_div(ann_ret, abs(max_dd))


def _profit_factor(net_pnl: np.ndarray) -> float:
    wins = net_pnl[net_pnl > 0].sum()
    losses = -net_pnl[net_pnl < 0].sum()
    return _safe_div(wins, losses)


def _hit_rate(net_pnl: np.ndarray) -> float:
    if net_pnl.size == 0:
        return float("nan")
    return float(np.mean(net_pnl > 0))


def _avg_win_loss(net_pnl: np.ndarray) -> tuple[float, float]:
    wins = net_pnl[net_pnl > 0]
    losses = net_pnl[net_pnl < 0]
    avg_win = float(wins.mean()) if wins.size else float("nan")
    avg_loss = float(losses.mean()) if losses.size else float("nan")
    return avg_win, avg_loss


def _regime_split(trades: pd.DataFrame, threshold: float = SHOCK_TARGET_THRESHOLD) -> pd.Series:
    """Метка режима (шок/тихо) по строке - на основе максимума |realized_dlog_iv| дня."""
    daily_max = (
        trades.assign(abs_real=trades["realized_dlog_iv"].abs())
        .groupby("trade_date")["abs_real"].max()
    )
    shock_days = set(daily_max[daily_max >= threshold].index)
    return trades["trade_date"].map(lambda d: "shock" if d in shock_days else "quiet")


def _bucket_split(trades: pd.DataFrame, threshold_days: int = BUCKET_THRESHOLD_DAYS) -> pd.Series:
    return np.where(trades["tau"].to_numpy() * 365.0 < threshold_days, "gamma", "vega")


def _per_year(daily: pd.DataFrame) -> dict:
    if daily.empty:
        return {}
    daily = daily.copy()
    daily["year"] = pd.to_datetime(daily["trade_date"]).dt.year
    out = {}
    for y, g in daily.groupby("year"):
        ret = g["daily_ret"].to_numpy()
        out[int(y)] = {
            "n_days": int(g.shape[0]),
            "net_pnl": float(g["net"].sum()),
            "ann_ret": _annualise_ret(ret),
            "sharpe": _sharpe(ret),
            "max_dd": _max_drawdown(g["equity"].to_numpy()),
        }
    return out


def _segment(net_pnl: np.ndarray, daily_ret: Optional[np.ndarray] = None) -> dict:
    avg_w, avg_l = _avg_win_loss(net_pnl)
    return {
        "n_trades": int(net_pnl.size),
        "net_pnl": float(net_pnl.sum()) if net_pnl.size else 0.0,
        "edge_per_trade": float(net_pnl.mean()) if net_pnl.size else float("nan"),
        "hit_rate": _hit_rate(net_pnl),
        "profit_factor": _profit_factor(net_pnl),
        "avg_win": avg_w,
        "avg_loss": avg_l,
        "win_loss_ratio": _safe_div(avg_w, abs(avg_l)) if avg_l < 0 else float("nan"),
        "sharpe_daily_ret": _sharpe(daily_ret) if daily_ret is not None and daily_ret.size else float("nan"),
    }


def compute_metrics(daily: pd.DataFrame, trades: pd.DataFrame, cfg) -> dict:
    if trades.empty:
        return {"n_trades": 0, "n_days": 0, "edge_per_trade": 0.0}

    daily_ret = daily["daily_ret"].to_numpy()
    equity = daily["equity"].to_numpy()
    net_pnl = trades["pnl_net"].to_numpy()

    ann_ret = _annualise_ret(daily_ret)
    ann_vol = _annualise_vol(daily_ret)
    sharpe = _sharpe(daily_ret)
    sortino = _sortino(daily_ret)
    max_dd = _max_drawdown(equity)

    avg_w, avg_l = _avg_win_loss(net_pnl)

    out = {
        "n_trades": int(trades.shape[0]),
        "n_days": int(daily.shape[0]),
        "start_date": str(pd.to_datetime(daily["trade_date"].min()).date()),
        "end_date": str(pd.to_datetime(daily["trade_date"].max()).date()),
        "initial_capital": float(getattr(cfg, "initial_capital", 0.0)),
        "final_equity": float(equity[-1]) if equity.size else float("nan"),
        "total_pnl": float(daily["net"].sum()),
        "total_gross": float(daily["gross"].sum()),
        "total_costs": float(daily["costs"].sum()),
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "calmar": _calmar(ann_ret, max_dd),
        "profit_factor": _profit_factor(net_pnl),
        "hit_rate": _hit_rate(net_pnl),
        "edge_per_trade": float(net_pnl.mean()),
        "avg_win": avg_w,
        "avg_loss": avg_l,
        "win_loss_ratio": _safe_div(avg_w, abs(avg_l)) if avg_l < 0 else float("nan"),
        "trades_per_day": float(trades.shape[0] / max(daily.shape[0], 1)),
    }

    # Разбивка по режимам (шок / тихо)
    regime = _regime_split(trades)
    by_regime = {}
    for label in ("shock", "quiet"):
        mask = (regime == label).to_numpy()
        seg_trades = trades[mask]
        seg_dates = seg_trades["trade_date"].unique()
        seg_daily = daily[daily["trade_date"].isin(seg_dates)]
        by_regime[label] = _segment(
            seg_trades["pnl_net"].to_numpy(),
            seg_daily["daily_ret"].to_numpy(),
        )
        by_regime[label]["n_days"] = int(seg_dates.size)
    out["by_regime"] = by_regime

    # Разбивка по τ-бакету (гамма <30d / вега ≥30d)
    bucket = _bucket_split(trades)
    by_bucket = {}
    for label in ("gamma", "vega"):
        mask = (bucket == label)
        by_bucket[label] = _segment(trades.loc[mask, "pnl_net"].to_numpy())
    out["by_bucket"] = by_bucket

    out["by_year"] = _per_year(daily)

    return out
