"""Движок бектеста для стратегий, использующих прогноз IV.

Вход:
    `oos_predictions.parquet` из `pipeline.run_with_report`. У каждой строки
    есть `target_dlog_iv` (что реально произошло на день t→t+1) и
    `pred_dlog_iv` (прогноз модели, посчитанный OOS). Утечки нет: предсказания
    делались моделью, обученной только на датах строго до val-куска.

P&L считается с **вега-взвешиванием**: у каждой сделки фиксированный
вега-нотионал (`weight` = вега-экспозиция в P&L на 1 единицу σ). Число
контрактов выводится как `n_contracts = weight / vega_per_contract`. Это
стандартное правило вол-трейдинга: оно убирает асимметрию между деep-OTM
(низкая вега, низкая премия) и ATM (высокая вега, высокая премия).

    sigma_t       = exp(log_iv_t)
    realized      = target_dlog_iv  (= log_iv_{t+1} − log_iv_t)
    n_contracts   = weight / vega(F, K, τ, σ_t)
    Δσ            = σ_t · realized        (правило цепочки для log-σ)
    gross_pnl     = side · n_contracts · vega · Δσ
                  = side · weight · σ_t · realized
    premium       = price(F, K, τ, σ_t)
    cost          = 2 · half_spread · premium · n_contracts   (открыли + закрыли)
    net_pnl       = gross_pnl − cost

По построению `gross_pnl` не зависит от веги конкретного контракта (в этом и
смысл вега-взвешивания). `cost` масштабируется как премия/вега - это
реальная экономика: контракты с маленькой вегой дорого торговать на
единицу вега-экспозиции.

Что отдаётся:
    BacktestResult(daily_pnl, trades, metrics, config)
        daily_pnl: (date, n_trades, gross, costs, net, equity, daily_ret)
        trades:    одна строка на сделку с её P&L
        metrics:   словарь из metrics.compute_metrics()
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from black76 import price as bs_price, vega as bs_vega
from strategy import StrategyConfig, attach_vega, make_strategy

LOG = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    start: Optional[str] = None
    end: Optional[str] = None
    strategy: str = "top_k_rotation"
    k: int = 10
    min_abs_pred: float = 0.02
    vega_weight: float = 1000.0
    half_spread: float = 0.01      # round-trip получится 2× от этого значения
    holding_days: int = 1
    initial_capital: float = 1_000_000.0
    seed: int = 42

    def strategy_config(self) -> StrategyConfig:
        return StrategyConfig(
            name=self.strategy,
            k=self.k,
            min_abs_pred=self.min_abs_pred,
            vega_weight=self.vega_weight,
            holding_days=self.holding_days,
        )


@dataclass
class BacktestResult:
    daily_pnl: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict
    config: BacktestConfig
    extras: dict = field(default_factory=dict)

    def write(self, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.daily_pnl.to_parquet(out_dir / "daily_pnl.parquet", index=False)
        self.trades.to_parquet(out_dir / "trades.parquet", index=False)
        with (out_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(asdict(self.config), f, indent=2, default=str)
        with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2, default=_jsonable)
        if self.extras:
            with (out_dir / "extras.json").open("w", encoding="utf-8") as f:
                json.dump(self.extras, f, indent=2, default=_jsonable)


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------------------
# Сам движок
# ---------------------------------------------------------------------------


def _slice_window(preds: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    df = preds.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    if start is not None:
        df = df[df["trade_date"] >= pd.to_datetime(start)]
    if end is not None:
        df = df[df["trade_date"] <= pd.to_datetime(end)]
    return df


def _row_premiums(df: pd.DataFrame) -> np.ndarray:
    """Премия колла по Black-76 при σ_t - нужна для оценки стоимости спрэда.

    Используем колл (а не пут), потому что колл выпукл по σ и его премия -
    верхняя оценка стоимости спрэда. Это консервативно для бектеста.
    """
    F = df["F"].to_numpy()
    K = df["K"].to_numpy()
    tau = df["tau"].to_numpy()
    sigma = df["sigma_t"].to_numpy()
    out = np.empty(len(df))
    for i in range(len(df)):
        out[i] = bs_price(float(F[i]), float(K[i]), float(tau[i]), float(sigma[i]), kind="C")
    return out


class BacktestEngine:
    def __init__(self, cfg: BacktestConfig) -> None:
        self.cfg = cfg
        self.strategy = make_strategy(cfg.strategy_config())

    def run(self, predictions: pd.DataFrame) -> BacktestResult:
        cfg = self.cfg
        preds = _slice_window(predictions, cfg.start, cfg.end)
        if preds.empty:
            raise ValueError("no predictions in window")
        if "target_dlog_iv" not in preds.columns:
            raise ValueError("predictions must include target_dlog_iv (realized) for backtest")

        preds = attach_vega(preds)
        trades = self.strategy.generate_trades(preds)
        if trades.empty:
            return _empty_result(cfg)

        # Подцепляем реализованный таргет по (trade_date, SECID)
        target = preds.set_index(["trade_date", "SECID"])["target_dlog_iv"]
        idx = pd.MultiIndex.from_frame(trades[["trade_date", "SECID"]])
        trades["realized_dlog_iv"] = target.reindex(idx).to_numpy()
        trades = trades.dropna(subset=["realized_dlog_iv"]).reset_index(drop=True)
        if trades.empty:
            return _empty_result(cfg)

        # P&L по сделкам (вывод формулы - в docstring модуля)
        sigma_t = trades["sigma_t"].to_numpy()
        vega = trades["vega"].to_numpy()
        realized = trades["realized_dlog_iv"].to_numpy()
        side = trades["side"].to_numpy()
        weight = trades["weight"].to_numpy()      # целевой вега-нотионал на сделку

        n_contracts = np.where(vega > 0, weight / vega, 0.0)
        gross = side * weight * sigma_t * realized

        premium = _row_premiums(trades)
        cost = 2.0 * cfg.half_spread * premium * n_contracts
        net = gross - cost

        trades["n_contracts"] = n_contracts
        trades["premium"] = premium
        trades["pnl_gross"] = gross
        trades["cost"] = cost
        trades["pnl_net"] = net

        # Агрегация по датам
        daily = (
            trades.groupby("trade_date", as_index=False)
            .agg(
                n_trades=("SECID", "size"),
                gross=("pnl_gross", "sum"),
                costs=("cost", "sum"),
                net=("pnl_net", "sum"),
            )
            .sort_values("trade_date")
            .reset_index(drop=True)
        )
        daily["equity"] = cfg.initial_capital + daily["net"].cumsum()
        equity_prev = np.r_[cfg.initial_capital, daily["equity"].to_numpy()[:-1]]
        daily["daily_ret"] = daily["net"].to_numpy() / np.where(equity_prev > 0, equity_prev, np.nan)

        # Метрики
        from metrics import compute_metrics
        metrics = compute_metrics(daily, trades, cfg)

        return BacktestResult(
            daily_pnl=daily,
            trades=trades,
            metrics=metrics,
            config=cfg,
        )


def _empty_result(cfg: BacktestConfig) -> BacktestResult:
    daily = pd.DataFrame(
        columns=["trade_date", "n_trades", "gross", "costs", "net", "equity", "daily_ret"]
    )
    trades = pd.DataFrame(
        columns=[
            "trade_date", "SECID", "F", "K", "tau", "log_iv", "sigma_t", "vega",
            "pred_dlog_iv", "side", "weight", "realized_dlog_iv", "n_contracts",
            "premium", "pnl_gross", "cost", "pnl_net",
        ]
    )
    return BacktestResult(
        daily_pnl=daily,
        trades=trades,
        metrics={"n_trades": 0, "n_days": 0, "edge_per_trade": 0.0},
        config=cfg,
    )


def cost_sweep(
    predictions: pd.DataFrame,
    base_cfg: BacktestConfig,
    half_spreads: tuple[float, ...] = (0.005, 0.01, 0.02),
) -> pd.DataFrame:
    """Прогон движка по списку значений half-spread; возвращает сводку метрик."""
    rows = []
    for hs in half_spreads:
        cfg = BacktestConfig(**{**asdict(base_cfg), "half_spread": float(hs)})
        result = BacktestEngine(cfg).run(predictions)
        m = result.metrics
        rows.append({
            "half_spread": hs,
            "n_trades": m.get("n_trades", 0),
            "ann_ret": m.get("ann_ret"),
            "ann_vol": m.get("ann_vol"),
            "sharpe": m.get("sharpe"),
            "sortino": m.get("sortino"),
            "max_dd": m.get("max_dd"),
            "edge_per_trade": m.get("edge_per_trade"),
            "hit_rate": m.get("hit_rate"),
        })
    return pd.DataFrame(rows)
