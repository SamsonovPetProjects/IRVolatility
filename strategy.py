"""Торговые стратегии поверх прогноза IV.

Дефолтная стратегия - top-K ротация:
    каждый торговый день берём K контрактов с наибольшим |pred Δlog_IV|,
    знак прогноза определяет сторону (long IV / short IV), равная
    вега-экспозиция на сделку, держим один день.

Стратегии - чистые функции: на входе DataFrame с предсказаниями,
на выходе DataFrame со сделками. Один и тот же код используется и для
бектеста (по `oos_predictions.parquet`), и для живых сигналов от сервиса.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from black76 import vega as bs_vega


_REQUIRED_COLS = {
    "trade_date", "SECID", "F", "K", "tau", "log_iv", "pred_dlog_iv",
}


def _check_columns(df: pd.DataFrame) -> None:
    missing = _REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"strategy input missing columns: {sorted(missing)}")


def attach_vega(df: pd.DataFrame) -> pd.DataFrame:
    """Добавить колонку `vega`, посчитанную по (F, K, tau, iv_t).

    Вега Black-76 - чувствительность цены к изменению σ на 1.0. Поскольку
    прогноз модели в шкале Δlog_IV, P&L одного контракта на +1 единицу
    реализованного Δlog_IV равен `vega * sigma_t` (правило цепочки
    log-IV → IV → цена).
    """
    out = df.copy()
    sigma = np.exp(out["log_iv"].to_numpy())
    F = out["F"].to_numpy()
    K = out["K"].to_numpy()
    tau = out["tau"].to_numpy()
    v = np.empty_like(sigma)
    for i in range(len(out)):
        v[i] = bs_vega(float(F[i]), float(K[i]), float(tau[i]), float(sigma[i]))
    out["vega"] = v
    out["sigma_t"] = sigma
    return out


# ---------------------------------------------------------------------------
# Базовый абстрактный класс стратегии
# ---------------------------------------------------------------------------


@dataclass
class StrategyConfig:
    name: str = "top_k_rotation"
    k: int = 10
    min_abs_pred: float = 0.02
    vega_weight: float = 1000.0
    holding_days: int = 1


class Strategy(ABC):
    name: ClassVar[str]

    def __init__(self, cfg: StrategyConfig) -> None:
        self.cfg = cfg

    @abstractmethod
    def generate_trades(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """Сформировать сделки на основании предсказаний.

        Колонки на выходе (одна строка на сделку):
            trade_date, SECID, F, K, tau, log_iv, sigma_t, vega, pred_dlog_iv,
            side ∈ {+1,-1}, weight (вега-нотионал сделки).
        """
        ...


# ---------------------------------------------------------------------------
# Top-K ротация
# ---------------------------------------------------------------------------


class TopKRotation(Strategy):
    """Берём K самых сильных по |pred| контрактов в день, одинаковый вега-вес.

    side = sign(pred): покупаем волатильность, если модель ждёт рост IV;
                       продаём - если ждёт падение.
    Фильтруем по `min_abs_pred`, чтобы не торговать там, где ожидаемое
    движение меньше стоимости пересечения спрэда.
    """
    name: ClassVar[str] = "top_k_rotation"

    def generate_trades(self, predictions: pd.DataFrame) -> pd.DataFrame:
        _check_columns(predictions)
        cfg = self.cfg

        df = predictions if "vega" in predictions.columns else attach_vega(predictions)

        df = df[df["pred_dlog_iv"].abs() >= cfg.min_abs_pred].copy()
        if df.empty:
            return _empty_trades()

        df = df[df["vega"] > 0].copy()
        if df.empty:
            return _empty_trades()

        df["abs_pred"] = df["pred_dlog_iv"].abs()
        df = df.sort_values(["trade_date", "abs_pred"], ascending=[True, False])
        picks = df.groupby("trade_date", group_keys=False).head(cfg.k).copy()
        picks["side"] = np.sign(picks["pred_dlog_iv"]).astype(int)
        picks["weight"] = float(cfg.vega_weight)

        cols = [
            "trade_date", "SECID", "F", "K", "tau", "log_iv", "sigma_t",
            "vega", "pred_dlog_iv", "side", "weight",
        ]
        return picks[cols].reset_index(drop=True)


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "trade_date", "SECID", "F", "K", "tau", "log_iv", "sigma_t",
            "vega", "pred_dlog_iv", "side", "weight",
        ]
    )


_REGISTRY = {TopKRotation.name: TopKRotation}


def make_strategy(cfg: StrategyConfig) -> Strategy:
    if cfg.name not in _REGISTRY:
        raise ValueError(f"unknown strategy: {cfg.name}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[cfg.name](cfg)
