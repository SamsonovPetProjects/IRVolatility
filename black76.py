"""Модель Блэка-76 для опционов на фьючерсы (FORTS / маржируемый стиль).

На FORTS и опцион, и фьючерс маржируются ежедневно - деньги не уходят
вперёд, поэтому в формуле нет дисконтирования (форма Asay 1982):

    C = F N(d1) - K N(d2)
    P = K N(-d2) - F N(-d1)
    d1 = [ln(F/K) + 0.5 σ² τ] / (σ √τ),   d2 = d1 - σ √τ

τ - время до экспирации в годах. Implied volatility (IV) находим методом
Брента в узком интервале значений σ.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

OptionType = Literal["C", "P"]

_SIGMA_LO = 1e-6
_SIGMA_HI = 5.0           # 500% IV - больше уже не сигнал, а битые данные
_TAU_FLOOR = 1.0 / 365.0  # пол ~полдня; ближе - это внутридневная история


def price(F: float, K: float, tau: float, sigma: float, kind: OptionType) -> float:
    """Цена опциона по Black-76 без дисконтирования."""
    if tau <= 0 or sigma <= 0:
        intrinsic = max(F - K, 0.0) if kind == "C" else max(K - F, 0.0)
        return intrinsic
    sqrt_t = math.sqrt(tau)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * tau) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if kind == "C":
        return F * norm.cdf(d1) - K * norm.cdf(d2)
    return K * norm.cdf(-d2) - F * norm.cdf(-d1)


def vega(F: float, K: float, tau: float, sigma: float) -> float:
    """Чувствительность цены к σ. Используется как фильтр (отбрасываем точки с нулевой вегой)."""
    if tau <= 0 or sigma <= 0:
        return 0.0
    sqrt_t = math.sqrt(tau)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * tau) / (sigma * sqrt_t)
    return F * norm.pdf(d1) * sqrt_t


def implied_vol(
    market_price: float,
    F: float,
    K: float,
    tau: float,
    kind: OptionType,
    *,
    lo: float = _SIGMA_LO,
    hi: float = _SIGMA_HI,
) -> float:
    """Инверсия IV через метод Брента. Возвращает NaN, если цена нарушает no-arb.

    Безарбитражные границы цены опциона на FORTS:
        call: max(F - K, 0)  ≤ C ≤ F
        put : max(K - F, 0)  ≤ P ≤ K
    """
    if not (math.isfinite(market_price) and market_price > 0):
        return float("nan")
    if tau < _TAU_FLOOR:
        return float("nan")

    if kind == "C":
        intrinsic = max(F - K, 0.0)
        upper = F
    else:
        intrinsic = max(K - F, 0.0)
        upper = K
    if not (intrinsic - 1e-9 <= market_price <= upper + 1e-9):
        return float("nan")

    target = market_price

    def f(sigma: float) -> float:
        return price(F, K, tau, sigma, kind) - target

    try:
        f_lo, f_hi = f(lo), f(hi)
        if f_lo * f_hi > 0:
            return float("nan")
        return brentq(f, lo, hi, xtol=1e-6, maxiter=100)
    except (ValueError, RuntimeError):
        return float("nan")


def implied_vol_vec(
    market_price: np.ndarray,
    F: np.ndarray,
    K: np.ndarray,
    tau: np.ndarray,
    kind: np.ndarray,
) -> np.ndarray:
    """Векторная обёртка над `implied_vol`; `kind` - массив строк 'C'/'P'."""
    n = len(market_price)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        out[i] = implied_vol(
            float(market_price[i]),
            float(F[i]),
            float(K[i]),
            float(tau[i]),
            "C" if str(kind[i]).upper().startswith("C") else "P",
        )
    return out
