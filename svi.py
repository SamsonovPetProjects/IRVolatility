"""Параметрическая улыбка SVI (Stochastic Volatility Inspired) на срез (дата, экспирация).

Сырое представление Гатарала:

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )

где:
    k     = log(K / F)              (логарифмическая денежность)
    w     = iv^2 * tau              (полная вариация)
    a     ∈ R                       (сдвиг по уровню)
    b     ≥ 0                       (наклон крыльев)
    |rho| ≤ 1                       (асимметрия крыльев; rho<0 = пут-скью)
    m     ∈ R                       (горизонтальный сдвиг)
    sigma > 0                       (гладкость улыбки около минимума)

Условия неотрицательной вариации:
    b ≥ 0, |rho| < 1, sigma > 0,
    a + b * sigma * sqrt(1 - rho²) ≥ 0  (значение в точке k=m не уходит ниже нуля)

Зачем это нужно как фичи: CatBoost по точечным (m, τ) не учит параметрическую
структуру улыбки. Подогнав SVI на каждом срезе и выдав её параметры в виде
фичей, мы даём модели низкоразмерное физически осмысленное представление
формы улыбки.

Колонки, которые добавляет `add_svi_features`:
    svi_a, svi_b, svi_rho, svi_m, svi_sigma  - сырые параметры
    svi_atm_var                              - w в точке k=m
    svi_left_wing, svi_right_wing            - наклоны крыльев
    svi_skew                                 - правое минус левое крыло (= 2bρ)
    svi_min_var                              - глобальный минимум w(k)
    svi_resid_l2                             - остаточная ошибка подгонки
    svi_n_pts                                - сколько точек участвовало
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize

log = logging.getLogger(__name__)


SVI_FEATURE_COLS: tuple[str, ...] = (
    "svi_a", "svi_b", "svi_rho", "svi_m", "svi_sigma",
    "svi_atm_var", "svi_left_wing", "svi_right_wing", "svi_skew",
    "svi_min_var", "svi_resid_l2", "svi_n_pts",
)


@dataclass(frozen=True)
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    resid_l2: float
    n_pts: int

    def w(self, k: np.ndarray) -> np.ndarray:
        d = k - self.m
        return self.a + self.b * (self.rho * d + np.sqrt(d * d + self.sigma * self.sigma))

    @property
    def atm_var(self) -> float:
        return self.a + self.b * self.sigma * np.sqrt(max(1.0 - self.rho ** 2, 0.0))

    @property
    def left_wing(self) -> float:
        return self.b * (1.0 - self.rho)

    @property
    def right_wing(self) -> float:
        return self.b * (1.0 + self.rho)

    @property
    def skew(self) -> float:
        return self.right_wing - self.left_wing  # = 2 b rho

    @property
    def min_var(self) -> float:
        # Минимум w(k) достигается в точке d = -sigma * rho / sqrt(1 - rho^2)
        # и равен a + b * sigma * sqrt(1 - rho^2).
        return self.atm_var

    def to_dict(self) -> dict[str, float]:
        return {
            "svi_a": self.a, "svi_b": self.b, "svi_rho": self.rho,
            "svi_m": self.m, "svi_sigma": self.sigma,
            "svi_atm_var": self.atm_var,
            "svi_left_wing": self.left_wing, "svi_right_wing": self.right_wing,
            "svi_skew": self.skew,
            "svi_min_var": self.min_var,
            "svi_resid_l2": self.resid_l2,
            "svi_n_pts": float(self.n_pts),
        }


def fit_svi_slice(
    k: np.ndarray,
    w: np.ndarray,
    *,
    n_restarts: int = 4,
) -> SVIParams | None:
    """Подгонка SVI методом наименьших квадратов на одном срезе.

    Стратегия: небольшая сетка стартовых точек (rho, m), на каждой L-BFGS-B
    с ограничениями. Выбираем точку с наименьшим остатком. SVI - невыпуклая
    задача, мульти-старт нужен чтобы не залипнуть в локальном минимуме.
    """
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    mask = np.isfinite(k) & np.isfinite(w) & (w > 0)
    k = k[mask]
    w = w[mask]
    n = len(k)
    if n < 5:
        return None

    w_min = float(w.min())
    w_range = float(w.max() - w_min)
    k_range = float(k.max() - k.min())
    if k_range <= 0 or w_range <= 0:
        return None

    # Границы параметров - чтобы оптимизатор не убегал в нефизичные значения
    sigma_max = max(2.0 * k_range, 0.5)
    bounds = [
        (-1.0, 5.0),                # a
        (1e-6, 5.0),                # b
        (-0.999, 0.999),            # rho
        (k.min() - k_range, k.max() + k_range),  # m
        (1e-3, sigma_max),          # sigma
    ]

    def loss(theta: np.ndarray) -> float:
        a, b, rho, m, sig = theta
        d = k - m
        wm = a + b * (rho * d + np.sqrt(d * d + sig * sig))
        residual = wm - w
        l2 = float(np.mean(residual * residual))
        # Мягкий штраф за нарушение «вариация ≥ 0»
        floor = a + b * sig * np.sqrt(max(1.0 - rho * rho, 0.0))
        if floor < 0:
            l2 += 1.0 * (floor * floor)
        return l2

    # Стартовые точки: m фиксируем около точки минимума w; rho перебираем
    k_min_at = float(k[np.argmin(w)])
    rho_grid = (-0.7, -0.3, 0.0, 0.3) if n_restarts >= 4 else (-0.5, 0.0)
    starts: list[np.ndarray] = []
    for rho0 in rho_grid:
        starts.append(np.array([
            max(w_min - 1e-3, -0.5),
            max(w_range / max(k_range, 1e-3), 1e-4),
            rho0,
            k_min_at,
            max(0.5 * k_range, 0.05),
        ]))

    best: SVIParams | None = None
    for x0 in starts:
        try:
            res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": 200, "ftol": 1e-10})
        except Exception as exc:
            log.debug("SVI optimise raised: %s", exc)
            continue
        if not res.success and not np.all(np.isfinite(res.x)):
            continue
        a, b, rho, m, sig = res.x
        if b < 0 or sig <= 0 or abs(rho) >= 1.0:
            continue
        # Финальная проверка: вариация в минимуме не должна быть сильно отрицательной
        floor = a + b * sig * np.sqrt(max(1.0 - rho * rho, 0.0))
        if floor < -1e-4:
            continue
        cand = SVIParams(
            a=float(a), b=float(b), rho=float(rho),
            m=float(m), sigma=float(sig),
            resid_l2=float(np.sqrt(res.fun)), n_pts=int(n),
        )
        if best is None or cand.resid_l2 < best.resid_l2:
            best = cand

    return best


def add_svi_features(df: pd.DataFrame) -> pd.DataFrame:
    """Подогнать SVI по каждому (trade_date, opt_expiry) и разлить параметры по строкам.

    Ожидает колонки: trade_date, opt_expiry, m, tau, log_iv. Возвращает входной
    фрейм с добавленными колонками `svi_*`. Срезы, где подгонка не удалась,
    получают NaN - CatBoost умеет работать с пропусками.
    """
    if df.empty or "log_iv" not in df.columns:
        for c in SVI_FEATURE_COLS:
            df[c] = np.nan
        return df

    out = df.copy()
    iv = out["log_iv"].astype(float).to_numpy()
    iv = np.exp(iv)
    tau = out["tau"].astype(float).to_numpy()
    out["_w_total"] = iv * iv * tau          # полная вариация

    # Подгонка по каждому срезу
    rows: list[dict] = []
    for (d, exp), g in out.groupby(["trade_date", "opt_expiry"], sort=False):
        params = fit_svi_slice(g["m"].to_numpy(), g["_w_total"].to_numpy())
        if params is None:
            continue
        row = {"trade_date": d, "opt_expiry": exp, **params.to_dict()}
        rows.append(row)

    out = out.drop(columns=["_w_total"])
    if not rows:
        for c in SVI_FEATURE_COLS:
            out[c] = np.nan
        return out

    proxies = pd.DataFrame(rows)
    out = out.merge(proxies, on=["trade_date", "opt_expiry"], how="left")
    return out


def fit_svi_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Сводный фрейм: одна строка на (trade_date, opt_expiry) c колонками svi_*.

    Удобно для диагностики и сторонних расчётов без перестройки фичей.
    """
    if df.empty:
        return pd.DataFrame(columns=["trade_date", "opt_expiry", *SVI_FEATURE_COLS])
    iv = np.exp(df["log_iv"].astype(float).to_numpy())
    tau = df["tau"].astype(float).to_numpy()
    w = iv * iv * tau
    tmp = df.assign(_w_total=w)

    rows: list[dict] = []
    for (d, exp), g in tmp.groupby(["trade_date", "opt_expiry"], sort=False):
        params = fit_svi_slice(g["m"].to_numpy(), g["_w_total"].to_numpy())
        rec = {"trade_date": d, "opt_expiry": exp, "svi_n_pts": float(len(g))}
        if params is not None:
            rec.update(params.to_dict())
        rows.append(rec)
    return pd.DataFrame(rows)
