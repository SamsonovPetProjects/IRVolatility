"""Поверхность подразумеваемой волатильности (m, τ) для одного торгового дня.

Зачем нужна: чтобы построить лаговую IV-фичу - вчерашняя поверхность,
оценённая в сегодняшних координатах (m_t, τ_t). По умолчанию интерполируем
линейно (Delaunay), есть опция RBF для более гладкой экстраполяции.
Точки за пределами выпуклой оболочки получают NaN - `features.py` решает,
что с ними делать.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RBFInterpolator

Method = str  # "linear" | "rbf"


@dataclass
class Surface:
    """Подогнанная поверхность IV для одной даты.

    Храним log-IV, чтобы интерполяция никогда не давала отрицательных значений.
    """
    m: np.ndarray
    tau: np.ndarray
    log_iv: np.ndarray
    method: Method = "linear"

    _linear: LinearNDInterpolator | None = None
    _nearest: NearestNDInterpolator | None = None
    _rbf: RBFInterpolator | None = None

    def __post_init__(self) -> None:
        pts = np.column_stack([self.m, self.tau])
        # Ближайший сосед всегда доступен как запасной вариант на экстраполяции
        self._nearest = NearestNDInterpolator(pts, self.log_iv)
        if self.method == "linear":
            self._linear = LinearNDInterpolator(pts, self.log_iv)
        elif self.method == "rbf":
            # Сглаживание > 0 спасает от вырожденности при почти совпадающих точках
            self._rbf = RBFInterpolator(pts, self.log_iv, kernel="thin_plate_spline", smoothing=1e-6)
        else:
            raise ValueError(f"unknown surface method: {self.method}")

    def evaluate(self, m: np.ndarray, tau: np.ndarray, *, fill_nearest: bool = False) -> np.ndarray:
        """Вернуть log-IV в заданных точках. NaN вне области, если не задан fill_nearest."""
        m = np.asarray(m, dtype=float)
        tau = np.asarray(tau, dtype=float)
        pts = np.column_stack([m, tau])
        if self.method == "linear":
            out = self._linear(pts)
        else:
            out = self._rbf(pts)
        if fill_nearest:
            mask = np.isnan(out)
            if mask.any():
                out[mask] = self._nearest(pts[mask])
        return np.asarray(out, dtype=float)


def fit_daily_surface(
    df: pd.DataFrame,
    *,
    m_col: str = "m",
    tau_col: str = "tau",
    iv_col: str = "iv",
    method: Method = "linear",
    min_points: int = 20,
) -> Surface | None:
    """Подогнать поверхность по точкам одного дня.

    Возвращает None, если точек слишком мало для устойчивой интерполяции -
    тогда этот день будет помечен «лаг недоступен».
    """
    sub = df[[m_col, tau_col, iv_col]].dropna()
    sub = sub[sub[iv_col] > 0]
    if len(sub) < min_points:
        return None
    # RBF требует разнообразия точек по обеим осям (m, τ): если все опционы
    # этого дня на одной экспирации - матрица вырождена.
    if sub[tau_col].nunique() < 2 or sub[m_col].nunique() < 2:
        return None
    try:
        return Surface(
            m=sub[m_col].to_numpy(),
            tau=sub[tau_col].to_numpy(),
            log_iv=np.log(sub[iv_col].to_numpy()),
            method=method,
        )
    except np.linalg.LinAlgError:
        return None
