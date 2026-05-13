"""Совместная SDE-модель по нескольким активам.

Идея: вместо того, чтобы запихнуть макро-индикаторы напрямую в фичи
CatBoost, строим из них небольшой векторный авторегресс. Это даёт
параметрическую базовую оценку «куда сместится ATM IV», к которой
другие модели могут что-нибудь добавлять.

Конструкция
-----------

Дневной вектор состояния:

    z_t = (atm_log_iv_t,
           term_slope_t,
           usd_logret_1_t,
           brent_logret_1_t,
           moex_logret_1_t,
           ofz10_dyield_1_t)

Подгоняем дискретную VAR(1) с дрейфом и регуляризацией:

    z_{t+1} - mu = Phi (z_t - mu) + eps,  eps ~ N(0, Sigma).

Это дискретный аналог многомерного процесса Орнштейна-Уленбека вокруг
долгосрочного среднего `mu`. Матрица Phi ловит связи между активами:
шоки USD/RUB толкают волатильность RTS, скачки доходности ОФЗ
коррелируют с вега-компонентой и т.п.

Прогноз по строке
-----------------

Прогноз изменения atm_log_iv с t до t+1:

    pred_dlog_atm = Phi[atm,:] @ (z_t - mu).

Каждой строке опциона на дату t присваиваем одно и то же число
`pred_dlog_iv = pred_dlog_atm`. То есть SDE предсказывает только
параллельный сдвиг поверхности; форму улыбки в смеси даёт CatBoost.

API
---

Совпадает с `IVModel` (`cv_fit / predict / fit_fast / save / load /
feature_importances`), поэтому `CrossAssetSDEModel` может работать как
sub-модель внутри `BlendedIVModel`.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


TARGET_COL = "target_dlog_iv"

DEFAULT_STATE_COLS: tuple[str, ...] = (
    "atm_log_iv",
    "term_slope",
    "usd_logret_1",
    "brent_logret_1",
    "moex_logret_1",
    "ofz10_dyield_1",
)


def _fit_var1_ridge(
    Z_prev: np.ndarray,
    Z_next: np.ndarray,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Решить `Z_next ≈ Z_prev @ Phi.T` с регуляризацией Тихонова.

    Возвращает `(Phi, Sigma)`: Phi - (d, d), Sigma - выборочная ковариация
    остатков.
    """
    d = Z_prev.shape[1]
    A = Z_prev.T @ Z_prev + ridge_lambda * np.eye(d)
    rhs = Z_prev.T @ Z_next
    phi_t = np.linalg.solve(A, rhs)
    phi = phi_t.T
    resid = Z_next - Z_prev @ phi.T
    n = max(Z_prev.shape[0] - 1, 1)
    sigma = (resid.T @ resid) / n
    return phi, sigma


@dataclass
class CrossAssetSDEModel:
    """VAR(1) на дневном векторе состояния (атм IV + макро).

    Параметры
    ---------
    state_cols
        Колонки дневного разрешения, образующие вектор состояния.
        Должны быть наблюдаемы на конец дня t (сдвиг не нужен).
    target_col
        Какой компонент состояния превращать в предсказание Δlog_iv.
        По умолчанию `atm_log_iv` → прогнозируем сдвиг ATM на завтра.
    ridge_lambda
        Регуляризация Тихонова на (d × d) грам-матрицу. Маленькое
        положительное значение стабилизирует подгонку, когда компоненты
        коллинеарны (например, USD и Brent движутся вместе).
    standardise
        Если True (по умолчанию), нормируем каждую компоненту по
        среднему/std из тренировочного куска - Phi получается в
        безразмерной форме коэффициентов связи.
    """
    state_cols: tuple[str, ...] = DEFAULT_STATE_COLS
    target_col: str = "atm_log_iv"
    ridge_lambda: float = 1e-3
    standardise: bool = True

    # Выученные параметры
    state_cols_used_: tuple[str, ...] = ()
    mu_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    phi_: np.ndarray | None = None
    sigma_: np.ndarray | None = None
    target_idx_: int = 0
    n_train_dates_: int = 0
    fit_info_: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Извлечение состояния
    # ------------------------------------------------------------------
    def _present_state_cols(self, df: pd.DataFrame) -> tuple[str, ...]:
        present = tuple(c for c in self.state_cols if c in df.columns)
        if self.target_col not in present:
            raise ValueError(
                f"CrossAssetSDEModel: target_col={self.target_col!r} not present "
                f"in df columns; got state cols {present}"
            )
        if len(present) < 2:
            raise ValueError(
                "CrossAssetSDEModel: need at least 2 state cols, got "
                f"{present}"
            )
        return present

    def _per_date_state(
        self,
        df: pd.DataFrame,
        cols: tuple[str, ...],
    ) -> pd.DataFrame:
        """Сжать построчный фрейм до одной строки на trade_date."""
        sub = df[["trade_date", *cols]].copy()
        sub["trade_date"] = pd.to_datetime(sub["trade_date"])
        sub = sub.dropna(subset=list(cols))
        if sub.empty:
            return sub
        sub = sub.sort_values("trade_date").drop_duplicates("trade_date", keep="first")
        return sub.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Подгонка
    # ------------------------------------------------------------------
    def _fit_from_state(self, state: pd.DataFrame, cols: tuple[str, ...]) -> dict:
        if len(state) < 5:
            raise ValueError(
                f"CrossAssetSDEModel: need ≥ 5 daily state rows to fit, got {len(state)}"
            )
        X = state[list(cols)].to_numpy(dtype=float)
        mu = X.mean(axis=0)
        if self.standardise:
            scale = X.std(axis=0, ddof=0)
            scale = np.where(scale < 1e-12, 1.0, scale)
        else:
            scale = np.ones_like(mu)

        Y = (X - mu) / scale
        Y_prev = Y[:-1]
        Y_next = Y[1:]
        phi, sigma = _fit_var1_ridge(Y_prev, Y_next, self.ridge_lambda)

        self.state_cols_used_ = cols
        self.mu_ = mu
        self.scale_ = scale
        self.phi_ = phi
        self.sigma_ = sigma
        self.target_idx_ = cols.index(self.target_col)
        self.n_train_dates_ = int(len(state))

        # Диагностика - in-sample MAE по Δtarget
        pred_next_norm = Y_prev @ phi.T
        pred_next = pred_next_norm * scale + mu
        delta_pred = pred_next[:, self.target_idx_] - X[:-1, self.target_idx_]
        delta_true = X[1:, self.target_idx_] - X[:-1, self.target_idx_]
        mae_target = float(np.mean(np.abs(delta_pred - delta_true)))
        mae_persistence = float(np.mean(np.abs(delta_true)))

        self.fit_info_ = {
            "n_train_dates": int(len(state)),
            "n_state_cols": len(cols),
            "state_cols": list(cols),
            "ridge_lambda": float(self.ridge_lambda),
            "standardise": bool(self.standardise),
            "in_sample_mae_target": mae_target,
            "in_sample_mae_persistence_target": mae_persistence,
            "in_sample_skill_target_pct": (
                100.0 * (1.0 - mae_target / max(mae_persistence, 1e-12))
            ),
        }
        log.info(
            "CrossAssetSDE fit: dates=%d cols=%d in-sample MAE(Δ%s)=%.5f vs persistence %.5f (skill %.2f%%)",
            len(state), len(cols), self.target_col, mae_target, mae_persistence,
            self.fit_info_["in_sample_skill_target_pct"],
        )
        return self.fit_info_

    def cv_fit(self, df: pd.DataFrame) -> dict:
        """Подгонка на всём фрейме (внутренний CV не нужен - формула замкнутая).

        Возвращаемая структура повторяет `IVModel.cv_fit`, чтобы внешний
        код, ожидающий ключи `cv_scores`/`best_iters`/`final_iters`,
        не падал.
        """
        cols = self._present_state_cols(df)
        state = self._per_date_state(df, cols)
        info = self._fit_from_state(state, cols)
        return {
            "cv_scores": [info["in_sample_mae_target"]],
            "best_iters": [int(info["n_train_dates"])],
            "final_iters": int(info["n_train_dates"]),
            "fit_info": info,
        }

    def fit_fast(self, df: pd.DataFrame, val_frac: float = 0.2) -> dict:
        """Эквивалент `cv_fit` (формула замкнутая) - `val_frac` игнорируется."""
        info = self.cv_fit(df)["fit_info"]
        return {
            "n_iters": int(info["n_train_dates"]),
            "n_train": int(info["n_train_dates"]),
            "n_val": 0,
            "fit_info": info,
        }

    # ------------------------------------------------------------------
    # Предсказание
    # ------------------------------------------------------------------
    def _check_fit(self) -> None:
        if self.phi_ is None or self.mu_ is None or self.scale_ is None:
            raise RuntimeError("CrossAssetSDEModel not fitted")

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Предсказание Δtarget, разбрасываемое на каждую строку.

        Пропущенные значения состояния заменяем на `mu_` (долгосрочное
        среднее) - это даёт ноль для центрированного входа, то есть
        соответствующий драйвер вклада не делает. NaN-устойчиво.
        """
        self._check_fit()
        cols = self.state_cols_used_
        out = np.zeros(len(df), dtype=float)
        if df.empty:
            return out

        sub = df[list(cols)].copy()
        for j, c in enumerate(cols):
            sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(self.mu_[j])
        X = sub.to_numpy(dtype=float)
        Y = (X - self.mu_) / self.scale_
        # E[z_{t+1} | z_t] = mu + scale * (Phi @ y_t)
        next_norm = Y @ self.phi_.T
        next_state = next_norm * self.scale_ + self.mu_
        # Δtarget на строку
        out = next_state[:, self.target_idx_] - X[:, self.target_idx_]
        return out.astype(float, copy=False)

    # ------------------------------------------------------------------
    # Диагностика
    # ------------------------------------------------------------------
    def feature_importances(self) -> pd.Series:
        """|Phi[target_idx, :]| - сила связи каждой компоненты с целевой.

        Чем больше число, тем сильнее компонента j влияет на завтрашнее
        значение target. Отсортировано по убыванию. Возвращает Series,
        совместимый с контрактом `IVModel.feature_importances`.
        """
        self._check_fit()
        coupling = np.abs(self.phi_[self.target_idx_])
        s = pd.Series(coupling, index=list(self.state_cols_used_),
                      name="sde_coupling_to_target")
        return s.sort_values(ascending=False)

    def to_dict(self) -> dict:
        return {
            "kind": "cross_asset_sde",
            "state_cols": list(self.state_cols),
            "state_cols_used": list(self.state_cols_used_),
            "target_col": self.target_col,
            "target_idx": int(self.target_idx_),
            "ridge_lambda": float(self.ridge_lambda),
            "standardise": bool(self.standardise),
            "mu": [float(x) for x in (self.mu_.tolist() if self.mu_ is not None else [])],
            "scale": [float(x) for x in (self.scale_.tolist() if self.scale_ is not None else [])],
            "phi": [[float(x) for x in row] for row in (self.phi_.tolist() if self.phi_ is not None else [])],
            "sigma": [[float(x) for x in row] for row in (self.sigma_.tolist() if self.sigma_ is not None else [])],
            "n_train_dates": int(self.n_train_dates_),
            "fit_info": self.fit_info_,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "CrossAssetSDEModel":
        m = cls(
            state_cols=tuple(payload.get("state_cols", DEFAULT_STATE_COLS)),
            target_col=payload.get("target_col", "atm_log_iv"),
            ridge_lambda=float(payload.get("ridge_lambda", 1e-3)),
            standardise=bool(payload.get("standardise", True)),
        )
        m.state_cols_used_ = tuple(payload.get("state_cols_used") or m.state_cols)
        m.target_idx_ = int(payload.get("target_idx", 0))
        m.mu_ = np.asarray(payload.get("mu") or [], dtype=float)
        m.scale_ = np.asarray(payload.get("scale") or [], dtype=float)
        m.phi_ = np.asarray(payload.get("phi") or [], dtype=float)
        m.sigma_ = np.asarray(payload.get("sigma") or [], dtype=float)
        m.n_train_dates_ = int(payload.get("n_train_dates", 0))
        m.fit_info_ = dict(payload.get("fit_info") or {})
        return m

    # ------------------------------------------------------------------
    # Сохранение/загрузка
    # ------------------------------------------------------------------
    # Формат: <path>.crossasset_sde.json (без .cbm - модель замкнутая, не
    # CatBoost-бинарник). load_iv_model определяет модель по этому суффиксу.

    def save(self, path: str | Path) -> Path:
        self._check_fit()
        path = Path(path).with_suffix(".cbm")
        path.parent.mkdir(parents=True, exist_ok=True)
        meta_path = path.with_suffix(".crossasset_sde.json")
        meta_path.write_text(
            json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CrossAssetSDEModel":
        path = Path(path).with_suffix(".cbm")
        meta_path = path.with_suffix(".crossasset_sde.json")
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)
