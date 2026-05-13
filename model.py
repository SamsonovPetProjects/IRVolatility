"""Обучение CatBoost: строгий по времени CV + (опционально) монотонные ограничения.

Зачем кастомный сплиттер
------------------------
В каждый торговый день у нас много строк (точек поверхности на разных страйках
и экспирациях). Если делать i.i.d. сплит, тестовые точки будущего попадут
в тренировку - будет утечка. Поэтому делим *даты* на разрастающиеся фолды
и оставляем embargo-промежуток между train/val, чтобы лаги не утекали.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from config import CFG

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Сплиттер по датам
# ---------------------------------------------------------------------------

@dataclass
class DateExpandingSplit:
    n_splits: int = CFG.model.cv_n_splits
    embargo_days: int = CFG.model.cv_embargo_days

    def split(self, df: pd.DataFrame, date_col: str = "trade_date"):
        dates = pd.to_datetime(df[date_col]).sort_values().unique()
        if len(dates) < self.n_splits + 2:
            raise ValueError(f"need ≥ {self.n_splits + 2} unique dates, got {len(dates)}")
        # Валидационные фолды формируем из второй половины оси дат
        val_anchors = np.array_split(dates[len(dates) // 2:], self.n_splits)
        for fold in val_anchors:
            val_start, val_end = fold[0], fold[-1]
            embargo = pd.Timedelta(days=self.embargo_days)
            train_mask = pd.to_datetime(df[date_col]) <= (val_start - embargo)
            val_mask = (pd.to_datetime(df[date_col]) >= val_start) & (pd.to_datetime(df[date_col]) <= val_end)
            yield np.where(train_mask)[0], np.where(val_mask)[0]


# ---------------------------------------------------------------------------
# Обёртка над CatBoost
# ---------------------------------------------------------------------------

DEFAULT_FEATURES: tuple[str, ...] = (
    "m", "tau",
    "log_iv_lag",
    "dlog_iv_lag1", "dlog_iv_lag2", "dlog_iv_lag5", "dlog_iv_lag10", "dlog_iv_lag21",
    "atm_log_iv", "term_slope",
    "skew_proxy", "kurt_proxy",
    # Кроссы по m, чтобы модель видела «где на улыбке» относительно ATM и наклона
    "m_x_atm", "m_x_term", "m_squared",
    "rv_5", "rv_10", "rv_21", "rv_63",
    # Поток по фронту фьючерса (бесплатно из ISS)
    "fut_ret1", "fut_ret_oc", "fut_range",
    "fut_oi_chg", "fut_volume_z", "fut_numtrades_z",
    "dow", "is_monday", "is_friday", "days_to_expiry", "is_expiry_week",
)

# Дополнительные наборы фичей, которые включаются ablation-скриптами
CYCLE_FEATURES: tuple[str, ...] = (
    "days_since_3rd_thu", "days_to_next_3rd_thu", "cycle_phase",
    "cycle_sin", "cycle_cos",
)
REGIME_FEATURES: tuple[str, ...] = ("rv_ratio_5_63", "rv_diff_5_63", "rv_ratio_5_21")
CUBIC_SMILE_FEATURES: tuple[str, ...] = ("m_cubed", "m_squared_x_atm", "m_squared_x_term")

# Платные ALGOPACK tradestats. Если токен не активен - приходят NaN, модель
# сама их обнулит. Включается явно через эксперимент.
TRADESTATS_RAW_FEATURES: tuple[str, ...] = (
    "ts_disb_w_mean", "ts_disb_abs_mean",
    "ts_buy_share_vol", "ts_buy_share_val", "ts_buy_share_trades",
    "ts_pr_std_mean", "ts_pr_std_max",
    "ts_total_val", "ts_total_trades",
    "ts_vwap_spread_bps",
    "ts_oi_change_pct", "ts_oi_range_pct",
    "ts_n_bars",
)
TRADESTATS_Z_FEATURES: tuple[str, ...] = tuple(f"{c}_z" for c in TRADESTATS_RAW_FEATURES)
# Подмножество tradestats для ablation: дисбаланс + доля покупок + спрэд + дельта OI
TRADESTATS_FEATURES: tuple[str, ...] = (
    "ts_disb_w_mean", "ts_disb_abs_mean",
    "ts_buy_share_val", "ts_buy_share_trades",
    "ts_vwap_spread_bps",
    "ts_oi_change_pct",
    "ts_total_val_z", "ts_total_trades_z",
    "ts_pr_std_mean_z",
    "ts_disb_w_mean_z", "ts_buy_share_val_z",
)

# Параметры улыбки SVI. Низкоразмерное представление формы улыбки.
SVI_FEATURES: tuple[str, ...] = (
    "svi_b", "svi_rho", "svi_sigma",
    "svi_atm_var", "svi_left_wing", "svi_right_wing", "svi_skew",
    "svi_min_var",
)
SVI_FEATURES_FULL: tuple[str, ...] = (
    "svi_a", "svi_b", "svi_rho", "svi_m", "svi_sigma",
    "svi_atm_var", "svi_left_wing", "svi_right_wing", "svi_skew",
    "svi_min_var",
)

# Макро-фичи (USD/RUB, MOEX, ОФЗ, Brent). По умолчанию выключены.
MACRO_FEATURES: tuple[str, ...] = (
    "usd_logret_1", "usd_logret_5", "usd_rv_5",
    "moex_logret_1", "moex_rv_5",
    "ofz10_yield", "ofz10_dyield_1", "ofz10_dyield_5",
    "brent_logret_1", "brent_rv_5",
)
MACRO_FEATURES_FULL: tuple[str, ...] = (
    "usd_logret_1", "usd_logret_5", "usd_logret_21",
    "usd_rv_5", "usd_rv_21",
    "moex_logret_1", "moex_logret_5", "moex_logret_21",
    "moex_rv_5", "moex_rv_21",
    "ofz10_yield", "ofz10_dyield_1", "ofz10_dyield_5",
    "brent_logret_1", "brent_logret_5", "brent_logret_21",
    "brent_rv_5",
)

TARGET_COL = "target_dlog_iv"


@dataclass
class IVModel:
    features: tuple[str, ...] = DEFAULT_FEATURES
    cat_features: tuple[str, ...] = ("dow", "is_monday", "is_friday", "is_expiry_week")
    monotone: dict[str, int] = field(default_factory=lambda: dict(CFG.model.monotone))
    loss_function: str | None = None
    eval_metric: str | None = None
    estimator: CatBoostRegressor | None = None
    best_iteration_: int | None = None

    def _build(self, n_iters: int | None = None) -> CatBoostRegressor:
        # Подготовка вектора monotone_constraints в порядке self.features
        mono = [self.monotone.get(f, 0) for f in self.features]
        loss = self.loss_function or CFG.model.loss_function
        metric = self.eval_metric or CFG.model.eval_metric
        kwargs = dict(
            iterations=n_iters or CFG.model.iterations,
            learning_rate=CFG.model.learning_rate,
            depth=CFG.model.depth,
            l2_leaf_reg=CFG.model.l2_leaf_reg,
            loss_function=loss,
            eval_metric=metric,
            random_seed=CFG.model.random_seed,
            verbose=False,
            allow_writing_files=False,
        )
        # CatBoost не принимает monotone_constraints вместе с не-RMSE лоссом,
        # если есть ненулевые значения. По умолчанию словарь пустой; пробрасываем
        # только если есть хоть одно ограничение.
        if any(v != 0 for v in mono):
            kwargs["monotone_constraints"] = mono
        return CatBoostRegressor(**kwargs)

    def _select_xy(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        present = [f for f in self.features if f in df.columns]
        missing = set(self.features) - set(present)
        if missing:
            log.warning("missing features dropped: %s", sorted(missing))
        X = df[present].copy()
        # CatBoost умеет в NaN на числах, но категориальные нужно заполнять
        for c in self.cat_features:
            if c in X.columns:
                X[c] = X[c].fillna(-1).astype("int64")
        y = df[TARGET_COL]
        return X, y

    def cv_fit(self, df: pd.DataFrame) -> dict:
        df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        splitter = DateExpandingSplit()
        cat_idx = [i for i, f in enumerate(self.features) if f in self.cat_features and f in df.columns]

        fold_scores: list[float] = []
        best_iters: list[int] = []
        for fold, (tr, va) in enumerate(splitter.split(df)):
            X, y = self._select_xy(df)
            train_pool = Pool(X.iloc[tr], y.iloc[tr], cat_features=cat_idx)
            val_pool = Pool(X.iloc[va], y.iloc[va], cat_features=cat_idx)

            est = self._build()
            est.fit(train_pool, eval_set=val_pool,
                    early_stopping_rounds=CFG.model.early_stopping_rounds, verbose=False)
            metric = self.eval_metric or CFG.model.eval_metric
            score = est.best_score_["validation"][metric]
            fold_scores.append(score)
            best_iters.append(est.get_best_iteration() or CFG.model.iterations)
            log.info("fold %d: %s=%.5f best_iter=%d", fold, metric, score, best_iters[-1])

        # Финальная подгонка на всех данных c количеством итераций = median по фолдам
        n_iters = int(np.median(best_iters))
        X, y = self._select_xy(df)
        cat_idx = [i for i, f in enumerate(X.columns) if f in self.cat_features]
        self.estimator = self._build(n_iters=n_iters)
        self.estimator.fit(Pool(X, y, cat_features=cat_idx), verbose=False)
        self.best_iteration_ = n_iters
        return {"cv_scores": fold_scores, "best_iters": best_iters, "final_iters": n_iters}

    def fit_fast(self, df: pd.DataFrame, val_frac: float = 0.2) -> dict:
        """Подгонка одним проходом: один holdout по датам для ранней остановки.

        Используется в OOS-экспериментах, где честная оценка качества всё равно
        делается внешним CV; запускать ещё один внутренний 5-fold ради подбора
        `n_iters` - слишком дорого. Берём последние `val_frac` уникальных
        дат как val-сет, обучаемся один раз.
        """
        df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        dates = pd.to_datetime(df["trade_date"]).sort_values().unique()
        if len(dates) < 4:
            # Слишком мало дат - учим без early stopping на фиксированном бюджете
            X, y = self._select_xy(df)
            cat_idx = [i for i, f in enumerate(X.columns) if f in self.cat_features]
            self.estimator = self._build(n_iters=300)
            self.estimator.fit(Pool(X, y, cat_features=cat_idx), verbose=False)
            self.best_iteration_ = 300
            return {"n_iters": 300, "n_train": int(len(df)), "n_val": 0}

        cut = dates[max(int(len(dates) * (1.0 - val_frac)), 1)]
        ts_dates = pd.to_datetime(df["trade_date"])
        tr_mask = ts_dates < cut
        va_mask = ts_dates >= cut
        X, y = self._select_xy(df)
        cat_idx = [i for i, f in enumerate(X.columns) if f in self.cat_features]
        train_pool = Pool(X[tr_mask], y[tr_mask], cat_features=cat_idx)
        val_pool = Pool(X[va_mask], y[va_mask], cat_features=cat_idx)

        est = self._build()
        est.fit(train_pool, eval_set=val_pool,
                early_stopping_rounds=CFG.model.early_stopping_rounds, verbose=False)
        best_iter = est.get_best_iteration() or CFG.model.iterations
        self.estimator = est
        self.best_iteration_ = best_iter
        return {"n_iters": int(best_iter), "n_train": int(tr_mask.sum()), "n_val": int(va_mask.sum())}

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.estimator is None:
            raise RuntimeError("model not fitted")
        X, _ = self._select_xy(df)
        return self.estimator.predict(X)

    def feature_importances(self) -> pd.Series:
        if self.estimator is None:
            raise RuntimeError("model not fitted")
        names = self.estimator.feature_names_
        return pd.Series(self.estimator.feature_importances_, index=names).sort_values(ascending=False)

    # ----- Сохранение/загрузка -----
    # Раскладка на диске: <path>.cbm + <path>.meta.json.
    # В мете сохраняем список фичей, чтобы при загрузке восстановить
    # тот же набор колонок и не упасть, если DEFAULT_FEATURES когда-то поменяется.

    def save(self, path: str | Path) -> Path:
        if self.estimator is None:
            raise RuntimeError("model not fitted")
        path = Path(path).with_suffix(".cbm")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.estimator.save_model(str(path))
        meta = {
            "features": list(self.features),
            "cat_features": list(self.cat_features),
            "loss_function": self.loss_function or CFG.model.loss_function,
            "eval_metric": self.eval_metric or CFG.model.eval_metric,
            "best_iteration": int(self.best_iteration_) if self.best_iteration_ else None,
        }
        path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "IVModel":
        path = Path(path).with_suffix(".cbm")
        if not path.exists():
            raise FileNotFoundError(path)
        meta_path = path.with_suffix(".meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            features = tuple(meta.get("features", DEFAULT_FEATURES))
            cat_features = tuple(meta.get("cat_features", ("dow", "is_monday", "is_friday", "is_expiry_week")))
            loss = meta.get("loss_function")
            eval_metric = meta.get("eval_metric")
            best_iter = meta.get("best_iteration")
        else:
            features = DEFAULT_FEATURES
            cat_features = ("dow", "is_monday", "is_friday", "is_expiry_week")
            loss = eval_metric = None
            best_iter = None
        est = CatBoostRegressor()
        est.load_model(str(path))
        m = cls(features=features, cat_features=cat_features, loss_function=loss, eval_metric=eval_metric)
        m.estimator = est
        m.best_iteration_ = best_iter
        return m


# ---------------------------------------------------------------------------
# Раздельная модель: гамма (короткие опционы) vs вега (длинные)
# ---------------------------------------------------------------------------

@dataclass
class BucketIVModel:
    """Две модели CatBoost: одна для τ < threshold, вторая для τ ≥ threshold.

    Идея: у коротких и длинных опционов разная динамика. Короткие живут
    реализованной волатильностью, временным распадом и механикой
    экспирации; длинные - сдвигами ATM-уровня и срочной структурой.
    Если учить одну модель, градиенты усредняются и обе зоны страдают.
    """
    features: tuple[str, ...] = DEFAULT_FEATURES
    cat_features: tuple[str, ...] = ("dow", "is_monday", "is_friday", "is_expiry_week")
    threshold_days: int = field(default_factory=lambda: CFG.model.bucket_threshold_days)
    loss_function: str | None = None
    eval_metric: str | None = None
    short_model: IVModel | None = None
    long_model: IVModel | None = None

    def _split_mask(self, df: pd.DataFrame) -> pd.Series:
        return (df["tau"] * 365.0) < self.threshold_days

    def _make_sub(self) -> IVModel:
        return IVModel(
            features=self.features,
            cat_features=self.cat_features,
            loss_function=self.loss_function,
            eval_metric=self.eval_metric,
        )

    def cv_fit(self, df: pd.DataFrame) -> dict:
        is_short = self._split_mask(df)
        info: dict = {}
        if is_short.any() and df.loc[is_short, "trade_date"].nunique() >= CFG.model.cv_n_splits + 2:
            self.short_model = self._make_sub()
            info["short"] = self.short_model.cv_fit(df.loc[is_short].copy())
        if (~is_short).any() and df.loc[~is_short, "trade_date"].nunique() >= CFG.model.cv_n_splits + 2:
            self.long_model = self._make_sub()
            info["long"] = self.long_model.cv_fit(df.loc[~is_short].copy())
        return info

    def fit_fast(self, df: pd.DataFrame, val_frac: float = 0.2) -> dict:
        is_short = self._split_mask(df)
        info: dict = {}
        if is_short.any() and df.loc[is_short, "trade_date"].nunique() >= 4:
            self.short_model = self._make_sub()
            info["short"] = self.short_model.fit_fast(df.loc[is_short].copy(), val_frac=val_frac)
        if (~is_short).any() and df.loc[~is_short, "trade_date"].nunique() >= 4:
            self.long_model = self._make_sub()
            info["long"] = self.long_model.fit_fast(df.loc[~is_short].copy(), val_frac=val_frac)
        return info

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        is_short = self._split_mask(df).to_numpy()
        out = np.full(len(df), np.nan, dtype=float)
        if self.short_model is not None and is_short.any():
            out[is_short] = self.short_model.predict(df[is_short])
        if self.long_model is not None and (~is_short).any():
            out[~is_short] = self.long_model.predict(df[~is_short])
        # Если в каком-то ведре нет модели - добиваем тем, что есть
        if np.isnan(out).any():
            fallback = self.short_model or self.long_model
            if fallback is not None:
                miss = np.isnan(out)
                out[miss] = fallback.predict(df[miss])
        return out

    def feature_importances(self) -> pd.Series:
        """Взвешенное среднее importances по двум подмоделям.

        В роли веса берём количество итераций каждой подмодели (это разумная
        прокси для объёма данных). Если работает только одна - возвращаем её.
        """
        parts: list[pd.Series] = []
        weights: list[float] = []
        for m in (self.short_model, self.long_model):
            if m is None or m.estimator is None:
                continue
            parts.append(m.feature_importances())
            weights.append(float(m.best_iteration_ or 1))
        if not parts:
            raise RuntimeError("BucketIVModel has no fitted sub-models")
        if len(parts) == 1:
            return parts[0]
        df = pd.concat(parts, axis=1).fillna(0.0)
        w = np.array(weights, dtype=float)
        avg = (df.values * w / w.sum()).sum(axis=1)
        return pd.Series(avg, index=df.index).sort_values(ascending=False)

    # ----- Сохранение/загрузка -----
    # Раскладка: <path>.short.cbm / <path>.long.cbm + <path>.bucket.json
    # с порогом, списком фичей и т.п. Метаданные подмоделей пишет IVModel.save.

    def save(self, path: str | Path) -> Path:
        path = Path(path).with_suffix(".cbm")
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.short_model is not None and self.short_model.estimator is not None:
            self.short_model.save(path.with_suffix(".short.cbm"))
        if self.long_model is not None and self.long_model.estimator is not None:
            self.long_model.save(path.with_suffix(".long.cbm"))
        meta = {
            "kind": "bucket",
            "threshold_days": int(self.threshold_days),
            "features": list(self.features),
            "cat_features": list(self.cat_features),
            "loss_function": self.loss_function or CFG.model.loss_function,
            "eval_metric": self.eval_metric or CFG.model.eval_metric,
            "has_short": self.short_model is not None and self.short_model.estimator is not None,
            "has_long": self.long_model is not None and self.long_model.estimator is not None,
        }
        path.with_suffix(".bucket.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "BucketIVModel":
        path = Path(path).with_suffix(".cbm")
        meta_path = path.with_suffix(".bucket.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            features = tuple(meta.get("features", DEFAULT_FEATURES))
            cat_features = tuple(meta.get("cat_features", ("dow", "is_monday", "is_friday", "is_expiry_week")))
            threshold = int(meta.get("threshold_days", CFG.model.bucket_threshold_days))
            loss = meta.get("loss_function")
            eval_metric = meta.get("eval_metric")
        else:
            features = DEFAULT_FEATURES
            cat_features = ("dow", "is_monday", "is_friday", "is_expiry_week")
            threshold = CFG.model.bucket_threshold_days
            loss = eval_metric = None

        m = cls(
            features=features, cat_features=cat_features,
            threshold_days=threshold,
            loss_function=loss, eval_metric=eval_metric,
        )
        short_path = path.with_suffix(".short.cbm")
        long_path = path.with_suffix(".long.cbm")
        if short_path.exists():
            m.short_model = IVModel.load(short_path)
        if long_path.exists():
            m.long_model = IVModel.load(long_path)
        if m.short_model is None and m.long_model is None:
            raise FileNotFoundError(f"no sub-models found at {short_path} / {long_path}")
        return m


# ---------------------------------------------------------------------------
# Квантильный ансамбль для интервалов прогноза
# ---------------------------------------------------------------------------
#
# Ансамбль трёх моделей, обученных на квантильный лосс (по умолчанию 0.1 / 0.5 / 0.9
# - это даёт 80% «номинальный» интервал). Используется как дополнительный
# сигнал к точечному прогнозу: ширина интервала - индикатор уверенности модели.

@dataclass
class QuantileEnsemble:
    """Три CatBoost-модели на квантильном лоссе {lo, mid, hi}.

    Каждая подмодель может быть BucketIVModel, чтобы разделение по τ
    сохранялось.
    """
    quantiles: tuple[float, float, float] = (0.1, 0.5, 0.9)
    features: tuple[str, ...] = DEFAULT_FEATURES
    cat_features: tuple[str, ...] = ("dow", "is_monday", "is_friday", "is_expiry_week")
    threshold_days: int = field(default_factory=lambda: CFG.model.bucket_threshold_days)
    use_per_bucket: bool = field(default_factory=lambda: CFG.model.use_per_bucket)
    models: dict[float, IVModel | BucketIVModel] = field(default_factory=dict)

    def _make(self, alpha: float) -> IVModel | BucketIVModel:
        loss = f"Quantile:alpha={alpha}"
        kwargs = dict(
            features=self.features,
            cat_features=self.cat_features,
            loss_function=loss,
            eval_metric="MAE",
        )
        if self.use_per_bucket:
            return BucketIVModel(threshold_days=self.threshold_days, **kwargs)
        return IVModel(**kwargs)

    def cv_fit(self, df: pd.DataFrame) -> dict:
        info: dict = {}
        for q in self.quantiles:
            m = self._make(q)
            info[str(q)] = m.cv_fit(df)
            self.models[q] = m
        return info

    def fit_fast(self, df: pd.DataFrame, val_frac: float = 0.2) -> dict:
        info: dict = {}
        for q in self.quantiles:
            m = self._make(q)
            info[str(q)] = m.fit_fast(df, val_frac=val_frac)
            self.models[q] = m
        return info

    def predict_intervals(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        if not self.models:
            raise RuntimeError("QuantileEnsemble not fitted")
        lo, mid, hi = self.quantiles
        return {
            "q_low": self.models[lo].predict(df),
            "q_mid": self.models[mid].predict(df),
            "q_high": self.models[hi].predict(df),
        }

    def calibration(self, df: pd.DataFrame, target_col: str = TARGET_COL) -> dict:
        """Эмпирическое покрытие интервала (q_high − q_low).

        Хорошо откалиброванный ансамбль имеет эмпирическое покрытие близкое
        к номинальному. Если они сильно расходятся - квантили мис-специфицированы.
        """
        preds = self.predict_intervals(df)
        y = df[target_col].to_numpy()
        nominal = self.quantiles[2] - self.quantiles[0]
        covered = (y >= preds["q_low"]) & (y <= preds["q_high"])
        widths = preds["q_high"] - preds["q_low"]
        return {
            "nominal_coverage": float(nominal),
            "empirical_coverage": float(np.mean(covered)),
            "mean_width": float(np.mean(widths)),
            "median_width": float(np.median(widths)),
            "n": int(len(y)),
        }

    def save(self, base_path: str | Path) -> Path:
        base = Path(base_path).with_suffix("")
        base.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "kind": "quantile_ensemble",
            "quantiles": list(self.quantiles),
            "features": list(self.features),
            "cat_features": list(self.cat_features),
            "threshold_days": int(self.threshold_days),
            "use_per_bucket": bool(self.use_per_bucket),
        }
        for q, m in self.models.items():
            sub_path = base.parent / f"{base.name}.q{int(round(q * 100)):02d}.cbm"
            m.save(sub_path)
        (base.parent / f"{base.name}.qens.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return base

    @classmethod
    def load(cls, base_path: str | Path) -> "QuantileEnsemble":
        base = Path(base_path).with_suffix("")
        meta_path = base.parent / f"{base.name}.qens.json"
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ens = cls(
            quantiles=tuple(meta["quantiles"]),
            features=tuple(meta.get("features", DEFAULT_FEATURES)),
            cat_features=tuple(meta.get("cat_features", ("dow", "is_monday", "is_friday", "is_expiry_week"))),
            threshold_days=int(meta.get("threshold_days", CFG.model.bucket_threshold_days)),
            use_per_bucket=bool(meta.get("use_per_bucket", CFG.model.use_per_bucket)),
        )
        for q in ens.quantiles:
            sub_path = base.parent / f"{base.name}.q{int(round(q * 100)):02d}.cbm"
            ens.models[q] = load_iv_model(sub_path)
        return ens


# ---------------------------------------------------------------------------
# Модель с маршрутизацией по режиму волатильности
# ---------------------------------------------------------------------------

@dataclass
class RegimeGatedModel:
    """Две подмодели с разными наборами фичей: одна для «спокойных» дней, вторая для «шоковых».

    В тихие дни сигнал-к-шуму меньше, поэтому богатый набор фичей быстро
    переобучается. В шоковые наоборот - больше структуры. RegimeGated
    учит одну подмодель только на тихих строках с базовым набором фичей,
    а вторую - на шоковых с расширенным. На предикте маршрутизация по
    индикатору режима, посчитанному из самих фичей (бектраекторно,
    без подсматривания будущего).

    Индикаторы режима без утечки:
      - "rv5_quantile": шоковая подмодель отрабатывает, если rv_5 ≥ квантиля,
        выученного на тренировке (по умолчанию 0.70).
      - "static_threshold": фиксированный порог `regime_threshold` по
        `regime_column`.
    """
    features_quiet: tuple[str, ...] = DEFAULT_FEATURES
    features_shock: tuple[str, ...] = DEFAULT_FEATURES + SVI_FEATURES
    cat_features: tuple[str, ...] = ("dow", "is_monday", "is_friday", "is_expiry_week")
    threshold_days: int = field(default_factory=lambda: CFG.model.bucket_threshold_days)
    loss_function: str | None = None
    eval_metric: str | None = None
    regime_kind: str = "rv5_quantile"
    regime_column: str = "rv_5"
    regime_quantile: float = 0.70
    regime_threshold: float | None = None  # для режима static_threshold
    _learned_threshold: float | None = None
    quiet_model: BucketIVModel | None = None
    shock_model: BucketIVModel | None = None

    def _learn_threshold(self, df: pd.DataFrame) -> None:
        if self.regime_kind == "rv5_quantile":
            if self.regime_column not in df.columns:
                raise ValueError(f"regime_column {self.regime_column!r} missing from df")
            v = df[self.regime_column].dropna()
            if v.empty:
                self._learned_threshold = 0.0
            else:
                self._learned_threshold = float(np.quantile(v.to_numpy(), self.regime_quantile))
        elif self.regime_kind == "static_threshold":
            if self.regime_threshold is None:
                raise ValueError("regime_kind=static_threshold requires regime_threshold")
            self._learned_threshold = float(self.regime_threshold)
        else:
            raise ValueError(f"unknown regime_kind: {self.regime_kind!r}")

    def _regime_mask(self, df: pd.DataFrame) -> pd.Series:
        """True = маршрут «шок»."""
        if self._learned_threshold is None:
            raise RuntimeError("regime threshold not learned; call cv_fit/fit_fast first")
        col = df[self.regime_column].fillna(0.0)
        return col >= self._learned_threshold

    def _make_sub(self, features: tuple[str, ...]) -> BucketIVModel:
        return BucketIVModel(
            features=features,
            cat_features=self.cat_features,
            threshold_days=self.threshold_days,
            loss_function=self.loss_function,
            eval_metric=self.eval_metric,
        )

    def _split_kwargs(self, df: pd.DataFrame, *, fit_kind: str, val_frac: float) -> dict:
        self._learn_threshold(df)
        is_shock = self._regime_mask(df)
        info: dict = {
            "regime_kind": self.regime_kind,
            "regime_quantile": self.regime_quantile if self.regime_kind == "rv5_quantile" else None,
            "regime_threshold": self._learned_threshold,
            "n_shock_rows": int(is_shock.sum()),
            "n_quiet_rows": int((~is_shock).sum()),
            "n_shock_dates": int(df.loc[is_shock, "trade_date"].nunique()) if is_shock.any() else 0,
            "n_quiet_dates": int(df.loc[~is_shock, "trade_date"].nunique()) if (~is_shock).any() else 0,
        }
        # Для CV нужно ≥ cv_n_splits+2 дат в каждом режиме; для fit_fast хватит 4
        min_dates = (CFG.model.cv_n_splits + 2) if fit_kind == "cv" else 4
        if (~is_shock).any() and df.loc[~is_shock, "trade_date"].nunique() >= min_dates:
            self.quiet_model = self._make_sub(self.features_quiet)
            sub = df.loc[~is_shock].copy()
            info["quiet"] = (self.quiet_model.cv_fit(sub) if fit_kind == "cv"
                             else self.quiet_model.fit_fast(sub, val_frac=val_frac))
        if is_shock.any() and df.loc[is_shock, "trade_date"].nunique() >= min_dates:
            self.shock_model = self._make_sub(self.features_shock)
            sub = df.loc[is_shock].copy()
            info["shock"] = (self.shock_model.cv_fit(sub) if fit_kind == "cv"
                             else self.shock_model.fit_fast(sub, val_frac=val_frac))
        return info

    def cv_fit(self, df: pd.DataFrame) -> dict:
        return self._split_kwargs(df, fit_kind="cv", val_frac=0.2)

    def fit_fast(self, df: pd.DataFrame, val_frac: float = 0.2) -> dict:
        return self._split_kwargs(df, fit_kind="fast", val_frac=val_frac)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        is_shock = self._regime_mask(df).to_numpy()
        out = np.full(len(df), np.nan, dtype=float)
        if self.quiet_model is not None and (~is_shock).any():
            out[~is_shock] = self.quiet_model.predict(df[~is_shock])
        if self.shock_model is not None and is_shock.any():
            out[is_shock] = self.shock_model.predict(df[is_shock])
        if np.isnan(out).any():
            fallback = self.quiet_model or self.shock_model
            if fallback is not None:
                miss = np.isnan(out)
                out[miss] = fallback.predict(df[miss])
        return out

    def feature_importances(self) -> pd.Series:
        """importances обеих подмоделей с суффиксами `_quiet` / `_shock`.

        Так видно, какая фича работает в каком режиме.
        """
        parts: list[pd.Series] = []
        if self.quiet_model is not None:
            try:
                s = self.quiet_model.feature_importances()
                s.index = [f"{n}_quiet" for n in s.index]
                parts.append(s)
            except Exception:
                pass
        if self.shock_model is not None:
            try:
                s = self.shock_model.feature_importances()
                s.index = [f"{n}_shock" for n in s.index]
                parts.append(s)
            except Exception:
                pass
        if not parts:
            return pd.Series(dtype=float)
        return pd.concat(parts).sort_values(ascending=False)

    def save(self, path: str | Path) -> Path:
        path = Path(path).with_suffix(".cbm")
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.quiet_model is not None:
            self.quiet_model.save(path.with_suffix(".regime_quiet.cbm"))
        if self.shock_model is not None:
            self.shock_model.save(path.with_suffix(".regime_shock.cbm"))
        meta = {
            "kind": "regime_gated",
            "features_quiet": list(self.features_quiet),
            "features_shock": list(self.features_shock),
            "cat_features": list(self.cat_features),
            "threshold_days": int(self.threshold_days),
            "loss_function": self.loss_function or CFG.model.loss_function,
            "eval_metric": self.eval_metric or CFG.model.eval_metric,
            "regime_kind": self.regime_kind,
            "regime_column": self.regime_column,
            "regime_quantile": self.regime_quantile,
            "regime_threshold": self.regime_threshold,
            "learned_threshold": self._learned_threshold,
            "has_quiet": self.quiet_model is not None,
            "has_shock": self.shock_model is not None,
        }
        path.with_suffix(".regime.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RegimeGatedModel":
        path = Path(path).with_suffix(".cbm")
        meta_path = path.with_suffix(".regime.json")
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        m = cls(
            features_quiet=tuple(meta.get("features_quiet", DEFAULT_FEATURES)),
            features_shock=tuple(meta.get("features_shock", DEFAULT_FEATURES + SVI_FEATURES)),
            cat_features=tuple(meta.get("cat_features", ("dow", "is_monday", "is_friday", "is_expiry_week"))),
            threshold_days=int(meta.get("threshold_days", CFG.model.bucket_threshold_days)),
            loss_function=meta.get("loss_function"),
            eval_metric=meta.get("eval_metric"),
            regime_kind=meta.get("regime_kind", "rv5_quantile"),
            regime_column=meta.get("regime_column", "rv_5"),
            regime_quantile=float(meta.get("regime_quantile", 0.70)),
            regime_threshold=meta.get("regime_threshold"),
        )
        m._learned_threshold = meta.get("learned_threshold")
        quiet_path = path.with_suffix(".regime_quiet.cbm")
        shock_path = path.with_suffix(".regime_shock.cbm")
        if quiet_path.with_suffix(".bucket.json").exists():
            m.quiet_model = BucketIVModel.load(quiet_path)
        if shock_path.with_suffix(".bucket.json").exists():
            m.shock_model = BucketIVModel.load(shock_path)
        if m.quiet_model is None and m.shock_model is None:
            raise FileNotFoundError(f"no sub-models found at {quiet_path} / {shock_path}")
        return m


# ---------------------------------------------------------------------------
# Смесь моделей (ансамбль через усреднение предсказаний)
# ---------------------------------------------------------------------------

@dataclass
class BlendedIVModel:
    """Взвешенное среднее двух IV-моделей (например, prod + SVI).

    Идея простая: два разных взгляда на ту же поверхность дают
    взаимокомпенсирующие ошибки, поэтому усреднение их предсказаний
    обычно стабильнее, чем любая по отдельности.

    Реализация: две подмодели (в любых сочетаниях `IVModel`,
    `BucketIVModel`, `RegimeGatedModel`) учатся независимо на тех же
    данных, предсказания усредняются с весом `weight_a` (по умолчанию 0.5).
    """
    model_a: "IVModel | BucketIVModel | RegimeGatedModel"
    model_b: "IVModel | BucketIVModel | RegimeGatedModel"
    weight_a: float = 0.5
    label_a: str = "prod"
    label_b: str = "svi"

    def __post_init__(self) -> None:
        if not (0.0 <= self.weight_a <= 1.0):
            raise ValueError(f"weight_a must be in [0, 1], got {self.weight_a}")

    @property
    def weight_b(self) -> float:
        return 1.0 - self.weight_a

    def cv_fit(self, df: pd.DataFrame) -> dict:
        """Учим обе подмодели независимо на одних и тех же данных."""
        return {
            self.label_a: self.model_a.cv_fit(df),
            self.label_b: self.model_b.cv_fit(df),
        }

    def fit_fast(self, df: pd.DataFrame, val_frac: float = 0.2) -> dict:
        return {
            self.label_a: self.model_a.fit_fast(df, val_frac=val_frac),
            self.label_b: self.model_b.fit_fast(df, val_frac=val_frac),
        }

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        a = np.asarray(self.model_a.predict(df), dtype=float)
        b = np.asarray(self.model_b.predict(df), dtype=float)
        return self.weight_a * a + self.weight_b * b

    def predict_components(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Вернуть предсказания обеих подмоделей + готовую смесь.

        Полезно для диагностики и для последующей калибровки веса по
        режимам без перезапуска подмоделей.
        """
        a = np.asarray(self.model_a.predict(df), dtype=float)
        b = np.asarray(self.model_b.predict(df), dtype=float)
        return {
            self.label_a: a,
            self.label_b: b,
            "blend": self.weight_a * a + self.weight_b * b,
        }

    def feature_importances(self) -> pd.Series:
        """importances обеих подмоделей с суффиксами `_a` / `_b`.

        Подмодели могут использовать разные наборы фичей, поэтому единый
        вектор важностей был бы некорректным.
        """
        parts: list[pd.Series] = []
        for sub, lab in ((self.model_a, self.label_a), (self.model_b, self.label_b)):
            try:
                s = sub.feature_importances()
                s.index = [f"{n}_{lab}" for n in s.index]
                parts.append(s)
            except Exception:
                pass
        if not parts:
            return pd.Series(dtype=float)
        return pd.concat(parts).sort_values(ascending=False)

    # ----- Сохранение/загрузка -----
    # Формат на диске: <path>.a.cbm + <path>.b.cbm + <path>.blend.json с весом
    # и типами подмоделей. Подмодели сохраняют сами себя своим методом save().

    def save(self, path: str | Path) -> Path:
        path = Path(path).with_suffix(".cbm")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model_a.save(path.with_suffix(f".{self.label_a}.cbm"))
        self.model_b.save(path.with_suffix(f".{self.label_b}.cbm"))
        meta = {
            "kind": "blended",
            "weight_a": float(self.weight_a),
            "label_a": self.label_a,
            "label_b": self.label_b,
            "type_a": type(self.model_a).__name__,
            "type_b": type(self.model_b).__name__,
        }
        path.with_suffix(".blend.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "BlendedIVModel":
        path = Path(path).with_suffix(".cbm")
        meta_path = path.with_suffix(".blend.json")
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        label_a = meta.get("label_a", "prod")
        label_b = meta.get("label_b", "svi")
        model_a = load_iv_model(path.with_suffix(f".{label_a}.cbm"))
        model_b = load_iv_model(path.with_suffix(f".{label_b}.cbm"))
        return cls(
            model_a=model_a, model_b=model_b,
            weight_a=float(meta.get("weight_a", 0.5)),
            label_a=label_a, label_b=label_b,
        )


def make_blended_iv_model(
    *,
    weight_a: float = 0.5,
    features_a: tuple[str, ...] = DEFAULT_FEATURES,
    features_b: tuple[str, ...] = DEFAULT_FEATURES + SVI_FEATURES,
    label_a: str = "prod",
    label_b: str = "svi",
    threshold_days: int | None = None,
    loss_function: str | None = None,
    eval_metric: str | None = None,
) -> BlendedIVModel:
    """Удобный конструктор для дефолтной смеси.

    Два BucketIVModel с `Huber:delta=0.05`, порог 30 дней; подмодель A
    использует базовые фичи, подмодель B добавляет параметры SVI.
    """
    th = threshold_days if threshold_days is not None else CFG.model.bucket_threshold_days
    loss = loss_function or CFG.model.loss_function
    metric = eval_metric or CFG.model.eval_metric
    model_a = BucketIVModel(
        features=features_a, threshold_days=th,
        loss_function=loss, eval_metric=metric,
    )
    model_b = BucketIVModel(
        features=features_b, threshold_days=th,
        loss_function=loss, eval_metric=metric,
    )
    return BlendedIVModel(
        model_a=model_a, model_b=model_b, weight_a=weight_a,
        label_a=label_a, label_b=label_b,
    )


def load_iv_model(path: str | Path) -> IVModel | BucketIVModel | RegimeGatedModel | BlendedIVModel:
    """Автоопределение типа модели по файлу.

    Приоритет:
      1. `<path>.blend.json` - BlendedIVModel
      2. `<path>.regime.json` - RegimeGatedModel
      3. `<path>.bucket.json` - BucketIVModel
      4. `<path>.cbm` + `<path>.meta.json` - IVModel
      5. `<path>.short.cbm` / `<path>.long.cbm` - старый формат BucketIVModel
    """
    p = Path(path).with_suffix(".cbm")
    if p.with_suffix(".blend.json").exists():
        return BlendedIVModel.load(p)
    if p.with_suffix(".regime.json").exists():
        return RegimeGatedModel.load(p)
    if p.with_suffix(".bucket.json").exists():
        return BucketIVModel.load(p)
    if p.exists():
        return IVModel.load(p)
    # Запасной вариант: старая раскладка bucket без .bucket.json
    if p.with_suffix(".short.cbm").exists() or p.with_suffix(".long.cbm").exists():
        return BucketIVModel.load(p)
    raise FileNotFoundError(p)


def make_iv_model(**overrides) -> IVModel | BucketIVModel | BlendedIVModel:
    """Фабрика, учитывающая флаги CFG.model.use_per_bucket и use_blend.

    Порядок выбора:
      1. `use_blend=True` → BlendedIVModel (по умолчанию).
      2. `use_per_bucket=True` → BucketIVModel.
      3. иначе → IVModel.
    """
    if CFG.model.use_blend:
        blend_kwargs = {
            "weight_a": CFG.model.blend_weight_a,
            "label_a": CFG.model.blend_label_a,
            "label_b": CFG.model.blend_label_b,
        }
        # Прокидываем явные overrides
        for k in ("weight_a", "label_a", "label_b",
                  "features_a", "features_b", "threshold_days",
                  "loss_function", "eval_metric"):
            if k in overrides:
                blend_kwargs[k] = overrides.pop(k)
        if overrides:
            log.warning("make_iv_model: dropping unrecognised overrides for blend mode: %s",
                        sorted(overrides.keys()))
        return make_blended_iv_model(**blend_kwargs)
    if CFG.model.use_per_bucket:
        return BucketIVModel(**overrides)
    return IVModel(**overrides)
