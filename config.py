"""Единый конфиг для пайплайна прогноза IV по RTS.

Все настройки (пути, гиперпараметры, фичи, CV) собраны здесь. В остальных
модулях импортируется `CFG` и читаются его поля - никаких магических констант
по другим файлам.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Mapping

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class DataConfig:
    underlying_root: str = "RI"            # префикс фьючерсов на индекс RTS (RIH6, RIM6, ...)
    history_years: int = 3
    end_date: date = field(default_factory=date.today)

    iss_base: str = "https://iss.moex.com/iss"
    algopack_base: str = "https://apim.moex.com/iss/datashop/algopack"
    algopack_token_env: str = "ALGOPACK_TOKEN"

    raw_dir: Path = ROOT / "data" / "raw"
    interim_dir: Path = ROOT / "data" / "interim"
    processed_dir: Path = ROOT / "data" / "processed"
    cache_dir: Path = ROOT / "data" / "cache"

    @property
    def start_date(self) -> date:
        return self.end_date - timedelta(days=int(self.history_years * 365.25))

    @property
    def algopack_token(self) -> str | None:
        return os.getenv(self.algopack_token_env)


@dataclass(frozen=True)
class FilterConfig:
    """Фильтры качества/ликвидности по сырым опционам."""
    min_volume: int = 1
    min_open_interest: int = 10
    max_relative_spread: float = 0.25     # (ask - bid) / mid
    min_tau_days: int = 5                  # отбрасываем самые короткие опционы (шум у истечения)
    max_tau_days: int = 270
    abs_moneyness_cap: float = 0.40        # отбрасываем дальние крылья (|ln K/F| > 0.40)


@dataclass(frozen=True)
class FeatureConfig:
    """Настройки расчёта фичей."""
    iv_lags: tuple[int, ...] = (1, 2, 5, 10, 21)
    rv_windows: tuple[int, ...] = (5, 10, 21, 63)
    rv_estimator: str = "garman_klass"     # "close_to_close" | "parkinson" | "garman_klass"
    use_calendar_features: bool = True
    use_term_structure: bool = True
    surface_lag_method: str = "rbf"        # как интерполируем вчерашнюю поверхность: "rbf" | "linear"


@dataclass(frozen=True)
class ModelConfig:
    """Гиперпараметры CatBoost + настройки кросс-валидации."""
    iterations: int = 3000
    learning_rate: float = 0.03
    depth: int = 6
    l2_leaf_reg: float = 3.0
    # Huber устойчивее к выбросам Δlog(IV), чем MSE: редкие большие скачки
    # не утаскивают за собой коэффициенты.
    loss_function: str = "Huber:delta=0.05"
    eval_metric: str = "MAE"
    early_stopping_rounds: int = 200
    random_seed: int = 42

    cv_n_splits: int = 5
    cv_embargo_days: int = 1               # gap между train/val, чтобы не утекли лаги

    # Раздельная модель: одна для коротких опционов (tau < 30 дней),
    # вторая для длинных. У них разная физика - короткие живут гаммой,
    # длинные - уровнем волатильности.
    use_per_bucket: bool = True
    bucket_threshold_days: int = 30

    # Усреднение двух моделей на разных наборах фичей. Снижает дисперсию
    # предсказаний и стабильнее себя ведёт на разных режимах рынка.
    use_blend: bool = True
    blend_weight_a: float = 0.5            # вес первой модели в смеси
    blend_label_a: str = "prod"
    blend_label_b: str = "svi"

    # Монотонные ограничения CatBoost (имя фичи → знак). Пусто по умолчанию:
    # пробовали навешивать +1 на лаги Δlog(IV), но они мало значат, и
    # ограничения только мешали бустингу.
    monotone: Mapping[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    filt: FilterConfig = field(default_factory=FilterConfig)
    feat: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)


CFG = Config()
