# Карта файлов проекта

Что делает каждый файл репозитория. Ниже - построчная разметка
по конкретным модулям.

## Корень - pipeline и ядро модели

| файл | назначение |
| --- | --- |
| `config.py` | Один dataclass `CFG`: пути, окно дат, hyper'ы CatBoost, monotone constraints, CV-настройки. Все модули читают атрибуты, констант в других местах не держим. |
| `black76.py` | Black-76 для маржируемых опционов FORTS (Asay-1982): цены call/put по `F, K, σ, τ` и инверсия IV через Brent. Без discount factor - для futures-style margining он сокращается. |
| `surface.py` | Класс `Surface`: интерполяция дневной IV-поверхности в координатах `(m, τ)`. Linear через Delaunay по умолчанию, RBF опционально. Используется для построения lag-фичи (`IV_{t-1}^{interp}` в координатах сегодняшней точки). |
| `data_loader.py` | Клиенты MOEX ISS (public, без токена) и ALGOPACK (Bearer). Качают опционы, фьючерсы, super-candles, security metadata, кросс-ассеты (USD/Si, Brent, MOEX index, OFZ10y). Все ответы парсятся через cursor-пагинацию и кэшируются в parquet под `data/cache/`. |
| `features.py` | Feature engineering. От сырых строк ISS → `F_t` для каждого опциона по expiry, `m = ln K/F`, `τ`, инверсия IV, фильтры ликвидности из `CFG.filt`, RV-предикторы, lag-IV из surface, фичи microstructure фьючей, опциональные macro-фичи. Target: `Δlog(IV)_{t+1} = log(IV_{t+1}) − log(IV_t)` для того же SECID. |
| `model.py` | CatBoost обёртки: `IVModel` (single), `BucketIVModel` (gamma <30d / vega ≥30d), `BlendedIVModel` (50/50 prod+SVI - текущий ship default), `QuantileEnsemble` (q10/q50/q90 интервалы), `DateExpandingSplit` (CV-сплиттер по датам с embargo), `make_iv_model` factory, `load_iv_model` auto-dispatch при загрузке. |
| `evaluate.py` | Метрики и baseline'ы: bucketed RMSE, persistence baseline, EWMA, `bootstrap_skill_ci` (resample по торговым дням), `walk_forward_by_year`, `no_arb_panel` (butterfly/calendar/wing), `stress_test_skill` (shock vs quiet), `isotonic_calendar_clip` для post-process. |
| `pipeline.py` | End-to-end оркестрация: загрузка → features → train → predict → report. Пишет `reports/current/{evaluation.md,evaluation.json,oos_predictions.parquet,feature_importance.png}` и сохраняет модель в `models/`. CLI: `--days N`, `--start`, `--end`, `--blend`, `--feature-cache`. |
| `metrics.py` | Чисто торговые метрики: Sharpe, Sortino, Calmar, max DD, profit factor, hit rate, edge, per-regime breakdown. Используется backtest'ом и UI. |
| `strategy.py` | Торговые стратегии поверх предсказаний модели. ABC + `TopKRotation` (Phase-6 default: каждый день top-K по `|pred|`, sign(pred) → side, equal vega-weight, hold 1d). Pure-функция, тот же код для backtest и для live. |
| `backtest.py` | `BacktestEngine`: читает `oos_predictions.parquet`, считает vega-weighted P&L, применяет cost model, агрегирует по дням/регионам. Учитывает `n_contracts = weight / vega_per_contract` чтобы deep-OTM и ATM трейды масштабировались одинаково. |
| `svi.py` | Параметрический SVI (Gatheral raw form): `w(k) = a + b(ρ(k−m) + √((k−m)² + σ²))`, fit per (date, expiry). Используется как источник 8 фичей (`svi_b, rho, sigma, atm_var, left_wing, right_wing, skew, min_var`) для SVI sub-модели в blend. |
| `sde.py` | Tier-3 5.16 - closed-form cross-asset SDE: VAR(1) на векторе `(atm_log_iv, term_slope, usd_logret, brent_logret, moex_logret, ofz10_dyield)`. Альтернатива к macro-как-flat-features (которые ломают quiet bucket). Standalone level-only слабый; полезен в blend `prod_sde_75_25` где даёт +1.40pp на quiet за -0.39pp на headline. |
| `requirements.txt` | Pinned зависимости: catboost, pandas, numpy, scipy, requests, python-dotenv, fastapi, uvicorn, streamlit, plotly, matplotlib, pyarrow. |
| `README.md` | Обзор: target, источники данных, layout, setup, branch policy. |
| `NEXT_STEPS.md` | Текущий план фаз (Phase-1..Phase-8.X) с verdict'ами по каждой суб-гипотезе. Источник истины по «что делаем дальше». |
| `FILES.md` | Этот файл. |

## scripts/ - одноразовые ранеры

Каждый скрипт изолирован, читает кэшированные артефакты, пишет в `reports/<phase>/`.

| скрипт | что делает |
| --- | --- |
| `prefetch.py` | Параллельный warm-up ISS кэша (4-8 worker'ов, adaptive backoff на 429/5xx). Идемпотентен - пропускает уже скачанное, пустые торговые дни помечает `.empty`. Полный год = ~52с на тёплом кэше. |
| `refresh_and_train.py` | Nightly cron: prefetch trailing window → опциональный retrain на `--retrain-weekday` → атомарная публикация `models/` + `reports/current/`. Старые отчёты архивируются под `reports/_history/<run_ts>/`. |
| `experiments.py` | Phase-4 experiment runner: загружает данные один раз, прогоняет именованные эксперименты (feature set / loss / per-bucket). Пишет `reports/experiments_phase4.json`. |
| `summarize_experiments.py` | Рендер `experiments_phase4.json` в markdown comparison таблицу. |
| `diagnose.py` | Post-run диагностика: bootstrap CI cross-check, walk-forward, stress-test split, no-arb panel, mean \|SHAP\|. Декаплирован от pipeline.py - можно крутить пороги без retrain'а. |
| `daily_brief.py` | Ежедневный brief: top movers, per-τ-bucket dispersion, опциональные intervals из quantile ensemble, heatmap PNG. Алёрты через `--alert-threshold` для пайпа в Slack/TG. |
| `backtest_cli.py` | Phase-6 backtest CLI: читает `oos_predictions.parquet`, гоняет `BacktestEngine`, пишет полный отчёт под `reports/backtest/{run_ts}/` (daily_pnl, trades, metrics, cost_sweep, summary). |
| `validate_bucket_20d.py` | cv_fit-валидация 20d threshold (Phase-5 5.2 кандидат). Прогоняет honest OOS-протокол с `BucketIVModel(threshold_days=20)`. |
| `validate_tier3_cv_fit.py` | cv_fit harness для Tier-3 feature sets. Все кандидаты обязаны пройти honest cv_fit на полном окне перед flip CFG default. |
| `validate_cross_asset_sde.py` | cv_fit для Tier-3 5.16 cross-asset SDE: 4 варианта (prod baseline, standalone SDE, blend 50/50, blend 75/25). |
| `diagnose_pareto_break.py` | Phase-7 7.1: эмпирическая декомпозиция «откуда берётся quiet-collapse» у 20d/cubic/SVI кандидатов. Per-regime калибровка, pred-magnitude shift, per-day skill stability, residual ACF. |
| `diagnose_regime_ensemble.py` | Phase-7 7.2b: predict-only regime routing на cached OOS preds (без retrain'а). 30+ blend-вариантов scan'ятся за минуты. |
| `diagnose_macro_3way_blend.py` | Phase-8.A.1.g: macro как 3rd predict-only blend component поверх prod+svi. 38 вариантов через grid + NNLS-optimal upper bound. |
| `diagnose_tau_cutoff_cv_fit.py` | Phase-8 8.A.2: honest cv_fit для τ-cutoff (train-time фильтр `τ ≥ N`). Меряет настоящий impact (не eval-time иллюзию). |
| `diagnose_tau_microstructure.py` | Phase-8 8.A.2: per-τ-bin диагностика (n_rows, RMSE, noise floor, residual ACF) на cached blend preds - без retrain'а. |
| `diagnose_tau_per_component.py` | Phase-8 8.A.2 supplementary: где prod vs SVI лучше в τ-пространстве. Готовит ground для tau-conditional blend weight. |
| `diagnose_tau_weighted_cv_fit.py` | Phase-8 8.A.2: τ-tapered sample-weight cv_fit (linear/quad taper) - пытается сохранить training dataset shape вместо binary cut. |
| `backtest_vega_only.py` | Phase-8.B.3: τ-cutoff sweep (≥30/45/60/90d) на blend OOS preds с cost-sensitivity. Тест гипотезы «vega-only разблокирует Phase-6». |
| `backtest_vega_only_robustness.py` | Phase-8.B.3 robustness: daily-PnL bootstrap Sharpe, per-year breakdown. Проверка sample-size fragility headline-числа. |
| `backtest_vega_only_threshold_sweep.py` | Phase-8.B.3.b: sweep `min_abs_pred` × `k` для vega-only. Bootstrap edge_per_trade (sample-size-robust at N=50+). |
| `probe_iss_orderbook.py` | Phase-8.B.1.a: probe MOEX ISS на наличие public bid-ask endpoint'ов (orderbook/trades/quotes) для опционов. |
| `snapshot_iss_options_marketdata.py` | Phase-8.B.1.b: snapshot ISS marketdata table, анализ распределения half-spread'ов на RI опционах. |
| `check_macro_iss_coverage.py` | Phase-8.A.1.a: ISS coverage probe для macro кандидатов (USD/Si, MOEX, OFZ10y, Brent) - какие имеют чистую дневную историю на окне 2024-01-01..now. |
| `smoke_blend_consumers.py` | Phase-8.S1 smoke: проверка что после blend prod-run работают consumer'ы - `load_iv_model` auto-dispatch, `service/app.py /health`, `daily_brief.py`, `ui/app.py` import. |
| `_augment_cache_macro.py` | In-place добавление macro-колонок в `features_full.parquet`. Идемпотентен (skip если `usd_logret_1` уже есть). Экономит ~10 мин full rebuild. |
| `_augment_cache_svi.py` | In-place добавление SVI-колонок в `features_full.parquet`. Fit SVI per (date, expiry), записывает обратно. Идемпотентен. |

## service/ - production API

| файл | назначение |
| --- | --- |
| `service/app.py` | FastAPI сервис: `/health`, `/forecast/{date}`, `/forecast/{date}/intervals`, `/diagnose/{date}/top-movers`, `/reload`. Модель грузится один раз при старте, 180-day rolling cache window так что запросы не бьют в ISS. POST `/reload` позволяет cron'у поменять бинарник без bouncing worker'а. |
| `service/__init__.py` | Пустой, делает service пакетом. |

## ui/ - Streamlit dashboard

| файл | назначение |
| --- | --- |
| `ui/app.py` | 4-табовый Streamlit dashboard: Live trades (top-K на выбранную дату, ходит в service/app.py), Backtest (equity + drawdown overlay), Metrics (Sharpe/Sortino/edge cards + per-regime/bucket breakdown), Trade journal (sortable trade table). Запуск: `streamlit run ui/app.py --server.port 8501`. |

## tests/ - лёгкие проверки (не pytest)

Каждый тест возвращает (name, ok, detail) и main печатает summary. Запуск из `-/`.

| тест | покрытие |
| --- | --- |
| `tests/test_smoke.py` | Math sanity (Black-76 roundtrip, put-call parity, no-arb rejection), ISS public reach (options+futures+pagination), ALGOPACK token presence, surface fit. |
| `tests/test_pipeline_short.py` | End-to-end pipeline на ~3 месяца ISS-данных. Сборка features, CV-fit CatBoost, печать метрик + baseline'ов. |
| `tests/test_evaluate.py` | Bootstrap CI, walk-forward, no-arb panel - на синтетике, без сети. Ловит регрессии в диагностике. |
| `tests/test_phase5.py` | PAV monotone, isotonic_calendar_clip, IVModel/BucketIVModel save/load roundtrip, QuantileEnsemble fit/predict/calibration, load_iv_model auto-dispatch. |
| `tests/test_phase6.py` | attach_vega положителен на ATM, TopKRotation respects k и min_abs_pred, sign(pred)=side, BacktestEngine gross/cost математика. |
| `tests/test_phase8.py` | load_secondary_asset cache + dtype, build_macro_frame coverage, add_macro_features idempotency, `_series_returns` math. |
| `tests/test_sde.py` | Unit-тесты для CrossAssetSDEModel (Tier-3 5.16). |

## Каталоги без исходников

| каталог | содержимое |
| --- | --- |
| `data/cache/` | Parquet-кэш ISS/ALGOPACK ответов. Gitignored. |
| `models/` | Сохранённые CatBoost бинарники (`*.cbm`), `MODEL_CARD.md`, `_archive/` для rollback'а старых prod-моделей. |
| `reports/current/` | Последний production-run: `evaluation.{md,json}`, `oos_predictions.parquet`, `feature_importance.png`, `diagnose.{md,json}`. |
| `reports/phase4..phase8/` | Снимки экспериментов конкретной фазы - JSON/MD для апельсин-к-апельсин сравнений. |
| `reports/_cache/` | Закэшированный feature frame (`features_full.parquet`). |
| `reports/_history/` | Архив `reports/current/` со старых runs (rolling 7 days). |
| `reports/backtest/{run_ts}/` | Полный backtest report: daily_pnl, trades, metrics, cost_sweep, summary. |
| `reports/daily/` | Ежедневные brief'ы из `daily_brief.py`. |
| `logs/` | Логи pipeline / prefetch / cron runs. |
