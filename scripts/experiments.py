"""Прогон ablation-экспериментов на едином датасете.

Один раз грузим ISS, один раз строим фрейм фичей, потом крутим список
именованных экспериментов. У каждого:
  - свой набор фичей (подмножество доступных колонок);
  - своя loss-функция (например, "RMSE" или "Quantile:alpha=0.5");
  - опциональный per-tau split (короткие <30d vs длинные ≥30d).

По каждому считаем: точечный skill + бутстрэп CI, долю календарных
нарушений, разбивку на шок/тихо, топ-5 SHAP. Все результаты складываются
в один JSON для сравнения.

Запуск:

    .venv\\Scripts\\python.exe scripts\\experiments.py \\
        --start 2024-01-01 --end 2026-05-02
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402
from data_loader import load_futures, load_options_chain, validate_chronology  # noqa: E402
from evaluate import (  # noqa: E402
    bootstrap_skill_ci,
    evaluate,
    isotonic_calendar_clip,
    no_arb_panel,
    stress_test_skill,
    walk_forward_by_year,
)
from features import build_dataset  # noqa: E402
from model import (  # noqa: E402
    CUBIC_SMILE_FEATURES,
    CYCLE_FEATURES,
    DEFAULT_FEATURES,
    DateExpandingSplit,
    IVModel,
    MACRO_FEATURES,
    MACRO_FEATURES_FULL,
    REGIME_FEATURES,
    SVI_FEATURES,
    SVI_FEATURES_FULL,
    TARGET_COL,
    TRADESTATS_FEATURES,
    TRADESTATS_RAW_FEATURES,
    TRADESTATS_Z_FEATURES,
)


log = logging.getLogger("experiments")


# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------

# Бейзлайн - дефолтный набор фичей. Все остальные эксперименты сравниваются
# с ним напрямую, поэтому изменения интерпретируются как delta к baseline.
BASELINE_FEATURES = tuple(DEFAULT_FEATURES)

# Drop the calendar proxies (`is_friday`, `is_monday`, `dow`) when we want to
# *replace* them with cycle-day physics - the test of A is whether physical
# cycle features carry the same edge alone.
CALENDAR_PROXIES = ("dow", "is_monday", "is_friday")


def _without(features: tuple[str, ...], drop: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f for f in features if f not in drop)


EXPERIMENTS: list[dict] = [
    {
        "name": "baseline",
        "features": BASELINE_FEATURES,
        "loss": None,
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Текущее ship-состояние: календарные прокси + кроссы по m",
    },
    # A: physical cycle features ADDED to the baseline (proxies kept).
    {
        "name": "A_cycle_added",
        "features": BASELINE_FEATURES + CYCLE_FEATURES,
        "loss": None,
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Hypothesis A: cycle-day physics (days_since/to_3rd_thu, cycle_phase, sin/cos) added on top of baseline",
    },
    # A': physical cycle features REPLACING the proxies. The cleaner test.
    {
        "name": "A_cycle_replace",
        "features": _without(BASELINE_FEATURES, CALENDAR_PROXIES) + CYCLE_FEATURES,
        "loss": None,
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Hypothesis A': replace dow/is_monday/is_friday with cycle physics",
    },
    # C: extra sin/cos already inside CYCLE_FEATURES - A_cycle_added covers it.
    # Run the linear (since/to_next/phase) variant alone to isolate added value
    # from the trig encoding.
    {
        "name": "C_cycle_no_trig",
        "features": BASELINE_FEATURES
        + tuple(f for f in CYCLE_FEATURES if not f.startswith("cycle_sin") and not f.startswith("cycle_cos")),
        "loss": None,
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Hypothesis C control: cycle-day features WITHOUT sin/cos encoding",
    },
    # E: regime ratio features.
    {
        "name": "E_regime_ratio",
        "features": BASELINE_FEATURES + REGIME_FEATURES,
        "loss": None,
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Hypothesis E: rv_5/rv_63 ratio + diff as regime feature",
    },
    # B: quantile-loss training (median).
    {
        "name": "B_quantile_loss",
        "features": BASELINE_FEATURES,
        "loss": "Quantile:alpha=0.5",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Hypothesis B: Quantile:alpha=0.5 loss (median Δlog_iv)",
    },
    # D: isotonic calendar-arb post-process applied to baseline predictions.
    {
        "name": "D_iso_postproc",
        "features": BASELINE_FEATURES,
        "loss": None,
        "per_bucket": False,
        "isotonic_post": True,
        "note": "Hypothesis D: isotonic calendar-arb projection on baseline OOS preds",
    },
    # F: per-bucket model (gamma <30d, vega ≥30d).
    {
        "name": "F_per_bucket",
        "features": BASELINE_FEATURES,
        "loss": None,
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Hypothesis F: per-bucket CatBoost (τ<30d gamma vs τ≥30d vega)",
    },
    # Combinations of the winners (B is unambiguous; F is marginal; cycle features
    # MAY help once they no longer compete with the RMSE→quantile shift).
    {
        "name": "BF_quantile_per_bucket",
        "features": BASELINE_FEATURES,
        "loss": "Quantile:alpha=0.5",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Combo: quantile loss + per-bucket model",
    },
    {
        "name": "BC_quantile_cycle_no_trig",
        "features": BASELINE_FEATURES + tuple(
            f for f in CYCLE_FEATURES if f not in ("cycle_sin", "cycle_cos")
        ),
        "loss": "Quantile:alpha=0.5",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Combo: quantile loss + linear cycle features",
    },
    {
        "name": "BFC_all_winners",
        "features": BASELINE_FEATURES + tuple(
            f for f in CYCLE_FEATURES if f not in ("cycle_sin", "cycle_cos")
        ),
        "loss": "Quantile:alpha=0.5",
        "per_bucket": True,
        "isotonic_post": True,
        "note": "Combo: quantile + per-bucket + linear cycle + isotonic post",
    },
    # Sweep the quantile alpha to make sure 0.5 is the sweet spot.
    {
        "name": "B_q03",
        "features": BASELINE_FEATURES,
        "loss": "Quantile:alpha=0.3",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Quantile loss alpha=0.3 (lower-tail)",
    },
    {
        "name": "B_q07",
        "features": BASELINE_FEATURES,
        "loss": "Quantile:alpha=0.7",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Quantile loss alpha=0.7 (upper-tail)",
    },
    # Try MAE - close cousin of quantile-0.5, sometimes faster to converge in CatBoost.
    {
        "name": "B_mae",
        "features": BASELINE_FEATURES,
        "loss": "MAE",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "MAE loss",
    },
    # Huber loss - RMSE in the middle, MAE in the tails (try delta=0.05, 0.1).
    {
        "name": "B_huber_005",
        "features": BASELINE_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Huber loss δ=0.05",
    },
    {
        "name": "B_huber_010",
        "features": BASELINE_FEATURES,
        "loss": "Huber:delta=0.10",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Huber loss δ=0.10",
    },
    {
        "name": "B_huber_002",
        "features": BASELINE_FEATURES,
        "loss": "Huber:delta=0.02",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Huber loss δ=0.02",
    },
    # Combinations of Huber with per-bucket / cycle to find a balanced winner.
    {
        "name": "Huber_per_bucket",
        "features": BASELINE_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Huber δ=0.05 + per-bucket",
    },
    {
        "name": "Huber_cycle",
        "features": BASELINE_FEATURES + tuple(
            f for f in CYCLE_FEATURES if f not in ("cycle_sin", "cycle_cos")
        ),
        "loss": "Huber:delta=0.05",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Huber δ=0.05 + linear cycle features",
    },
    # Quantile + Huber comparison at finer resolution.
    {
        "name": "B_huber_003",
        "features": BASELINE_FEATURES,
        "loss": "Huber:delta=0.03",
        "per_bucket": False,
        "isotonic_post": False,
        "note": "Huber loss δ=0.03",
    },
    # Final candidate: Huber + per-bucket + linear cycle features.
    {
        "name": "Huber_per_bucket_cycle",
        "features": BASELINE_FEATURES + tuple(
            f for f in CYCLE_FEATURES if f not in ("cycle_sin", "cycle_cos")
        ),
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Huber δ=0.05 + per-bucket + linear cycle features",
    },
    {
        "name": "Huber_per_bucket_010",
        "features": BASELINE_FEATURES,
        "loss": "Huber:delta=0.10",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Huber δ=0.10 + per-bucket",
    },
    # Try MAE + per-bucket (functionally equal to quantile-0.5 + per-bucket).
    {
        "name": "MAE_per_bucket",
        "features": BASELINE_FEATURES,
        "loss": "MAE",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "MAE + per-bucket",
    },
    # Кубическая улыбка: `m_cubed`, `m²×atm`, `m²×term`. Расширение
    # квадратичного компонента; тестируем на раздельной модели - улыбка
    # больше всего «живёт» в коротком ведре.
    {
        "name": "5_1_cubic_smile_per_bucket",
        "features": BASELINE_FEATURES + CUBIC_SMILE_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Кубическая улыбка (m³, m²×atm, m²×term) поверх Huber+per-bucket",
    },
    # Развёртка порога раздельной модели: 20d / 45d. Записи здесь - заглушки,
    # фактический threshold подменяется через override CFG.
    {
        "name": "5_2_bucket_20d",
        "features": BASELINE_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "bucket_threshold_days": 20,
        "isotonic_post": False,
        "note": "Граница bucket 20d (дефолт 30d)",
    },
    {
        "name": "5_2_bucket_45d",
        "features": BASELINE_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "bucket_threshold_days": 45,
        "isotonic_post": False,
        "note": "Граница bucket 45d (дефолт 30d)",
    },
    # Платные tradestats ALGOPACK: знаковый дисбаланс, доля покупок, эффективный
    # спрэд (bps), внутридневной прирост OI и 21d z-скоры ликвидности.
    # Включаем per-bucket - сигнал должен жить в коротких опционах.
    {
        "name": "5_14_tradestats_per_bucket",
        "features": BASELINE_FEATURES + TRADESTATS_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Платные ALGOPACK tradestats (кураторский набор) поверх Huber+per-bucket",
    },
    {
        "name": "5_14_tradestats_full_per_bucket",
        "features": BASELINE_FEATURES + TRADESTATS_RAW_FEATURES + TRADESTATS_Z_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Все tradestats (raw + z) - контроль с переусложнением",
    },
    {
        "name": "5_14_tradestats_only_imbalance",
        "features": BASELINE_FEATURES + (
            "ts_disb_w_mean", "ts_disb_abs_mean",
            "ts_buy_share_val", "ts_disb_w_mean_z",
        ),
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Минимальный набор tradestats - только дисбаланс и доля покупок",
    },
    # SVI-параметры улыбки. По 5 параметров + производные (atm_var, wings, skew)
    # на каждом срезе (date, expiry). Структурно правильная альтернатива
    # дискриминативным кроссам по m.
    {
        "name": "5_13_svi_per_bucket",
        "features": BASELINE_FEATURES + SVI_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Параметры SVI (кураторский набор) поверх Huber+per-bucket",
    },
    {
        "name": "5_13_svi_full_per_bucket",
        "features": BASELINE_FEATURES + SVI_FEATURES_FULL,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Полный SVI: сырые параметры + производные - контроль",
    },
    # Combo: tradestats + SVI together. The two come from orthogonal sources
    # (order-flow vs. parametric smile), so combined gain ≈ sum of marginals
    # only if they're truly independent. Worth measuring directly.
    {
        "name": "5_combo_ts_svi_per_bucket",
        "features": BASELINE_FEATURES + TRADESTATS_FEATURES + SVI_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Комбо: tradestats + SVI поверх Huber+per-bucket",
    },
    # Макро/кросс-активные смоук-тесты. Baseline + дневные макро-фичи (USD/RUB,
    # MOEX, ОФЗ 10y, Brent). Ставка на ортогональный источник данных -
    # надеемся, что остатки моделей будут декоррелированы.
    {
        "name": "8_A_1d_macro_curated_pb30d",
        "features": BASELINE_FEATURES + MACRO_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Кураторский макро (USD rv/ret, MOEX rv/ret, OFZ y, Brent ret/rv) поверх Huber+pb30d",
    },
    {
        "name": "8_A_1d_macro_full_pb30d",
        "features": BASELINE_FEATURES + MACRO_FEATURES_FULL,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Полный макро (USD/MOEX/OFZ/Brent log-returns 1/5/21d + rv 5/21d) поверх Huber+pb30d",
    },
    {
        "name": "8_A_1d_macro_usd_only_pb30d",
        "features": BASELINE_FEATURES + ("usd_logret_1", "usd_logret_5", "usd_rv_5"),
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Только USD/RUB (3 фичи) - минимальный смоук на ортогональной оси",
    },
    {
        "name": "8_A_1d_macro_curated_combo_svi_pb30d",
        "features": BASELINE_FEATURES + MACRO_FEATURES + SVI_FEATURES,
        "loss": "Huber:delta=0.05",
        "per_bucket": True,
        "isotonic_post": False,
        "note": "Комбо: кураторский макро + SVI поверх Huber+pb30d",
    },
]


# ---------------------------------------------------------------------------
# Reusable OOS predictor (re-trains per CV fold on the train slice)
# ---------------------------------------------------------------------------

def _eval_metric_for(loss: str | None) -> str | None:
    """Pick a single-scalar eval metric compatible with the chosen loss.

    CatBoost insists eval_metric matches the loss family for early-stop
    monitoring. RMSE / Quantile / MAE / Huber all work with MAE as a generic
    "smaller-is-better" surrogate; we use MAE for non-RMSE losses.
    """
    if loss is None or loss == "RMSE":
        return None
    return "MAE"


def _oos_predict(
    df: pd.DataFrame,
    features: tuple[str, ...],
    loss: str | None,
    per_bucket: bool,
    bucket_threshold_days: int = 30,
) -> pd.DataFrame:
    """Concat OOS predictions across CV folds. Same protocol as pipeline.oos_predictions."""
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    splitter = DateExpandingSplit()

    parts: list[pd.DataFrame] = []
    for fold, (tr, va) in enumerate(splitter.split(df)):
        if per_bucket:
            preds_va = _fit_predict_per_bucket(
                df, tr, va, features=features, loss=loss,
                bucket_threshold_days=bucket_threshold_days,
            )
        else:
            m = IVModel(
                features=features,
                loss_function=loss,
                eval_metric=_eval_metric_for(loss),
            )
            m.fit_fast(df.iloc[tr].copy())
            preds_va = m.predict(df.iloc[va])

        sub = df.iloc[va].copy()
        sub["pred_dlog_iv"] = preds_va
        sub["fold"] = fold
        parts.append(sub)
        log.info("oos fold %d: n=%d", fold, len(sub))
    return pd.concat(parts, ignore_index=True)


def _fit_predict_per_bucket(
    df: pd.DataFrame,
    tr: np.ndarray,
    va: np.ndarray,
    features: tuple[str, ...],
    loss: str | None,
    bucket_threshold_days: int = 30,
) -> np.ndarray:
    """Fit two CatBoosts (τ<threshold, τ≥threshold) on `tr` and predict `va`.

    The split happens *inside* the train slice so each bucket's CV is honest.
    Predictions on the validation slice are joined back in original order.
    """
    train_df = df.iloc[tr].copy()
    val_df = df.iloc[va].copy()

    is_short_tr = (train_df["tau"] * 365.0) < bucket_threshold_days
    is_short_va = (val_df["tau"] * 365.0) < bucket_threshold_days

    eval_metric = "MAE" if loss and loss.startswith("Quantile") else None

    short_train = train_df[is_short_tr]
    long_train = train_df[~is_short_tr]

    pred_va = np.full(len(val_df), np.nan, dtype=float)

    min_dates_for_fast = 4
    if len(short_train) > 0 and short_train["trade_date"].nunique() >= min_dates_for_fast:
        m_short = IVModel(features=features, loss_function=loss, eval_metric=eval_metric)
        m_short.fit_fast(short_train)
        if is_short_va.any():
            pred_va[is_short_va.values] = m_short.predict(val_df[is_short_va])

    if len(long_train) > 0 and long_train["trade_date"].nunique() >= min_dates_for_fast:
        m_long = IVModel(features=features, loss_function=loss, eval_metric=eval_metric)
        m_long.fit_fast(long_train)
        if (~is_short_va).any():
            pred_va[(~is_short_va).values] = m_long.predict(val_df[~is_short_va])

    # Fallback: if a bucket has too few train dates, fall back to a single model
    if np.isnan(pred_va).any():
        m_all = IVModel(features=features, loss_function=loss, eval_metric=eval_metric)
        m_all.fit_fast(train_df)
        miss = np.isnan(pred_va)
        pred_va[miss] = m_all.predict(val_df[miss])

    return pred_va


# ---------------------------------------------------------------------------
# Reporting per experiment
# ---------------------------------------------------------------------------

def _summarise(df_oos: pd.DataFrame, pred_col: str = "pred_dlog_iv") -> dict:
    rep = evaluate(df_oos, pred_col=pred_col)
    skill = 1.0 - rep.overall["rmse_dlog_iv"] / max(rep.baselines["persistence_rmse"], 1e-12)
    ci = bootstrap_skill_ci(df_oos, pred_col=pred_col)
    arb = no_arb_panel(df_oos, pred_col=pred_col)
    stress = stress_test_skill(df_oos, pred_col=pred_col)
    wf = walk_forward_by_year(df_oos, pred_col=pred_col)

    # Per-bucket skill (gamma vs vega) - useful for hypothesis F evaluation.
    out = df_oos.copy()
    is_short = (out["tau"] * 365.0) < 30
    bucket = {}
    for label, mask in (("short_lt30", is_short), ("long_ge30", ~is_short)):
        sub = out[mask]
        if sub.empty:
            bucket[label] = {"n": 0}
            continue
        y = sub[TARGET_COL].to_numpy()
        yhat = sub[pred_col].to_numpy()
        mask_finite = np.isfinite(y) & np.isfinite(yhat)
        rmse_m = float(np.sqrt(np.mean((y[mask_finite] - yhat[mask_finite]) ** 2)))
        rmse_p = float(np.sqrt(np.mean(y[mask_finite] ** 2)))
        bucket[label] = {
            "n": int(len(sub)),
            "rmse_model": rmse_m,
            "rmse_persistence": rmse_p,
            "skill_pct": (1.0 - rmse_m / rmse_p) * 100.0 if rmse_p > 0 else float("nan"),
        }

    return {
        "rmse_model": rep.overall["rmse_dlog_iv"],
        "rmse_persistence": rep.baselines["persistence_rmse"],
        "skill_pct": skill * 100.0,
        "skill_ci_low_pct": ci["skill_ci_low"] * 100.0,
        "skill_ci_high_pct": ci["skill_ci_high"] * 100.0,
        "calendar_rate_pct": arb["calendar_rate"] * 100.0,
        "butterfly_rate_pct": arb["butterfly_rate"] * 100.0,
        "wing_rate_pct": arb["wing_rate"] * 100.0,
        "shock_skill_pct": stress["shock"].get("skill_pct", float("nan")),
        "shock_n_dates": stress["shock"].get("dates", 0),
        "quiet_skill_pct": stress["quiet"].get("skill_pct", float("nan")),
        "quiet_n_dates": stress["quiet"].get("dates", 0),
        "walk_forward": wf.to_dict(orient="records") if not wf.empty else [],
        "per_bucket": bucket,
    }


def _run_experiment(df: pd.DataFrame, exp: dict) -> dict:
    log.info("=== %s ===  %s", exp["name"], exp["note"])
    t0 = time.time()
    df_oos = _oos_predict(
        df,
        features=tuple(f for f in exp["features"] if f in df.columns),
        loss=exp["loss"],
        per_bucket=exp["per_bucket"],
        bucket_threshold_days=int(exp.get("bucket_threshold_days", 30)),
    )

    base_summary = _summarise(df_oos, pred_col="pred_dlog_iv")
    summary = {
        "name": exp["name"],
        "note": exp["note"],
        "n_rows_oos": int(len(df_oos)),
        "n_dates_oos": int(df_oos["trade_date"].nunique()),
        "loss": exp["loss"] or "RMSE",
        "per_bucket": exp["per_bucket"],
        "n_features": len(exp["features"]),
        "elapsed_sec": time.time() - t0,
        **base_summary,
    }

    if exp["isotonic_post"]:
        df_iso = isotonic_calendar_clip(df_oos)
        iso_summary = _summarise(df_iso, pred_col="pred_dlog_iv_iso")
        summary["isotonic"] = iso_summary

    log.info(
        "  skill=%+.2f%% CI [%+.2f, %+.2f]  cal=%.2f%%  shock=%+.2f%% quiet=%+.2f%%",
        summary["skill_pct"], summary["skill_ci_low_pct"], summary["skill_ci_high_pct"],
        summary["calendar_rate_pct"], summary["shock_skill_pct"], summary["quiet_skill_pct"],
    )
    return summary


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    p = argparse.ArgumentParser()
    p.add_argument("--start", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(), default=None)
    p.add_argument("--end", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(), default=None)
    p.add_argument("--days", type=int, default=None)
    p.add_argument("--only", type=str, default=None,
                   help="comma-separated list of experiment names to run; default = all")
    p.add_argument("--out", type=str, default="reports/phase4/experiments_phase4.json")
    p.add_argument("--feature-cache", type=str, default="reports/_cache/features_full.parquet",
                   help="cache the feature frame so re-runs don't re-build it")
    args = p.parse_args()

    end = args.end or CFG.data.end_date
    start = args.start
    if args.days is not None:
        start = end - timedelta(days=args.days)
    start = start or CFG.data.start_date

    cache_path = ROOT / args.feature_cache
    if cache_path.exists():
        log.info("loading cached feature frame: %s", cache_path)
        df = pd.read_parquet(cache_path)
        # filter window in case cache is wider
        d = pd.to_datetime(df["trade_date"])
        df = df[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].reset_index(drop=True)
    else:
        log.info("loading ISS %s..%s", start, end)
        options, opt_stats = load_options_chain(start, end)
        futures, fut_stats = load_futures(start, end)
        log.info("options: %s | futures: %s", opt_stats, fut_stats)
        validate_chronology(options)
        validate_chronology(futures)
        df = build_dataset(options, futures)
        log.info("feature frame: rows=%d, dates=%d", len(df), df["trade_date"].nunique())
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        log.info("cached feature frame -> %s", cache_path)

    df = df.dropna(subset=[TARGET_COL])
    log.info("after target dropna: rows=%d, dates=%d", len(df), df["trade_date"].nunique())

    only = set(args.only.split(",")) if args.only else None
    experiments = [e for e in EXPERIMENTS if (only is None or e["name"] in only)]
    log.info("running %d experiments: %s", len(experiments), [e["name"] for e in experiments])

    out_summaries: list[dict] = []
    for exp in experiments:
        try:
            summary = _run_experiment(df, exp)
        except Exception as e:
            log.exception("experiment %s failed: %s", exp["name"], e)
            summary = {"name": exp["name"], "error": str(e)}
        out_summaries.append(summary)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "n_rows": int(len(df)),
        "n_dates": int(df["trade_date"].nunique()),
        "experiments": out_summaries,
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    log.info("wrote experiment summary -> %s", out_path)
    print(json.dumps(payload, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
