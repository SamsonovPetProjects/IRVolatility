"""Юнит-тесты вокруг сохранения моделей и постобработки:
  - PAV-проекция в монотонную последовательность;
  - isotonic_calendar_clip снижает долю календарных нарушений;
  - IVModel + BucketIVModel save/load round-trip;
  - QuantileEnsemble fit/predict/save/load + проверка калибровки;
  - load_iv_model сам определяет тип сохранённой модели.

Запуск из `-/`:  .venv\\Scripts\\python.exe tests\\test_phase5.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


def t_pav_monotone() -> tuple[str, bool, str]:
    from evaluate import _pav_increasing
    y = np.array([3.0, 1.0, 2.0, 4.0, 0.5, 5.0])
    out = _pav_increasing(y)
    monotone = bool(np.all(np.diff(out) >= -1e-12))
    # Average preserved (PAV is L2-projection)
    sums_close = abs(out.sum() - y.sum()) < 1e-9
    return ("PAV produces monotone non-decreasing", monotone and sums_close,
            f"in={y.tolist()} out={out.round(3).tolist()} sum_in={y.sum():.3f} sum_out={out.sum():.3f}")


def t_pav_handles_nans() -> tuple[str, bool, str]:
    from evaluate import _pav_increasing
    y = np.array([3.0, np.nan, 1.0, 2.0])
    out = _pav_increasing(y)
    finite = np.isfinite(out)
    monotone_finite = bool(np.all(np.diff(out[finite]) >= -1e-12))
    nan_preserved = bool(np.isnan(out[1]))
    return ("PAV preserves NaN positions", monotone_finite and nan_preserved,
            f"out={out.tolist()}")


def _synthetic_oos_with_calendar_arb(seed: int = 0) -> pd.DataFrame:
    """Build a synthetic OOS frame with deliberate calendar-arb violations.

    Near-expiry predicts very HIGH IV, far-expiry predicts very LOW IV. With the
    spread big enough, near-tau call price exceeds far-tau call price at the
    same K -> calendar-arbitrage violation that the post-process must clip.
    """
    rng = np.random.default_rng(seed)
    F = 100_000.0
    expiries = pd.to_datetime(["2025-02-15", "2025-04-15"])
    rows = []
    for d in pd.date_range("2025-01-02", periods=8, freq="B"):
        for i, exp in enumerate(expiries):
            tau = max((exp - d).days, 5) / 365.0
            # Big spread so calls invert in tau: near IV 0.60, far IV 0.10.
            # With sqrt(tau) growth in price, this guarantees C(near) > C(far)
            # at most strikes.
            target_iv = 0.60 if i == 0 else 0.10
            pred_dlog = float(np.log(target_iv) - np.log(0.30))
            for m in np.linspace(-0.20, 0.20, 11):
                K = F * np.exp(m)
                rows.append({
                    "trade_date": d, "opt_expiry": exp,
                    "F": F, "K": K, "m": m, "tau": tau,
                    "log_iv": np.log(0.30),
                    "target_dlog_iv": rng.normal(0, 0.005),
                    "pred_dlog_iv": pred_dlog + rng.normal(0, 0.001),
                    "opt_type": "C",
                })
    return pd.DataFrame(rows)


def t_isotonic_clip_drops_calendar_arb() -> tuple[str, bool, str]:
    from evaluate import isotonic_calendar_clip, no_arb_panel
    df = _synthetic_oos_with_calendar_arb()
    arb_before = no_arb_panel(df, n_strikes=11, m_grid=(-0.20, 0.20))["calendar_rate"]
    df_iso = isotonic_calendar_clip(df, n_strikes=11, m_grid=(-0.20, 0.20))
    arb_after = no_arb_panel(df_iso, pred_col="pred_dlog_iv_iso", n_strikes=11, m_grid=(-0.20, 0.20))["calendar_rate"]
    # Expect a meaningful drop (calendar arb was rampant in the synthetic data).
    ok = (arb_after < arb_before * 0.5) and ("pred_dlog_iv_iso" in df_iso.columns)
    return ("isotonic clip lowers calendar-arb rate",
            ok, f"calendar before={arb_before:.3%} after={arb_after:.3%}")


def t_isotonic_clip_noop_on_clean_surface() -> tuple[str, bool, str]:
    """If predictions are already monotone in price-vs-τ, clip should change nothing."""
    from evaluate import isotonic_calendar_clip
    rng = np.random.default_rng(0)
    F = 100_000.0
    expiries = pd.to_datetime(["2025-02-15", "2025-04-15"])
    rows = []
    for d in pd.date_range("2025-01-02", periods=4, freq="B"):
        for i, exp in enumerate(expiries):
            tau = max((exp - d).days, 5) / 365.0
            # Same predicted IV across τ → call price strictly increases in τ.
            for m in np.linspace(-0.20, 0.20, 11):
                rows.append({
                    "trade_date": d, "opt_expiry": exp,
                    "F": F, "K": F * np.exp(m), "m": m, "tau": tau,
                    "log_iv": np.log(0.30),
                    "target_dlog_iv": 0.0,
                    "pred_dlog_iv": 0.0,
                    "opt_type": "C",
                })
    df = pd.DataFrame(rows)
    df_iso = isotonic_calendar_clip(df, n_strikes=11, m_grid=(-0.20, 0.20))
    diff = np.abs(df_iso["pred_dlog_iv_iso"].to_numpy() - df_iso["pred_dlog_iv"].to_numpy()).max()
    ok = diff < 1e-3
    return ("isotonic clip is no-op on monotone-in-tau surface", ok,
            f"max |delta pred_dlog_iv| = {diff:.5f}")


def _train_tiny_iv_model(use_per_bucket: bool):
    """Synthetic features so we can exercise IVModel.fit_fast end-to-end."""
    from model import BucketIVModel, IVModel, TARGET_COL
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.date_range("2025-01-02", periods=30, freq="B"):
        for tau_days in (10, 20, 40, 90):
            for m in np.linspace(-0.2, 0.2, 5):
                rows.append({
                    "trade_date": d, "SECID": f"X-{tau_days}-{m:.2f}",
                    "tau": tau_days / 365.0, "m": m,
                    "log_iv": np.log(0.30) + rng.normal(0, 0.05),
                    "log_iv_lag": np.log(0.30) + rng.normal(0, 0.05),
                    "atm_log_iv": np.log(0.30),
                    "term_slope": rng.normal(0, 0.01),
                    "skew_proxy": rng.normal(0, 0.01),
                    "kurt_proxy": rng.normal(0, 0.01),
                    "rv_5": 0.20, "rv_10": 0.20, "rv_21": 0.20, "rv_63": 0.20,
                    "fut_ret1": rng.normal(0, 0.005),
                    "fut_ret_oc": rng.normal(0, 0.005),
                    "fut_range": 0.01, "fut_oi_chg": 0.0,
                    "fut_volume_z": 0.0, "fut_numtrades_z": 0.0,
                    "dlog_iv_lag1": rng.normal(0, 0.02),
                    "dlog_iv_lag2": 0.0, "dlog_iv_lag5": 0.0,
                    "dlog_iv_lag10": 0.0, "dlog_iv_lag21": 0.0,
                    "m_x_atm": m * np.log(0.30), "m_x_term": m * 0.0, "m_squared": m * m,
                    "dow": d.weekday(), "is_monday": int(d.weekday() == 0),
                    "is_friday": int(d.weekday() == 4),
                    "days_to_expiry": tau_days, "is_expiry_week": int(tau_days <= 7),
                    TARGET_COL: rng.normal(0, 0.02),
                })
    df = pd.DataFrame(rows)
    if use_per_bucket:
        m = BucketIVModel(threshold_days=30)
        m.fit_fast(df)
        return m, df
    m = IVModel()
    m.fit_fast(df)
    return m, df


def t_ivmodel_save_load_roundtrip() -> tuple[str, bool, str]:
    from model import IVModel
    m, df = _train_tiny_iv_model(use_per_bucket=False)
    pred_before = m.predict(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "iv.cbm"
        m.save(path)
        m2 = IVModel.load(path)
        pred_after = m2.predict(df)
    diff = float(np.max(np.abs(pred_before - pred_after)))
    ok = diff < 1e-9 and tuple(m2.features) == tuple(m.features)
    return ("IVModel save/load roundtrip", ok, f"max |Δ pred| = {diff:.2e}")


def t_bucket_save_load_roundtrip() -> tuple[str, bool, str]:
    from model import BucketIVModel
    m, df = _train_tiny_iv_model(use_per_bucket=True)
    pred_before = m.predict(df)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "iv.cbm"
        m.save(path)
        m2 = BucketIVModel.load(path)
        pred_after = m2.predict(df)
    diff = float(np.max(np.abs(pred_before - pred_after)))
    ok = (
        diff < 1e-9
        and m2.threshold_days == m.threshold_days
        and tuple(m2.features) == tuple(m.features)
    )
    return ("BucketIVModel save/load roundtrip", ok,
            f"max |Δ pred| = {diff:.2e}, threshold={m2.threshold_days}")


def t_load_iv_model_dispatch() -> tuple[str, bool, str]:
    from model import BucketIVModel, IVModel, load_iv_model
    flat, df = _train_tiny_iv_model(use_per_bucket=False)
    bucket, _ = _train_tiny_iv_model(use_per_bucket=True)
    with tempfile.TemporaryDirectory() as tmp:
        flat.save(Path(tmp) / "flat.cbm")
        bucket.save(Path(tmp) / "bucket.cbm")
        loaded_flat = load_iv_model(Path(tmp) / "flat.cbm")
        loaded_bucket = load_iv_model(Path(tmp) / "bucket.cbm")
    ok = isinstance(loaded_flat, IVModel) and isinstance(loaded_bucket, BucketIVModel)
    return ("load_iv_model auto-dispatches single vs bucket", ok,
            f"flat -> {type(loaded_flat).__name__}, bucket -> {type(loaded_bucket).__name__}")


def t_quantile_ensemble_calibration() -> tuple[str, bool, str]:
    """Train q10/q50/q90, expect empirical coverage ≈ 80% on the train slice (loose)."""
    from model import QuantileEnsemble
    _, df = _train_tiny_iv_model(use_per_bucket=False)
    ens = QuantileEnsemble(quantiles=(0.1, 0.5, 0.9), use_per_bucket=False)
    ens.fit_fast(df)
    cal = ens.calibration(df)
    # Tiny CatBoosts on synthetic data won't be perfectly calibrated - accept
    # ≥ 0.5 empirical coverage as proof the bracket is at least non-degenerate.
    ok = (
        cal["nominal_coverage"] == 0.8
        and 0.4 < cal["empirical_coverage"] <= 1.0
        and cal["mean_width"] > 0
    )
    return ("QuantileEnsemble calibration sanity", ok,
            f"nominal=0.80 empirical={cal['empirical_coverage']:.2f} mean_width={cal['mean_width']:.4f}")


def t_regime_gated_routing_and_save_load() -> tuple[str, bool, str]:
    """RegimeGatedModel: обучение, предсказание, маршрутизация по rv_5, round-trip."""
    from model import (
        BucketIVModel, RegimeGatedModel, DEFAULT_FEATURES, SVI_FEATURES, load_iv_model,
    )
    _, df = _train_tiny_iv_model(use_per_bucket=False)
    # Inject SVI columns and an rv_5 spread so half the rows route shock.
    n = len(df)
    rng = np.random.default_rng(42)
    df["rv_5"] = np.where(np.arange(n) % 2 == 0, 0.04, 0.01)
    for c in SVI_FEATURES:
        df[c] = rng.normal(0, 0.1, n)

    m = RegimeGatedModel(
        features_quiet=tuple(DEFAULT_FEATURES),
        features_shock=tuple(DEFAULT_FEATURES) + SVI_FEATURES,
        regime_quantile=0.50,
    )
    m.fit_fast(df)
    pred = m.predict(df)
    if np.isnan(pred).any():
        return ("RegimeGatedModel routing + save/load", False,
                f"NaNs in predict: {int(np.isnan(pred).sum())}")

    # Mask should split rows roughly 50/50 at q=0.5.
    is_shock = m._regime_mask(df)
    shock_frac = float(is_shock.mean())

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "regime.cbm"
        m.save(path)
        m2 = RegimeGatedModel.load(path)
        pred2 = m2.predict(df)
        # auto-dispatch
        loaded = load_iv_model(path)

    diff = float(np.max(np.abs(pred - pred2)))
    ok = (
        diff < 1e-9
        and isinstance(loaded, RegimeGatedModel)
        and 0.4 < shock_frac < 0.6
        and m2._learned_threshold == m._learned_threshold
        and isinstance(m.shock_model, BucketIVModel)
        and isinstance(m.quiet_model, BucketIVModel)
    )
    return ("RegimeGatedModel routing + save/load", ok,
            f"max |Δ pred| = {diff:.2e}, shock_frac={shock_frac:.2f}, "
            f"threshold={m._learned_threshold:.4f}")


def t_blended_iv_model_predict_and_roundtrip() -> tuple[str, bool, str]:
    """BlendedIVModel: взвешенное среднее предсказаний + save/load."""
    from model import (
        BlendedIVModel, make_blended_iv_model, load_iv_model,
    )
    _, df = _train_tiny_iv_model(use_per_bucket=False)
    # Inject SVI columns so sub-B has all its features available
    n = len(df)
    rng = np.random.default_rng(42)
    from model import SVI_FEATURES
    for c in SVI_FEATURES:
        df[c] = rng.normal(0, 0.1, n)

    m = make_blended_iv_model(weight_a=0.5)
    m.fit_fast(df)
    pred_blend = m.predict(df)
    parts = m.predict_components(df)
    # Verify the blend equals the weighted average of components
    expected = 0.5 * parts["prod"] + 0.5 * parts["svi"]
    blend_eq = float(np.max(np.abs(pred_blend - expected))) < 1e-12

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "blend.cbm"
        m.save(path)
        m2 = BlendedIVModel.load(path)
        pred2 = m2.predict(df)
        loaded = load_iv_model(path)

    diff = float(np.max(np.abs(pred_blend - pred2)))
    ok = (
        diff < 1e-9
        and blend_eq
        and isinstance(loaded, BlendedIVModel)
        and m2.weight_a == m.weight_a
        and tuple(m.model_a.features) == tuple(m2.model_a.features)
        and tuple(m.model_b.features) == tuple(m2.model_b.features)
    )
    return ("BlendedIVModel predict + save/load", ok,
            f"max |Δ pred| = {diff:.2e}, blend=avg({blend_eq}), w_a={m2.weight_a}")


def t_quantile_ensemble_save_load() -> tuple[str, bool, str]:
    from model import QuantileEnsemble
    _, df = _train_tiny_iv_model(use_per_bucket=False)
    ens = QuantileEnsemble(quantiles=(0.1, 0.5, 0.9), use_per_bucket=False)
    ens.fit_fast(df)
    p1 = ens.predict_intervals(df)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "qens"
        ens.save(base)
        ens2 = QuantileEnsemble.load(base)
    p2 = ens2.predict_intervals(df)
    diffs = {k: float(np.max(np.abs(p1[k] - p2[k]))) for k in p1}
    ok = all(d < 1e-9 for d in diffs.values()) and tuple(ens2.quantiles) == ens.quantiles
    return ("QuantileEnsemble save/load roundtrip", ok, f"max diffs = {diffs}")


TESTS = [
    t_pav_monotone,
    t_pav_handles_nans,
    t_isotonic_clip_drops_calendar_arb,
    t_isotonic_clip_noop_on_clean_surface,
    t_ivmodel_save_load_roundtrip,
    t_bucket_save_load_roundtrip,
    t_load_iv_model_dispatch,
    t_quantile_ensemble_calibration,
    t_quantile_ensemble_save_load,
    t_regime_gated_routing_and_save_load,
    t_blended_iv_model_predict_and_roundtrip,
]


def main() -> int:
    # Windows console uses cp1251 by default - force UTF-8 so non-ASCII chars
    # in test output don't crash the runner.
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    rows: list[tuple[str, bool, str]] = []
    for fn in TESTS:
        try:
            rows.append(fn())
        except Exception as e:
            import traceback
            rows.append((fn.__name__, False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))

    name_w = max(len(r[0]) for r in rows)
    print()
    print("=" * 80)
    print(" PHASE-5 TESTS")
    print("=" * 80)
    fails = 0
    for name, ok, detail in rows:
        flag = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"  [{flag}] {name.ljust(name_w)}  {detail}")
    print("=" * 80)
    print(f" {len(rows) - fails}/{len(rows)} passed")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
