"""Юнит-тесты на CrossAssetSDEModel.

Запуск из `-/`:
 .venv\\Scripts\\python.exe tests\\test_sde.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import json
import tempfile

import numpy as np
import pandas as pd


def _synthetic_state_df(
 n_dates: int = 200,
 seed: int = 42,
 rho: float = 0.6,
 n_rows_per_date: int = 8,
) -> pd.DataFrame:
 """VAR(1)-ish synthetic frame with a known coupling.

 Two of the macro components Granger-cause atm_log_iv via Phi[atm, j] ≠ 0,
 so a correctly-fit CrossAssetSDEModel should recover non-trivial off-
 diagonal entries.
 """
 rng = np.random.default_rng(seed)
 cols = ("atm_log_iv", "term_slope", "usd_logret_1", "brent_logret_1",
 "moex_logret_1", "ofz10_dyield_1")
 d = len(cols)
 Phi_true = np.eye(d) * rho
 # Couple usd → atm and brent → atm (so feature_importances ranks them above zero)
 Phi_true[0, 2] = 0.25
 Phi_true[0, 3] = -0.15
 z = np.zeros(d)
 rows: list[dict] = []
 dates = pd.date_range("2024-01-02", periods=n_dates, freq="B")
 for d_t in dates:
 eps = rng.normal(scale=0.02, size=d)
 z = Phi_true @ z + eps
 # Broadcast state to multiple per-date rows (simulating the option frame)
 for k in range(n_rows_per_date):
 row = {"trade_date": d_t, "SECID": f"FAKE{k:02d}"}
 for j, c in enumerate(cols):
 row[c] = z[j]
 rows.append(row)
 df = pd.DataFrame(rows)
 return df


def t_var1_recovers_self_coupling() -> tuple[str, bool, str]:
 from sde import CrossAssetSDEModel

 df = _synthetic_state_df(n_dates=300, seed=1, rho=0.7, n_rows_per_date=4)
 m = CrossAssetSDEModel(ridge_lambda=1e-6, standardise=True)
 m.cv_fit(df)

 # The diagonal coupling should be close to rho=0.7 (in z-scored space the
 # AR(1) coefficient is preserved up to scale), and the macro→atm cells
 # should be non-trivial relative to a noise floor.
 diag = float(m.phi_[0, 0])
 self_coupling_strong = diag > 0.4
 cross = float(np.abs(m.phi_[0, 2]) + np.abs(m.phi_[0, 3]))
 cross_present = cross > 0.05
 ok = self_coupling_strong and cross_present
 return ("CrossAssetSDE: VAR(1) recovers self-coupling and cross-coupling on synthetic data",
 ok,
 f"phi[atm,atm]={diag:.3f} (>0.4?) cross |usd|+|brent|={cross:.3f} (>0.05?)")


def t_predict_shape_and_per_date_constant() -> tuple[str, bool, str]:
 """All rows on the same date should get the same broadcast prediction."""
 from sde import CrossAssetSDEModel

 df = _synthetic_state_df(n_dates=120, seed=2, n_rows_per_date=6)
 m = CrossAssetSDEModel(ridge_lambda=1e-3)
 m.cv_fit(df)
 pred = m.predict(df)

 shape_ok = pred.shape == (len(df),)
 # Pull predictions at a single date - they should all be identical
 sample_date = df["trade_date"].iloc[10 * 6]
 mask = df["trade_date"] == sample_date
 same = bool(np.allclose(pred[mask], pred[mask][0]))
 ok = shape_ok and same
 return ("CrossAssetSDE: predict broadcasts a single d_atm to every per-date row",
 ok,
 f"pred.shape={pred.shape} same_per_date={same} sample_pred={pred[mask][0]:.5f}")


def t_predict_handles_nan_state() -> tuple[str, bool, str]:
 """Missing state values should be filled with mu (centred → 0 contribution)."""
 from sde import CrossAssetSDEModel

 df = _synthetic_state_df(n_dates=200, seed=3, n_rows_per_date=4)
 m = CrossAssetSDEModel()
 m.cv_fit(df)

 # Inject NaN into a non-target state column
 eval_df = df.copy()
 eval_df.loc[eval_df.index[:50], "usd_logret_1"] = np.nan
 eval_df.loc[eval_df.index[50:100], "brent_logret_1"] = np.nan

 pred = m.predict(eval_df)
 finite = bool(np.isfinite(pred).all())
 return ("CrossAssetSDE: predict tolerates NaNs in state columns (fill-with-mu)",
 finite,
 f"finite={finite} n_pred={len(pred)} any_nan_in_pred={np.isnan(pred).any()}")


def t_save_load_round_trip() -> tuple[str, bool, str]:
 from sde import CrossAssetSDEModel
 from model import load_iv_model

 df = _synthetic_state_df(n_dates=150, seed=4, n_rows_per_date=3)
 m = CrossAssetSDEModel()
 m.cv_fit(df)
 pred_before = m.predict(df)

 with tempfile.TemporaryDirectory() as tmpd:
 path = Path(tmpd) / "test_sde.cbm"
 m.save(path)
 meta = path.with_suffix(".crossasset_sde.json")
 meta_exists = meta.exists()
 # Auto-dispatch via load_iv_model
 m2 = load_iv_model(path)
 same_kind = isinstance(m2, CrossAssetSDEModel)
 pred_after = m2.predict(df)
 same_pred = bool(np.allclose(pred_before, pred_after, atol=1e-12))
 ok = meta_exists and same_kind and same_pred
 return ("CrossAssetSDE: save/load round-trip preserves predictions",
 ok,
 f"meta={meta_exists} kind_ok={same_kind} pred_eq={same_pred}")


def t_no_lookahead_in_predict() -> tuple[str, bool, str]:
 """Fit on first 100 dates, predict on last 50 - fit must not use future state."""
 from sde import CrossAssetSDEModel

 df = _synthetic_state_df(n_dates=200, seed=5, n_rows_per_date=4)
 cutoff = df["trade_date"].sort_values().unique()[100]
 train = df[df["trade_date"] < cutoff].copy()
 test = df[df["trade_date"] >= cutoff].copy()

 m = CrossAssetSDEModel()
 info = m.cv_fit(train)
 n_train_dates = info["fit_info"]["n_train_dates"]
 pred_test = m.predict(test)
 train_dates_correct = n_train_dates == train["trade_date"].nunique()
 pred_finite = bool(np.isfinite(pred_test).all())
 ok = train_dates_correct and pred_finite
 return ("CrossAssetSDE: fit uses only train-slice dates; predict on later dates is finite",
 ok,
 f"n_train_dates={n_train_dates}, train_unique_dates={train['trade_date'].nunique()}, "
 f"pred_test_finite={pred_finite}")


def t_blend_with_bucket_model() -> tuple[str, bool, str]:
 """CrossAssetSDEModel slots into BlendedIVModel.predict path."""
 import json as _json
 from model import (
 BlendedIVModel, BucketIVModel, DEFAULT_FEATURES, load_iv_model,
 make_sde_blend_model,
 )
 from sde import CrossAssetSDEModel

 df = _synthetic_state_df(n_dates=140, seed=6, n_rows_per_date=4)
 # Synth target: 1-step-ahead d_atm_log_iv per (date, SECID)
 df = df.sort_values(["SECID", "trade_date"]).reset_index(drop=True)
 df["target_dlog_iv"] = df.groupby("SECID")["atm_log_iv"].shift(-1) - df["atm_log_iv"]
 # Also synth tau / m so BucketIVModel has something to split on
 rng = np.random.default_rng(7)
 df["tau"] = rng.uniform(0.05, 0.6, len(df))
 df["m"] = rng.uniform(-0.3, 0.3, len(df))
 df["log_iv_lag"] = df["atm_log_iv"] + rng.normal(scale=0.01, size=len(df))
 for c in ("dlog_iv_lag1", "dlog_iv_lag2", "dlog_iv_lag5", "dlog_iv_lag10",
 "dlog_iv_lag21", "skew_proxy", "kurt_proxy",
 "m_x_atm", "m_x_term", "m_squared", "rv_5", "rv_10", "rv_21",
 "rv_63", "fut_ret1", "fut_ret_oc", "fut_range",
 "fut_oi_chg", "fut_volume_z", "fut_numtrades_z",
 "days_to_expiry"):
 df[c] = rng.normal(scale=0.05, size=len(df))
 df["dow"] = (pd.to_datetime(df["trade_date"]).dt.dayofweek).astype(int)
 df["is_monday"] = (df["dow"] == 0).astype(int)
 df["is_friday"] = (df["dow"] == 4).astype(int)
 df["is_expiry_week"] = 0

 df_fit = df.dropna(subset=["target_dlog_iv"]).reset_index(drop=True)
 blend = make_sde_blend_model(weight_a=0.5)
 blend.cv_fit(df_fit)
 pred = blend.predict(df_fit)
 shape_ok = pred.shape == (len(df_fit),)

 # Save / round-trip
 with tempfile.TemporaryDirectory() as tmpd:
 path = Path(tmpd) / "blend_sde.cbm"
 blend.save(path)
 # Files we expect on disk:
 meta_blend = path.with_suffix(".blend.json").exists()
 sub_a_bucket = path.with_suffix(".prod.bucket.json").exists()
 sub_b_sde = path.with_suffix(".sde.crossasset_sde.json").exists()
 loaded = load_iv_model(path)
 same_kind = isinstance(loaded, BlendedIVModel)
 sub_b_kind = isinstance(loaded.model_b, CrossAssetSDEModel)
 pred2 = loaded.predict(df_fit)
 # CatBoost predictions can micro-vary across reload, but the Δ should be tiny
 close = bool(np.allclose(pred, pred2, atol=1e-6))
 ok = (shape_ok and meta_blend and sub_a_bucket and sub_b_sde
 and same_kind and sub_b_kind and close)
 return ("CrossAssetSDE: BlendedIVModel(prod, sde) cv_fit + predict + save/load works",
 ok,
 f"shape_ok={shape_ok} blend_json={meta_blend} sub_bucket={sub_a_bucket} "
 f"sub_sde={sub_b_sde} kind_ok={same_kind and sub_b_kind} close={close}")


def main() -> int:
 tests = [
 t_var1_recovers_self_coupling,
 t_predict_shape_and_per_date_constant,
 t_predict_handles_nan_state,
 t_save_load_round_trip,
 t_no_lookahead_in_predict,
 t_blend_with_bucket_model,
 ]
 passed = 0
 for fn in tests:
 try:
 name, ok, detail = fn()
 except Exception as exc:
 name, ok, detail = (fn.__name__, False, f"EXCEPTION: {exc}")
 status = "PASS" if ok else "FAIL"
 print(f"[{status}] {name} -- {detail}")
 passed += int(bool(ok))
 print(f"\n{passed}/{len(tests)} passed")
 return 0 if passed == len(tests) else 1


if __name__ == "__main__":
 sys.exit(main())
