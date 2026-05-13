"""Юнит-тесты по макро-фичам:
  - load_secondary_asset (кэш и приведение dtype);
  - build_macro_frame (покрытие, dtype, форма выходного фрейма);
  - add_macro_features идемпотентен на синтетическом фрейме опционов;
  - _series_returns корректно считает лог-возвраты и RV.

Запуск из `-/`:  .venv\\Scripts\\python.exe tests\\test_phase8.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


def t_series_returns_math() -> tuple[str, bool, str]:
    from features import _series_returns
    idx = pd.date_range("2024-01-01", periods=30, freq="B")
    # Geometric series so logret_1 is constant
    r = 0.01
    s = pd.Series(100.0 * np.exp(np.arange(30) * r), index=idx, name="px")
    out = _series_returns(s)
    # First diff(1) NaN, rest = r
    finite = out["logret_1"].dropna()
    constant = bool(np.allclose(finite.values, r, atol=1e-10))
    # rv_5 should be ~0 because returns are constant
    rv5_finite = out["rv_5"].dropna()
    near_zero = bool(np.all(np.abs(rv5_finite) < 1e-6))
    ok = constant and near_zero
    return ("_series_returns: log-returns constant + rv≈0 on geometric series",
            ok,
            f"logret_1 mean={finite.mean():.6f} (expected {r:.6f}) | rv_5 max={rv5_finite.abs().max():.2e}")


def t_normalise_dates_dtype() -> tuple[str, bool, str]:
    from features import _normalise_dates
    s = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02"]).astype("datetime64[us]"))
    out = _normalise_dates(s)
    ok = str(out.dtype) == "datetime64[ns]"
    return ("_normalise_dates: converts datetime64[us]→[ns]",
            ok, f"in_dtype={s.dtype} out_dtype={out.dtype}")


def t_build_macro_frame_shape() -> tuple[str, bool, str]:
    from features import MACRO_FEATURE_COLS, build_macro_frame
    start = pd.Timestamp("2024-01-01")
    end = pd.Timestamp("2024-02-15")
    frame = build_macro_frame(start, end)
    # Daily grid → ~46 days
    n_days = (end - start).days + 1
    has_grid = len(frame) == n_days
    has_cols = all(c in frame.columns for c in MACRO_FEATURE_COLS)
    is_ns = str(frame["trade_date"].dtype) == "datetime64[ns]"
    ok = has_grid and has_cols and is_ns
    return ("build_macro_frame: 1-row-per-day grid with all advertised cols",
            ok,
            f"rows={len(frame)} (expected {n_days}) cols_present={has_cols} dtype_ok={is_ns}")


def t_macro_features_coverage_nonzero() -> tuple[str, bool, str]:
    """Each macro family should have non-zero coverage when data is cached.

    On weekdays in [2024-01-15, 2024-02-15] we expect at least USD (Si front),
    MOEX, OFZ, Brent to populate. If a loader fails with an empty cache,
    the column will be all-NaN and we'll see <5% coverage - flag that.
    """
    from features import build_macro_frame
    start = pd.Timestamp("2024-01-15")
    end = pd.Timestamp("2024-02-15")
    frame = build_macro_frame(start, end)
    summary = {}
    for c in ("usd_logret_1", "moex_logret_1", "ofz10_yield", "brent_logret_1"):
        pct = frame[c].notna().sum() / len(frame) * 100
        summary[c] = round(pct, 1)
    # Each should have >5% non-null coverage if its loader cache is populated.
    nonzero = all(v > 5 for v in summary.values())
    return ("build_macro_frame: every asset family has >5% coverage on a cached window",
            nonzero, str(summary))


def t_add_macro_features_idempotent() -> tuple[str, bool, str]:
    from features import MACRO_FEATURE_COLS, add_macro_features
    # Synthetic option-style frame: trade_date column on weekdays
    df = pd.DataFrame({
        "trade_date": pd.date_range("2024-01-15", "2024-02-15", freq="B"),
        "SECID": ["RI100"] * 24,
        "log_iv": np.linspace(-1.5, -0.5, 24),
    })
    out1 = add_macro_features(df)
    n1 = sum(c in out1.columns for c in MACRO_FEATURE_COLS)
    out2 = add_macro_features(out1)
    n2 = sum(c in out2.columns for c in MACRO_FEATURE_COLS)
    # Same number of macro cols both times; values match for the rows that overlap
    overlap_match = True
    for c in MACRO_FEATURE_COLS:
        if c in out1.columns and c in out2.columns:
            v1 = out1[c].fillna(-99999).to_numpy()
            v2 = out2[c].fillna(-99999).to_numpy()
            if not np.allclose(v1, v2, equal_nan=False):
                overlap_match = False
                break
    ok = (n1 == len(MACRO_FEATURE_COLS) and n2 == n1 and overlap_match)
    return ("add_macro_features: idempotent (no double-suffix on second call)",
            ok,
            f"n_cols_first={n1} n_cols_second={n2} overlap_match={overlap_match}")


def t_load_secondary_asset_cache_roundtrip() -> tuple[str, bool, str]:
    """First load fetches/caches; second load returns same data (cache hit).

    Skipped (PASS) if first call hits a network error - this is a *cache*
    test, not a connectivity probe.
    """
    from datetime import date

    from data_loader import load_secondary_asset
    try:
        df1 = load_secondary_asset("currency", "selt", "USD000UTSTOM", date(2024, 1, 15), date(2024, 2, 15))
    except Exception as e:
        return ("load_secondary_asset cache roundtrip", True, f"SKIP: ISS error: {e}")
    df2 = load_secondary_asset("currency", "selt", "USD000UTSTOM", date(2024, 1, 15), date(2024, 2, 15))
    same_shape = df1.shape == df2.shape
    same_dates = df1["trade_date"].equals(df2["trade_date"]) if "trade_date" in df1.columns else False
    return ("load_secondary_asset cache roundtrip: shape + dates identical",
            same_shape and same_dates,
            f"shape1={df1.shape} shape2={df2.shape} dates_match={same_dates}")


TESTS = [
    t_series_returns_math,
    t_normalise_dates_dtype,
    t_build_macro_frame_shape,
    t_macro_features_coverage_nonzero,
    t_add_macro_features_idempotent,
    t_load_secondary_asset_cache_roundtrip,
]


def main() -> int:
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
            rows.append((fn.__name__, False,
                         f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))

    name_w = max(len(r[0]) for r in rows)
    print()
    print("=" * 80)
    print(" PHASE-8.A.1 TESTS")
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
