"""Базовые тесты на evaluate.py: бутстрэп CI, walk-forward, no-arb-панель.

Гоняем на синтетике - ни сети, ни ISS. Цель - поймать регрессии в
диагностиках, а не валидировать модель.

Запуск из `-/`:  .venv\\Scripts\\python.exe tests\\test_evaluate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


def t_bootstrap_skill_ci_brackets_point() -> tuple[str, bool, str]:
    """Point estimate must lie inside the bootstrap CI on a non-degenerate sample."""
    from evaluate import bootstrap_skill_ci

    rng = np.random.default_rng(0)
    n_dates = 60
    rows = []
    for d in pd.date_range("2025-01-01", periods=n_dates, freq="B"):
        for _ in range(15):
            y = rng.normal(0, 0.05)
            yhat = 0.5 * y + rng.normal(0, 0.03)  # better than persistence
            rows.append({"trade_date": d, "target_dlog_iv": y, "pred_dlog_iv": yhat,
                          "log_iv": rng.normal(-1.4, 0.2)})
    df = pd.DataFrame(rows)
    ci = bootstrap_skill_ci(df, n_resamples=300, seed=1)
    pt = ci["skill_point"]
    ok = ci["skill_ci_low"] <= pt <= ci["skill_ci_high"]
    return ("bootstrap CI brackets point", ok,
            f"point={pt:.3f} ci=[{ci['skill_ci_low']:.3f}, {ci['skill_ci_high']:.3f}] n_dates={ci['n_dates']}")


def t_walk_forward_by_year_splits_correctly() -> tuple[str, bool, str]:
    from evaluate import walk_forward_by_year

    rng = np.random.default_rng(0)
    rows = []
    for d in pd.date_range("2024-01-01", periods=500, freq="B"):
        y = rng.normal(0, 0.05)
        rows.append({"trade_date": d, "target_dlog_iv": y, "pred_dlog_iv": rng.normal(0, 0.04)})
    df = pd.DataFrame(rows)
    wf = walk_forward_by_year(df)
    years = sorted(wf["year"].unique().tolist())
    expected = sorted(pd.to_datetime(df["trade_date"]).dt.year.unique().tolist())
    ok = years == expected and {"rmse_model", "rmse_persistence", "skill_pct"}.issubset(wf.columns)
    return ("walk-forward year split", ok, f"years={years}")


def t_no_arb_panel_clean_surface() -> tuple[str, bool, str]:
    """A flat synthetic surface (constant IV) should violate nothing."""
    from evaluate import no_arb_panel

    rng = np.random.default_rng(0)
    rows = []
    F = 100_000.0
    expiries = pd.to_datetime(["2025-02-15", "2025-04-15", "2025-07-15"])
    for d in pd.date_range("2025-01-02", periods=10, freq="B"):
        for exp in expiries:
            tau = max((exp - d).days, 5) / 365.0
            for m in np.linspace(-0.25, 0.25, 12):
                K = F * np.exp(m)
                rows.append({
                    "trade_date": d, "opt_expiry": exp, "F": F, "K": K,
                    "m": m, "tau": tau, "log_iv": np.log(0.30),
                    "target_dlog_iv": 0.0,
                    "pred_dlog_iv": 0.0,  # predicts same vol next day
                })
    df = pd.DataFrame(rows)
    panel = no_arb_panel(df, n_strikes=11, m_grid=(-0.20, 0.20))
    # Flat IV → small butterfly violation rate (some numeric noise on edges OK).
    ok = panel["butterfly_rate"] < 0.05 and panel["wing_rate"] == 0.0 and panel["butterfly_n"] > 0
    return ("no-arb panel on flat surface", ok,
            f"butterfly={panel['butterfly_rate']:.3%} calendar={panel['calendar_rate']:.3%} wing={panel['wing_rate']:.3%}")


def t_stress_test_split_buckets() -> tuple[str, bool, str]:
    """Stress test should detect a synthetic regime where shock days are harder."""
    from evaluate import stress_test_skill

    rng = np.random.default_rng(0)
    rows = []
    for i, d in enumerate(pd.date_range("2025-01-01", periods=80, freq="B")):
        # every 10th day is a "shock" - realized move ~0.20, model has no edge
        is_shock = (i % 10 == 0)
        for _ in range(20):
            y = rng.normal(0.20 if is_shock else 0.0, 0.02)
            yhat = (rng.normal(0.0, 0.02) if is_shock
                    else 0.5 * y + rng.normal(0, 0.01))
            rows.append({"trade_date": d, "target_dlog_iv": y, "pred_dlog_iv": yhat})
    df = pd.DataFrame(rows)
    out = stress_test_skill(df, threshold=0.10)
    ok = (
        out["shock"]["n"] > 0 and out["quiet"]["n"] > 0
        and out["shock"]["dates"] >= 5  # 8 shock days in 80
        and out["quiet"]["skill_pct"] > out["shock"]["skill_pct"]  # quiet is easier
    )
    return ("stress test split", ok,
            f"shock skill={out['shock']['skill_pct']:+.1f}% (n={out['shock']['n']}); "
            f"quiet skill={out['quiet']['skill_pct']:+.1f}% (n={out['quiet']['n']})")


def t_mean_abs_shap_returns_per_feature() -> tuple[str, bool, str]:
    """Train a tiny CatBoost on synthetic data and check SHAP magnitudes line up."""
    from catboost import CatBoostRegressor
    from evaluate import mean_abs_shap

    rng = np.random.default_rng(0)
    n = 500
    X = pd.DataFrame({
        "strong": rng.normal(0, 1, size=n),
        "weak": rng.normal(0, 1, size=n),
        "noise": rng.normal(0, 1, size=n),
    })
    y = 2.0 * X["strong"] + 0.1 * X["weak"] + rng.normal(0, 0.1, size=n)

    est = CatBoostRegressor(iterations=200, depth=4, verbose=False, allow_writing_files=False)
    est.fit(X, y)
    shap = mean_abs_shap(est, X)
    ok = (
        list(shap.index)[0] == "strong"
        and shap["strong"] > shap["weak"] > shap["noise"]
        and shap.size == 3
    )
    return ("mean |SHAP| ranks by impact", ok, f"order={list(shap.index)} values={dict(round(shap, 4))}")


TESTS = [
    t_bootstrap_skill_ci_brackets_point,
    t_walk_forward_by_year_splits_correctly,
    t_no_arb_panel_clean_surface,
    t_stress_test_split_buckets,
    t_mean_abs_shap_returns_per_feature,
]


def main() -> int:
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
    print(" EVALUATE TESTS")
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
