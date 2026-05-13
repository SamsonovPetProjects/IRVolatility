"""Юнит-тесты стратегии, бектеста и метрик на синтетике:

  1. attach_vega даёт положительную вегу для ATM-строк;
  2. TopKRotation честно ограничивает k и фильтрует |pred| ниже порога;
  3. side = sign(pred);
  4. BacktestEngine даёт положительный gross, когда реализация совпадает с прогнозом;
  5. costs линейно зависят от half_spread;
  6. Sharpe > 0 на заведомо «выигрышном» синтетическом потоке и ≈0 на шуме;
  7. max-drawdown совпадает с заранее построенной кривой equity;
  8. разбивка по режимам шок/тихо правильно классифицирует дни;
  9. cost_sweep монотонно убывает по half_spread.

Запуск из `-/`:  .venv\\Scripts\\python.exe tests\\test_phase6.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _synthetic_predictions(
    n_dates: int = 30,
    n_secids: int = 25,
    seed: int = 0,
    pred_skill: float = 1.0,
    sigma_realized: float = 0.05,
) -> pd.DataFrame:
    """Build a synthetic OOS-predictions frame.

    Each (date, SECID) row gets:
      - F = 100_000 (constant for simplicity)
      - K spread across the moneyness range
      - log_iv from a per-SECID baseline + small noise
      - target_dlog_iv = pred * pred_skill + noise(σ=sigma_realized)
    With pred_skill = 1.0 and sigma_realized = 0 → predictions perfectly
    realized. With sigma_realized > 0 → noisy but unbiased.
    """
    rng = np.random.default_rng(seed)
    F = 100_000.0
    base_dt = pd.Timestamp("2025-01-02")
    dates = pd.date_range(base_dt, periods=n_dates, freq="B")
    rows = []
    secids = [f"SYN{ix:03d}" for ix in range(n_secids)]
    Ks = np.linspace(85_000, 115_000, n_secids).round(0)
    taus = np.linspace(20.0, 90.0, n_secids) / 365.0
    for d in dates:
        preds = rng.normal(0.0, 0.05, size=n_secids)
        for i, secid in enumerate(secids):
            K = float(Ks[i])
            tau = float(taus[i])
            sigma = 0.30
            log_iv = float(np.log(sigma) + rng.normal(0.0, 0.01))
            target = float(preds[i] * pred_skill + rng.normal(0.0, sigma_realized))
            rows.append({
                "trade_date": d,
                "SECID": secid,
                "F": F,
                "K": K,
                "tau": tau,
                "log_iv": log_iv,
                "log_iv_lag": log_iv - 0.001,
                "target_dlog_iv": target,
                "pred_dlog_iv": float(preds[i]),
                "fold": 0,
                "opt_expiry": d + pd.Timedelta(days=int(tau * 365)),
            })
    df = pd.DataFrame(rows)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["opt_expiry"] = pd.to_datetime(df["opt_expiry"])
    return df


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def t_attach_vega_positive() -> tuple[str, bool, str]:
    from strategy import attach_vega
    df = _synthetic_predictions(n_dates=2, n_secids=10, seed=1)
    out = attach_vega(df)
    ok = (out["vega"] > 0).all() and "sigma_t" in out.columns
    sample_vega = float(out["vega"].iloc[0])
    return ("attach_vega: positive ATM vegas", bool(ok),
            f"min={out['vega'].min():.0f} max={out['vega'].max():.0f} sample={sample_vega:.0f}")


def t_topk_respects_k_and_min_abs_pred() -> tuple[str, bool, str]:
    from strategy import StrategyConfig, TopKRotation, attach_vega
    df = _synthetic_predictions(n_dates=5, n_secids=20, seed=2)
    df = attach_vega(df)
    cfg = StrategyConfig(k=3, min_abs_pred=0.02)
    trades = TopKRotation(cfg).generate_trades(df)
    per_day = trades.groupby("trade_date").size()
    cap_ok = bool((per_day <= 3).all())
    filt_ok = bool((trades["pred_dlog_iv"].abs() >= 0.02).all())
    return ("TopK: per-day k cap and min_abs_pred filter",
            cap_ok and filt_ok,
            f"max_per_day={int(per_day.max())} min|pred|={trades['pred_dlog_iv'].abs().min():.4f}")


def t_topk_side_sign() -> tuple[str, bool, str]:
    from strategy import StrategyConfig, TopKRotation, attach_vega
    df = _synthetic_predictions(n_dates=3, n_secids=15, seed=3)
    df = attach_vega(df)
    trades = TopKRotation(StrategyConfig(k=10, min_abs_pred=0.0)).generate_trades(df)
    pred = trades["pred_dlog_iv"].to_numpy()
    side = trades["side"].to_numpy()
    ok = bool(np.all(np.sign(pred) == side))
    return ("TopK: side = sign(pred)", ok,
            f"n={len(trades)} mismatches={int(np.sum(np.sign(pred) != side))}")


def t_backtest_perfect_pred_positive_gross() -> tuple[str, bool, str]:
    """If pred == realized exactly, every trade is a winner before costs."""
    from backtest import BacktestConfig, BacktestEngine
    df = _synthetic_predictions(n_dates=10, n_secids=20, seed=4,
                                pred_skill=1.0, sigma_realized=0.0)
    cfg = BacktestConfig(k=5, min_abs_pred=0.01, half_spread=0.0,
                         vega_weight=1000.0)
    res = BacktestEngine(cfg).run(df)
    n = len(res.trades)
    pos = int((res.trades["pnl_gross"] > 0).sum())
    gross = float(res.trades["pnl_gross"].sum())
    ok = pos == n and gross > 0
    return ("Backtest: perfect-forecast → all trades positive gross",
            ok, f"n_trades={n} positive={pos} gross_total={gross:.1f}")


def t_costs_scale_linearly_with_half_spread() -> tuple[str, bool, str]:
    """costs(2h) ≈ 2 × costs(h) given identical trades."""
    from backtest import BacktestConfig, BacktestEngine
    df = _synthetic_predictions(n_dates=10, n_secids=15, seed=5,
                                pred_skill=1.0, sigma_realized=0.02)
    cfg_lo = BacktestConfig(k=5, min_abs_pred=0.01, half_spread=0.005)
    cfg_hi = BacktestConfig(k=5, min_abs_pred=0.01, half_spread=0.010)
    res_lo = BacktestEngine(cfg_lo).run(df)
    res_hi = BacktestEngine(cfg_hi).run(df)
    cost_lo = float(res_lo.trades["cost"].sum())
    cost_hi = float(res_hi.trades["cost"].sum())
    ratio = cost_hi / cost_lo if cost_lo > 0 else float("nan")
    ok = abs(ratio - 2.0) < 1e-6
    return ("Costs scale linearly with half_spread",
            bool(ok), f"cost_lo={cost_lo:.2f} cost_hi={cost_hi:.2f} ratio={ratio:.4f}")


def t_sharpe_sign() -> tuple[str, bool, str]:
    from metrics import _sharpe
    rng = np.random.default_rng(7)
    # Strong drift so a 252-sample realisation is well above Sharpe 1.
    # Drift 0.003 / vol 0.005 → ~9.5 in expectation.
    pos = rng.normal(0.003, 0.005, size=252 * 4)
    neg = rng.normal(-0.003, 0.005, size=252 * 4)
    s_pos = _sharpe(pos)
    s_neg = _sharpe(neg)
    ok = s_pos > 1.0 and s_neg < -1.0
    return ("Sharpe: positive on +drift, negative on −drift",
            bool(ok), f"sharpe_pos={s_pos:.2f} sharpe_neg={s_neg:.2f}")


def t_max_drawdown_known_curve() -> tuple[str, bool, str]:
    from metrics import _max_drawdown
    # Equity peaks at 110 then drops to 88 → DD = (88-110)/110 = -0.2
    eq = np.array([100.0, 105.0, 110.0, 100.0, 95.0, 88.0, 92.0])
    dd = _max_drawdown(eq)
    ok = abs(dd - (-0.2)) < 1e-9
    return ("Max drawdown matches hand-built curve",
            bool(ok), f"got={dd:.6f} expected=-0.200000")


def t_regime_split() -> tuple[str, bool, str]:
    from metrics import _regime_split
    trades = pd.DataFrame({
        "trade_date": pd.to_datetime(
            ["2025-01-02"] * 3 + ["2025-01-03"] * 3 + ["2025-01-06"] * 2
        ),
        "realized_dlog_iv": [0.01, 0.02, 0.005, 0.15, 0.05, -0.02, 0.03, 0.04],
    })
    labels = _regime_split(trades, threshold=0.10).to_numpy()
    # day 1 (max=0.02 < 0.10) -> quiet; day 2 (max=0.15) -> shock; day 3 -> quiet
    expected = np.array(["quiet"] * 3 + ["shock"] * 3 + ["quiet"] * 2)
    ok = bool(np.all(labels == expected))
    return ("Regime split: shock days correctly identified",
            ok, f"got={labels.tolist()}")


def t_cost_sweep_monotone() -> tuple[str, bool, str]:
    from backtest import BacktestConfig, cost_sweep
    df = _synthetic_predictions(n_dates=15, n_secids=15, seed=8,
                                pred_skill=0.5, sigma_realized=0.03)
    cfg = BacktestConfig(k=5, min_abs_pred=0.01, half_spread=0.005)
    sweep = cost_sweep(df, cfg, half_spreads=(0.005, 0.01, 0.02))
    edges = sweep["edge_per_trade"].to_numpy()
    ok = bool(np.all(np.diff(edges) <= 1e-9))
    return ("cost_sweep: edge_per_trade monotone non-increasing in half_spread",
            ok, f"edges={edges.round(2).tolist()}")


TESTS = [
    t_attach_vega_positive,
    t_topk_respects_k_and_min_abs_pred,
    t_topk_side_sign,
    t_backtest_perfect_pred_positive_gross,
    t_costs_scale_linearly_with_half_spread,
    t_sharpe_sign,
    t_max_drawdown_known_curve,
    t_regime_split,
    t_cost_sweep_monotone,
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
            rows.append((fn.__name__, False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))

    name_w = max(len(r[0]) for r in rows)
    print()
    print("=" * 80)
    print(" PHASE-6 TESTS")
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
