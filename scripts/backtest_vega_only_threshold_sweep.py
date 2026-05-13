"""Развёртка по (k, min_abs_pred) для vega-only бектеста + бутстрэп edge.

Sharpe на маленькой выборке нестабилен. Здесь перебираем параметры
(`min_abs_pred`, `k`), чтобы найти конфигурацию с более частыми сделками,
и оцениваем устойчивость через бутстрэп edge_per_trade - он стабильнее,
чем Sharpe, на выборках в десятки наблюдений.

Для каждой комбинации (min_tau, k, min_abs_pred):
- число сделок, дней, edge / hit / Sharpe;
- бутстрэп edge_per_trade (ресэмплинг сделок, n_boot=10k) с CI 95%.
  Если нижняя граница CI > 0 - alpha статистически положительная.

Результат: reports/phase8/vega_only_threshold_sweep.{json,md}
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtest import BacktestConfig, BacktestEngine  # noqa: E402

OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PRED_PATH = ROOT / "reports" / "current" / "oos_predictions.parquet"


def _bootstrap_edge(trades: pd.DataFrame, n_boot: int = 10000, seed: int = 42
                    ) -> dict:
    """Bootstrap CI on edge_per_trade by resampling trades with replacement.

    edge_per_trade = mean(pnl_net_per_trade). Sample size = N_trades.
    """
    if "pnl_net" not in trades.columns:
        return {"n_trades": 0, "ci_low": None, "ci_high": None,
                "median": None, "mean": None, "p_above_zero": None}
    pnl = trades["pnl_net"].dropna().to_numpy()
    if len(pnl) < 5:
        return {"n_trades": int(len(pnl)), "ci_low": None, "ci_high": None,
                "median": None, "mean": None, "p_above_zero": None}
    rng = np.random.default_rng(seed)
    n = len(pnl)
    edges = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        edges[i] = pnl[idx].mean()
    return {
        "n_trades": int(n),
        "ci_low": float(np.percentile(edges, 2.5)),
        "ci_high": float(np.percentile(edges, 97.5)),
        "median": float(np.median(edges)),
        "mean": float(np.mean(edges)),
        "p_above_zero": float(np.mean(edges > 0)),
    }


def _evaluate(preds: pd.DataFrame, *, min_tau_days: float, k: int,
              min_abs_pred: float, half_spread: float) -> dict:
    sub = preds[preds["tau"] * 365.0 >= min_tau_days].copy() if min_tau_days > 0 else preds.copy()
    if sub.empty:
        return {}
    cfg = BacktestConfig(strategy="top_k_rotation", k=k,
                          min_abs_pred=min_abs_pred,
                          vega_weight=1000.0, half_spread=half_spread)
    res = BacktestEngine(cfg).run(sub)
    boot = _bootstrap_edge(res.trades) if res.trades is not None else {"n_trades": 0}
    n_pos_trades = int((res.trades["pnl_net"] > 0).sum()) if (
        res.trades is not None and "pnl_net" in res.trades.columns) else 0
    n_neg_trades = int((res.trades["pnl_net"] < 0).sum()) if (
        res.trades is not None and "pnl_net" in res.trades.columns) else 0
    return {
        "min_tau_days": min_tau_days, "k": k, "min_abs_pred": min_abs_pred,
        "half_spread": half_spread,
        "n_pred_rows": int(len(sub)),
        "n_trades": int(res.metrics.get("n_trades", 0)),
        "n_trade_days": int((res.daily_pnl["n_trades"] > 0).sum()) if res.daily_pnl is not None else 0,
        "n_pos_trades": n_pos_trades, "n_neg_trades": n_neg_trades,
        "headline_sharpe": res.metrics.get("sharpe"),
        "headline_edge": res.metrics.get("edge_per_trade"),
        "headline_hit": res.metrics.get("hit_rate"),
        "edge_bootstrap": boot,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("vega_sweep")

    if not PRED_PATH.exists():
        log.error("missing %s", PRED_PATH); return 1
    preds = pd.read_parquet(PRED_PATH)
    log.info("loaded preds: %d rows / %d dates", len(preds), preds["trade_date"].nunique())

    # Sweep grid
    min_tau_grid = [0.0, 30.0, 45.0]
    k_grid = [3, 5, 10, 20]
    min_abs_pred_grid = [0.005, 0.010, 0.015, 0.020]
    half_spread = 0.010  # значение для ship-gate

    out = {"variants": [], "half_spread": half_spread,
           "predictions_path": str(PRED_PATH.relative_to(ROOT)),
           "fetched_at": datetime.now().isoformat(timespec="seconds")}

    print(f"{'tau':>3s} | {'k':>2s} | {'th':>5s} | {'rows':>5s} | "
          f"{'tr':>4s} | {'days':>4s} | {'hd_edge':>7s} | "
          f"{'boot_mean':>9s} | {'boot CI95':>16s} | {'P>0':>5s}")
    print("-" * 110)

    for tau in min_tau_grid:
        for k in k_grid:
            for thr in min_abs_pred_grid:
                row = _evaluate(preds, min_tau_days=tau, k=k,
                                min_abs_pred=thr, half_spread=half_spread)
                if not row:
                    continue
                out["variants"].append(row)
                b = row["edge_bootstrap"]
                lo = b.get("ci_low"); hi = b.get("ci_high"); mn = b.get("mean")
                pa = b.get("p_above_zero")
                print(f"{tau:>3.0f} | {k:>2d} | {thr:>5.3f} | "
                      f"{row['n_pred_rows']:>5d} | "
                      f"{row['n_trades']:>4d} | {row['n_trade_days']:>4d} | "
                      f"{(row['headline_edge'] or 0):>+7.2f} | "
                      f"{(mn if mn is not None else float('nan')):>+9.2f} | "
                      f"[{(lo if lo is not None else float('nan')):>+5.2f},{(hi if hi is not None else float('nan')):>+5.2f}] | "
                      f"{(pa or 0)*100:>4.1f}%")

    # Identify configs that pass: edge_per_trade CI low > 0 at 1% half-spread
    # AND ≥ 30 trade-days (≥ 1 per 10 days) AND hit rate sane (≥ 0.4).
    passers = []
    for v in out["variants"]:
        b = v["edge_bootstrap"]
        if (b.get("ci_low") is not None and b["ci_low"] > 0
            and v["n_trade_days"] >= 30
            and (v["headline_hit"] or 0) >= 0.4):
            passers.append(v)

    out["passers"] = passers
    log.info("passing configs (edge CI low > 0, ≥30 trade-days, hit ≥ 40%%): %d",
             len(passers))

    out_path = OUT_DIR / "vega_only_threshold_sweep.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    log.info("wrote -> %s", out_path)

    # Markdown summary
    md = ["# Vega-only: развёртка по threshold + k (бутстрэп edge_per_trade)", "",
          f"- Predictions: `{out['predictions_path']}` ({len(preds)} rows / "
          f"{preds['trade_date'].nunique()} dates)",
          f"- Half-spread: {half_spread:.3f} (значение для ship-gate)",
          f"- Bootstrap: 10k samples on TRADES (not days)",
          "",
          "## Acceptance criteria for ship-gate", "",
          "- edge_per_trade CI low > 0 (statistically positive after costs)",
          "- ≥ 30 trade-days (≥ 1 per 2 weeks ⇒ usable strategy)",
          "- hit rate ≥ 40% (avoid lottery-ticket P&L distribution)",
          "",
          f"**{len(passers)} configs pass.**",
          "",
          "## Full sweep",
          "",
          "| tau | k | min |pred| | rows | trades | trade-days | hd edge | boot mean | boot CI95 | P>0 |",
          "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in out["variants"]:
        b = v["edge_bootstrap"]
        lo = b.get("ci_low"); hi = b.get("ci_high"); mn = b.get("mean")
        pa = b.get("p_above_zero")
        ci_str = (f"[{lo:+.2f}, {hi:+.2f}]"
                  if lo is not None and hi is not None else "n/a")
        md.append(
            f"| {v['min_tau_days']:.0f}d | {v['k']} | {v['min_abs_pred']:.3f} | "
            f"{v['n_pred_rows']} | {v['n_trades']} | {v['n_trade_days']} | "
            f"{(v['headline_edge'] or 0):+.2f} | "
            f"{(mn if mn is not None else float('nan')):+.2f} | {ci_str} | "
            f"{(pa or 0)*100:.1f}% |"
        )

    md += ["", "## Passing configs", ""]
    if passers:
        md.append("| tau | k | min |pred| | trades | trade-days | hit | edge mean | edge CI95 |")
        md.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for v in passers:
            b = v["edge_bootstrap"]
            md.append(
                f"| {v['min_tau_days']:.0f}d | {v['k']} | {v['min_abs_pred']:.3f} | "
                f"{v['n_trades']} | {v['n_trade_days']} | "
                f"{(v['headline_hit'] or 0)*100:.1f}% | "
                f"{b.get('mean', float('nan')):+.2f} | "
                f"[{b.get('ci_low', float('nan')):+.2f}, "
                f"{b.get('ci_high', float('nan')):+.2f}] |"
            )
    else:
        md.append("(none - vega-only with current strategy doesn't pass at 1% half-spread)")

    md += ["", "## Ship-gate verdict", ""]
    if passers:
        md.append(f"**{len(passers)} configs pass robustness-aware criteria.** "
                  "edge_per_trade is statistically > 0 with sufficient trade frequency. "
                  "Strategy can ship at 1% half-spread with this configuration.")
    else:
        md.append("No vega-only config passes robustness-aware criteria at 1% "
                  "half-spread. Either (a) real bid-ask is < 1% (need 8.B.1 data), "
                  "(b) strategy redesign needed (vega-neutral pairs / different "
                  "selection logic), or (c) edge is not strong enough on the "
                  "vega bucket to overcome 1% half-spread cost.")

    (OUT_DIR / "vega_only_threshold_sweep.md").write_text("\n".join(md), encoding="utf-8")
    log.info("wrote -> %s", OUT_DIR / "vega_only_threshold_sweep.md")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
