"""Бектест с ограничением на длинные опционы (vega-only).

На коротких опционах (τ < 30 дней) большая часть alpha съедается стоимостью
торговли (низкое отношение премии к веге). Этот скрипт проверяет, помогает ли
торговать только более длинными контрактами: перебирает порог τ
(≥ 30/45/60/90 дней) и для каждого варианта прогоняет бектест с разверткой
по half-spread.

Запуск:
    .venv/Scripts/python.exe scripts/backtest_vega_only.py
Результаты:
    reports/phase8/vega_only_backtest.{json,md}
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtest import BacktestConfig, BacktestEngine, cost_sweep  # noqa: E402

OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PRED_PATH = ROOT / "reports" / "current" / "oos_predictions.parquet"


def _run(preds: pd.DataFrame, k: int, min_abs_pred: float, half_spread: float
         ) -> dict:
    cfg = BacktestConfig(strategy="top_k_rotation", k=k,
                          min_abs_pred=min_abs_pred,
                          vega_weight=1000.0, half_spread=half_spread)
    engine = BacktestEngine(cfg)
    res = engine.run(preds)
    return res.metrics


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("vega_only")

    if not PRED_PATH.exists():
        log.error("missing %s", PRED_PATH); return 1
    preds = pd.read_parquet(PRED_PATH)
    log.info("loaded preds: %d rows / %d dates", len(preds), preds["trade_date"].nunique())

    cuts = [
        ("all", 0.0),
        ("vega_30d", 30.0),
        ("vega_45d", 45.0),
        ("vega_60d", 60.0),
        ("vega_90d", 90.0),
    ]
    half_spreads = (0.000, 0.0025, 0.005, 0.0075, 0.010, 0.0125, 0.015, 0.020)

    out = {"variants": [], "predictions_path": str(PRED_PATH.relative_to(ROOT)),
           "fetched_at": datetime.now().isoformat(timespec="seconds")}

    print(f"{'variant':<12s} | {'cut':>5s} | {'n_pred':>6s} | "
          f"{'hs':>5s} | {'n_tr':>5s} | {'sharpe':>7s} | {'edge':>7s} | "
          f"{'hit%':>5s} | {'pf':>5s} | {'ann_ret':>7s}")
    print("-" * 100)

    for name, min_tau in cuts:
        if min_tau > 0:
            sub = preds[preds["tau"] * 365.0 >= min_tau].copy()
        else:
            sub = preds.copy()
        if sub.empty:
            log.info("%s: empty after cut", name)
            continue
        for hs in half_spreads:
            metrics = _run(sub, k=10, min_abs_pred=0.02, half_spread=hs)
            row = {"variant": name, "min_tau_days": min_tau,
                   "n_pred_rows": int(len(sub)), "half_spread": hs,
                   "n_trades": int(metrics.get("n_trades", 0)),
                   "n_days": int(metrics.get("n_days", 0)),
                   "sharpe": metrics.get("sharpe"),
                   "sortino": metrics.get("sortino"),
                   "ann_ret": metrics.get("ann_ret"),
                   "max_dd": metrics.get("max_dd"),
                   "edge_per_trade": metrics.get("edge_per_trade"),
                   "hit_rate": metrics.get("hit_rate"),
                   "profit_factor": metrics.get("profit_factor")}
            out["variants"].append(row)
            print(f"{name:<12s} | {min_tau:>4.0f}d | {len(sub):>6d} | "
                  f"{hs:>5.3f} | {row['n_trades']:>5d} | "
                  f"{row['sharpe'] if row['sharpe'] is not None else float('nan'):>+7.2f} | "
                  f"{row['edge_per_trade'] if row['edge_per_trade'] is not None else float('nan'):>+7.2f} | "
                  f"{(row['hit_rate'] or 0)*100:>4.1f}% | "
                  f"{row['profit_factor'] if row['profit_factor'] is not None else float('nan'):>5.2f} | "
                  f"{(row['ann_ret'] or 0)*100:>+7.2f}%")

    out_path = OUT_DIR / "vega_only_backtest.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    log.info("wrote -> %s", out_path)

    # Markdown summary - find break-even half-spread per variant
    df = pd.DataFrame(out["variants"])
    md = ["# Vega-only top-K backtest sweep", "",
          f"- Predictions: `{out['predictions_path']}` ({len(preds)} rows / "
          f"{preds['trade_date'].nunique()} dates)",
          f"- Generated: {out['fetched_at']}",
          "",
          "## Per-variant cost-sensitivity sweep", "",
          "Rows with τ < cutoff dropped before running TopKRotation (k=10, "
          "min_abs_pred=0.02). Trades come only from the surviving subset.",
          "",
          "| variant | min τ | rows | hs | trades | sharpe | edge | hit% | pf | ann_ret |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in out["variants"]:
        md.append(
            f"| {r['variant']} | {r['min_tau_days']:.0f}d | {r['n_pred_rows']} | "
            f"{r['half_spread']:.4f} | {r['n_trades']} | "
            f"{r['sharpe'] if r['sharpe'] is not None else float('nan'):+.2f} | "
            f"{r['edge_per_trade'] if r['edge_per_trade'] is not None else float('nan'):+.2f} | "
            f"{(r['hit_rate'] or 0)*100:.1f}% | "
            f"{r['profit_factor'] if r['profit_factor'] is not None else float('nan'):.2f} | "
            f"{(r['ann_ret'] or 0)*100:+.2f}% |"
        )
    md += ["", "## Break-even half-spread per variant", ""]
    md.append("| variant | rows | sharpe@gross | sharpe@0.5% | sharpe@1% | break-even hs (where Sharpe=0) |")
    md.append("| --- | ---: | ---: | ---: | ---: | --- |")
    for var in df["variant"].unique():
        sub = df[df["variant"] == var].sort_values("half_spread")
        s_gross = sub.loc[sub["half_spread"] == 0.0, "sharpe"].iloc[0] if (sub["half_spread"] == 0.0).any() else float("nan")
        s_005 = sub.loc[sub["half_spread"] == 0.005, "sharpe"].iloc[0] if (sub["half_spread"] == 0.005).any() else float("nan")
        s_010 = sub.loc[sub["half_spread"] == 0.010, "sharpe"].iloc[0] if (sub["half_spread"] == 0.010).any() else float("nan")
        # Break-even: linearly interpolate where sharpe hits 0
        be = "∅"
        for i in range(len(sub) - 1):
            s1, s2 = sub.iloc[i]["sharpe"], sub.iloc[i + 1]["sharpe"]
            h1, h2 = sub.iloc[i]["half_spread"], sub.iloc[i + 1]["half_spread"]
            if s1 is None or s2 is None:
                continue
            if (s1 > 0 > s2) or (s2 > 0 > s1):
                be = f"{h1 + (s1 / (s1 - s2)) * (h2 - h1):.4f}"
                break
        rows = int(sub["n_pred_rows"].iloc[0])
        md.append(
            f"| {var} | {rows} | {s_gross if isinstance(s_gross, float) else float('nan'):+.2f} | "
            f"{s_005 if isinstance(s_005, float) else float('nan'):+.2f} | "
            f"{s_010 if isinstance(s_010, float) else float('nan'):+.2f} | {be} |"
        )

    md += ["", "## Ship-gate interpretation", "",
           "Ship gate: Sharpe > 0.5 после costs при",
           "1% half-spread (round-trip 2%). On the blend predictions:",
           "",
           "- If any vega-only variant clears `sharpe@1% > 0.5` → that variant",
           "  ships; cost gap is closed by τ-restriction alone.",
           "- If only `break-even hs > 0.005` → spreads need to be < 0.5% in",
           "  practice (consistent with intuition for liquid front-month vega).",
           "- If no variant materially improves break-even hs over the all-tau",
           "  baseline → vega filtering doesn't fix the cost gap; need real",
           "  bid-ask data (8.B.1) to tell us actual half-spread."]

    (OUT_DIR / "vega_only_backtest.md").write_text("\n".join(md), encoding="utf-8")
    log.info("wrote -> %s", OUT_DIR / "vega_only_backtest.md")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
