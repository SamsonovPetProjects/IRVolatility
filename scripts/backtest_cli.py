"""CLI для бектеста стратегии.

Читает закэшированные `reports/current/oos_predictions.parquet`, запускает
`BacktestEngine` и складывает полный отчёт в `reports/backtest/{run_ts}/`:

    daily_pnl.parquet     equity и P&L по дням
    trades.parquet        журнал сделок с вегой / costs / net P&L
    metrics.json          Sharpe / Sortino / edge / DD + разбивки
    config.json           использованная конфигурация
    cost_sweep.csv        чувствительность к half-spread
    summary.md            человеко-читаемое резюме

Примеры:
    python scripts/backtest_cli.py
    python scripts/backtest_cli.py --start 2025-06-01 --k 5 --half-spread 0.005
    python scripts/backtest_cli.py --predictions reports/current/oos_predictions.parquet
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

# Make project root importable regardless of cwd.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backtest import BacktestConfig, BacktestEngine, cost_sweep  # noqa: E402

LOG = logging.getLogger("backtest_cli")


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CLI бектеста стратегии")
    p.add_argument("--predictions", type=Path,
                   default=_ROOT / "reports" / "current" / "oos_predictions.parquet")
    p.add_argument("--out", type=Path, default=None,
                   help="Output directory (default: reports/backtest/<ts>/)")
    p.add_argument("--start", type=str, default=None)
    p.add_argument("--end", type=str, default=None)
    p.add_argument("--strategy", type=str, default="top_k_rotation")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--min-abs-pred", type=float, default=0.02)
    p.add_argument("--vega-weight", type=float, default=1000.0)
    p.add_argument("--half-spread", type=float, default=0.01)
    p.add_argument("--initial-capital", type=float, default=1_000_000.0)
    p.add_argument("--no-sweep", action="store_true",
                   help="Skip cost-sensitivity sweep")
    return p.parse_args()


def _format_pct(x: float | None) -> str:
    if x is None or not isinstance(x, (int, float)) or pd.isna(x):
        return "nan"
    return f"{x*100:+.2f}%"


def _format_num(x: float | None, fmt: str = "{:.3f}") -> str:
    if x is None or pd.isna(x):
        return "nan"
    return fmt.format(x)


def _summary_md(metrics: dict, cfg: BacktestConfig, sweep: pd.DataFrame | None) -> str:
    lines = []
    lines.append(f"# Backtest summary - {cfg.strategy}")
    lines.append("")
    lines.append(f"**Window**: {metrics.get('start_date')} → {metrics.get('end_date')} "
                 f"({metrics.get('n_days', 0)} trading days)")
    lines.append(f"**Trades**: {metrics.get('n_trades', 0)} "
                 f"(~{metrics.get('trades_per_day', 0):.1f}/day)")
    lines.append(f"**Initial capital**: {cfg.initial_capital:,.0f}    "
                 f"**Final equity**: {metrics.get('final_equity', 0):,.0f}")
    lines.append("")
    lines.append("## Headline metrics")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Annualised return | {_format_pct(metrics.get('ann_ret'))} |")
    lines.append(f"| Annualised vol | {_format_pct(metrics.get('ann_vol'))} |")
    lines.append(f"| **Sharpe** | {_format_num(metrics.get('sharpe'))} |")
    lines.append(f"| **Sortino** | {_format_num(metrics.get('sortino'))} |")
    lines.append(f"| Max drawdown | {_format_pct(metrics.get('max_dd'))} |")
    lines.append(f"| Calmar | {_format_num(metrics.get('calmar'))} |")
    lines.append(f"| Profit factor | {_format_num(metrics.get('profit_factor'))} |")
    lines.append(f"| Hit rate | {_format_pct(metrics.get('hit_rate'))} |")
    lines.append(f"| Edge / trade | {_format_num(metrics.get('edge_per_trade'), '{:.2f}')} |")
    lines.append(f"| Win/loss ratio | {_format_num(metrics.get('win_loss_ratio'))} |")
    lines.append("")

    by_regime = metrics.get("by_regime", {})
    if by_regime:
        lines.append("## By regime")
        lines.append("")
        lines.append("| regime | n_days | n_trades | edge | hit | profit_factor |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for label in ("shock", "quiet"):
            r = by_regime.get(label, {})
            lines.append(
                f"| {label} | {r.get('n_days', 0)} | {r.get('n_trades', 0)} | "
                f"{_format_num(r.get('edge_per_trade'), '{:.2f}')} | "
                f"{_format_pct(r.get('hit_rate'))} | "
                f"{_format_num(r.get('profit_factor'))} |"
            )
        lines.append("")

    by_bucket = metrics.get("by_bucket", {})
    if by_bucket:
        lines.append("## By bucket (gamma <30d / vega ≥30d)")
        lines.append("")
        lines.append("| bucket | n_trades | edge | hit | profit_factor |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for label in ("gamma", "vega"):
            r = by_bucket.get(label, {})
            lines.append(
                f"| {label} | {r.get('n_trades', 0)} | "
                f"{_format_num(r.get('edge_per_trade'), '{:.2f}')} | "
                f"{_format_pct(r.get('hit_rate'))} | "
                f"{_format_num(r.get('profit_factor'))} |"
            )
        lines.append("")

    by_year = metrics.get("by_year", {})
    if by_year:
        lines.append("## By year")
        lines.append("")
        lines.append("| year | days | net P&L | ann_ret | sharpe | max_dd |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for y, r in sorted(by_year.items()):
            lines.append(
                f"| {y} | {r.get('n_days', 0)} | {r.get('net_pnl', 0):,.0f} | "
                f"{_format_pct(r.get('ann_ret'))} | {_format_num(r.get('sharpe'))} | "
                f"{_format_pct(r.get('max_dd'))} |"
            )
        lines.append("")

    if sweep is not None and not sweep.empty:
        lines.append("## Cost sensitivity sweep")
        lines.append("")
        lines.append("| half_spread | n_trades | ann_ret | sharpe | sortino | max_dd | edge | hit |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for _, row in sweep.iterrows():
            lines.append(
                f"| {row['half_spread']:.3f} | {int(row['n_trades'])} | "
                f"{_format_pct(row['ann_ret'])} | {_format_num(row['sharpe'])} | "
                f"{_format_num(row['sortino'])} | {_format_pct(row['max_dd'])} | "
                f"{_format_num(row['edge_per_trade'], '{:.2f}')} | "
                f"{_format_pct(row['hit_rate'])} |"
            )
        lines.append("")

    lines.append("## Ship gate")
    sharpe = metrics.get("sharpe", float("nan"))
    max_dd = metrics.get("max_dd", float("nan"))
    quiet = by_regime.get("quiet", {}).get("edge_per_trade", float("nan"))
    shock = by_regime.get("shock", {}).get("edge_per_trade", float("nan"))
    rows = [
        ("Sharpe > 0.5", isinstance(sharpe, float) and sharpe > 0.5, _format_num(sharpe)),
        ("Max DD < 25%", isinstance(max_dd, float) and max_dd > -0.25, _format_pct(max_dd)),
        ("Quiet edge > 0", isinstance(quiet, float) and quiet > 0, _format_num(quiet, '{:.2f}')),
        ("Shock edge > 0", isinstance(shock, float) and shock > 0, _format_num(shock, '{:.2f}')),
    ]
    if sweep is not None and not sweep.empty:
        worst = sweep.iloc[sweep["half_spread"].idxmax()]
        survives = isinstance(worst["edge_per_trade"], float) and worst["edge_per_trade"] > 0
        rows.append((f"Edge survives {worst['half_spread']:.1%} half-spread", survives,
                     _format_num(worst['edge_per_trade'], '{:.2f}')))
    lines.append("")
    lines.append("| gate | pass | observed |")
    lines.append("| --- | :---: | ---: |")
    for name, ok, val in rows:
        mark = "OK" if ok else "FAIL"
        lines.append(f"| {name} | {mark} | {val} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse()

    if not args.predictions.exists():
        LOG.error("predictions file not found: %s", args.predictions)
        return 2
    LOG.info("loading predictions from %s", args.predictions)
    preds = pd.read_parquet(args.predictions)

    cfg = BacktestConfig(
        start=args.start, end=args.end, strategy=args.strategy,
        k=args.k, min_abs_pred=args.min_abs_pred, vega_weight=args.vega_weight,
        half_spread=args.half_spread, initial_capital=args.initial_capital,
    )
    engine = BacktestEngine(cfg)
    LOG.info("running backtest on %d rows (%s..%s)",
             len(preds), preds["trade_date"].min(), preds["trade_date"].max())
    result = engine.run(preds)

    sweep = None
    if not args.no_sweep:
        LOG.info("running cost-sensitivity sweep")
        sweep = cost_sweep(preds, cfg, half_spreads=(0.005, 0.01, 0.02))

    out = args.out or _ROOT / "reports" / "backtest" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out)
    LOG.info("writing report to %s", out)
    result.write(out)
    if sweep is not None:
        sweep.to_csv(out / "cost_sweep.csv", index=False)
    md = _summary_md(result.metrics, cfg, sweep)
    (out / "summary.md").write_text(md, encoding="utf-8")

    # Echo headline numbers.
    m = result.metrics
    print()
    print(f"  trades            : {m.get('n_trades', 0)}")
    print(f"  days              : {m.get('n_days', 0)}")
    print(f"  ann_ret / vol     : {_format_pct(m.get('ann_ret'))} / {_format_pct(m.get('ann_vol'))}")
    print(f"  sharpe / sortino  : {_format_num(m.get('sharpe'))} / {_format_num(m.get('sortino'))}")
    print(f"  max DD / calmar   : {_format_pct(m.get('max_dd'))} / {_format_num(m.get('calmar'))}")
    print(f"  edge / hit / pf   : {_format_num(m.get('edge_per_trade'), '{:.2f}')} / "
          f"{_format_pct(m.get('hit_rate'))} / {_format_num(m.get('profit_factor'))}")
    print(f"  net P&L           : {m.get('total_pnl', 0):,.0f} (gross {m.get('total_gross', 0):,.0f}, "
          f"costs {m.get('total_costs', 0):,.0f})")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
