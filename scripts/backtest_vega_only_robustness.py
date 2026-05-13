"""Проверка устойчивости vega-only бектеста.

Vega-only вариант показывает хороший Sharpe на небольшом числе сделок
(порядка 87 за 294 торговых дня). Подозрение: метрика «надута» парой
крупных удач. Три проверки:

1. Бутстрэп Sharpe по дням: ресэмплируем торговые дни и считаем CI 95% на
   Sharpe. Если нижняя граница > 0, alpha статистически ненулевая.
2. По годам: держится ли alpha в каждом календарном году по отдельности?
   Если только в одном - это режимная случайность, а не стратегия.
3. Распределение P&L: какая доля прибыли приходит из топ-3 сделок или
   одного дня? Если >50% - Sharpe раздут одним событием.

Результат: reports/phase8/vega_only_robustness.{json,md}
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


def _bootstrap_sharpe(daily_pnl: pd.Series, n_boot: int = 10000,
                      seed: int = 42) -> dict:
    """Bootstrap CI on annualised Sharpe by resampling trading days."""
    rng = np.random.default_rng(seed)
    pnl = daily_pnl.dropna().to_numpy()
    if len(pnl) < 5:
        return {"n_days": int(len(pnl)), "ci_low": None, "ci_high": None,
                "median": None, "mean": None, "p_above_zero": None}
    # Convert to daily return on initial capital.
    n = len(pnl)
    sharpes = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        s = pnl[idx]
        m = s.mean()
        sd = s.std(ddof=1)
        sharpes[i] = (m / sd) * np.sqrt(252) if sd > 0 else 0.0
    return {
        "n_days": int(n),
        "ci_low": float(np.percentile(sharpes, 2.5)),
        "ci_high": float(np.percentile(sharpes, 97.5)),
        "median": float(np.median(sharpes)),
        "mean": float(np.mean(sharpes)),
        "p_above_zero": float(np.mean(sharpes > 0)),
    }


def _trade_concentration(daily_pnl: pd.DataFrame) -> dict:
    """How concentrated is the P&L? Top-day / top-3-day shares."""
    sorted_pnl = daily_pnl.sort_values("net", ascending=False)
    total = float(daily_pnl["net"].sum())
    if total <= 0:
        return {"total_pnl": total,
                "top1_share": None, "top3_share": None, "top10_share": None}
    return {
        "total_pnl": total,
        "top1_share": float(sorted_pnl["net"].iloc[:1].sum() / total) if len(sorted_pnl) else None,
        "top3_share": float(sorted_pnl["net"].iloc[:3].sum() / total) if len(sorted_pnl) >= 3 else None,
        "top10_share": float(sorted_pnl["net"].iloc[:10].sum() / total) if len(sorted_pnl) >= 10 else None,
        "n_pos_days": int((daily_pnl["net"] > 0).sum()),
        "n_neg_days": int((daily_pnl["net"] < 0).sum()),
        "max_day": float(sorted_pnl["net"].iloc[0]) if len(sorted_pnl) else None,
        "min_day": float(sorted_pnl["net"].iloc[-1]) if len(sorted_pnl) else None,
    }


def _per_year(daily_pnl: pd.DataFrame) -> dict:
    out = {}
    daily_pnl = daily_pnl.copy()
    daily_pnl["year"] = pd.to_datetime(daily_pnl["trade_date"]).dt.year
    for y, sub in daily_pnl.groupby("year"):
        n = len(sub)
        if n < 5:
            continue
        m = float(sub["net"].mean())
        sd = float(sub["net"].std(ddof=1))
        sharpe = m / sd * np.sqrt(252) if sd > 0 else 0.0
        out[int(y)] = {
            "n_days": int(n),
            "n_trade_days": int((sub["n_trades"] > 0).sum()),
            "ann_ret": float(sub["net"].sum() / 1_000_000 * 252.0 / n),
            "sharpe": sharpe,
            "total_pnl": float(sub["net"].sum()),
        }
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("vega_robust")

    if not PRED_PATH.exists():
        log.error("missing %s", PRED_PATH); return 1
    preds = pd.read_parquet(PRED_PATH)

    cuts = [
        ("all", 0.0),
        ("vega_30d", 30.0),
        ("vega_45d", 45.0),
        ("vega_60d", 60.0),
    ]
    half_spread = 0.010  # значение для ship-gate
    out = {"variants": [], "half_spread": half_spread,
           "predictions_path": str(PRED_PATH.relative_to(ROOT)),
           "fetched_at": datetime.now().isoformat(timespec="seconds")}

    for name, min_tau in cuts:
        sub = preds[preds["tau"] * 365.0 >= min_tau].copy() if min_tau > 0 else preds.copy()
        if sub.empty:
            continue
        cfg = BacktestConfig(strategy="top_k_rotation", k=10, min_abs_pred=0.02,
                              vega_weight=1000.0, half_spread=half_spread)
        result = BacktestEngine(cfg).run(sub)
        daily = result.daily_pnl
        if daily is None or daily.empty:
            log.info("%s: no daily P&L", name); continue
        boot = _bootstrap_sharpe(daily["net"])
        conc = _trade_concentration(daily)
        per_year = _per_year(daily)
        row = {
            "variant": name, "min_tau_days": min_tau,
            "n_pred_rows": int(len(sub)),
            "n_trades": int(result.metrics.get("n_trades", 0)),
            "n_trade_days": int((daily["n_trades"] > 0).sum()),
            "n_total_days": int(len(daily)),
            "headline_sharpe": result.metrics.get("sharpe"),
            "headline_edge": result.metrics.get("edge_per_trade"),
            "bootstrap_sharpe": boot,
            "concentration": conc,
            "per_year": per_year,
        }
        out["variants"].append(row)

    out_path = OUT_DIR / "vega_only_robustness.json"
    out_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    log.info("wrote -> %s", out_path)

    # Markdown summary
    md = ["# Vega-only: проверки устойчивости", "",
          f"- Predictions: `{out['predictions_path']}`",
          f"- Half-spread: {half_spread:.3f} (значение для ship-gate)",
          f"- Generated: {out['fetched_at']}",
          "",
          "## Bootstrap Sharpe CI (resample trading days, n_boot=10000)",
          "",
          "Tests whether headline Sharpe is robust to trading-day resample noise.",
          "Lower bound > 0 ⇒ statistically non-zero alpha for the sample.",
          "",
          "| variant | trades | trading days | total days | headline | mean | median | CI 95% | P(Sharpe > 0) |",
          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in out["variants"]:
        b = v["bootstrap_sharpe"]
        md.append(
            f"| `{v['variant']}` | {v['n_trades']} | {v['n_trade_days']} | "
            f"{v['n_total_days']} | "
            f"{v['headline_sharpe'] if v['headline_sharpe'] is not None else float('nan'):+.2f} | "
            f"{b.get('mean') if b.get('mean') is not None else float('nan'):+.2f} | "
            f"{b.get('median') if b.get('median') is not None else float('nan'):+.2f} | "
            f"[{b.get('ci_low') if b.get('ci_low') is not None else float('nan'):+.2f}, "
            f"{b.get('ci_high') if b.get('ci_high') is not None else float('nan'):+.2f}] | "
            f"{(b.get('p_above_zero') or 0)*100:.1f}% |"
        )

    md += ["", "## P&L concentration", "",
           "What fraction of total net P&L comes from the top N trading days?",
           "If > 50% from top-1, the headline alpha is essentially one event.",
           "",
           "| variant | total P&L | top-1 day | top-3 days | top-10 days | "
           "max day | min day | + days | - days |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in out["variants"]:
        c = v["concentration"]
        if c.get("total_pnl") is None or c["total_pnl"] <= 0:
            md.append(
                f"| `{v['variant']}` | total ≤ 0 - concentration N/A | | | | | | | |")
            continue
        md.append(
            f"| `{v['variant']}` | {c['total_pnl']:,.0f} | "
            f"{(c.get('top1_share') or 0)*100:.1f}% | "
            f"{(c.get('top3_share') or 0)*100:.1f}% | "
            f"{(c.get('top10_share') or 0)*100:.1f}% | "
            f"{c.get('max_day', 0):,.0f} | {c.get('min_day', 0):,.0f} | "
            f"{c.get('n_pos_days', 0)} | {c.get('n_neg_days', 0)} |"
        )

    md += ["", "## Per-year breakdown",
           "",
           "Исторически 2026 walk-forward сильнее 2025.",
           "If vega_30d alpha is concentrated in one year, it's regime-conditional.",
           "",
           "| variant | year | days | trade-days | total P&L | sharpe | ann_ret |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for v in out["variants"]:
        for y, py in sorted(v["per_year"].items()):
            md.append(
                f"| `{v['variant']}` | {y} | {py['n_days']} | "
                f"{py['n_trade_days']} | {py['total_pnl']:,.0f} | "
                f"{py['sharpe']:+.2f} | {py['ann_ret']*100:+.2f}% |"
            )

    md += ["", "## Ship-gate verdict (с учётом устойчивости)", ""]
    for v in out["variants"]:
        b = v["bootstrap_sharpe"]
        c = v["concentration"]
        if b is None or b.get("ci_low") is None:
            continue
        ci_low = b["ci_low"]; mean_b = b["mean"]; pa = b.get("p_above_zero", 0)
        top1 = c.get("top1_share") if c else None
        ship_ok = ci_low > 0.5 and (top1 or 1.0) < 0.5
        flag = "OK ROBUST PASS" if ship_ok else (
            "warn marginal" if ci_low > 0 else "FAIL noise-driven")
        md.append(
            f"- **{v['variant']}**: bootstrap CI Sharpe = "
            f"[{ci_low:+.2f}, {b['ci_high']:+.2f}] "
            f"(mean {mean_b:+.2f}, P>0 {pa*100:.1f}%); top-1 day "
            f"share {(top1 or 0)*100:.1f}% - **{flag}**"
        )

    (OUT_DIR / "vega_only_robustness.md").write_text("\n".join(md), encoding="utf-8")
    log.info("wrote -> %s", OUT_DIR / "vega_only_robustness.md")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
