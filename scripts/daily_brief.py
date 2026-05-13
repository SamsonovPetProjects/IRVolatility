"""Ежедневная сводка: предсказанная поверхность на завтра, топ-моверы, хитмап.

На заданную дату (по умолчанию - последняя закэшированная) грузит модель,
предсказывает поверхность на t+1 и формирует:

  - Markdown-сводку `reports/daily/{date}.md`:
      * топ-N контрактов по |Δlog_iv|;
      * среднее движение и разброс по τ-бакетам;
      * квантильные интервалы (если есть обученный QuantileEnsemble).
  - PNG-хитмап `reports/daily/{date}.png` с поверхностью в координатах (m, τ).

Флаг `--alert-threshold` печатает в stdout контракты, чьё |Δlog_iv_pred|
превышает порог - удобно прокидывать в webhook (Slack/TG) через curl.

Запуск:
    python scripts/daily_brief.py
    python scripts/daily_brief.py --date 2026-04-25 --alert-threshold 0.10
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_loader import load_futures, load_options_chain  # noqa: E402
from features import build_dataset  # noqa: E402
from model import QuantileEnsemble, load_iv_model  # noqa: E402

log = logging.getLogger("daily_brief")


def _build_frame(target: date, window_days: int = 180) -> pd.DataFrame:
    start = target - timedelta(days=window_days)
    options, _ = load_options_chain(start, target)
    futures, _ = load_futures(start, target)
    if options.empty or futures.empty:
        raise SystemExit(f"no cached data for {start}..{target}; run scripts/prefetch.py first")
    df = build_dataset(options, futures)
    sub = df[df["trade_date"] == pd.Timestamp(target)].reset_index(drop=True)
    if sub.empty:
        avail = sorted(df["trade_date"].dt.date.unique())[-5:]
        raise SystemExit(f"no rows for {target}; latest cached: {avail}")
    return sub


def _save_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        log.warning("matplotlib unavailable, skipping heatmap: %s", e)
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(
        df["m"], df["tau"] * 365.0, c=df["pred_dlog_iv"],
        cmap="RdBu_r", vmin=-0.10, vmax=0.10, s=14,
    )
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("predicted Δlog(IV)")
    ax.set_xlabel("moneyness  m = ln(K/F)")
    ax.set_ylabel("days to expiry")
    ax.set_title(f"RTS predicted next-day Δlog(IV)  ({df['trade_date'].iloc[0].date()})")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    log.info("wrote heatmap -> %s", out_path)


def _bucket_stats(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tau_bin"] = pd.cut(df["tau"] * 365.0, bins=[0, 14, 30, 60, 120, 270])
    agg = df.groupby("tau_bin", observed=True).agg(
        n=("pred_dlog_iv", "size"),
        mean_dlog_iv=("pred_dlog_iv", "mean"),
        std_dlog_iv=("pred_dlog_iv", "std"),
        max_abs=("pred_dlog_iv", lambda s: float(np.max(np.abs(s)))),
    ).reset_index()
    return agg


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--date", type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(), default=None)
    p.add_argument("--model", type=str, default=str(ROOT / "models" / "rts_iv_catboost.cbm"))
    p.add_argument("--quantile", type=str, default=str(ROOT / "models" / "rts_iv_quantile"),
                   help="optional QuantileEnsemble base path (without .cbm)")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--alert-threshold", type=float, default=None,
                   help="print contracts whose |Δlog_iv_pred| exceeds threshold (e.g. 0.10)")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "reports" / "daily"))
    args = p.parse_args()

    target = args.date or date.today()

    log.info("loading model: %s", args.model)
    model = load_iv_model(args.model)
    df = _build_frame(target)
    log.info("rows for %s: %d", target.isoformat(), len(df))

    pred = model.predict(df)
    df = df.assign(
        pred_dlog_iv=pred,
        pred_iv_next=np.exp(df["log_iv"].to_numpy() + pred),
        iv_today=np.exp(df["log_iv"].to_numpy()),
        days_to_expiry=(df["tau"] * 365.0).round().astype(int),
    )

    qens = None
    qens_meta = Path(args.quantile).with_suffix("").parent / f"{Path(args.quantile).with_suffix('').name}.qens.json"
    if qens_meta.exists():
        try:
            qens = QuantileEnsemble.load(args.quantile)
            log.info("loaded quantile ensemble: %s", args.quantile)
        except Exception as e:
            log.warning("quantile ensemble load failed: %s", e)

    out_dir = Path(args.out_dir)
    md_path = out_dir / f"{target.isoformat()}.md"
    json_path = out_dir / f"{target.isoformat()}.json"
    png_path = out_dir / f"{target.isoformat()}.png"

    movers = df.reindex(columns=[
        "SECID", "K", "F", "m", "days_to_expiry", "opt_type",
        "iv_today", "pred_iv_next", "pred_dlog_iv",
    ]).assign(abs_pred=np.abs(df["pred_dlog_iv"])).sort_values("abs_pred", ascending=False).head(args.top)

    bucket = _bucket_stats(df)

    md = []
    md.append(f"# RTS IV daily brief - {target.isoformat()}")
    md.append("")
    md.append(f"- Rows: **{len(df)}**, expiries: **{df['opt_expiry'].nunique()}**")
    md.append(f"- Mean predicted Δlog(IV): {df['pred_dlog_iv'].mean():+.4f} (std {df['pred_dlog_iv'].std():.4f})")
    md.append(f"- Generated: {datetime.now().isoformat(timespec='seconds')}")
    md.append("")
    md.append("## Per-τ-bucket predicted move")
    md.append("")
    md.append("```")
    md.append(bucket.to_string(index=False))
    md.append("```")
    md.append("")
    md.append(f"## Top {args.top} movers by |Δlog(IV)|")
    md.append("")
    md.append("```")
    md.append(movers.drop(columns=["abs_pred"]).to_string(index=False))
    md.append("```")
    md.append("")

    payload = {
        "trade_date": target.isoformat(),
        "n_rows": int(len(df)),
        "summary": {
            "mean_pred_dlog_iv": float(df["pred_dlog_iv"].mean()),
            "std_pred_dlog_iv": float(df["pred_dlog_iv"].std()),
            "max_abs_pred_dlog_iv": float(np.max(np.abs(pred))),
        },
        "buckets": bucket.to_dict(orient="records"),
        "top_movers": movers.drop(columns=["abs_pred"]).to_dict(orient="records"),
    }

    if qens is not None:
        preds = qens.predict_intervals(df)
        widths = preds["q_high"] - preds["q_low"]
        md.append("## Prediction intervals (5.7 quantile ensemble)")
        md.append("")
        nominal = qens.quantiles[2] - qens.quantiles[0]
        md.append(f"- Trained quantiles: {list(qens.quantiles)}  (nominal coverage {nominal:.0%})")
        md.append(f"- Mean width Δlog(IV): {widths.mean():.4f}, median: {np.median(widths):.4f}")
        md.append("")
        payload["intervals"] = {
            "trained_quantiles": list(qens.quantiles),
            "mean_width_dlog_iv": float(widths.mean()),
            "median_width_dlog_iv": float(np.median(widths)),
        }

    if args.alert_threshold is not None:
        thr = float(args.alert_threshold)
        alerts = movers[movers["abs_pred"] >= thr]
        md.append(f"## Alert threshold |Δlog(IV)| ≥ {thr:.3f}")
        md.append("")
        if alerts.empty:
            md.append("_no contracts exceeded threshold_")
        else:
            md.append("```")
            md.append(alerts.drop(columns=["abs_pred"]).to_string(index=False))
            md.append("```")
            # also print to stdout so a piping job can ship to Slack/TG
            print(f"[{target.isoformat()}] {len(alerts)} contracts above |Δlog_iv|={thr:.3f}")
            for _, r in alerts.iterrows():
                print(
                    f"  {r['SECID']:>14}  K={r['K']:.0f}  τ={r['days_to_expiry']:>3}d  "
                    f"Δlog_iv={r['pred_dlog_iv']:+.4f}  "
                    f"IV {r['iv_today']:.3f} → {r['pred_iv_next']:.3f}"
                )
        payload["alerts"] = {
            "threshold": thr,
            "count": int(len(alerts)),
            "secids": alerts["SECID"].tolist(),
        }

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(md), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    log.info("wrote %s + %s", md_path, json_path)

    _save_heatmap(df, png_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
