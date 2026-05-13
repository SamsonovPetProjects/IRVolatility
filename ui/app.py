"""Streamlit-дашборд по стратегии прогноза IV RTS.

Четыре вкладки:
  1. Live trades   - top-K предсказаний на выбранную дату (через service/app.py
                     если он запущен, иначе из закэшированных predictions).
  2. Backtest      - кривая equity + drawdown с настраиваемыми параметрами.
  3. Metrics       - Sharpe / Sortino / edge / DD + разбивка по режимам и бакетам.
  4. Trade journal - таблица всех сделок с P&L по каждой.

Запуск из `-/`:
    streamlit run ui/app.py --server.port 8501
"""
from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from backtest import BacktestConfig, BacktestEngine

DEFAULT_PREDICTIONS = ROOT / "reports" / "current" / "oos_predictions.parquet"
SERVICE_URL_DEFAULT = "http://127.0.0.1:8000"


# ---------------------------------------------------------------------------
# Кэшированные загрузчики
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_predictions(path_str: str) -> pd.DataFrame:
    df = pd.read_parquet(path_str)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


@st.cache_data(show_spinner=False)
def run_backtest_cached(
    path_str: str,
    start: Optional[str],
    end: Optional[str],
    k: int,
    min_abs_pred: float,
    vega_weight: float,
    half_spread: float,
    initial_capital: float,
) -> dict:
    df = load_predictions(path_str)
    cfg = BacktestConfig(
        start=start, end=end, k=k, min_abs_pred=min_abs_pred,
        vega_weight=vega_weight, half_spread=half_spread,
        initial_capital=initial_capital,
    )
    res = BacktestEngine(cfg).run(df)
    return {
        "daily_pnl": res.daily_pnl,
        "trades": res.trades,
        "metrics": res.metrics,
        "config": cfg,
    }


def fetch_live_forecast(service_url: str, target: date) -> Optional[pd.DataFrame]:
    """Дёргаем `service/app.py: /forecast/{date}` если доступно; иначе None."""
    try:
        import requests
        r = requests.get(f"{service_url.rstrip('/')}/forecast/{target.isoformat()}", timeout=180)
        if r.status_code != 200:
            return None
        payload = r.json()
        df = pd.DataFrame(payload.get("rows", []))
        df["trade_date"] = pd.to_datetime(target)
        df["abs_pred"] = df["pred_dlog_iv"].abs()
        return df
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Хелперы форматирования
# ---------------------------------------------------------------------------


def fmt_pct(x) -> str:
    if x is None or pd.isna(x):
        return "-"
    return f"{x*100:+.2f}%"


def fmt_num(x, fmt: str = "{:.3f}") -> str:
    if x is None or pd.isna(x):
        return "-"
    return fmt.format(x)


def kpi(col, label: str, value: str, help_text: str = "") -> None:
    col.metric(label, value, help=help_text)


# ---------------------------------------------------------------------------
# Боковая панель - глобальные настройки
# ---------------------------------------------------------------------------


def sidebar() -> dict:
    st.sidebar.header("Configuration")
    pred_path = st.sidebar.text_input(
        "Predictions parquet",
        value=str(DEFAULT_PREDICTIONS),
        help="Path to oos_predictions.parquet from pipeline.run_with_report",
    )
    service_url = st.sidebar.text_input(
        "Service URL (live tab)",
        value=SERVICE_URL_DEFAULT,
        help="FastAPI URL - service/app.py. Live tab falls back to cached predictions if unreachable.",
    )
    st.sidebar.divider()
    st.sidebar.subheader("Backtest knobs")
    k = st.sidebar.slider("k (trades/day)", 1, 30, 10)
    min_abs_pred = st.sidebar.slider(
        "min |pred|", 0.0, 0.10, 0.02, step=0.005,
        help="Drop predictions whose magnitude is below this threshold",
    )
    vega_weight = st.sidebar.number_input(
        "Vega weight per trade", min_value=100.0, max_value=10_000.0,
        value=1000.0, step=100.0,
    )
    half_spread = st.sidebar.slider(
        "Half-spread (round-trip = 2×)", 0.000, 0.05, 0.010, step=0.001,
        help="Modelled bid/ask half-spread; round-trip cost = 2 × this × premium × n_contracts",
    )
    initial_capital = st.sidebar.number_input(
        "Initial capital (RUB)", min_value=100_000.0, max_value=1e9,
        value=1_000_000.0, step=100_000.0,
    )
    return dict(
        pred_path=pred_path,
        service_url=service_url,
        k=k,
        min_abs_pred=min_abs_pred,
        vega_weight=vega_weight,
        half_spread=half_spread,
        initial_capital=initial_capital,
    )


# ---------------------------------------------------------------------------
# Вкладки
# ---------------------------------------------------------------------------


def tab_live(state: dict) -> None:
    st.subheader("Live trades - top-K rotation signal")
    preds = load_predictions(state["pred_path"])
    available_dates = sorted(preds["trade_date"].dt.date.unique())
    default_date = available_dates[-1] if available_dates else date.today()

    col1, col2, col3 = st.columns([2, 2, 1])
    target = col1.date_input("Date", value=default_date)
    k_live = col2.slider("Show top", 1, 30, value=int(state["k"]))
    use_service = col3.toggle("Service", value=True, help="Try service/app.py first, fall back to cache")

    df_live = None
    source = "cached"
    if use_service:
        df_live = fetch_live_forecast(state["service_url"], target)
        if df_live is not None:
            source = f"service @ {state['service_url']}"

    if df_live is None or df_live.empty:
        ts = pd.to_datetime(target)
        df_live = preds[preds["trade_date"] == ts].copy()
        df_live["abs_pred"] = df_live["pred_dlog_iv"].abs()

    if df_live is None or df_live.empty:
        st.warning(f"No predictions for {target.isoformat()}. "
                   f"Either the date isn't in the cache or the service is offline and unreachable.")
        return

    df_live = df_live.sort_values("abs_pred", ascending=False).head(k_live).copy()
    df_live["side"] = np.where(df_live["pred_dlog_iv"] > 0, "LONG IV", "SHORT IV")
    df_live["tau_days"] = (df_live["tau"] * 365.0).round(0).astype(int) if "tau" in df_live else None
    show_cols = ["SECID", "K", "side", "pred_dlog_iv", "abs_pred"]
    if "tau_days" in df_live:
        show_cols.insert(2, "tau_days")
    if "iv_today" in df_live.columns:
        show_cols.append("iv_today")
    elif "log_iv" in df_live.columns:
        df_live["iv_today"] = np.exp(df_live["log_iv"])
        show_cols.append("iv_today")
    if "F" in df_live.columns:
        show_cols.insert(1, "F")

    st.caption(f"Source: **{source}**.  {len(df_live)} signals · "
               f"long: {(df_live['side'] == 'LONG IV').sum()} · "
               f"short: {(df_live['side'] == 'SHORT IV').sum()}")
    st.dataframe(
        df_live[show_cols].reset_index(drop=True),
        use_container_width=True,
    )


def tab_backtest(state: dict) -> None:
    st.subheader("Backtest equity")
    preds = load_predictions(state["pred_path"])
    min_dt = preds["trade_date"].min().date()
    max_dt = preds["trade_date"].max().date()

    col1, col2 = st.columns(2)
    start = col1.date_input("Start", value=min_dt, min_value=min_dt, max_value=max_dt)
    end = col2.date_input("End", value=max_dt, min_value=min_dt, max_value=max_dt)

    with st.spinner("Running backtest..."):
        result = run_backtest_cached(
            state["pred_path"], start.isoformat(), end.isoformat(),
            state["k"], state["min_abs_pred"], state["vega_weight"],
            state["half_spread"], state["initial_capital"],
        )

    daily = result["daily_pnl"]
    metrics = result["metrics"]

    if daily.empty:
        st.error("Backtest produced no trades - relax min_abs_pred or expand the window.")
        return

    # KPI row.
    cols = st.columns(5)
    kpi(cols[0], "Sharpe", fmt_num(metrics.get("sharpe")))
    kpi(cols[1], "Sortino", fmt_num(metrics.get("sortino")))
    kpi(cols[2], "Ann. return", fmt_pct(metrics.get("ann_ret")))
    kpi(cols[3], "Max DD", fmt_pct(metrics.get("max_dd")))
    kpi(cols[4], "Edge / trade", fmt_num(metrics.get("edge_per_trade"), "{:.2f}"))

    eq = daily["equity"].to_numpy()
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=[0.7, 0.3],
        subplot_titles=("Equity", "Drawdown"),
    )
    fig.add_trace(
        go.Scatter(x=daily["trade_date"], y=eq, mode="lines", name="equity",
                   line=dict(color="#3366cc", width=2)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=daily["trade_date"], y=dd * 100, mode="lines",
                   name="drawdown %", fill="tozeroy",
                   line=dict(color="#cc3333", width=1)),
        row=2, col=1,
    )
    fig.update_layout(
        height=520, showlegend=False,
        margin=dict(l=10, r=10, t=40, b=10),
    )
    fig.update_yaxes(title="Equity (RUB)", row=1, col=1)
    fig.update_yaxes(title="Drawdown (%)", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        f"{metrics.get('n_trades', 0)} trades · "
        f"net P&L {metrics.get('total_pnl', 0):,.0f} RUB · "
        f"gross {metrics.get('total_gross', 0):,.0f} − costs {metrics.get('total_costs', 0):,.0f} · "
        f"trades/day {fmt_num(metrics.get('trades_per_day'), '{:.2f}')} · "
        f"hit rate {fmt_pct(metrics.get('hit_rate'))}"
    )


def tab_metrics(state: dict) -> None:
    st.subheader("Metrics")
    preds = load_predictions(state["pred_path"])
    min_dt = preds["trade_date"].min().date()
    max_dt = preds["trade_date"].max().date()

    with st.spinner("Computing..."):
        result = run_backtest_cached(
            state["pred_path"], min_dt.isoformat(), max_dt.isoformat(),
            state["k"], state["min_abs_pred"], state["vega_weight"],
            state["half_spread"], state["initial_capital"],
        )
    metrics = result["metrics"]

    cols = st.columns(4)
    kpi(cols[0], "Sharpe", fmt_num(metrics.get("sharpe")))
    kpi(cols[1], "Sortino", fmt_num(metrics.get("sortino")))
    kpi(cols[2], "Calmar", fmt_num(metrics.get("calmar")))
    kpi(cols[3], "Profit factor", fmt_num(metrics.get("profit_factor")))

    cols = st.columns(4)
    kpi(cols[0], "Ann. return", fmt_pct(metrics.get("ann_ret")))
    kpi(cols[1], "Ann. vol", fmt_pct(metrics.get("ann_vol")))
    kpi(cols[2], "Max DD", fmt_pct(metrics.get("max_dd")))
    kpi(cols[3], "Hit rate", fmt_pct(metrics.get("hit_rate")))

    st.markdown("### By regime (shock vs quiet)")
    by_regime = metrics.get("by_regime", {})
    if by_regime:
        rows = []
        for label in ("shock", "quiet"):
            r = by_regime.get(label, {})
            rows.append({
                "regime": label,
                "n_days": r.get("n_days", 0),
                "n_trades": r.get("n_trades", 0),
                "edge_per_trade": r.get("edge_per_trade"),
                "hit_rate": r.get("hit_rate"),
                "profit_factor": r.get("profit_factor"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.markdown("### By bucket (gamma <30d / vega ≥30d)")
    by_bucket = metrics.get("by_bucket", {})
    if by_bucket:
        rows = []
        for label in ("gamma", "vega"):
            r = by_bucket.get(label, {})
            rows.append({
                "bucket": label,
                "n_trades": r.get("n_trades", 0),
                "edge_per_trade": r.get("edge_per_trade"),
                "hit_rate": r.get("hit_rate"),
                "profit_factor": r.get("profit_factor"),
                "win_loss_ratio": r.get("win_loss_ratio"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    st.markdown("### By year")
    by_year = metrics.get("by_year", {})
    if by_year:
        rows = []
        for y in sorted(by_year):
            r = by_year[y]
            rows.append({
                "year": y,
                "n_days": r.get("n_days"),
                "net_pnl": r.get("net_pnl"),
                "ann_ret": r.get("ann_ret"),
                "sharpe": r.get("sharpe"),
                "max_dd": r.get("max_dd"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


def tab_journal(state: dict) -> None:
    st.subheader("Trade journal")
    preds = load_predictions(state["pred_path"])
    min_dt = preds["trade_date"].min().date()
    max_dt = preds["trade_date"].max().date()

    with st.spinner("Computing..."):
        result = run_backtest_cached(
            state["pred_path"], min_dt.isoformat(), max_dt.isoformat(),
            state["k"], state["min_abs_pred"], state["vega_weight"],
            state["half_spread"], state["initial_capital"],
        )
    trades = result["trades"]
    if trades.empty:
        st.warning("No trades - relax min_abs_pred or widen window.")
        return

    show_cols = [
        "trade_date", "SECID", "F", "K", "tau", "side",
        "pred_dlog_iv", "realized_dlog_iv",
        "n_contracts", "vega", "premium",
        "pnl_gross", "cost", "pnl_net",
    ]
    df_show = trades[show_cols].copy()
    df_show["tau_days"] = (df_show["tau"] * 365.0).round(0).astype(int)
    df_show.drop(columns=["tau"], inplace=True)
    df_show["trade_date"] = pd.to_datetime(df_show["trade_date"]).dt.date

    st.caption(
        f"{len(df_show)} trades · gross {trades['pnl_gross'].sum():,.0f} · "
        f"net {trades['pnl_net'].sum():,.0f} RUB"
    )
    st.dataframe(df_show.reset_index(drop=True), use_container_width=True, height=600)
    csv = df_show.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, "trades.csv", "text/csv")


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="RTS IV forecast - strategy dashboard",
        page_icon=":chart_with_upwards_trend:",
        layout="wide",
    )
    st.title("RTS IV forecast - стратегический дашборд")
    st.caption(
        "Top-K ротация по предсказанию Δlog(IV) модели. Backtest читает "
        "`oos_predictions.parquet`; вкладка Live подтягивает свежие сигналы "
        "из `service/app.py`, если он запущен."
    )
    state = sidebar()

    tabs = st.tabs(["Live trades", "Backtest", "Metrics", "Trade journal"])
    with tabs[0]:
        tab_live(state)
    with tabs[1]:
        tab_backtest(state)
    with tabs[2]:
        tab_metrics(state)
    with tabs[3]:
        tab_journal(state)


main()
