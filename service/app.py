"""FastAPI-сервис для прогноза IV RTS на следующий день.

Эндпоинты:
  GET  /health                         статус сервиса и модели
  GET  /forecast/{date}                предсказанная поверхность на `date`
  GET  /forecast/{date}/intervals      то же + квантили q10/q50/q90 (если есть)
  GET  /diagnose/{date}/top-movers     топ |Δlog_iv| контрактов за дату

Локальный запуск:
    uvicorn service.app:app --host 0.0.0.0 --port 8000

Заметки
-------
- Модель грузится один раз на старте в `state.model`. Подмена бинарника
  без перезапуска - через POST /reload (удобно для ночного крона).
- Фрейм фичей строится по запросу из закэшированных данных. Если
  даты нет в кэше - отдадим 503 с подсказкой запустить prefetch.
"""
from __future__ import annotations

import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import CFG  # noqa: E402
from data_loader import load_futures, load_options_chain  # noqa: E402
from features import build_dataset  # noqa: E402
from model import (  # noqa: E402
    BucketIVModel,
    IVModel,
    QuantileEnsemble,
    TARGET_COL,
    load_iv_model,
)

log = logging.getLogger("rts_iv.service")
log.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Состояние процесса
# ---------------------------------------------------------------------------

class _State:
    model: IVModel | BucketIVModel | None = None
    quantile: QuantileEnsemble | None = None
    model_path: Path = ROOT / "models" / "rts_iv_catboost.cbm"
    quantile_path: Path = ROOT / "models" / "rts_iv_quantile"
    feature_window_days: int = 180  # глубина истории для построения лаговых фичей
    loaded_at: datetime | None = None


state = _State()


def _load_models() -> None:
    state.model = load_iv_model(state.model_path)
    state.loaded_at = datetime.now()
    log.info("loaded model: %s", state.model_path)
    qens_meta = state.quantile_path.with_suffix("").parent / f"{state.quantile_path.with_suffix('').name}.qens.json"
    if qens_meta.exists():
        try:
            state.quantile = QuantileEnsemble.load(state.quantile_path)
            log.info("loaded quantile ensemble: %s", state.quantile_path)
        except Exception as e:
            log.warning("quantile ensemble load failed: %s", e)


# ---------------------------------------------------------------------------
# Фрейм фичей на одну дату
# ---------------------------------------------------------------------------

_FRAME_CACHE: dict[date, pd.DataFrame] = {}


def _frame_for_date(target: date) -> pd.DataFrame:
    """Собрать фрейм фичей на дату `target` из закэшированных данных + истории.

    Лаговые фичи требуют ~30 торговых дней истории; берём ~180 календарных
    дней с запасом, а в конце фильтруем только строки нужной даты.
    """
    if target in _FRAME_CACHE:
        return _FRAME_CACHE[target]
    start = target - timedelta(days=state.feature_window_days)
    end = target
    options, _ = load_options_chain(start, end)
    futures, _ = load_futures(start, end)
    if options.empty or futures.empty:
        raise HTTPException(503, f"no cached data for window {start}..{end}; run scripts/prefetch.py")
    df = build_dataset(options, futures)
    target_ts = pd.Timestamp(target)
    sub = df[df["trade_date"] == target_ts].reset_index(drop=True)
    if sub.empty:
        avail = sorted(df["trade_date"].dt.date.unique())[-5:]
        raise HTTPException(404, f"no rows for {target.isoformat()}; latest available: {avail}")
    _FRAME_CACHE[target] = sub
    return sub


# ---------------------------------------------------------------------------
# Эндпоинты
# ---------------------------------------------------------------------------

app = FastAPI(title="RTS IV forecast", version="0.5")


@app.on_event("startup")
def _startup() -> None:
    try:
        _load_models()
    except Exception as e:
        log.error("model load failed at startup: %s", e)


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    quantile_loaded: bool
    model_path: str
    loaded_at: str | None


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if state.model is not None else "degraded",
        model_loaded=state.model is not None,
        quantile_loaded=state.quantile is not None,
        model_path=str(state.model_path),
        loaded_at=state.loaded_at.isoformat() if state.loaded_at else None,
    )


@app.post("/reload")
def reload_model() -> dict:
    _load_models()
    return {"reloaded_at": state.loaded_at.isoformat() if state.loaded_at else None}


def _parse_date(s: str) -> date:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        raise HTTPException(400, f"date must be YYYY-MM-DD, got {s!r}")


@app.get("/forecast/{date_str}")
def forecast(date_str: str) -> dict:
    if state.model is None:
        raise HTTPException(503, "model not loaded; POST /reload after fitting")
    target = _parse_date(date_str)
    df = _frame_for_date(target)
    pred = state.model.predict(df)
    pred_log_next = df["log_iv"].to_numpy() + pred
    pred_iv_next = np.exp(pred_log_next)
    return {
        "trade_date": target.isoformat(),
        "n_rows": int(len(df)),
        "expiries": sorted({pd.Timestamp(e).date().isoformat() for e in df["opt_expiry"].unique()}),
        "rows": [
            {
                "SECID": r["SECID"],
                "K": float(r["K"]),
                "F": float(r["F"]),
                "tau_days": int(round(float(r["tau"]) * 365.0)),
                "m": float(r["m"]),
                "opt_type": str(r["opt_type"]),
                "opt_expiry": pd.Timestamp(r["opt_expiry"]).date().isoformat(),
                "iv_today": float(np.exp(r["log_iv"])),
                "pred_dlog_iv": float(p),
                "pred_iv_next": float(iv),
            }
            for r, p, iv in zip(df.to_dict("records"), pred, pred_iv_next)
        ],
    }


@app.get("/forecast/{date_str}/intervals")
def forecast_intervals(
    date_str: str,
    nominal: float = Query(0.80, description="nominal coverage of the interval (informational)"),
) -> dict:
    if state.quantile is None:
        raise HTTPException(503, "quantile ensemble not loaded; train via QuantileEnsemble.cv_fit + .save")
    target = _parse_date(date_str)
    df = _frame_for_date(target)
    preds = state.quantile.predict_intervals(df)
    log_iv = df["log_iv"].to_numpy()
    return {
        "trade_date": target.isoformat(),
        "nominal_coverage": float(nominal),
        "trained_quantiles": list(state.quantile.quantiles),
        "n_rows": int(len(df)),
        "rows": [
            {
                "SECID": r["SECID"],
                "K": float(r["K"]),
                "tau_days": int(round(float(r["tau"]) * 365.0)),
                "m": float(r["m"]),
                "iv_today": float(np.exp(r["log_iv"])),
                "iv_low":  float(np.exp(r["log_iv"] + lo)),
                "iv_mid":  float(np.exp(r["log_iv"] + mid)),
                "iv_high": float(np.exp(r["log_iv"] + hi)),
                "dlog_iv_low": float(lo),
                "dlog_iv_mid": float(mid),
                "dlog_iv_high": float(hi),
            }
            for r, lo, mid, hi in zip(
                df.to_dict("records"),
                preds["q_low"], preds["q_mid"], preds["q_high"],
            )
        ],
    }


@app.get("/diagnose/{date_str}/top-movers")
def top_movers(date_str: str, limit: int = Query(20, ge=1, le=200)) -> dict:
    """Контракты с наибольшим предсказанным |Δlog_iv| за дату."""
    if state.model is None:
        raise HTTPException(503, "model not loaded")
    target = _parse_date(date_str)
    df = _frame_for_date(target)
    pred = state.model.predict(df)
    df = df.assign(pred_dlog_iv=pred, abs_pred=np.abs(pred))
    df = df.sort_values("abs_pred", ascending=False).head(limit)
    return {
        "trade_date": target.isoformat(),
        "limit": int(limit),
        "rows": [
            {
                "SECID": r["SECID"],
                "K": float(r["K"]),
                "tau_days": int(round(float(r["tau"]) * 365.0)),
                "m": float(r["m"]),
                "opt_type": str(r["opt_type"]),
                "iv_today": float(np.exp(r["log_iv"])),
                "pred_dlog_iv": float(r["pred_dlog_iv"]),
                "pred_iv_next": float(np.exp(r["log_iv"] + r["pred_dlog_iv"])),
            }
            for r in df.to_dict("records")
        ],
    }
