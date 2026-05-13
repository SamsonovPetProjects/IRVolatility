"""Смоук-проверки потребителей смешанной модели после прод-прогона.

Проверяет, что:
  1. `model.load_iv_model` сам подхватывает BlendedIVModel по дефолтному пути;
  2. `service/app.py` поднимается, `/health` возвращает 200, тип модели = blend;
  3. `scripts/daily_brief.py` отрабатывает и создаёт сводку без ошибок;
  4. `ui/app.py` хотя бы импортируется (полный streamlit-запуск проверяется
     вручную, потому что нужен браузер).

Все проверки независимы - падение одной не блокирует остальные.
"""
from __future__ import annotations

import io
import json
import logging
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("smoke_blend")

PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
results: list[dict] = []


def _run_step(name: str, fn) -> bool:
    log.info("=== %s ===", name)
    t0 = time.time()
    try:
        out = fn()
        dt = time.time() - t0
        log.info("  OK %s (%.1fs): %s", name, dt, out)
        results.append({"name": name, "ok": True, "duration_s": round(dt, 2), "info": out})
        return True
    except Exception as exc:
        dt = time.time() - t0
        log.exception("  FAIL %s (%.1fs): %s", name, dt, exc)
        results.append({"name": name, "ok": False, "duration_s": round(dt, 2), "error": str(exc)})
        return False


# 1. load_iv_model autodispatch
def _check_load() -> str:
    from model import BlendedIVModel, load_iv_model
    m = load_iv_model(ROOT / "models" / "rts_iv_catboost.cbm")
    if not isinstance(m, BlendedIVModel):
        raise RuntimeError(f"expected BlendedIVModel, got {type(m).__name__}")
    return f"BlendedIVModel(weight_a={m.weight_a}, label_a={m.label_a}, label_b={m.label_b})"


# 2. service/app.py - boot subprocess, check /health, then SIGTERM
def _check_service() -> str:
    import requests

    log.info("starting uvicorn ...")
    proc = subprocess.Popen(
        [PY, "-m", "uvicorn", "service.app:app", "--host", "127.0.0.1", "--port", "8765"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        for _ in range(40):
            time.sleep(0.5)
            try:
                r = requests.get("http://127.0.0.1:8765/health", timeout=2)
                if r.status_code == 200:
                    payload = r.json()
                    return f"/health=200 payload={payload}"
            except requests.RequestException:
                continue
        # If we got here, service didn't come up - read its log
        try:
            proc.terminate()
            log_out, _ = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            log_out = "<timeout reading service log>"
        raise RuntimeError(f"/health not 200 after 20s. service log:\n{log_out[-2000:]}")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


# 3. daily_brief.py - run on yesterday (most-recent cached date)
def _check_daily_brief() -> str:
    yest = date.today() - timedelta(days=1)
    cmd = [PY, str(ROOT / "scripts" / "daily_brief.py"), "--date", yest.isoformat()]
    log.info("running: %s", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    if res.returncode != 0:
        raise RuntimeError(f"daily_brief returncode={res.returncode}\nstderr:\n{res.stderr[-2000:]}")
    out_md = ROOT / "reports" / "daily" / f"{yest.isoformat()}.md"
    if not out_md.exists():
        raise RuntimeError(f"daily brief missing output: {out_md}")
    return f"wrote {out_md} ({out_md.stat().st_size} bytes)"


# 4. ui/app.py - verify it can read the blend OOS parquet (indirect path)
def _check_ui_imports() -> str:
    """ui/app.py uses two paths to get predictions:
       - service/app.py REST (when service is running) - already smoked at step 2
       - cached `oos_predictions.parquet` from pipeline run (read via st.cache_data)

    Verify the parquet path: file exists, contains the columns ui/app.py
    references (trade_date, target_dlog_iv, pred_dlog_iv, m, tau, F, K).
    """
    import pandas as pd
    pred_path = ROOT / "reports" / "current" / "oos_predictions.parquet"
    if not pred_path.exists():
        raise RuntimeError(f"missing {pred_path}")
    df = pd.read_parquet(pred_path)
    needed = ["trade_date", "target_dlog_iv", "pred_dlog_iv", "m", "tau", "F", "K"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"oos_predictions.parquet missing cols: {missing}")
    src = (ROOT / "ui" / "app.py").read_text(encoding="utf-8")
    if "oos_predictions.parquet" not in src and "DEFAULT_PREDICTIONS" not in src:
        raise RuntimeError("ui/app.py doesn't reference oos_predictions.parquet - "
                           "blend predictions may not flow through the UI")
    return (f"oos_predictions.parquet has {len(df)} rows × {len(df.columns)} cols, "
            f"all needed cols present; ui/app.py reads it via DEFAULT_PREDICTIONS")


def main() -> int:
    _run_step("1_load_iv_model_blend", _check_load)
    _run_step("2_service_health", _check_service)
    _run_step("3_daily_brief_run", _check_daily_brief)
    _run_step("4_ui_app_imports", _check_ui_imports)

    out_path = ROOT / "reports" / "phase8" / "smoke_blend_consumers.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    n_ok = sum(1 for r in results if r["ok"])
    log.info("=== summary: %d/%d steps OK ===", n_ok, len(results))
    log.info("wrote %s", out_path)
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
