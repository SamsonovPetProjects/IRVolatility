"""Смоук-тесты: математика, доступность ISS, авторизация ALGOPACK, подгонка поверхности.

Запуск из `-/`: `.venv\\Scripts\\python.exe tests\\test_smoke.py`.

Без pytest, чтобы не тащить зависимости: каждая функция возвращает
(имя, ok, описание); `main` печатает сводную таблицу.
"""
from __future__ import annotations

import math
import os
import sys
import traceback
from datetime import date, timedelta
from pathlib import Path

# Allow running from project root: `python tests/test_smoke.py`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np


def t_black76_round_trip() -> tuple[str, bool, str]:
    from black76 import implied_vol, price

    F, K, tau, sigma, kind = 100_000.0, 105_000.0, 30 / 365.0, 0.30, "C"
    p = price(F, K, tau, sigma, kind)
    iv = implied_vol(p, F, K, tau, kind)
    err = abs(iv - sigma)
    ok = math.isfinite(iv) and err < 1e-5
    return ("black76 round-trip", ok, f"sigma={sigma:.5f} -> price={p:.4f} -> iv={iv:.6f} (err={err:.2e})")


def t_black76_put_call_parity() -> tuple[str, bool, str]:
    """Margin-style: C - P = F - K (no discounting)."""
    from black76 import price

    F, K, tau, sigma = 110_000.0, 100_000.0, 60 / 365.0, 0.25
    c = price(F, K, tau, sigma, "C")
    p = price(F, K, tau, sigma, "P")
    parity = c - p
    expected = F - K
    err = abs(parity - expected)
    ok = err < 1e-6
    return ("black76 put-call parity", ok, f"C-P={parity:.4f} vs F-K={expected:.4f} (err={err:.2e})")


def t_black76_no_arb_rejects_bad_price() -> tuple[str, bool, str]:
    from black76 import implied_vol

    # Call price below intrinsic must return NaN
    iv_bad = implied_vol(market_price=1.0, F=110_000.0, K=100_000.0, tau=30 / 365.0, kind="C")
    ok = math.isnan(iv_bad)
    return ("black76 rejects below-intrinsic", ok, f"iv={iv_bad}")


def t_surface_fits_and_evaluates() -> tuple[str, bool, str]:
    """Synthetic smile: fit, evaluate at known point, check sensible value."""
    from surface import fit_daily_surface
    import pandas as pd

    rng = np.random.default_rng(0)
    m = rng.uniform(-0.30, 0.30, size=200)
    tau = rng.uniform(7 / 365, 180 / 365, size=200)
    # Synthetic: ATM IV 0.25, smile term in m^2, term-structure slope in tau
    iv = 0.25 + 0.6 * m * m + 0.05 * (tau - 0.25)
    df = pd.DataFrame({"m": m, "tau": tau, "iv": iv})
    surf = fit_daily_surface(df, method="linear")
    if surf is None:
        return ("surface fit", False, "returned None")
    pred = surf.evaluate(np.array([0.0, 0.10]), np.array([30 / 365, 60 / 365]))
    pred_iv = np.exp(pred)
    # ATM value should be close to 0.25 + small term-structure contribution
    ok = np.isfinite(pred_iv).all() and 0.20 < pred_iv[0] < 0.30 and 0.22 < pred_iv[1] < 0.34
    return ("surface fit + evaluate", ok, f"pred IV at (0,30d)={pred_iv[0]:.4f}, (0.10,60d)={pred_iv[1]:.4f}")


def t_iss_public_options() -> tuple[str, bool, str]:
    """Hit the public ISS endpoint for a recent date and look for RI option rows."""
    from data_loader import IssClient

    iss = IssClient()
    # Walk back up to 7 calendar days to find a trading session with data
    detail = ""
    for back in range(1, 8):
        d = date.today() - timedelta(days=back)
        try:
            df = iss.options_history_for_date(d, asset_root="RI")
        except Exception as e:
            detail = f"{d}: {type(e).__name__}: {e}"
            continue
        if not df.empty:
            return ("iss public options", True, f"date={d}, rows={len(df)}, cols={len(df.columns)}")
        detail = f"{d}: empty"
    return ("iss public options", False, f"no data in last 7 days; last={detail}")


def t_iss_public_futures() -> tuple[str, bool, str]:
    from data_loader import IssClient

    iss = IssClient()
    detail = ""
    for back in range(1, 8):
        d = date.today() - timedelta(days=back)
        try:
            df = iss.futures_history_for_date(d, asset_root="RI")
        except Exception as e:
            detail = f"{d}: {type(e).__name__}: {e}"
            continue
        if not df.empty:
            return ("iss public futures", True, f"date={d}, rows={len(df)}, cols={len(df.columns)}")
        detail = f"{d}: empty"
    return ("iss public futures", False, f"no data in last 7 days; last={detail}")


def t_algopack_token_present() -> tuple[str, bool, str]:
    from config import CFG

    tok = CFG.data.algopack_token
    ok = bool(tok) and len(tok) > 100
    return ("algopack token loaded from .env", ok, f"len={len(tok) if tok else 0}")


def t_algopack_auth() -> tuple[str, bool, str]:
    """Make a single authenticated GET to ALGOPACK and verify it returns JSON.

    The ALGOPACK gateway returns an HTML landing page with status 200 when the
    token is invalid or the subscription doesn't cover the endpoint, so a 200
    alone is not proof of access - we also assert content-type is JSON.
    """
    import requests
    from config import CFG

    tok = CFG.data.algopack_token
    if not tok:
        return ("algopack auth", False, "no token")
    base = CFG.data.algopack_base
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "rts-iv-forecast/0.1 (test)"}
    candidates = ["RIM6", "RIH7", "RIU6", "RIZ6"]
    last = ""
    for s in candidates:
        for path in ("fo/tradestats", "eq/tradestats"):
            url = f"{base}/{path}/{s}.json"
            try:
                r = requests.get(url, headers=headers, params={"limit": 1}, timeout=20)
                ct = r.headers.get("content-type", "")
                last = f"{path}/{s}: HTTP {r.status_code} ct={ct}"
                if r.status_code == 200 and "json" in ct.lower():
                    return ("algopack auth", True, last)
                if r.status_code in (401, 403):
                    return ("algopack auth", False, f"{last} -> token rejected")
            except Exception as e:
                last = f"{path}/{s}: {type(e).__name__}: {e}"
    return ("algopack auth", False, f"no JSON 200 from any candidate; last={last}")


def t_iss_pagination_full() -> tuple[str, bool, str]:
    """Confirm cursor-based pagination pulls all rows for a large day.

    The options endpoint returns >30k rows on a typical session - this fails
    fast if pagination ever silently caps at the first page again.
    """
    from data_loader import IssClient

    iss = IssClient()
    # Walk back to find a session day; reuse the same logic as the options test.
    for back in range(1, 8):
        d = date.today() - timedelta(days=back)
        df = iss.options_history_for_date(d, asset_root="RI")
        if not df.empty:
            ok = len(df) >= 200  # RI has hundreds of strikes/expiries; first page would be 100
            return ("iss pagination > one page", ok, f"date={d} rows={len(df)}")
    return ("iss pagination > one page", False, "no trading day found")


TESTS = [
    t_black76_round_trip,
    t_black76_put_call_parity,
    t_black76_no_arb_rejects_bad_price,
    t_surface_fits_and_evaluates,
    t_iss_public_options,
    t_iss_public_futures,
    t_iss_pagination_full,
    t_algopack_token_present,
    t_algopack_auth,
]


def main() -> int:
    rows: list[tuple[str, bool, str]] = []
    for fn in TESTS:
        try:
            rows.append(fn())
        except Exception as e:
            rows.append((fn.__name__, False, f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))

    name_w = max(len(r[0]) for r in rows)
    print()
    print("=" * 80)
    print(" SMOKE TESTS")
    print("=" * 80)
    failures = 0
    for name, ok, detail in rows:
        flag = "PASS" if ok else "FAIL"
        if not ok:
            failures += 1
        print(f"  [{flag}] {name.ljust(name_w)}  {detail}")
    print("=" * 80)
    print(f" {len(rows) - failures}/{len(rows)} passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
