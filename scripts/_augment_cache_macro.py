"""Дописать макро-колонки в закэшированный parquet с фичами.

Джойнит USD/RUB, MOEX, ОФЗ 10y, Brent (лог-возвраты + RV) по trade_date.
Идемпотентно: если `usd_logret_1` уже заполнен - ничего не делает.
Экономит ~10 минут пересборки фрейма, когда поменялся только макро-блок.
"""
import sys, io, time, logging
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from features import add_macro_features, MACRO_FEATURE_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("augment_cache_macro")

CACHE = Path("reports/_cache/features_full.parquet")
df = pd.read_parquet(CACHE)
log.info(f"loaded cache: rows={len(df)} dates={df['trade_date'].nunique()}")
present = [c for c in MACRO_FEATURE_COLS if c in df.columns]
log.info(f"macro cols already present: {present}")

if "usd_logret_1" in df.columns and df["usd_logret_1"].notna().any():
    log.info("macro columns already present and populated - exiting (idempotent)")
    sys.exit(0)

t0 = time.time()
df = add_macro_features(df)
log.info(f"add_macro_features done in {time.time()-t0:.1f}s")

for c in MACRO_FEATURE_COLS:
    if c in df.columns:
        nn = df[c].notna().sum()
        mu = df[c].mean() if nn > 0 else float("nan")
        log.info(f"  {c}: notna={nn}/{len(df)} mean={mu:.4g}")
    else:
        log.warning(f"  {c}: NOT in frame")

df.to_parquet(CACHE, index=False)
log.info(f"wrote augmented cache → {CACHE} ({len(df)} rows × {len(df.columns)} cols)")
