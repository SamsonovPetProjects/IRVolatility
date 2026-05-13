"""Дописать колонки `svi_*` в закэшированный parquet с фичами.

Подгоняет SVI на каждом (дата, экспирация) и обновляет файл.
Идемпотентно: если `svi_a` уже есть - ничего не делает.
Экономит ~10 минут на пересборку фрейма.
"""
import sys, io, time, logging
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from svi import add_svi_features, SVI_FEATURE_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("augment_cache_svi")

CACHE = Path("reports/_cache/features_full.parquet")
df = pd.read_parquet(CACHE)
log.info(f"loaded cache: rows={len(df)} dates={df['trade_date'].nunique()}")
log.info(f"cols already present: {[c for c in df.columns if c.startswith('svi_')]}")

if "svi_a" in df.columns and df["svi_a"].notna().any():
    log.info("svi_* columns already present and populated - exiting (idempotent)")
    sys.exit(0)

t0 = time.time()
df = add_svi_features(df)
log.info(f"add_svi_features done in {time.time()-t0:.1f}s")

for c in SVI_FEATURE_COLS:
    nn = df[c].notna().sum() if c in df.columns else 0
    mu = df[c].mean() if c in df.columns and nn > 0 else float("nan")
    log.info(f"  {c}: notna={nn}/{len(df)} mean={mu:.4g}")

df.to_parquet(CACHE, index=False)
log.info(f"wrote augmented cache → {CACHE} ({len(df)} rows × {len(df.columns)} cols)")
