"""Разбор вклада каждой подмодели смеси по τ-бинам.

Вопрос: где именно во временной шкале blend выигрывает у prod? Если
выигрыш равномерный по всем τ - делать ничего не надо. Если SVI помогает
именно в среднем диапазоне [10, 30) дней (где prod недоучивает форму
улыбки) - есть смысл сделать веса смеси зависимыми от τ.

Входы (закэшированные OOS-предсказания, парные строки по trade_date+SECID):
 - reports/phase4/oos_prod_huber_pb30d.parquet
 - reports/phase4/oos_tier3_svi_curated_pb30d.parquet

Дефолтная смесь = простое среднее (prod + svi) / 2.

Выход: reports/phase8/tau_per_component.{json,md}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE4 = ROOT / "reports" / "phase4"
OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROD_PATH = PHASE4 / "oos_prod_huber_pb30d.parquet"
SVI_PATH = PHASE4 / "oos_tier3_svi_curated_pb30d.parquet"

TAU_BINS_DAYS = [5, 10, 15, 20, 25, 30, 45, 60, 90, 120, 180]
BIN_LABELS = [f"[{a},{b})" for a, b in zip(TAU_BINS_DAYS[:-1], TAU_BINS_DAYS[1:])]
N_BOOT = 1000
RNG = np.random.default_rng(20260506)
KEY_COLS = ["trade_date", "SECID", "K", "opt_expiry"]


def _load_paired() -> pd.DataFrame:
 prod = pd.read_parquet(PROD_PATH)
 svi = pd.read_parquet(SVI_PATH)
 prod = prod.rename(columns={"pred_dlog_iv": "pred_prod"})
 svi = svi.rename(columns={"pred_dlog_iv": "pred_svi"})[KEY_COLS + ["pred_svi"]]
 df = prod.merge(svi, on=KEY_COLS, how="inner")
 df["pred_blend"] = 0.5 * df["pred_prod"] + 0.5 * df["pred_svi"]
 df["tau_days"] = df["tau"] * 365.0
 df["tau_bin"] = pd.cut(
 df["tau_days"],
 bins=TAU_BINS_DAYS,
 right=False,
 labels=BIN_LABELS,
 include_lowest=True,
 )
 return df


def _skill_with_ci(sub: pd.DataFrame, pred_col: str) -> tuple[float, float, float]:
 if sub.empty:
 return float("nan"), float("nan"), float("nan")
 se_model = (sub[pred_col] - sub["target_dlog_iv"]) ** 2
 se_pers = sub["target_dlog_iv"] ** 2
 by_date = sub.assign(se_model=se_model, se_pers=se_pers).groupby("trade_date").agg(
 sse_model=("se_model", "sum"),
 sse_pers=("se_pers", "sum"),
 n=("target_dlog_iv", "size"),
 )
 if len(by_date) < 2:
 rmse_m = float(np.sqrt(by_date["sse_model"].sum() / by_date["n"].sum()))
 rmse_p = float(np.sqrt(by_date["sse_pers"].sum() / by_date["n"].sum()))
 return float((1 - rmse_m / rmse_p) * 100.0), float("nan"), float("nan")

 sse_m = by_date["sse_model"].to_numpy()
 sse_p = by_date["sse_pers"].to_numpy()
 n_arr = by_date["n"].to_numpy()
 point = 1.0 - np.sqrt(sse_m.sum() / n_arr.sum()) / np.sqrt(sse_p.sum() / n_arr.sum())

 samples = RNG.choice(len(by_date), size=(N_BOOT, len(by_date)), replace=True)
 skills = np.empty(N_BOOT)
 for i in range(N_BOOT):
 idx = samples[i]
 rmse_m = np.sqrt(sse_m[idx].sum() / max(n_arr[idx].sum(), 1))
 rmse_p = np.sqrt(sse_p[idx].sum() / max(n_arr[idx].sum(), 1))
 skills[i] = 1 - rmse_m / rmse_p if rmse_p > 0 else np.nan
 lo, hi = np.nanpercentile(skills, [2.5, 97.5])
 return float(point * 100.0), float(lo * 100.0), float(hi * 100.0)


def main() -> int:
 if not PROD_PATH.exists() or not SVI_PATH.exists():
 print(f"missing: {PROD_PATH if not PROD_PATH.exists() else SVI_PATH}", file=sys.stderr)
 return 2
 df = _load_paired()
 print(f"paired rows: {len(df)} ({df['trade_date'].nunique()} dates)")

 rows: list[dict] = []
 for label in BIN_LABELS:
 sub = df[df["tau_bin"] == label]
 if sub.empty:
 rows.append({"tau_bin": label, "n_rows": 0})
 continue
 prod_skill, prod_lo, prod_hi = _skill_with_ci(sub, "pred_prod")
 svi_skill, svi_lo, svi_hi = _skill_with_ci(sub, "pred_svi")
 bld_skill, bld_lo, bld_hi = _skill_with_ci(sub, "pred_blend")

 # Optimal weight (point estimate) by exhaustive search on this bin
 best_w = 0.5
 best_skill = bld_skill
 for w in np.linspace(0.0, 1.0, 21):
 tmp = w * sub["pred_prod"] + (1 - w) * sub["pred_svi"]
 se_m = ((tmp - sub["target_dlog_iv"]) ** 2).mean()
 se_p = (sub["target_dlog_iv"] ** 2).mean()
 sk = (1 - np.sqrt(se_m) / np.sqrt(max(se_p, 1e-12))) * 100.0
 if sk > best_skill:
 best_skill = sk
 best_w = float(w)

 rows.append({
 "tau_bin": label,
 "n_rows": int(len(sub)),
 "prod_skill_pct": prod_skill,
 "prod_ci_low": prod_lo,
 "svi_skill_pct": svi_skill,
 "svi_ci_low": svi_lo,
 "blend_skill_pct": bld_skill,
 "blend_ci_low": bld_lo,
 "delta_blend_minus_prod": bld_skill - prod_skill,
 "delta_svi_minus_prod": svi_skill - prod_skill,
 "best_w_prod_in_bin": best_w,
 "best_skill_in_bin_pct": best_skill,
 "lift_optimal_vs_blend": best_skill - bld_skill,
 })

 overall_prod = _skill_with_ci(df, "pred_prod")
 overall_svi = _skill_with_ci(df, "pred_svi")
 overall_blend = _skill_with_ci(df, "pred_blend")
 overall = {
 "n_rows": int(len(df)),
 "n_dates": int(df["trade_date"].nunique()),
 "prod_skill_pct": overall_prod[0],
 "svi_skill_pct": overall_svi[0],
 "blend_skill_pct": overall_blend[0],
 }

 out = {"overall": overall, "per_bin": rows}
 json_path = OUT_DIR / "tau_per_component.json"
 md_path = OUT_DIR / "tau_per_component.md"
 json_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

 # Markdown
 lines = [
 "# Разбор смеси по τ-бинам",
 "",
 f"Paired OOS rows: **{overall['n_rows']}** ({overall['n_dates']} dates). "
 f"Overall: prod **{overall['prod_skill_pct']:+.2f}%**, "
 f"SVI **{overall['svi_skill_pct']:+.2f}%**, "
 f"blend (50/50) **{overall['blend_skill_pct']:+.2f}%**.",
 "",
 "Each tau-bin reports skill (vs persistence) for the prod sub-model, "
 "the SVI sub-model, and the 50/50 blend. `best_w_prod` = grid-search "
 "optimum prod-weight inside that bin (1.0 = pure prod, 0.0 = pure SVI). "
 "`lift_optimal` = how much would a tau-bin-conditional blend gain over "
 "the global 50/50 - upper bound on a tau-conditional re-weighting strategy.",
 "",
 "| tau-bin (days) | n | prod | SVI | blend | Δ blend-prod | best_w_prod | best_skill | lift_optimal |",
 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
 ]
 for r in rows:
 if r.get("n_rows", 0) == 0:
 lines.append(f"| {r['tau_bin']} | 0 | - | - | - | - | - | - | - |")
 continue
 lines.append(
 f"| {r['tau_bin']} | {r['n_rows']} | "
 f"{r['prod_skill_pct']:+.2f}% | {r['svi_skill_pct']:+.2f}% | "
 f"{r['blend_skill_pct']:+.2f}% | "
 f"{r['delta_blend_minus_prod']:+.2f}pp | "
 f"{r['best_w_prod_in_bin']:.2f} | {r['best_skill_in_bin_pct']:+.2f}% | "
 f"{r['lift_optimal_vs_blend']:+.2f}pp |"
 )
 md_path.write_text("\n".join(lines), encoding="utf-8")
 print(f"wrote {md_path}")
 return 0


if __name__ == "__main__":
 sys.exit(main())
