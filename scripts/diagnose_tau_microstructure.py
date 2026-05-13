"""Подробная диагностика ошибок по τ-бинам.

Где «прячется» RMSE по сроку до экспирации? На короткой стороне
(τ ∈ (5, 30]) лежит большая часть OOS-строк и в 2× более высокая ошибка,
чем на длинной. Этот скрипт раскладывает метрики по τ-бинам, чтобы
понять: «оставить всё / отрезать τ<N / отдельная модель на ближнем
конце».

Выход: `reports/phase8/tau_microstructure.{json,md}`.

Диагностики (на парных prod+blend OOS-предсказаниях, без переобучения):
 D1. На каждый τ-бин: число строк, дат, mean|target|, std target.
 D2. RMSE модели vs persistence по бинам; skill + бутстрэп CI по датам.
 D3. std |остатков| - это нижняя граница достижимой RMSE.
 D4. Лаг-1 ACF остатков внутри SECID (усреднено по SECID с ≥5 наблюдений).
     Отрицательный = овершут/коррекция, около нуля = белый шум.
 D5. Сравнение |pred| с реализованным: mean и p90 ratio. >1 = переоценка.
 D6. Медианы pred и target по дням - проверка на смещение.

Бины: 5-дневные окна в τ_days = tau*365 - [5,10), [10,15), [15,20),
[20,25), [25,30), [30,45), [45,60), [60,90), [90,120), [120,180].
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = ROOT / "reports" / "current" / "oos_predictions.parquet"
OUT_DIR = ROOT / "reports" / "phase8"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TAU_BINS_DAYS = [5, 10, 15, 20, 25, 30, 45, 60, 90, 120, 180]
BIN_LABELS = [f"[{a},{b})" for a, b in zip(TAU_BINS_DAYS[:-1], TAU_BINS_DAYS[1:])]
N_BOOT = 1000
RNG = np.random.default_rng(20260506)


def _bootstrap_skill_ci(df: pd.DataFrame, n_boot: int = N_BOOT) -> tuple[float, float, float]:
 """Resample over trade dates; return (skill_pct, ci_lo, ci_hi)."""
 if df.empty:
 return float("nan"), float("nan"), float("nan")
 by_date = df.groupby(df["trade_date"]).agg(
 sse_model=("se_model", "sum"),
 sse_pers=("se_pers", "sum"),
 n=("target_dlog_iv", "size"),
 )
 dates = by_date.index.to_numpy()
 if len(dates) < 2:
 rmse_m = float(np.sqrt(by_date["sse_model"].sum() / by_date["n"].sum()))
 rmse_p = float(np.sqrt(by_date["sse_pers"].sum() / by_date["n"].sum()))
 skill = 1.0 - rmse_m / rmse_p if rmse_p > 0 else float("nan")
 return skill * 100.0, float("nan"), float("nan")

 samples = RNG.choice(len(dates), size=(n_boot, len(dates)), replace=True)
 sse_m = by_date["sse_model"].to_numpy()
 sse_p = by_date["sse_pers"].to_numpy()
 n_arr = by_date["n"].to_numpy()
 skills = np.empty(n_boot)
 for i in range(n_boot):
 idx = samples[i]
 rmse_m = np.sqrt(sse_m[idx].sum() / max(n_arr[idx].sum(), 1))
 rmse_p = np.sqrt(sse_p[idx].sum() / max(n_arr[idx].sum(), 1))
 skills[i] = 1.0 - rmse_m / rmse_p if rmse_p > 0 else np.nan

 point = 1.0 - np.sqrt(sse_m.sum() / n_arr.sum()) / np.sqrt(sse_p.sum() / n_arr.sum())
 lo, hi = np.nanpercentile(skills, [2.5, 97.5])
 return float(point * 100.0), float(lo * 100.0), float(hi * 100.0)


def _per_secid_lag1_acf(s: pd.Series) -> float:
 """Lag-1 autocorr of residuals across consecutive trade-dates of one SECID.
 Pandas autocorr uses pairwise-aligned shifted series - fine for our use."""
 s = s.dropna()
 if len(s) < 5:
 return np.nan
 return float(s.autocorr(lag=1))


def diagnose() -> dict:
 df = pd.read_parquet(PRED_PATH)
 df["tau_days"] = df["tau"] * 365.0
 df["resid"] = df["pred_dlog_iv"] - df["target_dlog_iv"]
 df["se_model"] = df["resid"] ** 2
 df["se_pers"] = df["target_dlog_iv"] ** 2 # persistence predicts 0 for Δlog_iv
 df["abs_pred"] = df["pred_dlog_iv"].abs()
 df["abs_target"] = df["target_dlog_iv"].abs()

 df["tau_bin"] = pd.cut(
 df["tau_days"],
 bins=TAU_BINS_DAYS,
 right=False,
 labels=BIN_LABELS,
 include_lowest=True,
 )

 rows: list[dict] = []
 for label in BIN_LABELS:
 sub = df[df["tau_bin"] == label]
 if sub.empty:
 rows.append({"tau_bin": label, "n_rows": 0})
 continue
 n_rows = len(sub)
 n_dates = sub["trade_date"].nunique()
 n_secids = sub["SECID"].nunique()

 rmse_m = float(np.sqrt(sub["se_model"].mean()))
 rmse_p = float(np.sqrt(sub["se_pers"].mean()))
 skill_point, skill_lo, skill_hi = _bootstrap_skill_ci(sub)

 std_resid = float(sub["resid"].std(ddof=1))
 std_target = float(sub["target_dlog_iv"].std(ddof=1))
 # Signal-to-noise: variance explained = 1 - var(resid)/var(target)
 var_explained = 1.0 - (std_resid ** 2) / max(std_target ** 2, 1e-12)

 # ACF: per-SECID lag-1 of residuals, averaged across SECIDs with enough obs
 acf_per_secid = (
 sub.sort_values("trade_date")
 .groupby("SECID")["resid"]
 .apply(_per_secid_lag1_acf)
 .dropna()
 )
 acf_target = (
 sub.sort_values("trade_date")
 .groupby("SECID")["target_dlog_iv"]
 .apply(_per_secid_lag1_acf)
 .dropna()
 )
 acf_resid_mean = float(acf_per_secid.mean()) if len(acf_per_secid) > 0 else float("nan")
 acf_resid_n = int(len(acf_per_secid))
 acf_target_mean = float(acf_target.mean()) if len(acf_target) > 0 else float("nan")

 # Pred magnitude vs realised
 mean_abs_pred = float(sub["abs_pred"].mean())
 mean_abs_target = float(sub["abs_target"].mean())
 p90_pred = float(sub["abs_pred"].quantile(0.90))
 p90_target = float(sub["abs_target"].quantile(0.90))
 pred_to_target_mean = mean_abs_pred / max(mean_abs_target, 1e-12)
 pred_to_target_p90 = p90_pred / max(p90_target, 1e-12)

 # Per-day median bias
 per_day = sub.groupby("trade_date").agg(
 med_pred=("pred_dlog_iv", "median"),
 med_target=("target_dlog_iv", "median"),
 )
 bias_med = float((per_day["med_pred"] - per_day["med_target"]).median())

 rows.append(
 {
 "tau_bin": label,
 "n_rows": int(n_rows),
 "n_dates": int(n_dates),
 "n_secids": int(n_secids),
 "rmse_model": rmse_m,
 "rmse_persistence": rmse_p,
 "skill_pct": skill_point,
 "skill_ci_low": skill_lo,
 "skill_ci_high": skill_hi,
 "std_target": std_target,
 "std_resid": std_resid,
 "var_explained": float(var_explained),
 "acf1_resid_mean": acf_resid_mean,
 "acf1_resid_n": acf_resid_n,
 "acf1_target_mean": acf_target_mean,
 "mean_abs_pred": mean_abs_pred,
 "mean_abs_target": mean_abs_target,
 "p90_abs_pred": p90_pred,
 "p90_abs_target": p90_target,
 "ratio_mean_abs": float(pred_to_target_mean),
 "ratio_p90_abs": float(pred_to_target_p90),
 "bias_median_per_day": bias_med,
 }
 )

 # Aggregate: total at the cutpoints (drop τ < N for N in candidate set)
 cuts = [5, 10, 15, 20, 25, 30]
 cut_summary: list[dict] = []
 for cut in cuts:
 sub = df[df["tau_days"] >= cut]
 if sub.empty:
 cut_summary.append({"cut_days": cut, "n_rows": 0})
 continue
 rmse_m = float(np.sqrt(sub["se_model"].mean()))
 rmse_p = float(np.sqrt(sub["se_pers"].mean()))
 skill_point, skill_lo, skill_hi = _bootstrap_skill_ci(sub)
 cut_summary.append(
 {
 "cut_days": cut,
 "n_rows": int(len(sub)),
 "rows_kept_pct": float(100.0 * len(sub) / len(df)),
 "n_dates": int(sub["trade_date"].nunique()),
 "rmse_model": rmse_m,
 "rmse_persistence": rmse_p,
 "skill_pct": skill_point,
 "skill_ci_low": skill_lo,
 "skill_ci_high": skill_hi,
 }
 )

 # Overall reference
 skill_overall, ci_lo_overall, ci_hi_overall = _bootstrap_skill_ci(df)
 overall = {
 "n_rows": int(len(df)),
 "n_dates": int(df["trade_date"].nunique()),
 "rmse_model": float(np.sqrt(df["se_model"].mean())),
 "rmse_persistence": float(np.sqrt(df["se_pers"].mean())),
 "skill_pct": skill_overall,
 "skill_ci_low": ci_lo_overall,
 "skill_ci_high": ci_hi_overall,
 }

 return {"overall": overall, "per_bin": rows, "cut_sweep": cut_summary}


def render_md(result: dict) -> str:
 o = result["overall"]
 lines = [
 "# Диагностика по τ-микроструктуре",
 "",
 f"OOS rows: **{o['n_rows']}**, dates: **{o['n_dates']}**, "
 f"overall skill **{o['skill_pct']:+.2f}%** "
 f"(CI [{o['skill_ci_low']:+.2f}%, {o['skill_ci_high']:+.2f}%]).",
 "",
 "## Per-τ bin",
 "",
 "Skill = 1 − RMSE(model)/RMSE(persistence). Persistence predicts 0 "
 "for Δlog_iv (i.e. log_iv unchanged day-over-day).",
 "",
 "| τ-bin (days) | n | dates | RMSE model | RMSE pers | skill % | "
 "CI low | CI high | std target | std resid | varexpl | "
 "acf1 resid | acf1 target | ratio |pred|/|tgt| | ratio p90 | bias_med |",
 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
 ]
 for r in result["per_bin"]:
 if r.get("n_rows", 0) == 0:
 lines.append(f"| {r['tau_bin']} | 0 | - | - | - | - | - | - | - | - | - | - | - | - | - | - |")
 continue
 lines.append(
 f"| {r['tau_bin']} | {r['n_rows']} | {r['n_dates']} | "
 f"{r['rmse_model']:.5f} | {r['rmse_persistence']:.5f} | "
 f"{r['skill_pct']:+.2f}% | {r['skill_ci_low']:+.2f}% | {r['skill_ci_high']:+.2f}% | "
 f"{r['std_target']:.5f} | {r['std_resid']:.5f} | "
 f"{r['var_explained']*100:+.2f}% | "
 f"{r['acf1_resid_mean']:+.3f} | {r['acf1_target_mean']:+.3f} | "
 f"{r['ratio_mean_abs']:.2f} | {r['ratio_p90_abs']:.2f} | "
 f"{r['bias_median_per_day']:+.4f} |"
 )
 lines.extend(
 [
 "",
 "## Drop-τ-cutoff sweep",
 "",
 "Counter-factual: if we filtered training and prediction to "
 "`tau_days >= cut`, what would full-window skill look like? "
 "(Computed on cached prod-blend OOS preds; does NOT retrain.)",
 "",
 "| cut (days) | rows kept | % kept | dates | RMSE model | RMSE pers | skill % | CI low | CI high |",
 "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
 ]
 )
 for c in result["cut_sweep"]:
 if c.get("n_rows", 0) == 0:
 continue
 lines.append(
 f"| ≥ {c['cut_days']} | {c['n_rows']} | {c['rows_kept_pct']:.1f}% | "
 f"{c['n_dates']} | {c['rmse_model']:.5f} | {c['rmse_persistence']:.5f} | "
 f"{c['skill_pct']:+.2f}% | {c['skill_ci_low']:+.2f}% | {c['skill_ci_high']:+.2f}% |"
 )
 lines.extend(
 [
 "",
 "## Reading guide",
 "",
 "- **std target**: noise floor (max useful RMSE = std_target if model "
 "predicted 0). Tells you the signal magnitude available.",
 "- **var_explained**: 1 − var(resid)/var(target). Negative = model "
 "is *worse* than predicting 0 because residuals are wider than "
 "target itself.",
 "- **acf1 resid**: lag-1 autocorr of model residuals inside each "
 "SECID. Negative = overshoot (model over-corrects, then under-"
 "corrects). Near zero = no exploitable structure left.",
 "- **acf1 target**: same on raw target. If high, target itself has "
 "predictable autocorrelation - model may be missing it.",
 "- **ratio |pred|/|target|** (mean and p90): >1 = predictions are "
 "wider than realised moves (over-prediction / noise amplification). "
 "<1 = under-prediction (CatBoost shrinking toward 0).",
 "- **bias_median_per_day**: median of (median_pred − median_target) "
 "across days; non-zero = systematic directional bias inside the bin.",
 ]
 )
 return "\n".join(lines)


def main() -> int:
 if not PRED_PATH.exists():
 print(f"missing {PRED_PATH}", file=sys.stderr)
 return 2
 result = diagnose()
 json_path = OUT_DIR / "tau_microstructure.json"
 md_path = OUT_DIR / "tau_microstructure.md"
 json_path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
 md_path.write_text(render_md(result), encoding="utf-8")
 print(f"wrote {json_path}")
 print(f"wrote {md_path}")
 print()
 print(render_md(result))
 return 0


if __name__ == "__main__":
 sys.exit(main())
