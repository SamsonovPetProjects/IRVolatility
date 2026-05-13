"""Сквозной пайплайн: загрузка → фичи → обучение → предсказание → отчёт.

Обратное преобразование: модель предсказывает Δlog(IV) с t на t+1 для
конкретного контракта. Восстанавливаем IV_{t+1} ≈ IV_t · exp(Δlog_IV_pred),
где IV_t - наблюдаемая сегодня implied vol по этому контракту.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import CFG
from data_loader import load_futures, load_options_chain, validate_chronology
from evaluate import (
    bootstrap_skill_ci,
    evaluate,
    isotonic_calendar_clip,
    no_arb_panel,
    walk_forward_by_year,
)
from features import build_dataset
from model import (
    BlendedIVModel, BucketIVModel, DateExpandingSplit, IVModel,
    TARGET_COL, make_iv_model,
)

log = logging.getLogger(__name__)

# Куда складываем отчёты и модели:
#   reports/current/      - последний прогон в проде (перезаписывается)
#   reports/_cache/       - кэш фрейма фичей (в гитигноре)
#   logs/                 - все логи
REPORTS_DIR = Path("reports") / "current"
MODELS_DIR = Path("models")


def run_training(
    start: date | None = None,
    end: date | None = None,
    save_to: Path | None = None,
    feature_cache: Path | None = None,
) -> tuple[IVModel | BucketIVModel | BlendedIVModel, pd.DataFrame, dict]:
    start = start or CFG.data.start_date
    end = end or CFG.data.end_date

    if feature_cache is not None and feature_cache.exists():
        log.info("loading feature frame from cache: %s", feature_cache)
        df = pd.read_parquet(feature_cache)
        d = pd.to_datetime(df["trade_date"])
        df = df[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].reset_index(drop=True)
        log.info("feature frame (cached): rows=%d, dates=%d", len(df), df["trade_date"].nunique())
    else:
        log.info("loading %s..%s", start, end)
        options, opt_stats = load_options_chain(start, end)
        futures, fut_stats = load_futures(start, end)
        log.info("options: %s | futures: %s", opt_stats, fut_stats)
        if options.empty or futures.empty:
            raise RuntimeError("ISS returned empty options or futures frame")
        validate_chronology(options)
        validate_chronology(futures)
        df = build_dataset(options, futures)
        log.info("feature frame: rows=%d, dates=%d", len(df), df["trade_date"].nunique())
        if feature_cache is not None:
            feature_cache.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(feature_cache, index=False)
            log.info("cached feature frame -> %s", feature_cache)

    df = df.dropna(subset=[TARGET_COL])
    log.info("after target dropna: rows=%d", len(df))

    model = make_iv_model()
    cv_info = model.cv_fit(df)
    if isinstance(model, BlendedIVModel):
        log.info("blend (w_a=%.2f) CV: %s=… / %s=…  (per-sub `short`/`long` keys nested)",
                 model.weight_a, model.label_a, model.label_b)
    elif isinstance(model, BucketIVModel):
        log.info("per-bucket CV: short=%s | long=%s",
                 cv_info.get("short", {}).get("cv_scores", []),
                 cv_info.get("long", {}).get("cv_scores", []))
    else:
        log.info("CV mean %s = %.5f", CFG.model.eval_metric,
                 float(np.mean(cv_info["cv_scores"])))

    if save_to is None:
        save_to = MODELS_DIR / "rts_iv_catboost.cbm"
    model.save(save_to)
    if isinstance(model, BlendedIVModel):
        log.info("saved blend to %s.{%s,%s}.cbm + .blend.json (w_a=%.2f)",
                 save_to.with_suffix(""), model.label_a, model.label_b, model.weight_a)
    elif isinstance(model, BucketIVModel):
        log.info("saved per-bucket models to %s.{short,long}.cbm + .bucket.json", save_to.with_suffix(""))
    else:
        log.info("saved model to %s + .meta.json", save_to)

    return model, df, cv_info


def predict_iv(model: IVModel, df: pd.DataFrame) -> pd.DataFrame:
    """Вернуть фрейм с предсказанной Δlog(IV) и восстановленной IV_{t+1}."""
    out = df.copy()
    out["pred_dlog_iv"] = model.predict(out)
    out["pred_log_iv_next"] = out["log_iv"] + out["pred_dlog_iv"]
    out["pred_iv_next"] = np.exp(out["pred_log_iv_next"])
    return out


# ---------------------------------------------------------------------------
# OOS-оценка: прогоняем сплиттер заново и предсказываем каждый val-фолд
# моделью, обученной только на соответствующем train-куске. Финальная модель
# в run_training учится на всех данных - оценка по ней была бы in-sample.
# Для отчёта используем OOS-вариант.
# ---------------------------------------------------------------------------

def oos_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Собрать OOS-предсказания по всем val-фолдам CV."""
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    splitter = DateExpandingSplit()
    parts = []
    for fold, (tr, va) in enumerate(splitter.split(df)):
        m = make_iv_model()
        m.cv_fit(df.iloc[tr].copy())  # внутренний CV на train-куске для early stop
        pred = m.predict(df.iloc[va])
        sub = df.iloc[va].copy()
        sub["pred_dlog_iv"] = pred
        sub["fold"] = fold
        parts.append(sub)
        log.info("oos fold %d: n=%d", fold, len(sub))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------

def _write_report(
    df_oos: pd.DataFrame,
    cv_info: dict,
    feat_imp: pd.Series,
    out_path: Path,
    *,
    start: date,
    end: date,
) -> None:
    rep = evaluate(df_oos, pred_col="pred_dlog_iv")
    md_lines: list[str] = []
    md_lines.append(f"# RTS IV forecast - evaluation report")
    md_lines.append("")
    md_lines.append(f"- Window: `{start}` .. `{end}`")
    md_lines.append(f"- Rows used (OOS): **{len(df_oos)}**, dates: **{df_oos['trade_date'].nunique()}**")
    md_lines.append(f"- Generated: {datetime.now().isoformat(timespec='seconds')}")
    md_lines.append("")
    md_lines.append("## Out-of-sample metrics (Δlog IV target)")
    md_lines.append("")
    md_lines.append(f"| metric | value |")
    md_lines.append(f"| --- | --- |")
    md_lines.append(f"| RMSE Δlog(IV) (model) | {rep.overall['rmse_dlog_iv']:.5f} |")
    md_lines.append(f"| RMSE Δlog(IV) (persistence baseline) | {rep.baselines['persistence_rmse']:.5f} |")
    md_lines.append(f"| RMSE Δlog(IV) (EWMA baseline) | {rep.baselines['ewma_rmse']:.5f} |")
    md_lines.append(f"| RMSE IV next (model, vol points) | {rep.overall['rmse_iv_next']:.5f} |")
    md_lines.append("")
    skill = 1.0 - rep.overall["rmse_dlog_iv"] / max(rep.baselines["persistence_rmse"], 1e-12)
    md_lines.append(f"**Skill vs persistence:** {skill * 100:+.1f}% (positive = beats baseline).")
    md_lines.append("")
    ci = bootstrap_skill_ci(df_oos)
    md_lines.append(
        f"**Bootstrap 95% CI on skill** ({ci['n_resamples_used']} resamples over "
        f"{ci['n_dates']} trade dates): [{ci['skill_ci_low']*100:+.1f}%, "
        f"{ci['skill_ci_high']*100:+.1f}%]."
    )
    md_lines.append("")
    md_lines.append("## CV inner-fold scores (train-side early stop)")
    md_lines.append("")
    for i, (s, n) in enumerate(zip(cv_info["cv_scores"], cv_info["best_iters"])):
        md_lines.append(f"- fold {i}: RMSE={s:.5f}  best_iter={n}")
    md_lines.append("")
    md_lines.append(f"Final-model iterations: **{cv_info['final_iters']}**")
    md_lines.append("")
    md_lines.append("## Bucketed RMSE - (m, days-to-expiry)")
    md_lines.append("")
    md_lines.append("```")
    md_lines.append(rep.by_bucket.to_string(index=False))
    md_lines.append("```")
    md_lines.append("")

    # Walk-forward по годам - устойчиво ли преимущество при смене режимов?
    wf = walk_forward_by_year(df_oos)
    if not wf.empty:
        md_lines.append("## Walk-forward skill by calendar year")
        md_lines.append("")
        md_lines.append("```")
        md_lines.append(wf.to_string(index=False))
        md_lines.append("```")
        md_lines.append("")

    # Проверки no-arb на предсказанной поверхности
    arb = no_arb_panel(df_oos)
    md_lines.append("## No-arb violation rates (predicted surface)")
    md_lines.append("")
    md_lines.append(f"| check | rate | n |")
    md_lines.append(f"| --- | --- | --- |")
    md_lines.append(f"| butterfly (∂²C/∂K² ≥ 0) | {arb['butterfly_rate']*100:.2f}% | {arb['butterfly_n']} |")
    md_lines.append(f"| calendar (C(τ_far) ≥ C(τ_near)) | {arb['calendar_rate']*100:.2f}% | {arb['calendar_n']} |")
    md_lines.append(f"| wing monotonicity (|m|>0.10 outward) | {arb['wing_rate']*100:.2f}% | {arb['wing_n']} |")
    md_lines.append("")

    md_lines.append("## Top feature importances")
    md_lines.append("")
    md_lines.append("```")
    md_lines.append(feat_imp.head(20).to_string())
    md_lines.append("```")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    log.info("wrote report → %s", out_path)


def _save_oos_parquet(df_oos: pd.DataFrame, out_path: Path) -> None:
    """Сохранить OOS-предсказания c координатами поверхности (F, K, expiry).

    Нужны последующим инструментам no-arb и бектестингу. Перезаписывает файл,
    если он уже есть.
    """
    extra = [c for c in ("F", "K", "opt_expiry") if c in df_oos.columns]
    out_cols = [
        "trade_date", "SECID", "m", "tau", "log_iv", "log_iv_lag",
        TARGET_COL, "pred_dlog_iv", "fold", *extra,
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_oos[out_cols].to_parquet(out_path, index=False)
    log.info("wrote OOS predictions → %s", out_path)


def _save_feature_importance_plot(feat_imp: pd.Series, out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        log.warning("matplotlib unavailable, skipping plot: %s", e)
        return
    top = feat_imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="#1f77b4")
    ax.set_title("Top 20 feature importances (CatBoost)")
    ax.set_xlabel("importance")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    log.info("wrote plot → %s", out_path)


def run_with_report(
    start: date | None = None,
    end: date | None = None,
    feature_cache: Path | None = None,
) -> dict:
    """Обучить модель, посчитать OOS-метрики, сложить артефакты в reports/ и models/."""
    start = start or CFG.data.start_date
    end = end or CFG.data.end_date
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model, df, cv_info = run_training(start=start, end=end, feature_cache=feature_cache)
    df_oos = oos_predictions(df)

    rep_path = REPORTS_DIR / "evaluation.md"
    json_path = REPORTS_DIR / "evaluation.json"
    plot_path = REPORTS_DIR / "feature_importance.png"
    pred_path = REPORTS_DIR / "oos_predictions.parquet"

    feat_imp = model.feature_importances()

    def _flatten_bucket(b: dict) -> dict:
        return {
            "cv_scores": (b.get("short", {}).get("cv_scores", [])
                          + b.get("long", {}).get("cv_scores", [])),
            "best_iters": (b.get("short", {}).get("best_iters", [])
                           + b.get("long", {}).get("best_iters", [])),
            "final_iters": int(b.get("short", {}).get("final_iters", 0)
                               + b.get("long", {}).get("final_iters", 0)),
        }

    # Структура cv_info зависит от типа модели; для отчёта приводим к плоскому виду.
    # У blend cv_info вложенный: {prod: {short,long}, svi: {short,long}} -
    # склеиваем по очереди фолды, чтобы в отчёте был полный список.
    if isinstance(model, BlendedIVModel):
        sub_a = _flatten_bucket(cv_info.get(model.label_a, {}))
        sub_b = _flatten_bucket(cv_info.get(model.label_b, {}))
        flat_cv = {
            "cv_scores": sub_a["cv_scores"] + sub_b["cv_scores"],
            "best_iters": sub_a["best_iters"] + sub_b["best_iters"],
            "final_iters": sub_a["final_iters"] + sub_b["final_iters"],
        }
    elif isinstance(model, BucketIVModel):
        flat_cv = _flatten_bucket(cv_info)
    else:
        flat_cv = cv_info

    # Сохраняем OOS-предсказания ДО написания отчёта, чтобы падение в отчёте
    # не уничтожало дорогостоящие предсказания. Внизу функции запись повторяется
    # - это безвредный дубликат.
    _save_oos_parquet(df_oos, pred_path)
    _write_report(df_oos, flat_cv, feat_imp, rep_path, start=start, end=end)
    _save_feature_importance_plot(feat_imp, plot_path)

    rep = evaluate(df_oos, pred_col="pred_dlog_iv")
    ci = bootstrap_skill_ci(df_oos)
    wf = walk_forward_by_year(df_oos)
    arb = no_arb_panel(df_oos)

    # Изотоническая пост-обработка против календарного арбитража. Skill почти
    # не двигается (это L2-проекция в пространстве цен), а доля нарушений
    # календарного no-arb заметно падает. Кладём обе панели рядом, чтобы
    # сравнение было прозрачно в json/md.
    try:
        df_iso = isotonic_calendar_clip(df_oos)
        rep_iso = evaluate(df_iso, pred_col="pred_dlog_iv_iso")
        ci_iso = bootstrap_skill_ci(df_iso, pred_col="pred_dlog_iv_iso")
        arb_iso = no_arb_panel(df_iso, pred_col="pred_dlog_iv_iso")
        iso_block = {
            "overall": rep_iso.overall,
            "skill_ci": ci_iso,
            "no_arb": arb_iso,
        }
    except Exception as e:
        log.warning("isotonic post-process failed: %s", e)
        iso_block = {"error": str(e)}

    summary = {
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "rows_oos": int(len(df_oos)),
        "dates_oos": int(df_oos["trade_date"].nunique()),
        "overall": rep.overall,
        "baselines": rep.baselines,
        "skill_ci": ci,
        "walk_forward": wf.to_dict(orient="records") if not wf.empty else [],
        "no_arb": arb,
        "isotonic_post": iso_block,
        "model_config": {
            "loss_function": CFG.model.loss_function,
            "use_per_bucket": CFG.model.use_per_bucket,
            "bucket_threshold_days": CFG.model.bucket_threshold_days,
        },
        "cv": {
            "scores": [float(x) for x in flat_cv["cv_scores"]],
            "best_iters": [int(x) for x in flat_cv["best_iters"]],
            "final_iters": int(flat_cv["final_iters"]),
        },
        "feature_importance_top10": {
            str(k): float(v) for k, v in feat_imp.head(10).items()
        },
    }
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    # Сохраняем доп. координаты поверхности (F, K, opt_expiry) - нужны для
    # последующего анализа no-arb.
    extra = [c for c in ("F", "K", "opt_expiry") if c in df_oos.columns]
    df_oos[[
        "trade_date", "SECID", "m", "tau", "log_iv", "log_iv_lag",
        TARGET_COL, "pred_dlog_iv", "fold", *extra,
    ]].to_parquet(pred_path, index=False)
    log.info("wrote OOS predictions → %s", pred_path)
    return summary


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=_parse_date, default=None)
    p.add_argument("--end", type=_parse_date, default=None)
    p.add_argument("--days", type=int, default=None,
                   help="convenience: end - days (overrides --start)")
    p.add_argument("--no-report", action="store_true",
                   help="train only, skip OOS evaluation and report writing")
    p.add_argument("--blend", action="store_true",
                   help="включить BlendedIVModel для этого прогона (0.5*prod + 0.5*svi)")
    p.add_argument("--feature-cache", type=str, default=None,
                   help="parquet path to cache the feature frame; "
                        "first run builds + writes, subsequent runs read")
    args = p.parse_args()

    end = args.end or CFG.data.end_date
    start = args.start
    if args.days is not None:
        start = end - timedelta(days=args.days)

    if args.blend:
        # CFG - frozen dataclass; обходим через object.__setattr__
        object.__setattr__(CFG.model, "use_blend", True)
        log.info("blend override: use_blend=True (weight_a=%.2f)",
                 CFG.model.blend_weight_a)

    fcache = Path(args.feature_cache) if args.feature_cache else None

    if args.no_report:
        run_training(start=start, end=end, feature_cache=fcache)
    else:
        summary = run_with_report(start=start, end=end, feature_cache=fcache)
        print(json.dumps(summary, indent=2, default=str))
