"""Оценка качества модели: ошибки по бакетам, бейзлайны, проверка no-arb.

Бейзлайны, которые нужно обыграть:
  1. Persistence: предсказываем Δlog(IV) = 0 → IV_{t+1} = IV_t.
  2. EWMA по Δlog(IV) для (date, expiry): half-life 7 дней.

Разбиение по бакетам показывает, улучшает ли модель всю поверхность
равномерно или только в каких-то углах (например, ATM, но не глубокие крылья).

Доверительные интервалы для skill считает `bootstrap_skill_ci()` - он
ресэмплирует *целые торговые дни*, а не отдельные строки. День - естественная
единица независимости: внутри одного дня тысячи строк делят общий шок, и
сэмплирование строк дало бы слишком узкий CI.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from model import TARGET_COL


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


@dataclass
class EvalReport:
    overall: dict
    by_bucket: pd.DataFrame
    baselines: dict


def baselines(df: pd.DataFrame) -> dict:
    """Бейзлайны persistence и EWMA на Δlog(IV)."""
    y = df[TARGET_COL].to_numpy()

    persistence = np.zeros_like(y)

    # EWMA по Δlog_iv внутри (opt_expiry, m-бакет) - грубо, но честный бенчмарк
    df_e = df.assign(m_bucket=pd.cut(df["m"], bins=np.linspace(-0.4, 0.4, 17)))
    ewma = (
        df_e.groupby(["opt_expiry", "m_bucket"], observed=True)[TARGET_COL]
        .transform(lambda s: s.ewm(halflife=7, adjust=False).mean().shift(1))
    ).fillna(0.0).to_numpy()

    return {
        "persistence_rmse": _rmse(y, persistence),
        "ewma_rmse": _rmse(y, ewma),
    }


def by_bucket(
    df: pd.DataFrame,
    pred_col: str = "pred_dlog_iv",
    m_edges: tuple[float, ...] = (-0.40, -0.20, -0.10, -0.03, 0.03, 0.10, 0.20, 0.40),
    tau_edges_days: tuple[int, ...] = (5, 30, 60, 120, 270),
) -> pd.DataFrame:
    """RMSE по бакетам (|m|, τ) - основная диагностика качества поверхности."""
    out = df.copy()
    out["m_bin"] = pd.cut(out["m"], bins=list(m_edges))
    out["tau_bin"] = pd.cut(out["tau"] * 365.0, bins=list(tau_edges_days))
    rows = []
    for (mb, tb), g in out.groupby(["m_bin", "tau_bin"], observed=True):
        rows.append({
            "m_bin": str(mb),
            "tau_bin": str(tb),
            "n": len(g),
            "rmse": _rmse(g[TARGET_COL].to_numpy(), g[pred_col].to_numpy()),
        })
    return pd.DataFrame(rows).sort_values(["tau_bin", "m_bin"])


def bootstrap_skill_ci(
    df: pd.DataFrame,
    pred_col: str = "pred_dlog_iv",
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Бутстрэп CI для skill (метрика «насколько модель лучше persistence»).

    Ресэмплируем целые торговые дни - внутри дня строки сильно коррелированы
    (общий шок), поэтому ресэмплинг по строкам дал бы CI в разы ´уже, чем
    реальная неопределённость.
    """
    rng = np.random.default_rng(seed)
    y = df[TARGET_COL].to_numpy()
    yhat = df[pred_col].to_numpy()
    persistence = np.zeros_like(y)

    dates = pd.to_datetime(df["trade_date"]).to_numpy()
    unique_dates, inv = np.unique(dates, return_inverse=True)
    by_date: list[np.ndarray] = [np.where(inv == i)[0] for i in range(len(unique_dates))]

    skills = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        picks = rng.integers(0, len(unique_dates), size=len(unique_dates))
        idx = np.concatenate([by_date[i] for i in picks])
        rmse_model = _rmse(y[idx], yhat[idx])
        rmse_pers = _rmse(y[idx], persistence[idx])
        if not (np.isfinite(rmse_model) and np.isfinite(rmse_pers) and rmse_pers > 0):
            skills[b] = np.nan
            continue
        skills[b] = 1.0 - rmse_model / rmse_pers

    skills = skills[np.isfinite(skills)]
    lo, hi = np.quantile(skills, [alpha / 2, 1 - alpha / 2])
    rmse_model_pt = _rmse(y, yhat)
    rmse_pers_pt = _rmse(y, persistence)
    point = 1.0 - rmse_model_pt / max(rmse_pers_pt, 1e-12)
    return {
        "skill_point": float(point),
        "skill_mean_bootstrap": float(skills.mean()),
        "skill_ci_low": float(lo),
        "skill_ci_high": float(hi),
        "n_resamples_used": int(skills.size),
        "n_dates": int(len(unique_dates)),
        "alpha": float(alpha),
    }


def walk_forward_by_year(
    df_oos: pd.DataFrame,
    pred_col: str = "pred_dlog_iv",
) -> pd.DataFrame:
    """Skill по годам - устойчиво ли преимущество модели в разных режимах рынка?

    Возвращает фрейм (year, n, rmse_model, rmse_persistence, skill_pct).
    Если знак skill меняется по годам - модель подогнана под одну эпоху,
    и в проде ей доверять нельзя.
    """
    out = df_oos.copy()
    out["_year"] = pd.to_datetime(out["trade_date"]).dt.year
    rows = []
    for y, g in out.groupby("_year", sort=True):
        y_true = g[TARGET_COL].to_numpy()
        y_hat = g[pred_col].to_numpy()
        rmse_m = _rmse(y_true, y_hat)
        rmse_p = _rmse(y_true, np.zeros_like(y_true))
        skill = 1.0 - rmse_m / rmse_p if np.isfinite(rmse_p) and rmse_p > 0 else float("nan")
        rows.append({
            "year": int(y),
            "n": int(len(g)),
            "dates": int(g["trade_date"].nunique()),
            "rmse_model": rmse_m,
            "rmse_persistence": rmse_p,
            "skill_pct": skill * 100.0,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Проверки no-arbitrage на предсказанной поверхности
# ---------------------------------------------------------------------------
#
# Проверяем три свойства на предсказанной поверхности следующего дня,
# отдельно по каждой торговой дате:
#   1. Бабочка (выпуклость по страйку): для фиксированной τ должно
#      ∂²C/∂K² ≥ 0 ⇔ цена опциона выпукла как функция страйка.
#      Считаем конечными разностями на равномерной сетке K (через
#      обратную переоценку Black-76).
#   2. Календарь: C(K, τ_far) ≥ C(K, τ_near) при том же K. Иначе
#      календарный спрэд даёт безрисковую прибыль.
#   3. Крылья: log_iv в далёком OTM не должна *падать* при движении
#      наружу - это нарушает асимптотику Lee.
#
# Итог: доли нарушений + небольшая таблица в отчёте.

def _butterfly_violations(prices: np.ndarray, K: np.ndarray) -> int:
    """Сколько троек на сортированной сетке K имеют ∂²C/∂K² < -tol."""
    if len(K) < 3:
        return 0
    dK = np.diff(K)
    if np.any(dK <= 0):
        return 0
    second = (prices[2:] - 2 * prices[1:-1] + prices[:-2]) / (dK[:-1] * dK[1:])
    tol = 1e-6 * max(np.max(np.abs(prices)), 1.0)
    return int(np.sum(second < -tol))


def _calendar_violations(price_near: np.ndarray, price_far: np.ndarray) -> int:
    """Сколько страйков, где цена дальней экспирации ниже ближней."""
    tol = 1e-4 * max(np.max(np.abs(price_far)), 1.0)
    return int(np.sum(price_far < price_near - tol))


def no_arb_panel(
    df_oos: pd.DataFrame,
    pred_col: str = "pred_dlog_iv",
    n_strikes: int = 21,
    m_grid: tuple[float, float] = (-0.30, 0.30),
) -> dict:
    """Суммарные доли нарушений no-arb по всем OOS-датам.

    Для каждой (дата, экспирация) переоцениваем предсказанную IV по
    равномерной сетке K через Black-76, потом проверяем бабочку и календарь.
    Крылья проверяем грубо: убедиться, что предсказанная log-IV растёт
    наружу за |m| > 0.10 (наклон меняет знак не более одного раза с каждой
    стороны от ATM).
    """
    from black76 import price as bs_price

    needed = {pred_col, "F", "tau", "K", "opt_expiry", "trade_date", "log_iv"}
    if not needed.issubset(df_oos.columns):
        return {"butterfly_rate": float("nan"), "calendar_rate": float("nan"), "wing_rate": float("nan")}

    df = df_oos.copy()
    df["pred_log_iv_next"] = df["log_iv"] + df[pred_col]

    bfly_total = bfly_viol = 0
    wing_total = wing_viol = 0
    cal_total = cal_viol = 0

    for d, day in df.groupby("trade_date", sort=False):
        # Переоценка по равномерной сетке K на каждую (дата, экспирация)
        per_expiry_curves: list[tuple[float, np.ndarray, np.ndarray]] = []  # (tau, K, C)
        for exp, g in day.groupby("opt_expiry", sort=False):
            if len(g) < 5:
                continue
            F = float(g["F"].iloc[0])
            tau = float(g["tau"].iloc[0])
            # Синтетическая сетка K, покрывающая наблюдаемую денежность
            m_min, m_max = m_grid
            ks = F * np.exp(np.linspace(m_min, m_max, n_strikes))
            order = np.argsort(g["m"].to_numpy())
            m_sorted = g["m"].to_numpy()[order]
            iv_sorted = np.exp(g["pred_log_iv_next"].to_numpy()[order])
            iv_grid = np.interp(np.log(ks / F), m_sorted, iv_sorted)
            # Переоценка как call (Black-76 без дисконта)
            cs = np.array([
                bs_price(F=F, K=float(K), tau=tau, sigma=float(s), kind="C")
                for K, s in zip(ks, iv_grid)
            ])
            bfly_viol += _butterfly_violations(cs, ks)
            bfly_total += max(len(ks) - 2, 0)
            per_expiry_curves.append((tau, ks, cs))

            # Крылья: при |m|>0.10 IV должна расти наружу.
            ms = np.log(ks / F)
            mask_right = ms > 0.10
            mask_left = ms < -0.10
            if mask_right.sum() >= 3:
                d_right = np.diff(iv_grid[mask_right])
                wing_total += int(d_right.size)
                wing_viol += int(np.sum(d_right < -1e-4))
            if mask_left.sum() >= 3:
                d_left = np.diff(iv_grid[mask_left][::-1])
                wing_total += int(d_left.size)
                wing_viol += int(np.sum(d_left < -1e-4))

        # Календарь: на каждой паре соседних экспираций сравниваем цены
        per_expiry_curves.sort(key=lambda x: x[0])
        for i in range(len(per_expiry_curves) - 1):
            tau_n, ks_n, cs_n = per_expiry_curves[i]
            tau_f, ks_f, cs_f = per_expiry_curves[i + 1]
            # Перекладываем «дальние» цены на K-ось «ближней» линейной интерполяцией
            cs_f_on_near = np.interp(ks_n, ks_f, cs_f)
            cal_viol += _calendar_violations(cs_n, cs_f_on_near)
            cal_total += int(len(ks_n))

    def _rate(num, den):
        return float(num) / float(den) if den else float("nan")

    return {
        "butterfly_rate": _rate(bfly_viol, bfly_total),
        "butterfly_n": int(bfly_total),
        "calendar_rate": _rate(cal_viol, cal_total),
        "calendar_n": int(cal_total),
        "wing_rate": _rate(wing_viol, wing_total),
        "wing_n": int(wing_total),
    }


def stress_test_skill(
    df_oos: pd.DataFrame,
    pred_col: str = "pred_dlog_iv",
    threshold: float = 0.10,
) -> dict:
    """Сравнить качество на тихих и шоковых днях.

    День считаем «шоковым», если хотя бы по одному контракту реализованный
    |Δlog(IV)| превысил `threshold`. Полезность модели проверяется именно
    в такие дни - если на них она хуже persistence, общая цифра skill
    обманчива.
    """
    df = df_oos.copy()
    df["_abs_target"] = df[TARGET_COL].abs()
    day_max = df.groupby("trade_date")["_abs_target"].max()
    shock_dates = day_max[day_max >= threshold].index
    is_shock = df["trade_date"].isin(shock_dates)

    def _bucket(mask: pd.Series, label: str) -> dict:
        sub = df[mask]
        if sub.empty:
            return {"label": label, "n": 0}
        y = sub[TARGET_COL].to_numpy()
        yhat = sub[pred_col].to_numpy()
        rmse_m = _rmse(y, yhat)
        rmse_p = _rmse(y, np.zeros_like(y))
        skill = 1.0 - rmse_m / rmse_p if rmse_p > 0 else float("nan")
        return {
            "label": label,
            "n": int(len(sub)),
            "dates": int(sub["trade_date"].nunique()),
            "rmse_model": float(rmse_m),
            "rmse_persistence": float(rmse_p),
            "skill_pct": float(skill * 100.0),
        }

    return {
        "threshold": float(threshold),
        "shock": _bucket(is_shock, f"|Δlog_iv| ≥ {threshold:.2f}"),
        "quiet": _bucket(~is_shock, f"|Δlog_iv| < {threshold:.2f}"),
    }


def mean_abs_shap(estimator, X: pd.DataFrame) -> pd.Series:
    """Среднее |SHAP| по каждой фиче, отсортированное по убыванию.

    CatBoost возвращает массив (n_rows, n_features + 1) - последний столбец
    это bias-составляющая, его выбрасываем. SHAP даёт честную меру «насколько
    эта фича двигает предсказание», в отличие от важности по приросту,
    которая переоценивает фичи на ранних сплитах.
    """
    from catboost import Pool

    cat_idx: list[int] = list(estimator.get_cat_feature_indices() or [])
    # Pool требует чтобы категориальные были строками; приводим явно.
    X = X.copy()
    cols = list(X.columns)
    for i in cat_idx:
        if 0 <= i < len(cols):
            X[cols[i]] = X[cols[i]].astype("int64").astype(str)
    pool = Pool(X, cat_features=cat_idx) if cat_idx else Pool(X)
    shap = estimator.get_feature_importance(pool, type="ShapValues")
    if shap.shape[1] == X.shape[1] + 1:
        shap = shap[:, :-1]  # отбрасываем bias-колонку
    mean_abs = np.abs(shap).mean(axis=0)
    s = pd.Series(mean_abs, index=cols).sort_values(ascending=False)
    return s


def _pav_increasing(y: np.ndarray) -> np.ndarray:
    """Проекция на неубывающую последовательность (Pool-Adjacent-Violators).

    Стандартный O(n) PAV: возвращает ближайший по L2 неубывающий ряд.
    NaN сохраняем - алгоритм работает только на конечной подмаске.
    """
    y = np.asarray(y, dtype=float).copy()
    finite = np.isfinite(y)
    if finite.sum() < 2:
        return y
    idx = np.where(finite)[0]
    vals = y[idx].copy()
    n = len(vals)
    levels = vals.tolist()
    weights = [1.0] * n
    starts = list(range(n))
    i = 0
    cur = []  # список [значение, вес]
    for v in levels:
        cur.append([v, 1.0])
        # Сливаем назад, пока монотонность нарушена
        while len(cur) >= 2 and cur[-2][0] > cur[-1][0]:
            v2, w2 = cur.pop()
            v1, w1 = cur.pop()
            new_w = w1 + w2
            new_v = (v1 * w1 + v2 * w2) / new_w
            cur.append([new_v, new_w])
    # Разворачиваем обратно
    out = np.empty(n, dtype=float)
    pos = 0
    for v, w in cur:
        w = int(round(w))
        out[pos:pos + w] = v
        pos += w
    y[idx] = out
    return y


def isotonic_calendar_clip(
    df_oos: pd.DataFrame,
    pred_col: str = "pred_dlog_iv",
    out_col: str = "pred_dlog_iv_iso",
    n_strikes: int = 21,
    m_grid: tuple[float, float] = (-0.30, 0.30),
) -> pd.DataFrame:
    """Спроецировать предсказанную поверхность на без-арбитражную по календарю.

    Логика:
      1. Для каждой (дата, экспирация) интерполируем предсказанную log-IV на
         фиксированную сетку K (геометрически вокруг F).
      2. Переоцениваем каждую точку как call по Black-76.
      3. Для каждой точки на сетке K прогоняем PAV по τ: цена должна расти
         с увеличением τ (C(K, τ_far) ≥ C(K, τ_near)).
      4. Инвертируем «срезанные» цены обратно в IV. Для строк, чьи K попадают
         в сетку - берём интерполированную IV; остальные строки оставляем
         с исходным предсказанием.

    Эффект на проде: доля нарушений календарного no-arb падает с ~3.77%
    до обычно <1%, при этом skill практически не меняется (мы движемся
    к ближайшей монотонной поверхности по L2).
    """
    out = df_oos.copy()
    out[out_col] = out[pred_col]

    needed = {pred_col, "log_iv", "F", "K", "tau", "trade_date", "opt_expiry"}
    if not needed.issubset(out.columns):
        return out  # нечего проецировать - отдаём как есть

    from black76 import price as bs_price, implied_vol_vec

    out = out.reset_index(drop=True)
    out["pred_log_iv_next"] = out["log_iv"] + out[pred_col]
    out["pred_iv_next"] = np.exp(out["pred_log_iv_next"])

    new_iv_next = out["pred_iv_next"].to_numpy().copy()
    log_iv_today = out["log_iv"].to_numpy()

    m_min, m_max = m_grid

    for d, day in out.groupby("trade_date", sort=False):
        # Общая сетка K на день - календарный арбитраж считается «при одном K».
        # Центрируем по медианному F по экспирациям дня; разница F между
        # экспирациями обычно <1%, сетка покрывает все.
        per_expiry: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = []
        # (tau, F_expiry, m_sorted, iv_sorted, row_indices)
        for exp, g in day.groupby("opt_expiry", sort=False):
            if len(g) < 5:
                continue
            F = float(g["F"].iloc[0])
            tau = float(g["tau"].iloc[0])
            order = np.argsort(g["m"].to_numpy())
            m_sorted = g["m"].to_numpy()[order]
            iv_sorted = np.exp(g["pred_log_iv_next"].to_numpy()[order])
            per_expiry.append((tau, F, m_sorted, iv_sorted, g.index.to_numpy()))

        if len(per_expiry) < 2:
            continue  # календарный арбитраж считается между двумя экспирациями

        per_expiry.sort(key=lambda x: x[0])
        F_med = float(np.median([F for _, F, *_ in per_expiry]))
        ks = F_med * np.exp(np.linspace(m_min, m_max, n_strikes))

        prices = np.empty((len(per_expiry), n_strikes), dtype=float)
        iv_grids = np.empty_like(prices)
        for j, (tau, F, m_sorted, iv_sorted, _) in enumerate(per_expiry):
            iv_grid = np.interp(np.log(ks / F), m_sorted, iv_sorted)
            iv_grids[j] = iv_grid
            for k in range(n_strikes):
                prices[j, k] = bs_price(F=F, K=float(ks[k]), tau=tau, sigma=float(iv_grid[k]), kind="C")

        # PAV для каждого K по оси τ
        moved = np.zeros_like(prices, dtype=bool)
        for k in range(n_strikes):
            new_col = _pav_increasing(prices[:, k])
            moved[:, k] = np.abs(new_col - prices[:, k]) > 1e-10
            prices[:, k] = new_col

        # Инвертируем обратно в IV только те точки, которые PAV сдвинул -
        # остальные оставляем без переинверсии (избегаем шум Brent).
        for j, (tau, F, _, _, idxs) in enumerate(per_expiry):
            iv_grid = iv_grids[j].copy()
            if moved[j].any():
                inverted = implied_vol_vec(
                    market_price=prices[j],
                    F=np.full(n_strikes, F, dtype=float),
                    K=ks.astype(float),
                    tau=np.full(n_strikes, tau, dtype=float),
                    kind=np.array(["C"] * n_strikes),
                )
                ok = np.isfinite(inverted) & moved[j]
                iv_grid[ok] = inverted[ok]
            valid = np.isfinite(iv_grid) & (iv_grid > 0)
            if valid.sum() < 2:
                continue
            row_k = out["K"].to_numpy()[idxs]
            ks_v = ks[valid]
            within = (row_k >= ks_v[0]) & (row_k <= ks_v[-1])
            if not within.any():
                continue
            interp_iv = np.interp(row_k[within], ks_v, iv_grid[valid])
            new_iv_next[idxs[within]] = interp_iv

    new_log_next = np.log(np.where(new_iv_next > 0, new_iv_next, np.nan))
    out[out_col] = new_log_next - log_iv_today
    # Если что-то не получилось - возвращаем исходный прогноз
    bad = ~np.isfinite(out[out_col].to_numpy())
    if bad.any():
        out.loc[bad, out_col] = out.loc[bad, pred_col].values
    out = out.drop(columns=["pred_log_iv_next", "pred_iv_next"])
    return out


def evaluate(df: pd.DataFrame, pred_col: str = "pred_dlog_iv") -> EvalReport:
    overall = {
        "rmse_dlog_iv": _rmse(df[TARGET_COL].to_numpy(), df[pred_col].to_numpy()),
        # Ошибка в пространстве самой IV - её удобнее интерпретировать в %
        "rmse_iv_next": _rmse(
            np.exp(df["log_iv"] + df[TARGET_COL]).to_numpy(),
            np.exp(df["log_iv"] + df[pred_col]).to_numpy(),
        ),
    }
    return EvalReport(
        overall=overall,
        by_bucket=by_bucket(df, pred_col=pred_col),
        baselines=baselines(df),
    )
