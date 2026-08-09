"""GSPO 稳定性指标 S(t)（与 experiment/lwlr_fit_performance 共用）。"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from RL.gsc_knn_fit import knn_reward_trend_series


def stability_score_window(
    step_w: np.ndarray,
    r_w: np.ndarray,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> float:
    """
    复合稳定性指标（越低越稳）:
      S = σ_detrend + α·DownsideRisk + β·max(0, ρ)
    """
    step_w = np.asarray(step_w, dtype=float)
    r_w = np.asarray(r_w, dtype=float)
    n = int(r_w.size)
    if n < 3 or not (np.all(np.isfinite(step_w)) and np.all(np.isfinite(r_w))):
        return float("nan")
    x = step_w
    if float(np.std(x)) < 1e-12:
        x = np.arange(n, dtype=float)
    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, r_w, rcond=None)
    r_hat = X @ coef
    resid = r_w - r_hat
    sigma_detrend = float(np.std(resid, ddof=1)) if n > 1 else 0.0
    downside = np.minimum(0.0, resid)
    downside_risk = float(np.sqrt(np.mean(downside**2)))
    if n > 2 and float(np.std(resid)) > 1e-12:
        rho = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        if not np.isfinite(rho):
            rho = 0.0
    else:
        rho = 0.0
    return sigma_detrend + float(alpha) * downside_risk + float(beta) * max(0.0, rho)


def stability_score_residuals(
    resid_w: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> float:
    """对 KNN 去趋势残差 ε=R-R̂_KNN 直接计算 S(t)。"""
    resid = np.asarray(resid_w, dtype=float)
    n = int(resid.size)
    if n < 3 or not np.all(np.isfinite(resid)):
        return float("nan")
    sigma_detrend = float(np.std(resid, ddof=1)) if n > 1 else 0.0
    downside_risk = float(np.sqrt(np.mean(np.minimum(0.0, resid) ** 2)))
    if n > 2 and float(np.std(resid)) > 1e-12:
        rho = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        if not np.isfinite(rho):
            rho = 0.0
    else:
        rho = 0.0
    return sigma_detrend + float(alpha) * downside_risk + float(beta) * max(0.0, rho)


def _residual_stability_components(resid_w: np.ndarray) -> Tuple[float, float, float]:
    resid = np.asarray(resid_w, dtype=float)
    n = int(resid.size)
    sig = float(np.std(resid, ddof=1)) if n > 1 else 0.0
    ds = float(np.sqrt(np.mean(np.minimum(0.0, resid) ** 2)))
    if n > 2 and float(np.std(resid)) > 1e-12:
        rho = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
        if not np.isfinite(rho):
            rho = 0.0
    else:
        rho = 0.0
    return sig, ds, max(0.0, rho)


def _window_r_linear_coef(step_w: np.ndarray, r_w: np.ndarray) -> Tuple[float, float]:
    step_w = np.asarray(step_w, dtype=float)
    r_w = np.asarray(r_w, dtype=float)
    n = int(r_w.size)
    if n < 2:
        return float(np.mean(r_w)) if n else 0.0, 0.0
    x = step_w
    if float(np.std(x)) < 1e-12:
        x = np.arange(n, dtype=float)
    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, r_w, rcond=None)
    return float(coef[0]), float(coef[1])


def delta_r_linear_slope(step_w: np.ndarray, r_w: np.ndarray) -> float:
    return _window_r_linear_coef(step_w, r_w)[1]


def compute_s_at_window_end(
    step_w: np.ndarray,
    r_w: np.ndarray,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> float:
    """窗口末端 S(t)。"""
    step_w = np.asarray(step_w, dtype=float)
    r_w = np.asarray(r_w, dtype=float)
    if r_w.size < 3:
        return float("nan")
    return stability_score_window(step_w, r_w, alpha=alpha, beta=beta)


def _resolve_knn_log_y(
    r_buf: np.ndarray,
    *,
    knn_log_y: bool,
    reward_is_neg_time: bool,
) -> bool:
    """总奖励常为负值，自动退回线性 KNN；仅拟合正的时间序列时才用 log(y)。"""
    if not knn_log_y:
        return False
    r = np.asarray(r_buf, dtype=float)
    ok = r[np.isfinite(r)]
    if ok.size == 0:
        return True
    if reward_is_neg_time:
        y = -ok
        return bool(np.all(y > 0))
    return bool(np.all(ok > 0))


def compute_s_knn_detrend_at_window_end(
    step_buf: np.ndarray,
    r_buf: np.ndarray,
    *,
    window_size: int,
    k_bandwidth: int,
    knn_log_y: bool = True,
    reward_is_neg_time: bool = False,
    knn_phase_mode: str = "k",
    knn_phase_step: float | None = 20.0,
    knn_k_early: float = 2.0,
    knn_k_late: float = 8.0,
    knn_history_mode: str = "window",
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Tuple[float, float]:
    """KNN 去趋势后的 S(t) 与窗口末端 R_knn。"""
    step_buf = np.asarray(step_buf, dtype=float)
    r_buf = np.asarray(r_buf, dtype=float)
    w = int(max(3, window_size))
    if r_buf.size < 3:
        return float("nan"), float("nan")

    try:
        log_y = _resolve_knn_log_y(
            r_buf, knn_log_y=bool(knn_log_y), reward_is_neg_time=bool(reward_is_neg_time)
        )
        r_knn_full = knn_reward_trend_series(
            step_buf,
            r_buf,
            int(k_bandwidth),
            log_y=log_y,
            reward_is_neg_time=bool(reward_is_neg_time),
            phase_mode=str(knn_phase_mode),
            phase_step=knn_phase_step,
            k_early=float(knn_k_early),
            k_late=float(knn_k_late),
            history_mode=str(knn_history_mode),
            history_window=w,
        )
    except ValueError:
        return float("nan"), float("nan")

    steps_w = step_buf[-w:]
    r_w = r_buf[-w:]
    r_knn_w = r_knn_full[-w:]
    ok = np.isfinite(steps_w) & np.isfinite(r_w) & np.isfinite(r_knn_w)
    if int(np.sum(ok)) < 3:
        return float("nan"), float("nan")

    resid_w = r_w[ok] - r_knn_w[ok]
    s_val = stability_score_residuals(resid_w, alpha=alpha, beta=beta)
    r_knn_end = float(r_knn_full[-1]) if r_knn_full.size else float("nan")
    return s_val, r_knn_end


def resolve_s_goal(
    *,
    s_goal: float | None,
    s_goal_plateau: float | None = None,
    in_target_tracking: bool = False,
) -> float:
    """人为给定的稳定性达标目标 S_goal（精调期收紧用）。"""
    if in_target_tracking and s_goal_plateau is not None and np.isfinite(
        float(s_goal_plateau)
    ):
        return float(max(float(s_goal_plateau), 1e-12))
    if s_goal is not None and np.isfinite(float(s_goal)):
        return float(max(float(s_goal), 1e-12))
    return float("nan")


def stability_sliding(
    steps: np.ndarray,
    r_series: np.ndarray,
    window_size: int,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """滑动窗口批量计算 S(t) 及分解项（离线分析）。"""
    steps = np.asarray(steps, dtype=float)
    r_series = np.asarray(r_series, dtype=float)
    w = int(max(3, window_size))
    n = int(steps.size)
    step_out: List[float] = []
    s_out: List[float] = []
    dr_out: List[float] = []
    sig_out: List[float] = []
    ds_out: List[float] = []
    rho_out: List[float] = []

    for i in range(n):
        j0 = max(0, i - w + 1)
        step_w = steps[j0 : i + 1]
        r_w = r_series[j0 : i + 1]
        if r_w.size < 3:
            continue
        s_val = stability_score_window(step_w, r_w, alpha=alpha, beta=beta)
        delta_r = delta_r_linear_slope(step_w, r_w)
        x = step_w
        if float(np.std(x)) < 1e-12:
            x = np.arange(r_w.size, dtype=float)
        X = np.column_stack([np.ones(r_w.size), x])
        coef, *_ = np.linalg.lstsq(X, r_w, rcond=None)
        resid = r_w - (X @ coef)
        sig, ds, rho = _residual_stability_components(resid)
        step_out.append(float(steps[i]))
        s_out.append(s_val)
        dr_out.append(delta_r)
        sig_out.append(sig)
        ds_out.append(ds)
        rho_out.append(rho)

    return (
        np.array(step_out, dtype=float),
        np.array(s_out, dtype=float),
        np.array(dr_out, dtype=float),
        np.array(sig_out, dtype=float),
        np.array(ds_out, dtype=float),
        np.array(rho_out, dtype=float),
    )


def stability_sliding_knn_detrend(
    steps: np.ndarray,
    r_raw: np.ndarray,
    r_knn: np.ndarray,
    window_size: int,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """滑动窗口 S(t)：ε=R_raw-R_knn；ΔR 为窗口内 R_knn 斜率（离线分析）。"""
    steps = np.asarray(steps, dtype=float)
    r_raw = np.asarray(r_raw, dtype=float)
    r_knn = np.asarray(r_knn, dtype=float)
    w = int(max(3, window_size))
    n = int(steps.size)
    step_out: List[float] = []
    s_out: List[float] = []
    dr_out: List[float] = []
    sig_out: List[float] = []
    ds_out: List[float] = []
    rho_out: List[float] = []

    for i in range(n):
        j0 = max(0, i - w + 1)
        step_w = steps[j0 : i + 1]
        r_raw_w = r_raw[j0 : i + 1]
        r_knn_w = r_knn[j0 : i + 1]
        ok = np.isfinite(step_w) & np.isfinite(r_raw_w) & np.isfinite(r_knn_w)
        if int(np.sum(ok)) < 3:
            continue
        step_w = step_w[ok]
        r_raw_w = r_raw_w[ok]
        r_knn_w = r_knn_w[ok]
        resid_w = r_raw_w - r_knn_w
        s_val = stability_score_residuals(resid_w, alpha=alpha, beta=beta)
        delta_r = delta_r_linear_slope(step_w, r_knn_w)
        sig, ds, rho = _residual_stability_components(resid_w)
        step_out.append(float(steps[i]))
        s_out.append(s_val)
        dr_out.append(float(delta_r))
        sig_out.append(sig)
        ds_out.append(ds)
        rho_out.append(rho)

    return (
        np.array(step_out, dtype=float),
        np.array(s_out, dtype=float),
        np.array(dr_out, dtype=float),
        np.array(sig_out, dtype=float),
        np.array(ds_out, dtype=float),
        np.array(rho_out, dtype=float),
    )
