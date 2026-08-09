"""KNN 高斯加权滑动拟合（与 experiment/lwlr_fit_performance.py 一致，供控制图与离线分析共用）。"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def neighbor_indices_full_history(query_idx: int) -> np.ndarray:
    """邻居为 [0..query_idx]（含当前点）全历史。"""
    q = int(query_idx)
    if q < 0:
        return np.array([], dtype=int)
    return np.arange(0, q + 1, dtype=int)


def neighbor_indices_window(query_idx: int, history_window: int) -> np.ndarray:
    """因果窗口邻域 [max(0, q-W+1)..q]（含当前点），与在线 deque(maxlen=W) 一致。"""
    q = int(query_idx)
    if q < 0:
        return np.array([], dtype=int)
    w = int(max(1, history_window))
    j0 = max(0, q - w + 1)
    return np.arange(j0, q + 1, dtype=int)


def resolve_neighbor_indices(
    query_idx: int,
    *,
    history_mode: str = "window",
    history_window: int = 20,
) -> np.ndarray:
    """history_mode: window=最近 W 步因果邻域；full=全历史 [0..q]。"""
    mode = str(history_mode).strip().lower()
    if mode == "full":
        return neighbor_indices_full_history(query_idx)
    if mode in ("window", "causal"):
        return neighbor_indices_window(query_idx, int(history_window))
    raise ValueError(f"不支持的 history_mode={history_mode!r}，请用 window 或 full")


def k_bandwidth_for_step(
    x_query: float,
    phase_step: float,
    k_early: float,
    k_late: float,
) -> float:
    if float(x_query) < float(phase_step):
        return float(max(k_early, 1e-6))
    return float(max(k_late, 1e-6))


def gaussian_distance_weights(
    x_n: np.ndarray, x_query: float, k_bandwidth: float
) -> np.ndarray:
    k_w = float(max(k_bandwidth, 1e-6))
    d_sq = (x_n - float(x_query)) ** 2
    w = np.exp(-d_sq / (k_w**2))
    return w**2


def knn_weighted_mean_at_query(
    x_n: np.ndarray,
    y_n: np.ndarray,
    x_query: float,
    k_bandwidth: float,
    *,
    log_y: bool = True,
) -> float:
    x_n = np.asarray(x_n, dtype=float)
    y_n = np.asarray(y_n, dtype=float)
    wt = gaussian_distance_weights(x_n, x_query, k_bandwidth)
    s = float(np.sum(wt))
    if s <= 0.0 or not np.isfinite(s):
        return float(np.mean(y_n))
    if log_y:
        if np.any(y_n <= 0):
            raise ValueError("log(y) 拟合要求所有 y > 0")
        z_hat = float(np.sum(wt * np.log(y_n)) / s)
        return float(np.exp(z_hat))
    return float(np.sum(wt * y_n) / s)


def knn_trend_series(
    steps: np.ndarray,
    values: np.ndarray,
    k_bandwidth: int,
    *,
    log_y: bool = True,
    phase_mode: str = "k",
    phase_step: float | None = None,
    k_early: float = 12.0,
    k_late: float = 24.0,
    history_mode: str = "window",
    history_window: int = 20,
) -> np.ndarray:
    """与 steps 等长的 KNN 趋势线；邻居不足 2 点为 nan。"""
    steps = np.asarray(steps, dtype=float)
    values = np.asarray(values, dtype=float)
    n = int(steps.size)
    k_default = float(max(int(k_bandwidth), 1e-6))
    trend = np.full(n, float("nan"), dtype=float)
    if n < 2:
        return trend
    if log_y and np.any(values <= 0):
        raise ValueError("存在 y<=0，无法使用 log(y) 拟合；请改用 linear_y=True")
    for i in range(n):
        nbr = resolve_neighbor_indices(
            i, history_mode=history_mode, history_window=history_window
        )
        if nbr.size < 2:
            continue
        x_q = float(steps[i])
        if phase_mode == "k" and phase_step is not None:
            k_w = k_bandwidth_for_step(x_q, float(phase_step), k_early, k_late)
        else:
            k_w = k_default
        trend[i] = knn_weighted_mean_at_query(
            steps[nbr], values[nbr], x_q, k_w, log_y=log_y
        )
    return trend


def knn_sliding(
    steps: np.ndarray,
    values: np.ndarray,
    k_bandwidth: int,
    *,
    log_y: bool = True,
    phase_mode: str = "k",
    phase_step: float | None = None,
    k_early: float = 12.0,
    k_late: float = 24.0,
    history_mode: str = "window",
    history_window: int = 20,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    对每个 query 做 KNN 式高斯加权均值。
    history_mode: window=最近 history_window 步（因果，默认）；full=全历史 [0..q]。
    phase_mode: off=固定 K；k=按 step 分段带宽 k_early / k_late。
    """
    steps = np.asarray(steps, dtype=float)
    values = np.asarray(values, dtype=float)
    trend = knn_trend_series(
        steps,
        values,
        k_bandwidth,
        log_y=log_y,
        phase_mode=phase_mode,
        phase_step=phase_step,
        k_early=k_early,
        k_late=k_late,
        history_mode=history_mode,
        history_window=history_window,
    )
    valid = np.isfinite(trend)
    if not np.any(valid):
        return np.array([], dtype=float), np.array([], dtype=float), []
    neighbor_counts: List[int] = []
    for i in np.flatnonzero(valid):
        nbr = resolve_neighbor_indices(
            int(i), history_mode=history_mode, history_window=history_window
        )
        neighbor_counts.append(int(nbr.size))
    return steps[valid], trend[valid], neighbor_counts


def knn_fit_series(
    steps: np.ndarray,
    y_values: np.ndarray,
    *,
    k_bandwidth: int = 24,
    log_y: bool = False,
    phase_mode: str = "k",
    phase_step: float = 20.0,
    k_early: float = 2.0,
    k_late: float = 8.0,
    history_mode: str = "window",
    history_window: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """对任意逐步序列 y(step) 做 KNN 滑动拟合；负值序列须 log_y=False。"""
    steps = np.asarray(steps, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    ok = np.isfinite(steps) & np.isfinite(y_values)
    if int(np.sum(ok)) < 2:
        return np.array([], dtype=float), np.array([], dtype=float)
    s = steps[ok]
    y = y_values[ok]
    try:
        return knn_sliding(
            s,
            y,
            int(k_bandwidth),
            log_y=bool(log_y),
            phase_mode=str(phase_mode),
            phase_step=float(phase_step) if phase_mode == "k" else None,
            k_early=float(k_early),
            k_late=float(k_late),
            history_mode=str(history_mode),
            history_window=int(history_window),
        )[:2]
    except ValueError:
        return np.array([], dtype=float), np.array([], dtype=float)


def knn_fit_r_from_neg_time(
    steps: np.ndarray,
    r_values: np.ndarray,
    *,
    k_bandwidth: int = 24,
    log_y: bool = False,
    phase_mode: str = "k",
    phase_step: float = 20.0,
    k_early: float = 2.0,
    k_late: float = 8.0,
    history_mode: str = "window",
    history_window: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    对稳定性输入 R（=-avg_time）做 KNN 拟合。
    在 avg_time=-R>0 上拟合，再映射回 R 空间。
    """
    steps = np.asarray(steps, dtype=float)
    r_values = np.asarray(r_values, dtype=float)
    ok = np.isfinite(steps) & np.isfinite(r_values)
    if int(np.sum(ok)) < 2:
        return np.array([], dtype=float), np.array([], dtype=float)
    s = steps[ok]
    r = r_values[ok]
    times = -r
    if np.any(times <= 0):
        return np.array([], dtype=float), np.array([], dtype=float)
    try:
        fit_x, fit_time, _ = knn_sliding(
            s,
            times,
            int(k_bandwidth),
            log_y=bool(log_y),
            phase_mode=str(phase_mode),
            phase_step=float(phase_step) if phase_mode == "k" else None,
            k_early=float(k_early),
            k_late=float(k_late),
            history_mode=str(history_mode),
            history_window=int(history_window),
        )
    except ValueError:
        return np.array([], dtype=float), np.array([], dtype=float)
    return fit_x, -fit_time


def knn_reward_trend_series(
    steps: np.ndarray,
    r_values: np.ndarray,
    k_bandwidth: int,
    *,
    log_y: bool = True,
    reward_is_neg_time: bool = False,
    phase_mode: str = "k",
    phase_step: float | None = None,
    k_early: float = 2.0,
    k_late: float = 8.0,
    history_mode: str = "window",
    history_window: int = 20,
) -> np.ndarray:
    """
    逐步计算因果 KNN 奖励趋势线 R_knn(t)。
    reward_is_neg_time=False（默认）时在 R_total 空间直接拟合；
    reward_is_neg_time=True 时在 avg_time=-R>0 上拟合（仅用于离线时间曲线分析）。
    """
    steps = np.asarray(steps, dtype=float)
    r_values = np.asarray(r_values, dtype=float)
    n = int(steps.size)
    trend_r = np.full(n, float("nan"), dtype=float)
    if n < 2:
        return trend_r
    if reward_is_neg_time:
        y_fit = -r_values
        if log_y and np.any(y_fit <= 0):
            raise ValueError("log(y) 拟合要求 avg_time>0（R=-time）")
    else:
        y_fit = r_values.copy()
        if log_y and np.any(y_fit <= 0):
            raise ValueError("log(y) 拟合要求 y>0")
    k_default = float(max(int(k_bandwidth), 1e-6))
    for i in range(n):
        nbr = resolve_neighbor_indices(
            i, history_mode=history_mode, history_window=history_window
        )
        if nbr.size < 2:
            continue
        x_q = float(steps[i])
        if phase_mode == "k" and phase_step is not None:
            k_w = k_bandwidth_for_step(x_q, float(phase_step), k_early, k_late)
        else:
            k_w = k_default
        y_hat = knn_weighted_mean_at_query(
            steps[nbr], y_fit[nbr], x_q, k_w, log_y=log_y
        )
        trend_r[i] = -float(y_hat) if reward_is_neg_time else float(y_hat)
    return trend_r
