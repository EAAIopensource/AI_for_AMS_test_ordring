"""
两阶段 GSPO 稳定性调控共用工具。

超标线、平台期判定、连续超标收紧等，供 gsc_two_phase_controller 使用。
"""

from __future__ import annotations

from typing import Any, Deque, Dict, Sequence, Tuple

import numpy as np


def phase3_target_upper(
    s_goal: float,
    *,
    margin: float = 0.0,
    upper_offset: float | None = None,
) -> float:
    """S_goal 超标线：优先 S_goal + upper_offset，否则 S_goal×(1+margin)。"""
    sg = float(max(float(s_goal), 1e-12))
    if upper_offset is not None and np.isfinite(float(upper_offset)):
        return sg + float(max(0.0, float(upper_offset)))
    return sg * (1.0 + float(max(0.0, margin)))


def phase3_relative_excess(
    s_t: float,
    s_goal: float,
    *,
    margin: float = 0.0,
    upper_offset: float | None = None,
    target_upper: float | None = None,
) -> Tuple[float, float, float]:
    """
    相对超出量：
    target_upper = S_goal + upper_offset（优先）或 S_goal×(1+margin)
    e_t = 0 若 S_t <= target_upper，否则 (S_t - target_upper) / target_upper
    """
    sg = float(max(float(s_goal), 1e-12))
    upper = (
        float(target_upper)
        if target_upper is not None and np.isfinite(float(target_upper))
        else phase3_target_upper(sg, margin=margin, upper_offset=upper_offset)
    )
    upper = float(max(upper, 1e-12))
    st = float(s_t)
    if st <= upper:
        return 0.0, upper, 0.0
    excess = st - upper
    e_t = excess / upper
    return float(e_t), float(upper), float(excess)


def compute_s_rate_plateau_metrics(
    values: Sequence[float],
) -> Tuple[float, float, float, float]:
    """
    窗口内序列变化率指标：
    - mean_abs_delta: 逐步平均绝对变化
    - abs_slope: 线性拟合斜率绝对值
    - rel_range: (max-min) / |mean|
    - rel_mean_abs_delta: mean_abs_delta / |mean|
    对负值序列（如 -time 奖励）须用 |mean|，否则 max(mean, ε) 会落到 ε，rel 爆炸至 1e8。
    """
    arr = np.asarray(list(values), dtype=float)
    if arr.size < 2:
        return float("inf"), float("inf"), float("inf"), float("inf")
    deltas = np.diff(arr)
    mean_abs_delta = float(np.mean(np.abs(deltas)))
    x = np.arange(arr.size, dtype=float)
    slope = float(np.polyfit(x, arr, 1)[0])
    center = float(max(abs(float(np.mean(arr))), 1e-8))
    rel_range = float((np.max(arr) - np.min(arr)) / center)
    rel_mean_abs_delta = float(mean_abs_delta / center)
    return mean_abs_delta, abs(slope), rel_range, rel_mean_abs_delta


def is_s_rate_plateau(
    values: Sequence[float],
    *,
    max_mean_abs_delta: float,
    max_abs_slope: float,
    max_rel_range: float | None = None,
    max_rel_mean_abs_delta: float | None = None,
) -> bool:
    """判定窗口内序列是否无明显变化趋势。"""
    mean_abs_delta, abs_slope, rel_range, rel_mean_abs_delta = (
        compute_s_rate_plateau_metrics(values)
    )
    delta_ok = mean_abs_delta <= float(max_mean_abs_delta)
    if max_rel_mean_abs_delta is not None and np.isfinite(float(max_rel_mean_abs_delta)):
        delta_ok = delta_ok or (
            rel_mean_abs_delta <= float(max_rel_mean_abs_delta)
        )
    if not delta_ok:
        return False
    if abs_slope > float(max_abs_slope):
        return False
    if max_rel_range is not None and rel_range > float(max_rel_range):
        return False
    return True


class ConsecutiveExceedThreshold:
    """
    连续超标收紧：S(t) 连续 consecutive_steps 步高于 target_upper 则报警。

    用于检测「S 持续处于高位」；一步回落即清零计数（收紧侧迟滞）。
    """

    def __init__(
        self,
        *,
        target_upper: float,
        consecutive_steps: int = 5,
    ):
        self.target_upper = float(max(float(target_upper), 1e-12))
        self.consecutive_steps = int(max(1, consecutive_steps))
        self.streak = 0
        self.alarm_count = 0
        self.last_exceeded = False

    def reset(self, *, target_upper: float | None = None) -> None:
        if target_upper is not None:
            self.target_upper = float(max(float(target_upper), 1e-12))
        self.streak = 0
        self.last_exceeded = False

    def step(self, S_t: float) -> bool:
        st = float(S_t)
        if st > self.target_upper:
            self.last_exceeded = True
            self.streak += 1
        else:
            self.last_exceeded = False
            self.streak = 0
            return False

        if self.streak >= self.consecutive_steps:
            self.alarm_count += 1
            self.streak = 0
            return True
        return False

    def get_stats(self) -> Dict[str, Any]:
        return {
            "target_upper": self.target_upper,
            "consecutive_steps": self.consecutive_steps,
            "streak": self.streak,
            "last_exceeded": self.last_exceeded,
            "alarm_count": self.alarm_count,
        }


# 向后兼容旧名
Phase3PersistentLevelThreshold = ConsecutiveExceedThreshold
