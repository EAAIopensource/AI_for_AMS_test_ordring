"""
两阶段 GSPO 稳定性控制器：上升期 / 精调期。

- 上升期 (rising)：窗口内奖励变化幅度仍较大，关闭 G 参数调控。
- 精调期 (refinement)：奖励进入平台后，按 S(t) 与 S_goal 超标线做 G 调控。

收紧（方案 C）：连续 K 步 S(t) > target_upper → G↑（一步回落清零计数）。
"""

from __future__ import annotations

from collections import deque
from enum import Enum
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import numpy as np

from RL.gsc_core import (
    ConsecutiveExceedThreshold,
    compute_s_rate_plateau_metrics,
    is_s_rate_plateau,
    phase3_target_upper,
)


class TwoPhaseControlPhase(str, Enum):
    RISING = "rising"
    REFINEMENT = "refinement"


def is_reward_plateau(
    values: Sequence[float],
    *,
    max_mean_abs_delta: float,
    max_abs_slope: float,
    max_rel_range: float | None = None,
    max_rel_mean_abs_delta: float | None = None,
) -> bool:
    """窗口内奖励变化幅度是否低于阈值（进入精调期的判据）。"""
    return is_s_rate_plateau(
        values,
        max_mean_abs_delta=max_mean_abs_delta,
        max_abs_slope=max_abs_slope,
        max_rel_range=max_rel_range,
        max_rel_mean_abs_delta=max_rel_mean_abs_delta,
    )


class TwoPhaseGSPOController:
    """两阶段：奖励窗口判精调期；精调期内连续超标收紧 G。"""

    def __init__(
        self,
        *,
        s_goal: float | None = None,
        reward_window: int = 20,
        max_reward_mean_abs_delta: float = 0.35,
        max_reward_abs_slope: float = 0.05,
        max_reward_rel_range: float | None = None,
        max_reward_rel_mean_abs_delta: float | None = 0.008,
        reward_persistent_steps: int = 3,
        min_rising_steps: int = 20,
        tighten_consecutive: int = 5,
        target_margin: float = 0.0,
        target_upper_offset: float | None = 0.1,
        cooldown_steps: int = 1,
        enable_logging: bool = False,
    ):
        self.default_s_goal = (
            float(s_goal)
            if s_goal is not None and np.isfinite(float(s_goal)) and float(s_goal) > 0
            else float("nan")
        )
        self.reward_window = int(max(3, reward_window))
        self.max_reward_mean_abs_delta = float(max(0.0, max_reward_mean_abs_delta))
        self.max_reward_abs_slope = float(max(0.0, max_reward_abs_slope))
        self.max_reward_rel_range = (
            float(max_reward_rel_range)
            if max_reward_rel_range is not None
            and np.isfinite(float(max_reward_rel_range))
            else None
        )
        self.max_reward_rel_mean_abs_delta = (
            float(max_reward_rel_mean_abs_delta)
            if max_reward_rel_mean_abs_delta is not None
            and np.isfinite(float(max_reward_rel_mean_abs_delta))
            else None
        )
        self.reward_persistent_steps = int(max(1, reward_persistent_steps))
        self.min_rising_steps = int(max(1, min_rising_steps))
        self.tighten_consecutive = int(max(1, tighten_consecutive))
        self.target_margin = float(max(0.0, target_margin))
        self.target_upper_offset = (
            float(target_upper_offset)
            if target_upper_offset is not None
            and np.isfinite(float(target_upper_offset))
            else None
        )
        self.cooldown_steps = int(max(0, cooldown_steps))
        self.enable_logging = bool(enable_logging)

        self.phase = TwoPhaseControlPhase.RISING
        self.phase_start_step: Optional[int] = None
        self.refinement_start_step: Optional[int] = None
        self.S_goal_active = float("nan")
        self.target_upper_active = float("nan")

        self._reward_buffer: Deque[float] = deque(maxlen=self.reward_window)
        self._reward_plateau_streak = 0
        self._last_reward_mean_abs_delta = float("nan")
        self._last_reward_abs_slope = float("nan")
        self._last_reward_rel_range = float("nan")
        self._last_reward_rel_mean_abs_delta = float("nan")

        self.refinement_exceed: Optional[ConsecutiveExceedThreshold] = None
        self.last_tighten_alarm_source: Optional[str] = None
        # 训练启动延时：前 cooldown_steps 步禁止 G 收紧（与收紧后冷却共用计数器）
        self.cooldown_counter = int(self.cooldown_steps)
        self.exceed_streak = 0
        self._last_S_t = 0.0

        self.stats: Dict[str, Any] = {
            "rising_duration": 0,
            "refinement_duration": 0,
            "refinement_alarms": 0,
            "refinement_tighten_alarms": 0,
            "refinement_start_step": None,
            "S_goal": None,
        }

    def _resolve_s_goal(self, s_goal_passed: Optional[float]) -> float:
        if (
            s_goal_passed is not None
            and np.isfinite(float(s_goal_passed))
            and float(s_goal_passed) > 0
        ):
            return float(s_goal_passed)
        return float(self.default_s_goal)

    def _update_reward_metrics(self) -> None:
        if len(self._reward_buffer) < 2:
            return
        mad, slope, rel_rng, rel_mad = compute_s_rate_plateau_metrics(
            self._reward_buffer
        )
        self._last_reward_mean_abs_delta = mad
        self._last_reward_abs_slope = slope
        self._last_reward_rel_range = rel_rng
        self._last_reward_rel_mean_abs_delta = rel_mad

    def _is_reward_plateau_window(self) -> bool:
        if len(self._reward_buffer) < self.reward_window:
            return False
        return is_reward_plateau(
            self._reward_buffer,
            max_mean_abs_delta=self.max_reward_mean_abs_delta,
            max_abs_slope=self.max_reward_abs_slope,
            max_rel_range=self.max_reward_rel_range,
            max_rel_mean_abs_delta=self.max_reward_rel_mean_abs_delta,
        )

    def _enter_refinement(self, step: int, S_t: float, S_goal: float) -> None:
        sg = float(max(float(S_goal), 1e-12))
        upper = phase3_target_upper(
            sg,
            margin=self.target_margin,
            upper_offset=self.target_upper_offset,
        )
        self.phase = TwoPhaseControlPhase.REFINEMENT
        self.phase_start_step = int(step)
        if self.refinement_start_step is None:
            self.refinement_start_step = int(step)
            self.stats["refinement_start_step"] = int(step)
        self.S_goal_active = sg
        self.target_upper_active = float(upper)
        self.stats["S_goal"] = sg

        self.refinement_exceed = ConsecutiveExceedThreshold(
            target_upper=upper,
            consecutive_steps=self.tighten_consecutive,
        )
        self.last_tighten_alarm_source = None
        self.exceed_streak = 0

        if self.enable_logging:
            print(
                f"[TwoPhase] 上升期 -> 精调期 step={step}, "
                f"R窗口变化率达标, S={S_t:.4f}, S_goal={sg:.4f}, "
                f"target_upper={upper:.4f}, "
                f"tighten_consecutive={self.tighten_consecutive}"
            )

    def _maybe_enter_refinement(
        self, step: int, S_t: float, S_goal: Optional[float]
    ) -> None:
        if int(step) < self.min_rising_steps:
            self._reward_plateau_streak = 0
            return
        if self._is_reward_plateau_window():
            self._reward_plateau_streak += 1
        else:
            self._reward_plateau_streak = 0
        if self._reward_plateau_streak < self.reward_persistent_steps:
            return
        sg = self._resolve_s_goal(S_goal)
        if not np.isfinite(sg):
            if self.enable_logging:
                print(
                    "[TwoPhase] 无法进入精调期：未配置 S_goal (GSC_S_GOAL)"
                )
            return
        self._enter_refinement(step, S_t, sg)

    def _phase_rising(
        self,
        S_t: float,
        step: int,
        S_goal: Optional[float],
        reward: Optional[float],
    ) -> Tuple[str, Optional[str]]:
        self.stats["rising_duration"] += 1
        if reward is not None and np.isfinite(float(reward)):
            self._reward_buffer.append(float(reward))
            self._update_reward_metrics()
        self._maybe_enter_refinement(step, S_t, S_goal)
        self.exceed_streak = 0
        return self.phase.value, None

    def _emit_refinement_tighten(
        self, step: int, S_t: float, *, source: str
    ) -> Tuple[str, str]:
        self.stats["refinement_alarms"] += 1
        self.stats["refinement_tighten_alarms"] += 1
        self.last_tighten_alarm_source = source
        if self.cooldown_counter <= 0:
            self.cooldown_counter = self.cooldown_steps
        if self.enable_logging:
            upper = (
                self.target_upper_active
                if np.isfinite(self.target_upper_active)
                else float("nan")
            )
            print(
                f"[TwoPhase] 精调期收紧 alarm step={step}, S={S_t:.4f}, "
                f"upper={upper:.4f}, streak_req={self.tighten_consecutive}"
            )
        return self.phase.value, "tighten"

    def _phase_refinement(self, S_t: float, step: int) -> Tuple[str, Optional[str]]:
        self.stats["refinement_duration"] += 1
        S_t = float(S_t)

        if self.refinement_exceed is None:
            sg = self._resolve_s_goal(None)
            if np.isfinite(sg):
                self._enter_refinement(step, S_t, sg)
            else:
                return self.phase.value, None

        assert self.refinement_exceed is not None
        self.last_tighten_alarm_source = None
        alarm = self.refinement_exceed.step(S_t)
        self.exceed_streak = int(self.refinement_exceed.streak)

        if alarm:
            return self._emit_refinement_tighten(step, S_t, source="exceed")

        return self.phase.value, None

    def step(
        self,
        S_t: float,
        step: int,
        S_goal: Optional[float] = None,
        reward: Optional[float] = None,
    ) -> Tuple[str, Optional[str]]:
        suppress_action = self.cooldown_counter > 0
        if suppress_action:
            self.cooldown_counter -= 1

        self._last_S_t = float(S_t)
        if self.phase == TwoPhaseControlPhase.RISING:
            phase, action = self._phase_rising(S_t, step, S_goal, reward)
        else:
            phase, action = self._phase_refinement(S_t, step)
        if suppress_action:
            return phase, None
        return phase, action

    def is_refinement(self) -> bool:
        return self.phase == TwoPhaseControlPhase.REFINEMENT

    def is_past_peak(self) -> bool:
        """兼容早停/监控接口：精调期视为可计数阶段。"""
        return self.is_refinement()

    def force_enter_refinement(
        self, step: int, S_t: float, S_goal: float, *, reason: str = ""
    ) -> None:
        """外部同步进入精调期（如课程学习 time_only 平台期）。"""
        if self.phase == TwoPhaseControlPhase.REFINEMENT:
            return
        sg = self._resolve_s_goal(S_goal)
        if not np.isfinite(sg):
            return
        self._enter_refinement(int(step), float(S_t), float(sg))
        if self.enable_logging and reason:
            print(f"[TwoPhase] force_enter_refinement: {reason} step={step}")

    def reset_refinement_exceed_streak(self) -> None:
        """清零精调期连续超标计数（课程阶段切换后避免沿用旧窗口）。"""
        if self.refinement_exceed is not None:
            self.refinement_exceed.reset()
        self.exceed_streak = 0

    def reset_reward_window(self) -> None:
        """清空奖励平台检测窗（奖励口径变化后重新累计）。"""
        self._reward_buffer.clear()
        self._reward_plateau_streak = 0

    def reset(self) -> None:
        self.phase = TwoPhaseControlPhase.RISING
        self.phase_start_step = None
        self.refinement_start_step = None
        self.S_goal_active = float("nan")
        self.target_upper_active = float("nan")
        self._reward_buffer.clear()
        self._reward_plateau_streak = 0
        self.refinement_exceed = None
        self.last_tighten_alarm_source = None
        self.cooldown_counter = int(self.cooldown_steps)
        self.exceed_streak = 0
        self._last_reward_mean_abs_delta = float("nan")
        self._last_reward_abs_slope = float("nan")
        self._last_reward_rel_range = float("nan")
        self._last_reward_rel_mean_abs_delta = float("nan")
        self.stats = {
            "rising_duration": 0,
            "refinement_duration": 0,
            "refinement_alarms": 0,
            "refinement_tighten_alarms": 0,
            "refinement_start_step": None,
            "S_goal": None,
        }

    def get_stats(self) -> Dict[str, Any]:
        out = dict(self.stats)
        if self.refinement_exceed is not None:
            out["refinement_exceed"] = self.refinement_exceed.get_stats()
        return out

    def snapshot(self) -> Dict[str, Any]:
        snap: Dict[str, Any] = {
            "control_phase": self.phase.value,
            "cusum_phase": self.phase.value,
            "exceed_streak": self.exceed_streak,
            "tighten_consecutive": self.tighten_consecutive,
            "param_ctrl_enabled": self.is_refinement(),
            "cusum_cooldown": self.cooldown_counter,
            "phase3_start_step": self.refinement_start_step,
            "refinement_start_step": self.refinement_start_step,
        }
        if np.isfinite(self.S_goal_active):
            snap["S_goal"] = self.S_goal_active
        if np.isfinite(self.target_upper_active):
            snap["phase3_target_upper"] = self.target_upper_active
        if self.refinement_exceed is not None:
            snap["phase3_exceed_streak"] = self.refinement_exceed.streak
        if self.last_tighten_alarm_source is not None:
            snap["phase3_alarm_source"] = self.last_tighten_alarm_source
        if len(self._reward_buffer) >= 2:
            snap["reward_mean_abs_delta"] = self._last_reward_mean_abs_delta
            snap["reward_abs_slope"] = self._last_reward_abs_slope
            snap["reward_rel_range"] = self._last_reward_rel_range
            snap["reward_rel_mean_abs_delta"] = self._last_reward_rel_mean_abs_delta
            snap["reward_window_len"] = len(self._reward_buffer)
            snap["reward_plateau_streak"] = self._reward_plateau_streak
            snap["reward_rate_flat"] = self._is_reward_plateau_window()
            snap["phase3_mean_abs_delta"] = self._last_reward_mean_abs_delta
            snap["phase3_abs_slope"] = self._last_reward_abs_slope
            snap["phase3_rel_mean_abs_delta"] = self._last_reward_rel_mean_abs_delta
            snap["phase3_plateau_streak"] = self._reward_plateau_streak
            snap["phase3_rate_flat"] = self._is_reward_plateau_window()
        return snap


class GscTwoPhaseController:
    """兼容 GscController 的两阶段包装器。"""

    def __init__(self, **kwargs: Any):
        self.core = TwoPhaseGSPOController(**kwargs)
        self.enable_logging = bool(kwargs.get("enable_logging", False))
        self.violation_count = 0
        self.relax_count = 0
        self.zone = "rising"

    def observe_stability(
        self,
        S_t: float,
        step: int,
        S_goal: Optional[float] = None,
        reward: Optional[float] = None,
    ) -> Tuple[str, Optional[str]]:
        phase, action = self.core.step(
            float(S_t), int(step), S_goal, reward=reward
        )

        if not self.core.is_refinement():
            self.zone = "rising"
            self.violation_count = 0
            self.relax_count = 0
            return self.zone, None

        if action == "tighten":
            self.zone = "tighten_zone"
            self.violation_count += 1
            self.relax_count = 0
        elif action == "in_control":
            self.zone = "in_control"
            self.violation_count = 0
            self.relax_count = 0
        else:
            self.zone = phase
            if phase != "cooldown":
                self.violation_count = 0
                self.relax_count = 0

        return self.zone, action if action not in (None, "in_control") else None

    def is_refinement(self) -> bool:
        return self.core.is_refinement()

    def is_monitoring(self) -> bool:
        return self.core.is_refinement()

    def is_target_tracking(self) -> bool:
        return self.core.is_refinement()

    def force_enter_refinement(
        self, step: int, S_t: float, S_goal: float, *, reason: str = ""
    ) -> None:
        self.core.force_enter_refinement(step, S_t, S_goal, reason=reason)
        if self.core.is_refinement():
            self.zone = "in_control"

    def reset_refinement_exceed_streak(self) -> None:
        self.core.reset_refinement_exceed_streak()

    def reset_reward_window(self) -> None:
        self.core.reset_reward_window()

    def reset(self) -> None:
        self.core.reset()
        self.violation_count = 0
        self.relax_count = 0
        self.zone = "rising"

    def snapshot(self) -> Dict[str, Any]:
        return self.core.snapshot()

    def get_stats(self) -> Dict[str, Any]:
        return self.core.get_stats()
