"""
RL 课程学习（gspo / grpo / ppo / light_gspo 共用）：
- soft：前期仅 -T，平台期后引入约束奖励惩罚项（constraint_scale）
- hard：前期不施加 logits 硬掩码，平台期后施加硬掩码（见 resolve_rollout_apply_data_constraint_mask）
平台判据与 CUSUM rising→refinement 共用 TRAINING_PLATEAU_*（见 training_plateau_config）。
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, Optional

import numpy as np

from RL.training_plateau_config import (
    TrainingPlateauConfig,
    is_training_plateau,
    plateau_metrics,
    training_plateau_from_config,
)


def _rl_curriculum_cfg(config, name: str, default=None):
    key = f"RL_CURRICULUM_{name}"
    if hasattr(config, key):
        return getattr(config, key)
    return default


def resolve_rl_curriculum_enabled(config) -> bool:
    """解析课程是否启用。

    RL_CURRICULUM_ENABLED 为 None 时：soft / hard 自动开启，none 关闭。
    显式 True：仅 soft / hard 开启；显式 False：全部关闭。

    soft 课程：先仅测试时间奖励 → 再引入约束惩罚项。
    hard 课程：先不施加 logits 硬掩码 → 平台期后施加硬掩码。
    """
    try:
        from utils.train_constraint_mode import get_train_constraint_mode

        mode = get_train_constraint_mode(config)
    except Exception:
        mode = "hard"

    if mode == "none":
        return False

    key = "RL_CURRICULUM_ENABLED"
    if hasattr(config, key):
        val = getattr(config, key)
        if val is not None:
            if not bool(val):
                return False
            return mode in ("soft", "hard")
    return mode in ("soft", "hard")


class RLCurriculumController:
    """两阶段课程：soft=奖励约束项；hard=logits 硬掩码（均由 time_only → full 切换）。"""

    PHASE_TIME_ONLY = "time_only"
    PHASE_FULL = "full"

    def __init__(self, config, log_tag: str = "RL") -> None:
        self.config = config
        self.log_tag = str(log_tag)
        self.enabled = resolve_rl_curriculum_enabled(config)
        self.phase = self.PHASE_TIME_ONLY
        self.plateau: TrainingPlateauConfig = training_plateau_from_config(config)
        self.min_steps = int(self.plateau.min_steps)
        self.window = int(self.plateau.window)
        self.stable_steps_required = int(self.plateau.persist_steps)
        self.baseline_gap_ratio = float(
            _rl_curriculum_cfg(config, "BASELINE_GAP_RATIO", 0.04)
        )

        self._reward_history: Deque[float] = deque(maxlen=self.window)
        self._time_history: Deque[float] = deque(maxlen=self.window)
        self._stable_counter = 0
        self.switch_step: Optional[int] = None
        self.last_dr = float("nan")
        self.last_abs_slope = float("nan")
        self.last_rel_mad = float("nan")
        self.last_baseline_gap = float("nan")
        self.last_avg_time = float("nan")

    def _train_mode(self) -> str:
        try:
            from utils.train_constraint_mode import get_train_constraint_mode

            return get_train_constraint_mode(self.config)
        except Exception:
            return "soft"

    @property
    def constraint_scale(self) -> float:
        """soft 课程：控制约束奖励权重；hard 课程：奖励恒为纯时间，返回 0。"""
        if not self.enabled or self.phase == self.PHASE_FULL:
            return 1.0 if self._train_mode() == "soft" else 0.0
        return 0.0

    @property
    def phase_label(self) -> str:
        if not self.enabled:
            return "disabled"
        if self._train_mode() == "hard":
            return "无硬掩码" if self.phase == self.PHASE_TIME_ONLY else "硬掩码"
        return "仅测试时间" if self.phase == self.PHASE_TIME_ONLY else "时间+约束"

    def plateau_criterion_text(self) -> str:
        p = self.plateau
        rel = p.max_rel_mean_abs_delta
        rel_s = f"{rel:g}" if rel is not None else "off"
        return (
            f"平台(win={p.window}, rel_mad≤{rel_s}, "
            f"|slope|≤{p.max_abs_slope:g})"
        )

    def observe(
        self,
        step: int,
        avg_reward: float,
        avg_time: float,
        baseline_time: float,
    ) -> bool:
        """观测一步；若本步触发 time_only→full 切换则返回 True。"""
        if not self.enabled or self.phase == self.PHASE_FULL:
            return False

        self._reward_history.append(float(avg_reward))
        if np.isfinite(avg_time) and avg_time > 0:
            self._time_history.append(float(avg_time))
            self.last_avg_time = float(avg_time)

        if step < self.min_steps:
            self._stable_counter = 0
            return False
        if len(self._reward_history) < self.window:
            return False

        # time_only 阶段 R≈-T；用 avg_time 滑动窗更稳定地检测「时间优化平台」
        if len(self._time_history) >= self.window:
            series = list(self._time_history)
        else:
            series = list(self._reward_history)

        mad, slope, _rel_range, rel_mad = plateau_metrics(series)
        self.last_dr = float(mad)
        self.last_abs_slope = float(slope)
        self.last_rel_mad = float(rel_mad)

        gap = 0.0
        if baseline_time > 0 and np.isfinite(self.last_avg_time):
            gap = (float(baseline_time) - self.last_avg_time) / float(baseline_time)
        self.last_baseline_gap = float(gap)

        reward_stable = is_training_plateau(series, self.plateau)
        gap_ok = self.last_baseline_gap >= self.baseline_gap_ratio

        if reward_stable and gap_ok:
            self._stable_counter += 1
        else:
            self._stable_counter = 0

        if self._stable_counter >= self.stable_steps_required:
            self.phase = self.PHASE_FULL
            self.switch_step = int(step) + 1
            if self._train_mode() == "hard":
                phase_desc = "进入硬掩码学习阶段"
            else:
                phase_desc = "进入约束学习阶段"
            print(
                f"\n🎓 [{self.log_tag}][Curriculum] step={step} {phase_desc} "
                f"({self.plateau_criterion_text()}, "
                f"rel_mad={self.last_rel_mad:.4f}, |slope|={self.last_abs_slope:.4f}, "
                f"基线差距={self.last_baseline_gap:.2%}≥{self.baseline_gap_ratio:.2%}, "
                f"T_avg={self.last_avg_time:.2f}s, T_base={baseline_time:.2f}s)\n"
            )
            return True
        return False

    def status_dict(self) -> Dict[str, Any]:
        from utils.train_constraint_mode import resolve_rollout_apply_data_constraint_mask

        return {
            "curriculum_enabled": bool(self.enabled),
            "curriculum_phase": self.phase,
            "curriculum_phase_label": self.phase_label,
            "curriculum_constraint_scale": float(self.constraint_scale),
            "curriculum_rollout_hard_mask": bool(
                resolve_rollout_apply_data_constraint_mask(self.config, self)
            ),
            "curriculum_reward_dr_mean": float(self.last_dr)
            if self.last_dr == self.last_dr
            else float("nan"),
            "curriculum_plateau_abs_slope": float(self.last_abs_slope)
            if self.last_abs_slope == self.last_abs_slope
            else float("nan"),
            "curriculum_plateau_rel_mad": float(self.last_rel_mad)
            if self.last_rel_mad == self.last_rel_mad
            else float("nan"),
            "curriculum_baseline_gap_ratio": float(self.last_baseline_gap)
            if self.last_baseline_gap == self.last_baseline_gap
            else float("nan"),
            "curriculum_stable_counter": int(self._stable_counter),
            "curriculum_switch_step": self.switch_step,
        }


# 向后兼容 Light GSPO 专用名
LightGspoCurriculumController = RLCurriculumController
