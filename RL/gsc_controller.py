"""
S(t)-driven GSC (group-size control) controller（AIj建议.md 修正版）。

调控量：仅 group_size (G)。ppo_epochs (E) 与 ppo_minibatch_size 由 config 静态配置，不参与稳定性调控。

收紧：G 升一档（在 [G_MIN, G_MAX] 离散档位上）；仅收紧，不放松。
可选：G 已达收紧上界时，才启用 PPO ratio clip（见 GSC_RATIO_CLIP_LAST_RESORT）。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from RL.gsc_core import phase3_target_upper
from RL.training_plateau_config import training_plateau_from_config
from RL.gsc_stability import (
    compute_s_at_window_end,
    compute_s_knn_detrend_at_window_end,
    resolve_s_goal,
)
from RL.gsc_two_phase_controller import GscTwoPhaseController


def group_size_terminal_display(
    trainer: Any,
    metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """训练终端显示：返回 (tqdm_postfix, step_summary_suffix)，含当前 G。"""
    g: Optional[int] = None
    if metrics is not None:
        raw = metrics.get("group_size")
        if raw is not None and raw == raw:
            g = int(raw)
    if g is None:
        pc = getattr(trainer, "param_controller", None)
        if pc is not None:
            g = int(pc.group_size)
        else:
            g = int(getattr(trainer, "group_size", 0))
    postfix = f"G={g}"
    summary = f" {postfix}"
    if metrics:
        action = metrics.get("ctrl_action")
        if action:
            summary += f" ctrl={action}"
        zone = metrics.get("ctrl_zone")
        if zone in ("tighten", "cooldown", "rising"):
            summary += f" zone={zone}"
        s_t = metrics.get("S_t")
        if s_t is not None and s_t == s_t and metrics.get("stability_ready"):
            summary += f" S={float(s_t):.4f}"
    return postfix, summary


@dataclass
class GscControlConfig:
    """控制器与稳定性指标配置。"""

    enabled: bool = False
    n_confirm: int = 1
    n_cooldown: int = 1
    # G/E/B 在各自 [min,max] 上划分的控制间隔数 n（共 n+1 个档位，含端点）
    ctrl_n_intervals: int = 4
    ctrl_g_intervals: int | None = None
    ctrl_e_intervals: int | None = None
    ctrl_b_intervals: int | None = None
    g_bounds: Tuple[int, int] = (4, 64)
    e_bounds: Tuple[int, int] = (1, 4)
    b_bounds: Tuple[int, int] = (1, 64)
    window_size: int = 20
    stability_alpha: float = 1.0
    stability_beta: float = 1.0
    init_group_size: int = 8
    init_ppo_epochs: int = 1
    init_num_minibatches: int = 1
    plot_knn_overlay: bool = True
    knn_k_bandwidth: int = 24
    knn_linear_y: bool = False
    knn_phase_mode: str = "k"
    knn_phase_step: float = 20.0
    knn_k_early: float = 2.0
    knn_k_late: float = 8.0
    use_knn_detrend: bool = True
    knn_history_mode: str = "window"
    two_phase_enable_logging: bool = False
    s_goal: float | None = None
    s_goal_plateau: float | None = None
    early_stop_enabled: bool = False
    early_stop_s_goal: float | None = None
    early_stop_margin: float = 0.0
    early_stop_align_phase3_upper: bool = True
    early_stop_consecutive: int = 10
    early_stop_min_steps: int = 30
    early_stop_require_monitoring: bool = False
    # 两阶段：上升期(奖励窗口变化大) / 精调期(奖励平台→开启 G 调控)
    two_phase_reward_window: int = 20
    two_phase_max_reward_mean_abs_delta: float = 0.35
    two_phase_max_reward_abs_slope: float = 0.05
    two_phase_max_reward_rel_range: float | None = None
    two_phase_max_reward_rel_mean_abs_delta: float | None = 0.008
    two_phase_reward_persistent_steps: int = 3
    two_phase_min_rising_steps: int = 20
    two_phase_tighten_consecutive: int = 5
    two_phase_target_margin: float = 0.15
    two_phase_target_upper_offset: float | None = 0.1
    curriculum_reset_s_on_switch: bool = True
    g_ctrl_during_curriculum_time_only: bool = True

    @classmethod
    def from_config(cls, config: Any) -> "GscControlConfig":
        g_default = int(getattr(config, "GSPO_GROUP_SIZE", 8))
        g_init = getattr(config, "GSC_INIT_GROUP_SIZE", None)
        e_init_cfg = int(getattr(config, "GSPO_PPO_EPOCHS", 1))
        b_init_cfg = 1
        plateau = training_plateau_from_config(config)
        cfg = cls(
            enabled=bool(getattr(config, "GSC_ENABLED", False)),
            n_confirm=1,
            n_cooldown=int(max(0, getattr(config, "GSC_N_COOLDOWN", 1))),
            ctrl_n_intervals=int(max(1, getattr(config, "GSC_N_INTERVALS", 4))),
            ctrl_g_intervals=_optional_int_config(config, "GSC_G_INTERVALS"),
            g_bounds=(
                int(getattr(config, "GSC_G_MIN", 4)),
                int(getattr(config, "GSC_G_MAX", 64)),
            ),
            e_bounds=(1, 1),
            b_bounds=_b_bounds_from_config(config),
            window_size=int(plateau.window),
            stability_alpha=float(getattr(config, "GSC_ALPHA", 1.0)),
            stability_beta=float(getattr(config, "GSC_BETA", 1.0)),
            init_group_size=int(g_init if g_init is not None else g_default),
            init_ppo_epochs=int(e_init_cfg),
            init_num_minibatches=int(b_init_cfg),
            plot_knn_overlay=bool(getattr(config, "GSC_PLOT_KNN_OVERLAY", True)),
            knn_k_bandwidth=int(getattr(config, "GSC_KNN_K_BANDWIDTH", 24)),
            knn_linear_y=bool(getattr(config, "GSC_KNN_LINEAR_Y", False)),
            knn_phase_mode=str(getattr(config, "GSC_KNN_PHASE_MODE", "k")),
            knn_phase_step=float(getattr(config, "GSC_KNN_PHASE_STEP", 20.0)),
            knn_k_early=float(getattr(config, "GSC_KNN_K_EARLY", 2.0)),
            knn_k_late=float(getattr(config, "GSC_KNN_K_LATE", 8.0)),
            use_knn_detrend=bool(
                getattr(config, "GSC_USE_KNN_DETREND", True)
            ),
            knn_history_mode=str(
                getattr(config, "GSC_KNN_HISTORY_MODE", "window")
            ),
            two_phase_enable_logging=bool(
                getattr(
                    config,
                    "GSC_TWO_PHASE_ENABLE_LOGGING",
                    getattr(config, "GSC_CUSUM_ENABLE_LOGGING", False),
                )
            ),
            s_goal=_optional_float_config(config, "GSC_S_GOAL"),
            s_goal_plateau=_optional_float_config(
                config, "GSC_S_GOAL_PLATEAU"
            ),
            early_stop_enabled=bool(
                getattr(config, "GSC_EARLY_STOP_ENABLED", False)
                and not bool(getattr(config, "RL_FIXED_STEP_TRAINING", False))
            ),
            early_stop_s_goal=_optional_float_config(
                config,
                "GSC_EARLY_STOP_S_GOAL",
                fallback_name="GSC_EARLY_STOP_S_TARGET",
            ),
            early_stop_margin=float(
                getattr(config, "GSC_EARLY_STOP_MARGIN", 0.0)
            ),
            early_stop_align_phase3_upper=bool(
                getattr(config, "GSC_EARLY_STOP_ALIGN_PHASE3_UPPER", True)
            ),
            early_stop_consecutive=int(
                max(1, getattr(config, "GSC_EARLY_STOP_CONSECUTIVE", 10))
            ),
            early_stop_min_steps=int(
                max(0, getattr(config, "GSC_EARLY_STOP_MIN_STEPS", 30))
            ),
            early_stop_require_monitoring=bool(
                getattr(config, "GSC_EARLY_STOP_REQUIRE_MONITORING", False)
            ),
            two_phase_reward_window=int(plateau.window),
            two_phase_max_reward_mean_abs_delta=float(plateau.max_mean_abs_delta),
            two_phase_max_reward_abs_slope=float(plateau.max_abs_slope),
            two_phase_max_reward_rel_range=plateau.max_rel_range,
            two_phase_max_reward_rel_mean_abs_delta=plateau.max_rel_mean_abs_delta,
            two_phase_reward_persistent_steps=int(plateau.persist_steps),
            two_phase_min_rising_steps=int(plateau.min_steps),
            two_phase_tighten_consecutive=int(
                max(
                    1,
                    getattr(
                        config,
                        "GSC_TWO_PHASE_TIGHTEN_CONSECUTIVE",
                        getattr(config, "GSC_TWO_PHASE_PERSISTENT_STEPS", 5),
                    ),
                )
            ),
            two_phase_target_margin=float(
                getattr(config, "GSC_TWO_PHASE_TARGET_MARGIN", 0.15)
            ),
            two_phase_target_upper_offset=_optional_float_config(
                config, "GSC_TWO_PHASE_TARGET_UPPER_OFFSET"
            ),
            curriculum_reset_s_on_switch=bool(
                getattr(config, "GSC_CURRICULUM_RESET_S_ON_SWITCH", True)
            ),
            g_ctrl_during_curriculum_time_only=bool(
                getattr(config, "GSC_G_DURING_CURRICULUM_TIME_ONLY", True)
            ),
        )
        g, e, b, init_notes = normalize_ctrl_init_triplet(
            cfg.init_group_size,
            cfg.init_ppo_epochs,
            cfg.init_num_minibatches,
            cfg,
        )
        if init_notes:
            for note in init_notes:
                print(f"[GSC] 调控初值已对齐: {note}")
        return replace(
            cfg,
            init_group_size=g,
            init_ppo_epochs=e,
            init_num_minibatches=b,
        )


def _optional_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def _optional_int_config(config: Any, name: str) -> int | None:
    raw = getattr(config, name, None)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _optional_float_config(
    config: Any, name: str, *, fallback_name: str | None = None
) -> float | None:
    raw = getattr(config, name, None)
    if raw is None and fallback_name:
        raw = getattr(config, fallback_name, None)
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val):
        return None
    return val


def _b_bounds_from_config(config: Any) -> Tuple[int, int]:
    """B 的 [min, max]；CUSUM 仅调控 G，B 仅用于控制图展示。"""
    _ = config
    return 2, int(2**31 - 1)


def clamp_num_minibatches(
    group_size: int,
    num_batches: int,
    b_bounds: Tuple[int, int] | None = None,
) -> int:
    g = int(max(1, group_size))
    b_lo, b_hi_cfg = (1, g)
    if b_bounds is not None:
        b_lo = int(max(1, b_bounds[0]))
        b_hi_cfg = int(max(1, b_bounds[1]))
    b_hi = int(min(g, b_hi_cfg))
    if b_lo > b_hi:
        b_lo = b_hi
    return int(max(b_lo, min(int(num_batches), b_hi)))


def clamp_group_size(group_size: int, cfg: GscControlConfig) -> int:
    """将 G 限制在 g_bounds 内并吸附到离散控制档位。"""
    lo, hi = int(cfg.g_bounds[0]), int(cfg.g_bounds[1])
    g = int(max(lo, min(int(group_size), hi)))
    levels = control_level_values(lo, hi, _intervals_for_axis(cfg, "G"))
    return int(levels[_nearest_level_index(levels, g)])


def clamp_ppo_epochs(ppo_epochs: int, cfg: GscControlConfig) -> int:
    """将 E 限制在 e_bounds 内并吸附到离散控制档位。"""
    lo, hi = int(cfg.e_bounds[0]), int(cfg.e_bounds[1])
    e = int(max(lo, min(int(ppo_epochs), hi)))
    levels = control_level_values(lo, hi, _intervals_for_axis(cfg, "E"))
    return int(levels[_nearest_level_index(levels, e)])


def clamp_num_minibatches_to_levels(
    group_size: int,
    num_batches: int,
    cfg: GscControlConfig,
) -> int:
    """B 先按 bounds 与 G 截断，再吸附到 B 离散档位。"""
    g = int(max(1, group_size))
    b = clamp_num_minibatches(g, num_batches, cfg.b_bounds)
    levels = _b_level_values(g, cfg)
    return int(levels[_nearest_level_index(levels, b)])


def normalize_ctrl_init_triplet(
    group_size: int,
    ppo_epochs: int,
    num_minibatches: int,
    cfg: GscControlConfig,
) -> Tuple[int, int, int, List[str]]:
    """统一初值 G：钳制到控制范围并吸附档位；E/B 仅透传（不参与调控）。"""
    g_raw = int(group_size)
    g = clamp_group_size(g_raw, cfg)
    notes: List[str] = []
    if g != g_raw:
        notes.append(
            f"G={g_raw}→{g}（范围 [{cfg.g_bounds[0]}, {cfg.g_bounds[1]}] 档位）"
        )
    return g, int(ppo_epochs), int(num_minibatches), notes


def _effective_b_hi(group_size: int, cfg: GscControlConfig) -> int:
    return clamp_num_minibatches(group_size, cfg.b_bounds[1], cfg.b_bounds)


def ppo_minibatch_size_from_num_batches(
    group_size: int,
    num_batches: int,
    b_bounds: Tuple[int, int] | None = None,
) -> int:
    g = int(max(1, group_size))
    b = clamp_num_minibatches(g, num_batches, b_bounds)
    return int(max(1, (g + b - 1) // b))


def _intervals_for_axis(cfg: GscControlConfig, axis: str) -> int:
    if axis == "G" and cfg.ctrl_g_intervals is not None:
        return int(cfg.ctrl_g_intervals)
    if axis == "E" and cfg.ctrl_e_intervals is not None:
        return int(cfg.ctrl_e_intervals)
    if axis == "B" and cfg.ctrl_b_intervals is not None:
        return int(cfg.ctrl_b_intervals)
    return int(cfg.ctrl_n_intervals)


def control_level_values(lo: int, hi: int, n_intervals: int) -> Tuple[int, ...]:
    """将 [lo, hi] 均分为 n_intervals 段，得到 n_intervals+1 个整数档位（含端点）。"""
    lo_f, hi_f = int(lo), int(hi)
    if lo_f > hi_f:
        lo_f, hi_f = hi_f, lo_f
    n_iv = max(1, int(n_intervals))
    if lo_f == hi_f:
        return (lo_f,)
    pts = np.unique(np.round(np.linspace(lo_f, hi_f, n_iv + 1)).astype(int))
    return tuple(int(x) for x in pts)


def _nearest_level_index(levels: Tuple[int, ...], value: int) -> int:
    v = int(value)
    arr = np.asarray(levels, dtype=int)
    return int(np.argmin(np.abs(arr - v)))


def _step_on_levels(
    levels: Tuple[int, ...],
    value: int,
    delta_index: int,
    *,
    floor_index: int = 0,
    ceil_index: int | None = None,
) -> Tuple[int, bool, int, int]:
    """沿档位索引移动 delta_index 步；返回 (新值, 是否变化, 原索引, 新索引)。"""
    if not levels:
        return int(value), False, 0, 0
    if ceil_index is None:
        ceil_index = len(levels) - 1
    ceil_index = int(min(ceil_index, len(levels) - 1))
    floor_index = int(max(0, min(floor_index, ceil_index)))
    i = _nearest_level_index(levels, value)
    j = int(np.clip(i + int(delta_index), floor_index, ceil_index))
    return int(levels[j]), j != i, i, j


def _ctrl_action_label(
    prefix: str,
    axis: str,
    new_val: int,
    idx: int,
    n_intervals: int,
) -> str:
    return f"{prefix}:{axis}→{new_val}[档{idx}/{n_intervals}]"


def _b_level_values(group_size: int, cfg: GscControlConfig) -> Tuple[int, ...]:
    b_lo = int(cfg.b_bounds[0])
    b_hi = _effective_b_hi(group_size, cfg)
    return control_level_values(b_lo, b_hi, _intervals_for_axis(cfg, "B"))


def tighten_gsc_params(
    group_size: int,
    ppo_epochs: int,
    num_minibatches: int,
    cfg: GscControlConfig,
) -> Tuple[int, int, int, str]:
    """收紧：G 升一档（E/B 不变）。"""
    g = int(group_size)
    e, b = int(ppo_epochs), int(num_minibatches)

    n_g = _intervals_for_axis(cfg, "G")
    g_levels = control_level_values(cfg.g_bounds[0], cfg.g_bounds[1], n_g)
    if len(g_levels) > 1:
        new_g, changed, _, j = _step_on_levels(g_levels, g, +1)
        if changed and new_g != g:
            return new_g, e, b, _ctrl_action_label("tighten", "G", new_g, j, n_g)

    return g, e, b, "tighten:at_bound"


# 兼容旧名
tighten_gspo_params = tighten_gsc_params


def is_at_tighten_bound(
    group_size: int,
    ppo_epochs: int,
    num_minibatches: int,
    cfg: GscControlConfig,
) -> bool:
    """G 是否已无可再收紧空间（与 tighten_gsc_params 返回 at_bound 等价）。"""
    _, _, _, lbl = tighten_gsc_params(
        int(group_size), int(ppo_epochs), int(num_minibatches), cfg
    )
    return lbl == "tighten:at_bound"


class GscController:
    """在线 S(t) 控制器：维护 R 滑动窗与 G 状态机（E/minibatch 固定）。"""

    def __init__(self, config: Any):
        if isinstance(config, GscControlConfig):
            self.cfg = config
        else:
            self.cfg = GscControlConfig.from_config(config)
        self._fixed_ppo_epochs = int(
            getattr(config, "GSPO_PPO_EPOCHS", self.cfg.init_ppo_epochs)
        )
        self._fixed_ppo_minibatch_size = int(
            max(1, getattr(config, "GSPO_PPO_MINIBATCH_SIZE", 4))
        )
        g, _, _, _ = normalize_ctrl_init_triplet(
            self.cfg.init_group_size,
            self._fixed_ppo_epochs,
            1,
            self.cfg,
        )
        self.group_size = g
        self.violation_count = 0
        self.cooldown = int(max(0, self.cfg.n_cooldown))
        self.last_zone = "init"
        self.last_action = ""
        self.ratio_clip_last_resort = bool(
            getattr(config, "GSC_RATIO_CLIP_LAST_RESORT", True)
        )
        self._ratio_clip_active = False
        w = int(max(3, self.cfg.window_size))
        buf_len = (2 * w - 1) if self.cfg.use_knn_detrend else w
        self._steps: Deque[float] = deque(maxlen=buf_len)
        self._r: Deque[float] = deque(maxlen=buf_len)
        self._hist_train_step: List[float] = []
        self._hist_s: List[float] = []
        self._hist_s_goal: List[float] = []
        self._hist_g: List[float] = []
        self._hist_e: List[float] = []
        self._hist_b: List[float] = []
        self._hist_mb: List[float] = []
        self._hist_violation: List[float] = []
        self._hist_cooldown: List[float] = []
        self._hist_zone: List[str] = []
        self._hist_action: List[str] = []
        self._hist_avg_reward: List[float] = []
        self._hist_r: List[float] = []
        self._hist_r_time: List[float] = []
        self._hist_r_knn: List[float] = []
        self._hist_cusum_phase: List[str] = []
        self._hist_control_phase: List[str] = []
        self._hist_exceed_streak: List[float] = []
        self._hist_phase3_start_step: List[float] = []
        self._hist_phase3_mean_abs_delta: List[float] = []
        self._hist_phase3_rel_mean_abs_delta: List[float] = []
        self._hist_phase3_abs_slope: List[float] = []
        self._hist_phase3_rate_flat: List[float] = []
        self._hist_phase3_plateau_streak: List[float] = []
        self.early_stop_triggered = False
        self._estop_satisfy_count = 0
        self._estop_target_last = float("nan")
        self._curriculum_phase: str = ""
        c = self.cfg
        self.two_phase_controller = GscTwoPhaseController(
            s_goal=c.s_goal,
            reward_window=c.two_phase_reward_window,
            max_reward_mean_abs_delta=c.two_phase_max_reward_mean_abs_delta,
            max_reward_abs_slope=c.two_phase_max_reward_abs_slope,
            max_reward_rel_range=c.two_phase_max_reward_rel_range,
            max_reward_rel_mean_abs_delta=c.two_phase_max_reward_rel_mean_abs_delta,
            reward_persistent_steps=c.two_phase_reward_persistent_steps,
            min_rising_steps=c.two_phase_min_rising_steps,
            tighten_consecutive=c.two_phase_tighten_consecutive,
            target_margin=c.two_phase_target_margin,
            target_upper_offset=c.two_phase_target_upper_offset,
            cooldown_steps=c.n_cooldown,
            enable_logging=c.two_phase_enable_logging,
        )

    @property
    def ppo_epochs(self) -> int:
        return self._fixed_ppo_epochs

    @property
    def num_minibatches(self) -> int:
        g = int(max(1, self.group_size))
        mb = int(max(1, self._fixed_ppo_minibatch_size))
        return int(max(1, (g + mb - 1) // mb))

    @property
    def ppo_minibatch_size(self) -> int:
        return int(max(1, self._fixed_ppo_minibatch_size))

    def stability_goal(self, *, in_target_tracking: bool = False) -> float:
        """人为给定的最终达标 S_goal（精调期收紧）。"""
        return resolve_s_goal(
            s_goal=self.cfg.s_goal,
            s_goal_plateau=self.cfg.s_goal_plateau,
            in_target_tracking=in_target_tracking,
        )

    def early_stop_goal_value(self) -> float:
        """早停判定用的 S_goal；优先级：早停专用 > 全局 S_goal。"""
        if self.cfg.early_stop_s_goal is not None:
            return float(self.cfg.early_stop_s_goal)
        return float(self.stability_goal(in_target_tracking=True))

    def early_stop_threshold_value(self, goal: float) -> float:
        """早停达标阈值；默认与精调期超标线 target_upper 一致。"""
        g = float(max(float(goal), 1e-12))
        cfg = self.cfg
        if bool(getattr(cfg, "early_stop_align_phase3_upper", True)):
            return phase3_target_upper(
                g,
                margin=float(cfg.two_phase_target_margin),
                upper_offset=cfg.two_phase_target_upper_offset,
            )
        margin = float(max(0.0, cfg.early_stop_margin))
        return g * (1.0 + margin)

    def _update_early_stop(
        self,
        train_step: int,
        s_value: float,
        ctrl_out: Dict[str, Any],
    ) -> None:
        cfg = self.cfg
        if not cfg.early_stop_enabled or self.early_stop_triggered:
            return
        if not ctrl_out.get("stability_ready"):
            return
        if int(train_step) < int(cfg.early_stop_min_steps):
            return
        if cfg.early_stop_require_monitoring:
            if not self.two_phase_controller.is_refinement():
                self._estop_satisfy_count = 0
                return
        elif not np.isfinite(s_value):
            return

        goal = self.early_stop_goal_value()
        self._estop_target_last = goal
        if not (np.isfinite(s_value) and np.isfinite(goal) and goal > 0):
            return

        threshold = self.early_stop_threshold_value(goal)
        if float(s_value) <= threshold:
            self._estop_satisfy_count += 1
        else:
            self._estop_satisfy_count = 0

        ctrl_out["stability_estop_goal"] = goal
        ctrl_out["stability_estop_threshold"] = threshold
        ctrl_out["stability_estop_satisfy_count"] = self._estop_satisfy_count
        ctrl_out["stability_estop_need"] = int(cfg.early_stop_consecutive)
        ctrl_out["stability_estop_align_phase3"] = bool(
            getattr(cfg, "early_stop_align_phase3_upper", True)
        )

        if self._estop_satisfy_count >= int(cfg.early_stop_consecutive):
            self.early_stop_triggered = True
            ctrl_out["stability_early_stop"] = True
            if getattr(cfg, "early_stop_align_phase3_upper", True):
                off = cfg.two_phase_target_upper_offset
                off_s = (
                    f"+{float(off):.3f}"
                    if off is not None and np.isfinite(float(off))
                    else f"×{1.0 + float(cfg.two_phase_target_margin):.3f}"
                )
                thresh_desc = f"S_goal{off_s}={threshold:.4f}(=精调期超标线)"
            else:
                thresh_desc = (
                    f"threshold={threshold:.4f} "
                    f"(goal={goal:.4f}, margin={float(cfg.early_stop_margin):.3f})"
                )
            ctrl_out["stability_early_stop_reason"] = (
                f"S<={threshold:.4f} 连续{self._estop_satisfy_count}步 ({thresh_desc})"
            )

    def reset_runtime_params(
        self,
        group_size: Optional[int] = None,
        ppo_epochs: Optional[int] = None,
        num_minibatches: Optional[int] = None,
    ) -> None:
        if group_size is None:
            return
        g, _, _, notes = normalize_ctrl_init_triplet(
            int(group_size), self._fixed_ppo_epochs, 1, self.cfg
        )
        for note in notes:
            print(f"[GSC] reset_runtime_params 已对齐: {note}")
        self.group_size = g

    def observe_stability(
        self,
        s_value: float,
        *,
        s_goal: float = float("nan"),
        train_step: int = 0,
        reward: float = float("nan"),
    ) -> Dict[str, Any]:
        """根据 S(t) 与 S_goal 执行两阶段收紧调控。"""
        return self._observe_stability_two_phase(
            s_value,
            s_goal=s_goal,
            train_step=int(train_step),
            reward=reward,
        )

    def _observe_stability_two_phase(
        self,
        s_value: float,
        *,
        s_goal: float = float("nan"),
        train_step: int = 0,
        reward: float = float("nan"),
    ) -> Dict[str, Any]:
        """两阶段：奖励窗口判精调期；精调期内连续超标收紧 G，上升期不调 G。"""
        cfg = self.cfg
        out = self._stability_out_base(s_value, s_goal)
        out["ctrl_mode"] = "two_phase"

        if not np.isfinite(s_value):
            self.last_zone = "skip"
            out["ctrl_zone"] = "skip"
            return self._finalize_stability_out(out)

        tp = self.two_phase_controller
        assert tp is not None

        sg = float(s_goal) if np.isfinite(s_goal) and float(s_goal) > 0 else float("nan")
        out["S_goal"] = sg
        cusum_goal_arg = sg if np.isfinite(sg) else None
        r_arg = float(reward) if np.isfinite(reward) else None

        zone, action = tp.observe_stability(
            s_value, train_step, cusum_goal_arg, reward=r_arg
        )
        snap = tp.snapshot()
        out.update(snap)
        if np.isfinite(float(snap.get("S_goal", float("nan")))):
            out["S_goal"] = float(snap["S_goal"])
        out["control_phase"] = snap.get("control_phase", snap.get("cusum_phase", ""))
        out["param_ctrl_enabled"] = bool(snap.get("param_ctrl_enabled", False))
        streak = float(snap.get("exceed_streak", snap.get("phase3_exceed_streak", float("nan"))))
        if np.isfinite(streak):
            out["exceed_streak"] = streak
            out["phase3_exceed_streak"] = streak

        self.violation_count = int(tp.violation_count)

        if not tp.is_refinement():
            cc = int(snap.get("cusum_cooldown", 0) or 0)
            if cc > 0:
                self.last_zone = "cooldown"
                out["ctrl_zone"] = "cooldown"
                out["param_ctrl_enabled"] = False
            else:
                self.last_zone = "rising"
                out["ctrl_zone"] = "rising"
            self.last_action = ""
            return self._finalize_stability_out(out, phase_snap=snap)

        g, e, b = self.group_size, self.ppo_epochs, self.num_minibatches

        if action == "tighten":
            new_g, _, _, lbl = tighten_gsc_params(g, e, b, cfg)
            if new_g != g:
                self.group_size = new_g
                print(
                    f"[GSC] G 收紧 step={train_step}: {g} → {new_g} ({lbl})"
                )
            self.last_action = lbl
            self.last_zone = "tighten"
            out["ctrl_zone"] = "tighten"
            out["ctrl_action"] = lbl
            self.cooldown = max(
                int(cfg.n_cooldown), int(snap.get("cusum_cooldown", 0))
            )
            out["stability_alarm"] = True
            return self._finalize_stability_out(out, phase_snap=snap)

        if zone == "cooldown" or snap.get("cusum_cooldown", 0) > 0:
            self.last_zone = "cooldown"
            out["ctrl_zone"] = "cooldown"
            self.cooldown = int(snap.get("cusum_cooldown", 0))
            return self._finalize_stability_out(out, phase_snap=snap)

        if self.cooldown > 0:
            self.last_zone = "cooldown"
            out["ctrl_zone"] = "cooldown"
            self.cooldown -= 1
            return self._finalize_stability_out(out, phase_snap=snap)

        self.last_zone = zone if zone else "hold"
        out["ctrl_zone"] = self.last_zone
        return self._finalize_stability_out(out, phase_snap=snap)

    def _stability_out_base(
        self,
        s_value: float,
        s_goal: float = float("nan"),
    ) -> Dict[str, Any]:
        return {
            "stability_ready": True,
            "S_t": s_value,
            "S_goal": s_goal,
            "ctrl_zone": "hold",
            "ctrl_action": "",
            "ctrl_mode": "two_phase",
            "group_size": self.group_size,
            "ppo_epochs": self.ppo_epochs,
            "num_minibatches": self.num_minibatches,
            "ppo_minibatch_size": self.ppo_minibatch_size,
            "violation_count": self.violation_count,
            "cooldown": self.cooldown,
        }

    def _finalize_stability_out(
        self,
        out: Dict[str, Any],
        *,
        phase_snap: Optional[Dict[str, Any]] = None,
        cusum_snap: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        snap = phase_snap if phase_snap is not None else cusum_snap
        cfg = self.cfg
        out["at_tighten_bound"] = is_at_tighten_bound(
            self.group_size, self.ppo_epochs, self.num_minibatches, cfg
        )
        out["group_size"] = self.group_size
        out["ppo_epochs"] = self.ppo_epochs
        out["num_minibatches"] = self.num_minibatches
        out["ppo_minibatch_size"] = self.ppo_minibatch_size
        out["violation_count"] = self.violation_count
        out["cooldown"] = self.cooldown
        if snap is not None:
            out.setdefault("cusum_phase", snap.get("cusum_phase"))
            out.setdefault("control_phase", snap.get("control_phase"))
            out.setdefault("phase3_start_step", snap.get("phase3_start_step"))
            out.setdefault("exceed_streak", snap.get("exceed_streak"))
            out.setdefault("phase3_exceed_streak", snap.get("phase3_exceed_streak"))
            out.setdefault("phase3_target_upper", snap.get("phase3_target_upper"))
            for key in (
                "phase3_mean_abs_delta",
                "phase3_rel_mean_abs_delta",
                "phase3_abs_slope",
                "phase3_rate_flat",
                "phase3_plateau_streak",
                "phase3_alarm_source",
            ):
                if key in snap:
                    out.setdefault(key, snap.get(key))
        return out

    def reset_stability_buffers(
        self,
        train_step: int,
        *,
        reason: str = "curriculum_switch",
        reset_reward_window: bool = True,
    ) -> None:
        """清空 S(t) 滑动窗；课程阶段切换时避免旧奖励口径污染新阶段。"""
        self._steps.clear()
        self._r.clear()
        self.two_phase_controller.reset_refinement_exceed_streak()
        if reset_reward_window:
            self.two_phase_controller.reset_reward_window()
        print(
            f"[GSC] S(t) 窗口已重置 step={train_step} ({reason})"
        )

    def _maybe_sync_refinement_for_curriculum_time_only(
        self,
        train_step: int,
        s_value: float,
        stats: Dict[str, Any],
    ) -> None:
        """课程 time_only 阶段：时间平台形成后提前进入精调期以启用 G 调控。"""
        if not self.cfg.g_ctrl_during_curriculum_time_only:
            return
        if not bool(stats.get("curriculum_enabled")):
            return
        if str(stats.get("curriculum_phase", "")) != "time_only":
            return
        if self.two_phase_controller.is_refinement():
            return
        stable_n = int(stats.get("curriculum_stable_counter", 0) or 0)
        if stable_n < 1:
            return
        sg = self.stability_goal(in_target_tracking=False)
        if not np.isfinite(sg):
            return
        self.two_phase_controller.force_enter_refinement(
            int(train_step),
            float(s_value),
            float(sg),
            reason="curriculum_time_only_plateau",
        )

    def _handle_curriculum_phase_switch(
        self,
        train_step: int,
        stats: Dict[str, Any],
    ) -> None:
        if not bool(stats.get("curriculum_phase_just_switched")):
            return
        new_phase = str(stats.get("curriculum_phase", ""))
        if new_phase != "full":
            return
        if self.cfg.curriculum_reset_s_on_switch:
            self.reset_stability_buffers(
                int(train_step),
                reason="curriculum_time_only→full",
            )
        sg = self.stability_goal(in_target_tracking=True)
        if np.isfinite(sg):
            self.two_phase_controller.force_enter_refinement(
                int(train_step),
                float("nan"),
                float(sg),
                reason="curriculum_enter_full",
            )

    def step(self, train_step: int, stats: Dict[str, Any]) -> Dict[str, Any]:
        """记录本步 R，计算 S(t)，并执行参数调控。"""
        if not self.cfg.enabled:
            return {"stability_ctrl_enabled": False}

        self._curriculum_phase = str(stats.get("curriculum_phase", "") or "")
        self._handle_curriculum_phase_switch(train_step, stats)

        r_val = float(stats.get("avg_reward", float("nan")))

        self._steps.append(float(train_step))
        self._r.append(float(r_val))

        if len(self._r) < 3:
            ctrl_out = {
                "stability_ctrl_enabled": True,
                "stability_ready": False,
                "stability_window_fill": len(self._r),
                "group_size": self.group_size,
                "ppo_epochs": self.ppo_epochs,
                "num_minibatches": self.num_minibatches,
                "ppo_minibatch_size": self.ppo_minibatch_size,
            }
            self._append_history(float(train_step), ctrl_out, stats, r_val)
            return ctrl_out

        w = int(max(3, self.cfg.window_size))
        steps_buf = np.array(self._steps, dtype=float)
        r_buf = np.array(self._r, dtype=float)
        r_knn_end = float("nan")
        if self.cfg.use_knn_detrend:
            s_val, r_knn_end = compute_s_knn_detrend_at_window_end(
                steps_buf,
                r_buf,
                window_size=self.cfg.window_size,
                k_bandwidth=self.cfg.knn_k_bandwidth,
                knn_log_y=not self.cfg.knn_linear_y,
                reward_is_neg_time=False,
                knn_phase_mode=self.cfg.knn_phase_mode,
                knn_phase_step=(
                    float(self.cfg.knn_phase_step)
                    if self.cfg.knn_phase_mode == "k"
                    else None
                ),
                knn_k_early=self.cfg.knn_k_early,
                knn_k_late=self.cfg.knn_k_late,
                knn_history_mode=self.cfg.knn_history_mode,
                alpha=self.cfg.stability_alpha,
                beta=self.cfg.stability_beta,
            )
        else:
            steps_w = steps_buf[-w:] if steps_buf.size > w else steps_buf
            r_w = r_buf[-w:] if r_buf.size > w else r_buf
            s_val = compute_s_at_window_end(
                steps_w,
                r_w,
                alpha=self.cfg.stability_alpha,
                beta=self.cfg.stability_beta,
            )

        self._maybe_sync_refinement_for_curriculum_time_only(
            train_step, float(s_val), stats
        )

        in_tt = self.two_phase_controller.is_refinement()
        s_goal = self.stability_goal(in_target_tracking=in_tt)

        ctrl_out = self.observe_stability(
            s_val,
            s_goal=s_goal,
            train_step=int(train_step),
            reward=r_val,
        )
        ctrl_out.update(
            {
                "stability_ctrl_enabled": True,
                "stability_ready": True,
                "R_knn_trend": r_knn_end,
                "control_phase": self.two_phase_controller.core.phase.value,
            }
        )
        self._update_early_stop(int(train_step), float(s_val), ctrl_out)
        self._append_history(float(train_step), ctrl_out, stats, r_val, r_knn_end)
        return ctrl_out

    def _append_history(
        self,
        train_step: float,
        ctrl_out: Dict[str, Any],
        stats: Dict[str, Any],
        r_val: float,
        r_knn_val: float = float("nan"),
    ) -> None:
        """每步追加 G/E/B 与奖励；S(t) 在 stability_ready 时写入，否则为 nan。"""
        self._hist_train_step.append(train_step)
        avg_r = float(stats.get("avg_reward", float("nan")))
        avg_t = float(stats.get("avg_time", float("nan")))
        r_time = (
            -float(avg_t)
            if np.isfinite(avg_t) and avg_t > 0
            else float("nan")
        )
        self._hist_avg_reward.append(avg_r)
        self._hist_r.append(float(r_val))
        self._hist_r_time.append(r_time)
        rk = ctrl_out.get("R_knn_trend", r_knn_val)
        self._hist_r_knn.append(float(rk) if rk is not None and rk == rk else float("nan"))
        self._hist_g.append(float(ctrl_out.get("group_size", self.group_size)))
        self._hist_e.append(float(ctrl_out.get("ppo_epochs", self.ppo_epochs)))
        self._hist_b.append(float(ctrl_out.get("num_minibatches", self.num_minibatches)))
        self._hist_mb.append(float(ctrl_out.get("ppo_minibatch_size", self.ppo_minibatch_size)))

        if ctrl_out.get("stability_ready"):
            self._hist_s.append(float(ctrl_out.get("S_t", float("nan"))))
            self._hist_s_goal.append(float(ctrl_out.get("S_goal", float("nan"))))
            self._hist_violation.append(float(ctrl_out.get("violation_count", 0)))
            self._hist_cooldown.append(float(ctrl_out.get("cooldown", 0)))
            self._hist_zone.append(str(ctrl_out.get("ctrl_zone", "")))
            self._hist_action.append(str(ctrl_out.get("ctrl_action", "")))
            self._hist_exceed_streak.append(
                float(ctrl_out.get("exceed_streak", float("nan")))
            )
            phase = str(
                ctrl_out.get("control_phase") or ctrl_out.get("cusum_phase") or ""
            )
            self._hist_cusum_phase.append(phase)
            self._hist_control_phase.append(phase)
            self._hist_phase3_start_step.append(
                _optional_float(ctrl_out.get("phase3_start_step"))
            )
            self._hist_phase3_mean_abs_delta.append(
                float(ctrl_out.get("phase3_mean_abs_delta", float("nan")))
            )
            self._hist_phase3_rel_mean_abs_delta.append(
                float(ctrl_out.get("phase3_rel_mean_abs_delta", float("nan")))
            )
            self._hist_phase3_abs_slope.append(
                float(ctrl_out.get("phase3_abs_slope", float("nan")))
            )
            flat = ctrl_out.get("phase3_rate_flat")
            self._hist_phase3_rate_flat.append(
                1.0 if flat is True else (0.0 if flat is False else float("nan"))
            )
            self._hist_phase3_plateau_streak.append(
                _optional_float(ctrl_out.get("phase3_plateau_streak"))
            )
        else:
            nan = float("nan")
            self._hist_s.append(nan)
            self._hist_s_goal.append(nan)
            self._hist_violation.append(0.0)
            self._hist_cooldown.append(0.0)
            self._hist_zone.append("")
            self._hist_action.append("")
            self._hist_exceed_streak.append(nan)
            self._hist_cusum_phase.append("")
            self._hist_control_phase.append("")
            self._hist_phase3_start_step.append(nan)
            self._hist_phase3_mean_abs_delta.append(nan)
            self._hist_phase3_rel_mean_abs_delta.append(nan)
            self._hist_phase3_abs_slope.append(nan)
            self._hist_phase3_rate_flat.append(nan)
            self._hist_phase3_plateau_streak.append(nan)

    def build_sim_dict(self) -> Dict[str, np.ndarray]:
        """与离线 simulate_gsc_param_control 返回结构一致，供绘图/CSV 使用。"""
        return {
            "steps": np.asarray(self._hist_train_step, dtype=float),
            "S": np.asarray(self._hist_s, dtype=float),
            "S_goal": np.asarray(self._hist_s_goal, dtype=float),
            "group_size": np.asarray(self._hist_g, dtype=float),
            "ppo_epochs": np.asarray(self._hist_e, dtype=float),
            "num_minibatches": np.asarray(self._hist_b, dtype=float),
            "ppo_minibatch_size": np.asarray(self._hist_mb, dtype=float),
            "violation_count": np.asarray(self._hist_violation, dtype=float),
            "cooldown": np.asarray(self._hist_cooldown, dtype=float),
            "zone": np.asarray(self._hist_zone, dtype=object),
            "action": np.asarray(self._hist_action, dtype=object),
            "R_total": np.asarray(self._hist_avg_reward, dtype=float),
            "R_time": np.asarray(self._hist_r_time, dtype=float),
            "R_knn_trend": np.asarray(self._hist_r_knn, dtype=float),
            "exceed_streak": np.asarray(self._hist_exceed_streak, dtype=float),
            "cusum_phase": np.asarray(self._hist_cusum_phase, dtype=object),
            "control_phase": np.asarray(self._hist_control_phase, dtype=object),
            "phase3_start_step": np.asarray(self._hist_phase3_start_step, dtype=float),
            "phase3_mean_abs_delta": np.asarray(
                self._hist_phase3_mean_abs_delta, dtype=float
            ),
            "phase3_rel_mean_abs_delta": np.asarray(
                self._hist_phase3_rel_mean_abs_delta, dtype=float
            ),
            "phase3_abs_slope": np.asarray(self._hist_phase3_abs_slope, dtype=float),
            "phase3_rate_flat": np.asarray(self._hist_phase3_rate_flat, dtype=float),
            "phase3_plateau_streak": np.asarray(
                self._hist_phase3_plateau_streak, dtype=float
            ),
        }

    def export_control_plot(
        self,
        log_dir: str,
        config: Any,
        *,
        tag: str = "GscControl_online",
        tag_suffix: str = "",
    ) -> Optional[Tuple[Path, Path]]:
        """导出与离线版相同格式的 PNG/CSV 到 log_dir 子目录。"""
        if not bool(getattr(config, "GSC_PLOT_ENABLED", True)):
            return None
        sim = self.build_sim_dict()
        if int(sim["steps"].size) < 1:
            return None
        from RL.gsc_control_plots import export_gsc_control_artifacts

        subdir = str(getattr(config, "GSC_PLOT_SUBDIR", "gsc_control"))
        outdir = Path(log_dir) / subdir
        name = tag if not tag_suffix else f"{tag}_{tag_suffix}"
        return export_gsc_control_artifacts(
            sim,
            outdir,
            name,
            self.cfg,
            control_mode="online",
        )

    def apply_to_trainer(self, trainer: Any) -> None:
        """将当前 G 写入 GSPOTrainer 与 GroupSequenceSampler，并同步 PPO ratio clip。"""
        trainer.group_size = int(self.group_size)
        if hasattr(trainer, "group_sampler"):
            trainer.group_sampler.group_size = int(self.group_size)
        self._sync_ratio_clip_to_trainer(trainer)

    def _sync_ratio_clip_to_trainer(self, trainer: Any) -> None:
        master = bool(getattr(trainer, "ratio_clip_master_enabled", True))
        if not master:
            prev = self._ratio_clip_active
            trainer.use_ratio_clip = False
            self._ratio_clip_active = False
            if prev:
                print("[GSC] ratio clip 总开关关闭，全程不裁剪")
            return
        if not self.ratio_clip_last_resort:
            trainer.use_ratio_clip = True
            self._ratio_clip_active = True
            return
        at_bound = is_at_tighten_bound(
            self.group_size, self.ppo_epochs, self.num_minibatches, self.cfg
        )
        want_clip = at_bound
        prev = self._ratio_clip_active
        trainer.use_ratio_clip = want_clip
        self._ratio_clip_active = want_clip
        if want_clip and not prev:
            eps = float(getattr(trainer, "ratio_clip_eps", 0.2))
            g = self.group_size
            print(
                "[GSC] G 已达收紧上界，启用 PPO ratio clip "
                f"(eps={eps}, G={g})"
            )
        elif prev and not want_clip:
            g = self.group_size
            print(
                "[GSC] G 下调后仍有收紧空间，关闭 PPO ratio clip "
                f"(G={g})"
            )


def simulate_gsc_param_control(
    steps_s: np.ndarray,
    s_values: np.ndarray,
    *,
    init_group_size: int = 8,
    init_ppo_epochs: int = 1,
    init_num_minibatches: int = 1,
    cfg: Optional[GscControlConfig] = None,
    avg_reward: Optional[np.ndarray] = None,
    r_values: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """离线批量回放：用已有 S(t) 序列驱动与训练相同的两阶段状态机。"""
    cfg = cfg or GscControlConfig(
        init_group_size=init_group_size,
        init_ppo_epochs=init_ppo_epochs,
        init_num_minibatches=init_num_minibatches,
    )
    ctrl = GscController.__new__(GscController)
    ctrl.cfg = cfg
    g0, e0, b0, sim_notes = normalize_ctrl_init_triplet(
        init_group_size, init_ppo_epochs, init_num_minibatches, cfg
    )
    for note in sim_notes:
        print(f"[GSC] 离线初值已对齐: {note}")
    ctrl.group_size = g0
    ctrl._fixed_ppo_epochs = int(e0)
    ctrl._fixed_ppo_minibatch_size = int(
        max(1, ppo_minibatch_size_from_num_batches(g0, b0, cfg.b_bounds))
    )
    ctrl.violation_count = 0
    ctrl.cooldown = int(max(0, cfg.n_cooldown))
    ctrl.two_phase_controller = GscTwoPhaseController(
        s_goal=cfg.s_goal,
        reward_window=cfg.two_phase_reward_window,
        max_reward_mean_abs_delta=cfg.two_phase_max_reward_mean_abs_delta,
        max_reward_abs_slope=cfg.two_phase_max_reward_abs_slope,
        max_reward_rel_range=cfg.two_phase_max_reward_rel_range,
        max_reward_rel_mean_abs_delta=cfg.two_phase_max_reward_rel_mean_abs_delta,
        reward_persistent_steps=cfg.two_phase_reward_persistent_steps,
        min_rising_steps=cfg.two_phase_min_rising_steps,
        tighten_consecutive=cfg.two_phase_tighten_consecutive,
        target_margin=cfg.two_phase_target_margin,
        target_upper_offset=cfg.two_phase_target_upper_offset,
        cooldown_steps=cfg.n_cooldown,
        enable_logging=cfg.two_phase_enable_logging,
    )
    ctrl._hist_exceed_streak = []
    ctrl._hist_cusum_phase = []

    n = int(steps_s.size)
    g_hist = np.full(n, ctrl.group_size, dtype=float)
    e_hist = np.full(n, ctrl.ppo_epochs, dtype=float)
    b_hist = np.full(n, ctrl.num_minibatches, dtype=float)
    mb_hist = np.full(n, ctrl.ppo_minibatch_size, dtype=float)
    violation_hist = np.zeros(n, dtype=int)
    cooldown_hist = np.zeros(n, dtype=int)
    zone = np.array(["hold"] * n, dtype=object)
    action = np.array([""] * n, dtype=object)
    exceed_streak_hist = np.full(n, float("nan"), dtype=float)
    cusum_phase_hist = np.array([""] * n, dtype=object)
    s_goal_hist = np.full(n, float("nan"), dtype=float)
    phase3_start_hist = np.full(n, float("nan"), dtype=float)
    control_phase_hist = np.array([""] * n, dtype=object)
    p3_mad_hist = np.full(n, float("nan"), dtype=float)
    p3_rel_mad_hist = np.full(n, float("nan"), dtype=float)
    p3_slope_hist = np.full(n, float("nan"), dtype=float)
    p3_flat_hist = np.full(n, float("nan"), dtype=float)
    p3_streak_hist = np.full(n, float("nan"), dtype=float)

    if avg_reward is not None and int(avg_reward.size) == n:
        reward_hist = np.asarray(avg_reward, dtype=float)
    else:
        reward_hist = np.full(n, float("nan"), dtype=float)
    if r_values is not None and int(r_values.size) == n:
        r_hist = np.asarray(r_values, dtype=float)
    else:
        r_hist = np.full(n, float("nan"), dtype=float)

    for i in range(n):
        r_i = float(r_hist[i]) if i < len(r_hist) else float("nan")
        in_tt = ctrl.two_phase_controller.is_refinement()
        sg = ctrl.stability_goal(in_target_tracking=in_tt)
        out = ctrl.observe_stability(
            float(s_values[i]),
            s_goal=sg,
            train_step=int(steps_s[i]) if steps_s.size else i,
            reward=r_i,
        )
        g_hist[i] = out["group_size"]
        e_hist[i] = out["ppo_epochs"]
        b_hist[i] = out["num_minibatches"]
        mb_hist[i] = out["ppo_minibatch_size"]
        violation_hist[i] = out["violation_count"]
        cooldown_hist[i] = out["cooldown"]
        zone[i] = out["ctrl_zone"]
        action[i] = out.get("ctrl_action", "")
        exceed_streak_hist[i] = float(out.get("exceed_streak", float("nan")))
        cusum_phase_hist[i] = str(out.get("cusum_phase", ""))
        control_phase_hist[i] = str(
            out.get("control_phase", out.get("cusum_phase", ""))
        )
        s_goal_hist[i] = float(out.get("S_goal", float("nan")))
        p3s = out.get("phase3_start_step")
        if p3s is not None:
            phase3_start_hist[i] = float(p3s)
        p3_mad_hist[i] = float(out.get("phase3_mean_abs_delta", float("nan")))
        p3_rel_mad_hist[i] = float(out.get("phase3_rel_mean_abs_delta", float("nan")))
        p3_slope_hist[i] = float(out.get("phase3_abs_slope", float("nan")))
        flat = out.get("phase3_rate_flat")
        p3_flat_hist[i] = (
            1.0 if flat is True else (0.0 if flat is False else float("nan"))
        )
        p3_streak_hist[i] = float(out.get("phase3_plateau_streak", float("nan")))

    return {
        "steps": steps_s,
        "S": s_values,
        "S_goal": s_goal_hist,
        "group_size": g_hist,
        "ppo_epochs": e_hist,
        "num_minibatches": b_hist,
        "ppo_minibatch_size": mb_hist,
        "violation_count": violation_hist,
        "cooldown": cooldown_hist,
        "zone": zone,
        "action": action,
        "R_total": reward_hist,
        "R_time": r_hist,
        "exceed_streak": exceed_streak_hist,
        "cusum_phase": cusum_phase_hist,
        "control_phase": control_phase_hist,
        "phase3_start_step": phase3_start_hist,
        "phase3_mean_abs_delta": p3_mad_hist,
        "phase3_rel_mean_abs_delta": p3_rel_mad_hist,
        "phase3_abs_slope": p3_slope_hist,
        "phase3_rate_flat": p3_flat_hist,
        "phase3_plateau_streak": p3_streak_hist,
    }
simulate_gspo_param_control = simulate_gsc_param_control  # 兼容旧名

