"""
训练阶段「平台期」检测的共享配置（课程学习 + CUSUM 两阶段共用）。

课程 time_only→full 与 CUSUM rising→refinement 使用同一套窗口/阈值/确认步数，
仅各自保留专用门控（如课程基线差距、CUSUM S_goal）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from RL.gsc_core import (
    compute_s_rate_plateau_metrics,
    is_s_rate_plateau,
)


@dataclass(frozen=True)
class TrainingPlateauConfig:
    window: int = 20
    min_steps: int = 20
    persist_steps: int = 5
    max_mean_abs_delta: float = 0.35
    max_abs_slope: float = 0.05
    max_rel_range: float | None = None
    max_rel_mean_abs_delta: float | None = 0.008


def _optional_float_attr(config: Any, name: str) -> float | None:
    raw = getattr(config, name, None)
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not (val == val):  # nan
        return None
    return val


def _first_int(config: Any, names: Sequence[str], default: int) -> int:
    for name in names:
        raw = getattr(config, name, None)
        if raw is None:
            continue
        try:
            return int(raw)
        except (TypeError, ValueError):
            continue
    return int(default)


def _first_float(config: Any, names: Sequence[str], default: float) -> float:
    for name in names:
        raw = getattr(config, name, None)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return float(default)


def _first_optional_float(
    config: Any, names: Sequence[str]
) -> float | None:
    for name in names:
        val = _optional_float_attr(config, name)
        if val is not None:
            return val
    return None


def training_plateau_from_config(config: Any) -> TrainingPlateauConfig:
    """读取 TRAINING_PLATEAU_*；兼容已删除的旧 config 名。"""
    window = _first_int(
        config,
        (
            "TRAINING_PLATEAU_WINDOW",
            "GSC_WINDOW",
            "GSC_TWO_PHASE_REWARD_WINDOW",
            "RL_CURRICULUM_WINDOW",
        ),
        20,
    )
    min_steps = _first_int(
        config,
        (
            "TRAINING_PLATEAU_MIN_STEPS",
            "GSC_TWO_PHASE_MIN_RISING_STEPS",
            "RL_CURRICULUM_MIN_STEPS",
        ),
        20,
    )
    persist = _first_int(
        config,
        (
            "TRAINING_PLATEAU_PERSIST_STEPS",
            "GSC_TWO_PHASE_REWARD_PERSISTENT_STEPS",
            "RL_CURRICULUM_STABLE_STEPS",
        ),
        5,
    )
    max_mad = _first_float(
        config,
        (
            "TRAINING_PLATEAU_MAX_MEAN_ABS_DELTA",
            "GSC_TWO_PHASE_MAX_REWARD_MEAN_ABS_DELTA",
        ),
        0.35,
    )
    max_slope = _first_float(
        config,
        (
            "TRAINING_PLATEAU_MAX_ABS_SLOPE",
            "GSC_TWO_PHASE_MAX_REWARD_ABS_SLOPE",
        ),
        0.05,
    )
    rel_range = _first_optional_float(
        config,
        (
            "TRAINING_PLATEAU_MAX_REL_RANGE",
            "GSC_TWO_PHASE_MAX_REWARD_REL_RANGE",
        ),
    )
    rel_mad = _first_optional_float(
        config,
        (
            "TRAINING_PLATEAU_MAX_REL_MEAN_ABS_DELTA",
            "GSC_TWO_PHASE_MAX_REWARD_REL_MEAN_ABS_DELTA",
        ),
    )
    if rel_mad is None:
        rel_mad = 0.008

    return TrainingPlateauConfig(
        window=int(max(3, window)),
        min_steps=int(max(1, min_steps)),
        persist_steps=int(max(1, persist)),
        max_mean_abs_delta=float(max_mad),
        max_abs_slope=float(max_slope),
        max_rel_range=rel_range,
        max_rel_mean_abs_delta=rel_mad,
    )


def is_training_plateau(
    values: Sequence[float],
    cfg: TrainingPlateauConfig,
) -> bool:
    return is_s_rate_plateau(
        values,
        max_mean_abs_delta=cfg.max_mean_abs_delta,
        max_abs_slope=cfg.max_abs_slope,
        max_rel_range=cfg.max_rel_range,
        max_rel_mean_abs_delta=cfg.max_rel_mean_abs_delta,
    )


def plateau_metrics(values: Sequence[float]) -> tuple[float, float, float, float]:
    return compute_s_rate_plateau_metrics(values)
