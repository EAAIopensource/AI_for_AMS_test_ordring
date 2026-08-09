"""
固定权重与拉格朗日约束增广奖励（软约束对照组）。

与 RL.composite_time_reward.compute_composite_reward_parts 接口对齐：
返回 (task_reward, constraint_reward, raw_reward, task_time, constraint_time)。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from RL.composite_time_reward import compute_composite_reward_parts
from utils.constraint_reward_mode import get_constraint_reward_mode


def _penalty_coeff(config: Any, lagrangian_lambda: Optional[float]) -> Tuple[float, str]:
    mode = get_constraint_reward_mode(config)
    if mode == "fixed_weight":
        return float(getattr(config, "CONSTRAINT_FIXED_WEIGHT", 10.0)), "fixed_weight"
    if mode == "lagrangian":
        lam = float(lagrangian_lambda if lagrangian_lambda is not None else getattr(
            config, "CONSTRAINT_LAGRANGIAN_INITIAL_LAMBDA", 1.0
        ))
        return lam, "lagrangian"
    return 0.0, mode


def compute_fixed_weight_reward_parts(
    task_time: float,
    n_vio: int,
    *,
    weight: float,
    constraint_scale: float = 1.0,
) -> Tuple[float, float, float, float, float]:
    """
    R_task = -T；C_penalty = w×n_vio；raw = R_task - scale×C_penalty。
    constraint_time 字段存 C_penalty（非物理时间，便于日志对齐）。
    """
    tt = float(task_time)
    nv = max(0, int(n_vio))
    task_reward = -tt
    penalty = float(weight) * float(nv)
    scale = float(constraint_scale)
    scaled_penalty = scale * penalty
    constraint_reward = -scaled_penalty
    raw_reward = task_reward + constraint_reward
    constraint_time = penalty
    total_score = tt + constraint_time
    return task_reward, constraint_reward, raw_reward, tt, constraint_time


def compute_lagrangian_reward_parts(
    task_time: float,
    n_vio: int,
    *,
    lagrangian_lambda: float,
    constraint_scale: float = 1.0,
) -> Tuple[float, float, float, float, float]:
    """与固定权重相同形式，系数换为当前 λ。"""
    return compute_fixed_weight_reward_parts(
        task_time,
        n_vio,
        weight=float(lagrangian_lambda),
        constraint_scale=constraint_scale,
    )


def compute_rollout_reward_parts(
    task_time: float,
    n_vio: int,
    average_time: float,
    total_constraints: int,
    config: Any,
    *,
    constraint_scale: float = 1.0,
    lagrangian_lambda: Optional[float] = None,
) -> Tuple[float, float, float, float, float, Dict[str, Any]]:
    """
    按 CONSTRAINT_REWARD_MODE 计算 rollout 奖励分量。
    返回 (...parts, meta)。
    """
    mode = get_constraint_reward_mode(config)
    meta: Dict[str, Any] = {"constraint_reward_mode": mode}

    if mode == "composite_time":
        task_reward, constraint_reward, raw_reward, tt, ct = compute_composite_reward_parts(
            task_time,
            n_vio,
            average_time,
            total_constraints,
        )
        scale = float(constraint_scale)
        scaled_cr = scale * float(constraint_reward)
        raw_reward = float(task_reward) + scaled_cr
        meta.update(
            {
                "average_time_baseline": float(average_time),
                "curriculum_constraint_reward": float(scaled_cr),
            }
        )
        return task_reward, constraint_reward, raw_reward, tt, ct, meta

    coeff, _ = _penalty_coeff(config, lagrangian_lambda)
    if mode == "lagrangian":
        meta["lagrangian_lambda"] = float(coeff)
        parts = compute_lagrangian_reward_parts(
            task_time,
            n_vio,
            lagrangian_lambda=coeff,
            constraint_scale=constraint_scale,
        )
    else:
        meta["fixed_weight_w"] = float(coeff)
        parts = compute_fixed_weight_reward_parts(
            task_time,
            n_vio,
            weight=coeff,
            constraint_scale=constraint_scale,
        )

    task_reward, constraint_reward, raw_reward, tt, ct = parts
    meta["curriculum_constraint_reward"] = float(constraint_reward)
    return task_reward, constraint_reward, raw_reward, tt, ct, meta


class LagrangianMultiplierController:
    """训练步间维护拉格朗日乘子 λ。"""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.lambda_ = float(getattr(config, "CONSTRAINT_LAGRANGIAN_INITIAL_LAMBDA", 1.0))
        self.lambda_lr = float(getattr(config, "CONSTRAINT_LAGRANGIAN_LR", 0.01))
        self.tolerance = float(getattr(config, "CONSTRAINT_LAGRANGIAN_TOLERANCE", 0.0))
        self.max_lambda = float(getattr(config, "CONSTRAINT_LAGRANGIAN_MAX", 1000.0))
        self.min_lambda = float(getattr(config, "CONSTRAINT_LAGRANGIAN_MIN", 0.0))
        self.last_mean_violations = float("nan")
        self.violation_history: List[float] = []
        self.lambda_history: List[float] = []

    @property
    def current_lambda(self) -> float:
        return float(self.lambda_)

    def update_lambda(self, mean_violations: float) -> float:
        mv = float(mean_violations)
        self.last_mean_violations = mv
        delta = self.lambda_lr * (mv - self.tolerance)
        self.lambda_ = max(self.min_lambda, min(self.max_lambda, self.lambda_ + delta))
        self.violation_history.append(mv)
        self.lambda_history.append(self.lambda_)
        return self.lambda_

    def update_from_reward_infos(self, reward_infos: List[Dict]) -> float:
        counts: List[float] = []
        for info in reward_infos or []:
            if not isinstance(info, dict):
                continue
            if info.get("invalid_sequence") or info.get("invalid_time"):
                continue
            penalty = info.get("constraint_penalty", {}) or {}
            counts.append(float(penalty.get("violation_count", info.get("n_vio", 0)) or 0))
        mean_v = float(np.mean(counts)) if counts else 0.0
        return self.update_lambda(mean_v)

    def status_dict(self) -> Dict[str, Any]:
        return {
            "lagrangian_lambda": float(self.lambda_),
            "lagrangian_mean_violations": float(self.last_mean_violations)
            if self.last_mean_violations == self.last_mean_violations
            else float("nan"),
        }
