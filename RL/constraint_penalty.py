"""
约束惩罚工具：软约束惩罚方案已弃用（仅保留兼容空实现）。
"""

from typing import Any, Dict, List, Tuple

from utils.train_constraint_mode import train_env_constraints_enabled


def compute_training_progress(step: int, total_steps: int) -> float:
    """将训练步数映射到 [0, 1]。"""
    if total_steps <= 0:
        return 0.0
    return max(0.0, min(1.0, float(step) / float(total_steps)))


def apply_constraint_penalty_to_time(
    total_time: float,
    sequence_indices: List[int],
    env: Any,
    config: Any,
    progress: float,
) -> Tuple[float, Dict[str, Any]]:
    """
    软约束惩罚方案已弃用：
    不再对 total_time 施加任何惩罚，直接透传。
    """
    info: Dict[str, Any] = {
        "raw_time": float(total_time),
        "penalized_time": float(total_time),
        "violation_count": 0,
        "violation_score": 0.0,
        "violations_by_type": {},
        "penalty_applied": False,
        "hard_constraints_enabled": train_env_constraints_enabled(config),
        "penalty_status": "deprecated_soft_penalty_removed",
    }
    return float(total_time), info


def compute_constraint_reward(
    total_time: float,
    sequence_indices: List[int],
    env: Any,
    config: Any,
    progress: float,
) -> Tuple[float, Dict[str, Any]]:
    """
    计算独立的约束奖励增量（<=0），不修改任务时间/任务奖励输入。

    语义：
    - task_reward 仍基于 raw_time 计算
    - constraint_reward 独立计算并叠加
    - total_reward = task_reward + constraint_reward
    """
    _, info = apply_constraint_penalty_to_time(
        total_time=total_time,
        sequence_indices=sequence_indices,
        env=env,
        config=config,
        progress=progress,
    )
    info["constraint_reward"] = 0.0
    info["delta_time"] = 0.0
    return 0.0, info
