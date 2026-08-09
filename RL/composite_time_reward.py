"""
Composite time reward（两项各自带负号，再相加）：

  task_reward       = -current_time
  constraint_time   = softplus(T_rand - T_cur) / N_c * n_vio
                    # softplus(x)=log(1+e^x)，x=T_rand-T_cur；T_cur>T_rand 时≈0 且处处可导
  constraint_reward = -constraint_time                                          # n_vio>0 时恒 <= 0
  raw_reward        = task_reward + constraint_reward
                    = -(current_time + constraint_time)   # within-group relative advantage uses this scalar

优化目标：minimize total_score = current_time + constraint_time。
无违反 (n_vio=0) 时 constraint_time=0，为最优约束情形。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def sample_random_feasible_sequence(env: Any, rng: np.random.Generator) -> List[int]:
    """随机逐步在满足序约束下选测试项（与 infer.random_baseline 一致）。"""
    test_items = getattr(env, 'test_items', None) or []
    n = len(test_items)
    if n == 0:
        return []

    constraints = getattr(env, 'constraints', None) or {}
    if isinstance(constraints, dict):
        constraint_list = constraints.get('sequential', []) or []
    else:
        constraint_list = list(constraints) if constraints else []

    available = list(range(n))
    schedule: List[int] = []
    completed = set()

    while len(schedule) < n:
        valid: List[int] = []
        for test_id in available:
            if test_id in completed:
                continue
            constraints_satisfied = True
            for constraint in constraint_list:
                if isinstance(constraint, (list, tuple)) and len(constraint) == 2:
                    i, j = int(constraint[0]), int(constraint[1])
                    if j == test_id and i not in completed:
                        constraints_satisfied = False
                        break
            if constraints_satisfied:
                valid.append(test_id)

        if not valid:
            break
        chosen = int(rng.choice(valid))
        schedule.append(chosen)
        completed.add(chosen)

    return schedule


def estimate_random_baseline_average_time(
    env: Any,
    sequence_evaluator: Any,
    test_config_path: str,
    num_samples: int = 20,
    seed: int = 42,
) -> Optional[float]:
    """随机可行序列评估耗时的均值，作为 average_time 基线。"""
    rng = np.random.default_rng(int(seed))
    times: List[float] = []
    old_exec = bool(getattr(env.config, 'EXECUTION_TIME_NOISE_ENABLED', False))
    old_param = bool(getattr(env.config, 'PARAM_CHANGE_TIME_NOISE_ENABLED', False))
    env.config.EXECUTION_TIME_NOISE_ENABLED = False
    env.config.PARAM_CHANGE_TIME_NOISE_ENABLED = False
    try:
        for _ in range(max(1, int(num_samples))):
            try:
                state = env.reset(test_config_path=test_config_path, skip_shuffle_check=True)
                seq = sample_random_feasible_sequence(env, rng)
                if len(seq) == 0:
                    continue
                total_time, _, _ = sequence_evaluator.evaluate_sequence(seq, initial_state=state)
                if isinstance(total_time, (int, float)) and np.isfinite(total_time) and total_time > 0:
                    times.append(float(total_time))
            except Exception:
                continue
    finally:
        env.config.EXECUTION_TIME_NOISE_ENABLED = old_exec
        env.config.PARAM_CHANGE_TIME_NOISE_ENABLED = old_param

    if not times:
        return None
    return float(np.mean(times))


def softplus(x: float) -> float:
    """
    softplus(x) = log(1 + exp(x))，全实数 C∞ 光滑。
    在 x=0 处可导（导数 0.5），用于替代 max(0, x) 的硬折点。
    """
    x = float(x)
    if not np.isfinite(x):
        return 0.0
    # logaddexp(0, x) = log(e^0 + e^x) = log(1 + e^x)
    return float(np.logaddexp(0.0, x))


def compute_constraint_time_component(
    current_time: float,
    n_vio: int,
    average_time: float,
    total_constraints: int,
) -> float:
    """
    非负约束惩罚项（计入 total_score）：
    constraint_time = softplus(T_rand - T_cur) / N_c * n_vio

    T_rand 即随机可行基线 average_time。softplus 在 T_cur=T_rand 处光滑可导；
    T_cur >> T_rand 时 softplus→0（变慢主要由 task_time 体现），T_cur << T_rand 时≈T_rand-T_cur。
    n_vio=0 时为 0；n_vio>0 时恒 > 0（含 T_cur=T_rand 时 softplus(0)=log2），constraint_reward≤0。
    """
    n_vio = max(0, int(n_vio))
    if n_vio <= 0:
        return 0.0
    denom = max(1, int(total_constraints))
    gap = softplus(float(average_time) - float(current_time))
    return gap / float(denom) * float(n_vio)


def compute_composite_time_score(
    current_time: float,
    n_vio: int,
    average_time: float,
    total_constraints: int,
) -> Tuple[float, float, float]:
    """
    返回 (task_time, constraint_time, total_score)。
    task_time = current_time；total_score = task_time + constraint_time（越小越好）。
    """
    task_time = float(current_time)
    constraint_time = compute_constraint_time_component(
        task_time, n_vio, average_time, total_constraints
    )
    total_score = task_time + constraint_time
    return task_time, constraint_time, total_score


def compute_composite_reward_parts(
    current_time: float,
    n_vio: int,
    average_time: float,
    total_constraints: int,
) -> Tuple[float, float, float, float, float]:
    """
    返回 (task_reward, constraint_reward, raw_reward, task_time, constraint_time)。

    task_reward = -task_time
    constraint_reward = -constraint_time
    raw_reward = task_reward + constraint_reward
    """
    task_time, constraint_time, total_score = compute_composite_time_score(
        current_time, n_vio, average_time, total_constraints
    )
    task_reward = -float(task_time)
    constraint_reward = -float(constraint_time)
    raw_reward = task_reward + constraint_reward
    # 数值上应满足 raw_reward == -total_score
    return task_reward, constraint_reward, raw_reward, task_time, constraint_time


def composite_gspo_raw_reward(
    total_score: float,
) -> float:
    """GSPO 组内打分：最小化 total_score <=> 最大化 -total_score。"""
    return -float(total_score)
