"""
Rollout 序列的综合时间奖励评估（GSPO / PPO 共用）。

与 GSPOTrainer._evaluate_sequences_for_rewards 中 composite 分支口径一致。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from RL.constraint_augmented_reward import (
    LagrangianMultiplierController,
    compute_rollout_reward_parts,
)
from RL.composite_time_reward import estimate_random_baseline_average_time
from utils.constraint_reward_mode import get_constraint_reward_mode
from models.policy_network import AutoregressivePolicyNetwork
from utils.transformer_fixed import (
    TRANSFORMER_GSPO_SIMPLE_NEGATIVE_TIME_REWARD,
    TRANSFORMER_REQUIRE_VALID_PERMUTATION_FOR_REWARD,
)


def composite_reward_from_sequence_eval(
    current_time: float,
    valid_seq: List[int],
    is_complete_permutation: bool,
    constraint_rules_total: int,
    invalid_time_fallback: float,
    average_time: float,
    penalty_info: Optional[Dict] = None,
    constraint_scale: float = 1.0,
    config: Any = None,
    lagrangian_lambda: Optional[float] = None,
) -> Tuple[float, Dict[str, Any]]:
    """按 CONSTRAINT_REWARD_MODE 计算增广奖励（composite / fixed_weight / lagrangian）。"""
    if penalty_info is None:
        penalty_info = {"violation_count": 0, "violation_score": 0.0}

    n_vio = int(penalty_info.get("violation_count", 0) or 0)
    time_ok = (
        isinstance(current_time, (int, float))
        and np.isfinite(current_time)
        and float(current_time) > 0
    )

    if is_complete_permutation and time_ok:
        task_time = float(current_time)
    else:
        task_time = float(invalid_time_fallback)
        if not is_complete_permutation and n_vio <= 0:
            n_vio = max(1, int(constraint_rules_total))

    if config is None:
        from config import Config

        config = Config()

    task_reward, constraint_reward, raw_reward, task_time, constraint_time, mode_meta = (
        compute_rollout_reward_parts(
            task_time,
            n_vio,
            average_time,
            constraint_rules_total,
            config,
            constraint_scale=constraint_scale,
            lagrangian_lambda=lagrangian_lambda,
        )
    )
    scale = float(constraint_scale)
    total_score = float(task_time) + float(constraint_time)
    info: Dict[str, Any] = {
        "reward": float(raw_reward),
        "task_reward": float(task_reward),
        "constraint_reward": float(constraint_reward),
        "curriculum_constraint_reward": float(
            mode_meta.get("curriculum_constraint_reward", constraint_reward)
        ),
        "constraint_scale": scale,
        "task_time": float(task_time),
        "constraint_time": float(constraint_time),
        "gspo_total_score": float(total_score),
        "average_time_baseline": float(
            mode_meta.get("average_time_baseline", average_time)
        ),
        "n_vio": int(n_vio),
        "total_constraints": int(constraint_rules_total),
        "raw_time": float(current_time) if time_ok else current_time,
        "constraint_penalty": penalty_info,
        "reward_from_composite_time": True,
        **mode_meta,
    }
    return float(raw_reward), info


def ensure_random_baseline_average_time(
    env: Any,
    sequence_evaluator: Any,
    config: Any,
    cache: Dict[str, float],
    test_config_path: Optional[str],
    *,
    log_prefix: str = "GSPO",
) -> float:
    """按数据源缓存随机可行基线 average_time（与 GSPOTrainer 一致）。"""
    source_key = str(test_config_path or getattr(config, "TEST_CONFIG_PATH", "") or "default")
    if source_key in cache:
        return float(cache[source_key])

    cfg_path = test_config_path or getattr(config, "TEST_CONFIG_PATH", "")
    n_samples = int(getattr(config, "GSPO_RANDOM_BASELINE_SAMPLES", 20))
    seed = int(getattr(config, "SEED", 42))

    avg_t = estimate_random_baseline_average_time(
        env,
        sequence_evaluator,
        str(cfg_path),
        num_samples=n_samples,
        seed=seed,
    )
    if avg_t is None or not np.isfinite(avg_t) or avg_t <= 0:
        avg_t = float(getattr(config, "GSPO_INVALID_TIME_FALLBACK", 120.0))
        print(
            f"⚠️ [{log_prefix}] 随机基线估计失败，回退 GSPO_INVALID_TIME_FALLBACK: "
            f"{avg_t:.4f}s (source={source_key})"
        )

    cache[source_key] = float(avg_t)
    print(
        f"📌 [{log_prefix}] 随机采样基线 average_time={avg_t:.4f}s "
        f"(source={source_key}, samples={n_samples})"
    )
    return float(avg_t)


def _strict_penalty_info(env: Any, valid_seq: List[int]) -> Dict[str, Any]:
    constraints_for_check = (
        getattr(env, "source_constraints", None)
        or getattr(env, "constraints", None)
        or {}
    )
    seq_ids_for_check: List[int] = []
    if isinstance(valid_seq, list) and getattr(env, "test_items", None):
        n_items = len(env.test_items)
        for idx in valid_seq:
            if isinstance(idx, int) and 0 <= idx < n_items:
                seq_ids_for_check.append(int(env.test_items[idx].get("id", idx)))
    strict_check = (
        AutoregressivePolicyNetwork.validate_constraints(
            seq_ids_for_check, constraints_for_check, verbose=False
        )
        if seq_ids_for_check
        else {"valid": False, "violations": []}
    )
    strict_violation_count = int(len(strict_check.get("violations", []) or []))
    strict_valid = bool(strict_check.get("valid", False))
    penalty_info = {
        "violation_count": int(strict_violation_count),
        "violation_score": float(strict_violation_count),
        "strict_violation_count": strict_violation_count,
        "strict_valid": strict_valid,
    }
    return penalty_info


def evaluate_rollout_composite_rewards(
    env: Any,
    sequence_evaluator: Any,
    sequences: List[List[int]],
    config: Any,
    test_config_path: Optional[str],
    baseline_cache: Dict[str, float],
    *,
    log_prefix: str = "GSPO",
    constraint_scale: float = 1.0,
    lagrangian_lambda: Optional[float] = None,
) -> Dict[str, Any]:
    """
    对 rollout 中每条序列计算 GSPO 复合奖励。
    返回 rewards, execution_times, reward_infos, constraint_rules_total。
    """
    constraint_rules_total = AutoregressivePolicyNetwork.count_constraint_rules(
        getattr(env, "source_constraints", None)
        or getattr(env, "constraints", None)
        or {}
    )
    average_time = ensure_random_baseline_average_time(
        env,
        sequence_evaluator,
        config,
        baseline_cache,
        test_config_path,
        log_prefix=log_prefix,
    )

    invalid_time_fallback = float(getattr(config, "GSPO_INVALID_TIME_FALLBACK", 120.0))
    reward_neg_time_only = bool(getattr(config, "GSPO_REWARD_USE_NEGATIVE_TIME_ONLY", True))
    simple_transformer_neg_t = (
        reward_neg_time_only
        and str(getattr(config, "DECODER_TYPE", "")).lower() == "transformer"
        and TRANSFORMER_GSPO_SIMPLE_NEGATIVE_TIME_REWARD
    )
    expected_len = len(env.test_items)
    transformer_strict_perm = (
        str(getattr(config, "DECODER_TYPE", "")).lower() == "transformer"
        and TRANSFORMER_REQUIRE_VALID_PERMUTATION_FOR_REWARD
        and not simple_transformer_neg_t
    )

    raw_rewards: List[float] = []
    execution_times: List[float] = []
    reward_infos: List[Dict[str, Any]] = []

    for seq in sequences:
        valid_seq = [a for a in seq if 0 <= a < len(env.test_items)]
        if len(valid_seq) == 0:
            reward_info: Dict[str, Any] = {
                "invalid_sequence": True,
                "original_sequence": seq,
                "valid_sequence": valid_seq,
            }
            reward, reward_info = composite_reward_from_sequence_eval(
                float("inf"),
                valid_seq,
                False,
                constraint_rules_total,
                invalid_time_fallback,
                average_time,
                penalty_info={
                    "violation_count": max(1, int(constraint_rules_total)),
                    "violation_score": float(max(1, int(constraint_rules_total))),
                },
                constraint_scale=constraint_scale,
                config=config,
                lagrangian_lambda=lagrangian_lambda,
            )
            reward_info["invalid_sequence"] = True
            reward_info["original_sequence"] = seq
            raw_rewards.append(reward)
            execution_times.append(float("inf"))
            reward_infos.append(reward_info)
            continue

        structural_permutation = (
            len(valid_seq) == expected_len and len(set(valid_seq)) == expected_len
        )
        if transformer_strict_perm and not structural_permutation:
            reward_info = {
                "transformer_rejected_non_permutation": True,
                "expected_len": int(expected_len),
                "actual_len": int(len(valid_seq)),
                "unique_len": int(len(set(valid_seq))),
                "sequence": valid_seq,
                "original_sequence": seq,
                "reward_from_negative_time_only": bool(reward_neg_time_only),
            }
            reward, comp_info = composite_reward_from_sequence_eval(
                float("inf"),
                valid_seq,
                False,
                constraint_rules_total,
                invalid_time_fallback,
                average_time,
                constraint_scale=constraint_scale,
                config=config,
                lagrangian_lambda=lagrangian_lambda,
            )
            reward_info.update(comp_info)
            raw_rewards.append(reward)
            execution_times.append(float("inf"))
            reward_infos.append(reward_info)
            continue

        env.reset(test_config_path=test_config_path, skip_shuffle_check=True)
        total_time, _, eval_info = sequence_evaluator.evaluate_sequence(valid_seq)
        execution_times.append(total_time)

        unique_len = len(set(valid_seq))
        all_completed = bool((eval_info or {}).get("all_completed", False))
        is_complete_permutation = (
            len(valid_seq) == expected_len
            and unique_len == expected_len
            and all_completed
        )

        penalty_for_reward = (
            _strict_penalty_info(env, valid_seq) if len(valid_seq) > 0 else {"violation_count": 0}
        )
        reward, reward_info = composite_reward_from_sequence_eval(
            total_time,
            valid_seq,
            is_complete_permutation,
            constraint_rules_total,
            invalid_time_fallback,
            average_time,
            penalty_info=penalty_for_reward,
            constraint_scale=constraint_scale,
            config=config,
            lagrangian_lambda=lagrangian_lambda,
        )
        reward_info.update(
            {
                "total_time": total_time,
                "eval_info": eval_info,
                "incomplete_or_duplicate_sequence": not is_complete_permutation,
                "expected_len": int(expected_len),
                "actual_len": int(len(valid_seq)),
                "unique_len": int(unique_len),
                "all_completed": bool(all_completed),
                "sequence": valid_seq,
            }
        )
        if not is_complete_permutation:
            execution_times[-1] = float("inf")
        raw_rewards.append(reward)
        reward_infos.append(reward_info)

    return {
        "rewards": raw_rewards,
        "execution_times": execution_times,
        "reward_infos": reward_infos,
        "constraint_rules_total": constraint_rules_total,
        "constraint_reward_mode": get_constraint_reward_mode(config),
    }


def update_lagrangian_after_rollout(
    controller: Optional[LagrangianMultiplierController],
    reward_infos: List[Dict],
    *,
    config: Any,
) -> Optional[float]:
    """batch 结束后更新 λ（仅 lagrangian 模式）。"""
    if controller is None:
        return None
    if get_constraint_reward_mode(config) != "lagrangian":
        return None
    return controller.update_from_reward_infos(reward_infos)


def composite_metrics_from_reward_infos(reward_infos: List[Dict]) -> Dict[str, float]:
    """从 reward_info 汇总复合总评分（日志 / TensorBoard）。"""
    total_scores: List[float] = []
    constraint_times: List[float] = []
    task_times: List[float] = []
    task_rewards: List[float] = []
    constraint_rewards: List[float] = []
    raw_rewards: List[float] = []
    for info in reward_infos or []:
        if not isinstance(info, dict) or not info.get("reward_from_composite_time"):
            continue
        ts = info.get("gspo_total_score")
        ct = info.get("constraint_time")
        tt = info.get("task_time")
        tr = info.get("task_reward")
        cr = info.get("constraint_reward")
        rw = info.get("reward")
        if ts is not None and np.isfinite(float(ts)):
            total_scores.append(float(ts))
        if ct is not None and np.isfinite(float(ct)):
            constraint_times.append(float(ct))
        if tt is not None and np.isfinite(float(tt)):
            task_times.append(float(tt))
        if tr is not None and np.isfinite(float(tr)):
            task_rewards.append(float(tr))
        if cr is not None and np.isfinite(float(cr)):
            constraint_rewards.append(float(cr))
        if rw is not None and np.isfinite(float(rw)):
            raw_rewards.append(float(rw))
    return {
        "gspo_total_score_mean": float(np.mean(total_scores)) if total_scores else 0.0,
        "gspo_constraint_time_mean": float(np.mean(constraint_times)) if constraint_times else 0.0,
        "gspo_task_time_mean": float(np.mean(task_times)) if task_times else 0.0,
        "gspo_task_reward_mean": float(np.mean(task_rewards)) if task_rewards else 0.0,
        "gspo_constraint_reward_mean": float(np.mean(constraint_rewards)) if constraint_rewards else 0.0,
        "gspo_raw_reward_mean": float(np.mean(raw_rewards)) if raw_rewards else 0.0,
    }


def constraint_infos_from_sequences(
    env: Any,
    sequences: List[List[int]],
    execution_times: List[float],
) -> List[Dict[str, Any]]:
    """为 rollout 序列生成约束违规统计（供日志/曲线，非复合奖励路径也可用）。"""
    constraints = (
        getattr(env, "source_constraints", None)
        or getattr(env, "constraints", None)
        or {}
    )
    test_items = getattr(env, "test_items", None) or []
    infos: List[Dict[str, Any]] = []
    for seq, total_time in zip(sequences, execution_times):
        if not isinstance(seq, list) or len(seq) == 0:
            infos.append({"invalid_sequence": True})
            continue
        if not (np.isfinite(float(total_time)) and float(total_time) > 0):
            infos.append({"invalid_time": True})
            continue
        seq_ids: List[int] = []
        n_items = len(test_items)
        for idx in seq:
            if isinstance(idx, int) and 0 <= idx < n_items:
                seq_ids.append(int(test_items[idx].get("id", idx)))
        vr = AutoregressivePolicyNetwork.validate_constraints(
            seq_ids, constraints, verbose=False
        )
        infos.append(
            {
                "constraint_penalty": {
                    "violation_count": int(len(vr.get("violations", []) or [])),
                    "strict_violation_count": int(len(vr.get("violations", []) or [])),
                    "strict_valid": bool(vr.get("valid", False)),
                }
            }
        )
    return infos


def rollout_time_reward_metrics(
    avg_time: float,
    avg_reward: float,
    *,
    use_composite: bool,
    composite_metrics: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """统一 rollout 级时间/奖励分解字段，供训练曲线与 TensorBoard 使用。"""
    comp = composite_metrics or {}
    if use_composite and comp:
        return {
            "gspo_task_time_mean": float(comp.get("gspo_task_time_mean", 0.0)),
            "gspo_constraint_time_mean": float(comp.get("gspo_constraint_time_mean", 0.0)),
            "gspo_total_score_mean": float(comp.get("gspo_total_score_mean", 0.0)),
            "gspo_task_reward_mean": float(comp.get("gspo_task_reward_mean", 0.0)),
            "gspo_constraint_reward_mean": float(
                comp.get("gspo_constraint_reward_mean", 0.0)
            ),
            "gspo_raw_reward_mean": float(
                comp.get("gspo_raw_reward_mean", avg_reward)
            ),
        }
    task_t = float(avg_time) if np.isfinite(float(avg_time)) else float("nan")
    task_r = -task_t if np.isfinite(task_t) else float("nan")
    return {
        "gspo_task_time_mean": task_t,
        "gspo_constraint_time_mean": 0.0,
        "gspo_total_score_mean": task_t if np.isfinite(task_t) else float("nan"),
        "gspo_task_reward_mean": task_r,
        "gspo_constraint_reward_mean": 0.0,
        "gspo_raw_reward_mean": float(avg_reward),
    }


def resolve_rollout_violation_count(info: Dict[str, Any]) -> Optional[int]:
    """
    从单条 rollout reward_info 解析违规条数。
    返回 None 表示未做约束统计（不得默认为 0，否则会虚高满足率）。
    """
    if not isinstance(info, dict):
        return None
    penalty = info.get("constraint_penalty")
    if isinstance(penalty, dict) and penalty:
        if "violation_count" in penalty:
            return int(penalty.get("violation_count", 0) or 0)
        if "strict_violation_count" in penalty:
            return int(penalty.get("strict_violation_count", 0) or 0)
    if "n_vio" in info:
        return int(info.get("n_vio", 0) or 0)
    return None


def _rollout_info_is_invalid(info: Dict[str, Any], execution_time: float) -> bool:
    if not isinstance(info, dict):
        return True
    if (
        info.get("invalid_sequence", False)
        or info.get("invalid_time", False)
        or info.get("incomplete_or_duplicate_sequence", False)
    ):
        return True
    t = execution_time
    return (not np.isfinite(t)) or float(t) <= 0


def summarize_constraint_rollout_from_infos(
    reward_infos: List[Dict],
    execution_times: List[float],
    *,
    total_steps: int = 0,
    verbose: bool = False,
    log_prefix: str = "GSPO",
) -> Dict[str, Any]:
    """统计零违规比例等（仅日志，不参与优势）。"""
    n = len(reward_infos)
    tol = 0
    if n == 0:
        return {
            "feasible_count": 0,
            "feasible_ratio": 0.0,
            "score_mean": 0.0,
            "strict_feasible_count": 0,
            "strict_feasible_ratio": 0.0,
            "avg_violation_count": 0.0,
            "violation_tolerance": tol,
            "rollout_size": 0,
            "constraint_evaluated_count": 0,
            "constraint_unknown_count": 0,
        }

    violation_total = 0.0
    strict_feasible_count = 0
    evaluated_count = 0
    unknown_count = 0

    for idx in range(n):
        info = (
            reward_infos[idx]
            if idx < len(reward_infos) and isinstance(reward_infos[idx], dict)
            else {}
        )
        t = execution_times[idx] if idx < len(execution_times) else float("inf")
        evaluated_count += 1
        if _rollout_info_is_invalid(info, t):
            continue

        violation_count = resolve_rollout_violation_count(info)
        if violation_count is None:
            unknown_count += 1
            continue

        violation_total += float(violation_count)
        if violation_count == 0:
            strict_feasible_count += 1

    feasible_count = int(strict_feasible_count)
    denom = float(max(1, evaluated_count))
    feasible_ratio = float(feasible_count) / denom
    strict_ratio = float(strict_feasible_count) / denom
    known_eval = max(1, evaluated_count - unknown_count)
    avg_violation = float(violation_total) / float(known_eval)

    if verbose and total_steps % 10 == 0:
        print(
            f"[{log_prefix}][RolloutConstraints] "
            f"zero_violation={strict_feasible_count}/{evaluated_count} ({strict_ratio:.2%}) "
            f"avg_viol={avg_violation:.3f} unknown={unknown_count}"
        )

    return {
        "feasible_count": feasible_count,
        "feasible_ratio": feasible_ratio,
        "score_mean": 0.0,
        "strict_feasible_count": int(strict_feasible_count),
        "strict_feasible_ratio": strict_ratio,
        "avg_violation_count": avg_violation,
        "violation_tolerance": tol,
        "rollout_size": int(n),
        "constraint_evaluated_count": int(evaluated_count),
        "constraint_unknown_count": int(unknown_count),
    }


def constraint_rollout_metrics_dict(
    group_scoring_info: Optional[Dict], constraint_rules_total: int = 0
) -> Dict[str, float]:
    g = group_scoring_info or {}
    return {
        "constraint_feasible_ratio": float(g.get("feasible_ratio", 0.0)),
        "constraint_feasible_count": float(g.get("feasible_count", 0)),
        "constraint_strict_feasible_ratio": float(g.get("strict_feasible_ratio", 0.0)),
        "constraint_strict_feasible_count": float(g.get("strict_feasible_count", 0)),
        "constraint_avg_violation_count": float(g.get("avg_violation_count", 0.0)),
        "constraint_violation_tolerance": float(g.get("violation_tolerance", 0.0)),
        "constraint_rollout_size": float(g.get("rollout_size", 0.0)),
        "constraint_rules_total": float(int(constraint_rules_total)),
    }
