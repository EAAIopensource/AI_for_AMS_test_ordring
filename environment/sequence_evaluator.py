"""
序列评估器 - 用于评估完整测试序列

评估时从冷启动仪器状态执行，并在结束后完整恢复调用方环境，
避免元启发式连续评估时因仪器参数泄漏导致 makespan 系统性偏低。
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple


def _snapshot_execution_state(env: Any) -> Dict[str, Any]:
    """快照影响调度耗时的可变执行状态。"""
    inst_params: Dict[Any, Any] = {}
    for inst in getattr(env, "instrument_instances", None) or []:
        if not isinstance(inst, dict):
            continue
        iid = inst.get("id")
        inst_params[iid] = copy.deepcopy(inst.get("current_parameters", {}))
    return {
        "completed_tests": list(getattr(env, "completed_tests", []) or []),
        "current_time": float(getattr(env, "current_time", 0.0) or 0.0),
        "total_test_time": float(getattr(env, "total_test_time", 0.0) or 0.0),
        "episode_total_operation_count": int(
            getattr(env, "episode_total_operation_count", 0) or 0
        ),
        "non_blocking_time_offset": float(
            getattr(env, "non_blocking_time_offset", 0.0) or 0.0
        ),
        "instrument_params": inst_params,
        "parameter_history": copy.deepcopy(
            getattr(env, "parameter_history", {}) or {}
        ),
        "instrument_param_history": copy.deepcopy(
            getattr(env, "instrument_param_history", {}) or {}
        ),
        "test_completion_history": copy.deepcopy(
            getattr(env, "test_completion_history", {}) or {}
        ),
        "test_order": copy.deepcopy(getattr(env, "test_order", None)),
        "xml_generated_count": getattr(env, "xml_generated_count", None),
    }


def _restore_execution_state(env: Any, snap: Dict[str, Any]) -> None:
    """恢复 `_snapshot_execution_state` 保存的状态。"""
    env.completed_tests = list(snap.get("completed_tests") or [])
    env.current_time = float(snap.get("current_time", 0.0))
    env.total_test_time = float(snap.get("total_test_time", 0.0))
    env.episode_total_operation_count = int(
        snap.get("episode_total_operation_count", 0)
    )
    if hasattr(env, "non_blocking_time_offset"):
        env.non_blocking_time_offset = float(
            snap.get("non_blocking_time_offset", 0.0)
        )

    inst_params = snap.get("instrument_params") or {}
    for inst in getattr(env, "instrument_instances", None) or []:
        if not isinstance(inst, dict):
            continue
        iid = inst.get("id")
        if iid in inst_params:
            inst["current_parameters"] = copy.deepcopy(inst_params[iid])

    if hasattr(env, "parameter_history"):
        env.parameter_history = copy.deepcopy(snap.get("parameter_history") or {})
    if hasattr(env, "instrument_param_history"):
        env.instrument_param_history = copy.deepcopy(
            snap.get("instrument_param_history") or {}
        )
    if hasattr(env, "test_completion_history"):
        env.test_completion_history = copy.deepcopy(
            snap.get("test_completion_history") or {}
        )
    if "test_order" in snap and hasattr(env, "test_order"):
        env.test_order = copy.deepcopy(snap.get("test_order"))
    if "xml_generated_count" in snap and hasattr(env, "xml_generated_count"):
        env.xml_generated_count = snap.get("xml_generated_count")


def _cold_start_execution_state(env: Any) -> None:
    """
    将环境置于冷启动执行态（不清空 test_items / 不触发 shuffle）。

    必须重置仪器 current_parameters，否则 setup 精简会继承上一条序列的热机状态，
    使后续评估 makespan 系统性偏低。
    """
    env.completed_tests = []
    env.current_time = 0.0
    env.total_test_time = 0.0
    env.episode_total_operation_count = 0
    if hasattr(env, "non_blocking_time_offset"):
        env.non_blocking_time_offset = 0.0
    if hasattr(env, "instrument_param_history"):
        env.instrument_param_history = {}
    if hasattr(env, "test_completion_history"):
        env.test_completion_history = {}
    if getattr(env, "mode", None) == "inference":
        if hasattr(env, "test_order"):
            env.test_order = []
        if hasattr(env, "xml_generated_count"):
            env.xml_generated_count = 0

    parameter_history: Dict[Any, List[Dict]] = {}
    for inst in getattr(env, "instrument_instances", None) or []:
        if not isinstance(inst, dict):
            continue
        inst_type = inst.get("type", "")
        if hasattr(env, "_get_default_parameters"):
            inst["current_parameters"] = env._get_default_parameters(inst_type)
        else:
            inst["current_parameters"] = {}
        iid = inst.get("id")
        parameter_history[iid] = [copy.deepcopy(inst.get("current_parameters", {}))]
    if hasattr(env, "parameter_history"):
        env.parameter_history = parameter_history


class SequenceEvaluator:
    """序列评估器 - 用于评估完整测试序列"""

    def __init__(self, env, test_config=None):
        """
        初始化序列评估器

        Args:
            env: 测试环境实例
            test_config: 测试配置字典（若提供则评估前 env.reset(test_config=...)）
        """
        self.env = env
        self.test_config = test_config

    def evaluate_sequence(
        self, sequence: List[int], initial_state=None
    ) -> Tuple[float, float, Dict]:
        """
        评估完整测试序列

        Args:
            sequence: 测试序列（测试项索引列表）
            initial_state: 若为 None，从冷启动状态评估；非 None 时沿用当前环境状态继续执行

        Returns:
            total_time: 总测试时间
            total_reward: 总奖励（占位 0.0）
            info: 额外信息（包含详细信息）
        """
        snap = _snapshot_execution_state(self.env)

        try:
            if initial_state is None:
                if self.test_config is not None:
                    _ = self.env.reset(test_config=self.test_config)
                # 无论是否刚 reset：强制冷启动仪器，避免参数泄漏
                _cold_start_execution_state(self.env)
            # else: 沿用调用方当前状态（仍会在 finally 中完整恢复 snap）

            total_param_space_distance = 0.0
            param_space_distances: List[float] = []
            episode_info: Dict = {}
            step_traces: List[Dict] = []

            for step, action in enumerate(sequence):
                if action < 0 or action >= len(self.env.test_items):
                    break

                if action in self.env.completed_tests:
                    continue

                try:
                    pre_total_time = float(self.env.current_time)
                    _next_state, _reward, done, info = self.env.step(action)
                    post_total_time = float(self.env.current_time)

                    schedule_ops = []
                    raw_schedule = info.get("schedule", []) if isinstance(info, dict) else []
                    for op_idx, op in enumerate(raw_schedule or []):
                        if not isinstance(op, dict):
                            continue
                        start_t = op.get("start_time", 0.0)
                        end_t = op.get("end_time", 0.0)
                        time_cost = op.get("time_cost", 0.0)
                        try:
                            start_t = float(start_t)
                        except (TypeError, ValueError):
                            start_t = 0.0
                        try:
                            end_t = float(end_t)
                        except (TypeError, ValueError):
                            end_t = 0.0
                        try:
                            time_cost = float(time_cost)
                        except (TypeError, ValueError):
                            time_cost = 0.0
                        schedule_ops.append(
                            {
                                "op_index": int(op_idx),
                                "op_id": op.get("id", ""),
                                "instrument_id": op.get("instrument_id", None),
                                "operation_name": op.get("operation_name", ""),
                                "action": op.get("action", ""),
                                "parameters": op.get("parameters", {})
                                if isinstance(op.get("parameters", {}), dict)
                                else {},
                                "setup": bool(op.get("setup_operation", False)),
                                "execution": bool(op.get("execution_operation", False)),
                                "start_time": start_t,
                                "end_time": end_t,
                                "time_cost": time_cost,
                            }
                        )

                    test_name = (
                        info.get("test_name", f"Test_{action}")
                        if isinstance(info, dict)
                        else f"Test_{action}"
                    )
                    step_traces.append(
                        {
                            "step": int(step),
                            "action_index": int(action),
                            "test_name": str(test_name),
                            "estimated_time": float(info.get("estimated_time", 0.0))
                            if isinstance(info, dict)
                            else 0.0,
                            "actual_time": float(info.get("actual_time", 0.0))
                            if isinstance(info, dict)
                            else 0.0,
                            "time_before": pre_total_time,
                            "time_after": post_total_time,
                            "time_delta": post_total_time - pre_total_time,
                            "schedule_ops": schedule_ops,
                        }
                    )

                    if isinstance(info, dict) and "parameter_space_manhattan_distance" in info:
                        step_distance = info["parameter_space_manhattan_distance"]
                        total_param_space_distance += step_distance
                        param_space_distances.append(step_distance)

                    if not episode_info:
                        episode_info = info.copy() if isinstance(info, dict) else {}
                    elif isinstance(info, dict):
                        for key, value in info.items():
                            if isinstance(value, (int, float)):
                                episode_info[key] = episode_info.get(key, 0) + value
                            elif isinstance(value, dict):
                                if key not in episode_info:
                                    episode_info[key] = {}
                                episode_info[key].update(value)

                    if done:
                        break
                except Exception as e:
                    print(f"⚠️ 执行序列步骤时出错: {e}")
                    break

            total_time = self.env.current_time
            all_completed = len(self.env.completed_tests) == len(self.env.test_items)

            episode_info["total_param_space_distance"] = total_param_space_distance
            episode_info["param_space_distances"] = param_space_distances
            episode_info["avg_param_space_distance"] = (
                total_param_space_distance / len(sequence) if sequence else 0.0
            )
            episode_info["total_time"] = total_time
            episode_info["sequence_length"] = len(sequence)
            episode_info["completed_tests"] = len(self.env.completed_tests)
            episode_info["all_completed"] = all_completed
            episode_info["step_traces"] = step_traces

            return float(total_time), 0.0, episode_info

        finally:
            _restore_execution_state(self.env, snap)
