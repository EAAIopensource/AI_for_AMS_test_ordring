"""
序列级奖励：仅使用调度 makespan 的负值 reward = -total_time。
与历史「多阶段 / 自适应基准」实现解耦，配置项已移除。
"""
from typing import Any, Dict, List, Optional, Tuple


class UniversalRewardFunction:
    """逐步或回合评估后，对有效 makespan 返回 -total_time。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.total_steps = self.config.get("TOTAL_STEPS", None)
        self.phase = "optimization"
        self.stats: Dict[str, Any] = {
            "total_evaluations": 0,
            "best_time": float("inf"),
            "worst_time": 0.0,
        }
        self.best_time = float("inf")
        # 供训练器 / TensorBoard / checkpoint 元数据读取
        self.simple_mode = True
        self.reward_scale = 1.0
        self.weights: Dict[str, float] = {}
        self.moving_baseline = None

    def set_shuffle_order(self, test_items: Any) -> None:
        """兼容环境在重排后调用；当前实现无状态依赖。"""
        return

    def compute_reward(
        self,
        total_time: float,
        step: Optional[int] = None,
        sequence: Optional[List[Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, Dict[str, Any]]:
        if not isinstance(total_time, (int, float)) or total_time <= 0:
            raise ValueError(f"无效的时间值: {total_time}")

        self.stats["total_evaluations"] += 1
        if total_time < self.stats["best_time"]:
            self.stats["best_time"] = total_time
        if total_time > self.stats["worst_time"]:
            self.stats["worst_time"] = total_time

        bt = self.stats["best_time"]
        self.best_time = bt if bt != float("inf") else float("inf")

        reward = -float(total_time)
        reward_info: Dict[str, Any] = {
            "reward": reward,
            "total_time": float(total_time),
            "best_time": float(bt) if bt != float("inf") else None,
            "worst_time": float(self.stats["worst_time"]),
            "stats": {"evaluations": self.stats["total_evaluations"]},
        }
        if metadata:
            reward_info["metadata"] = metadata
        return reward, reward_info

    def reset(self) -> None:
        self.stats = {
            "total_evaluations": 0,
            "best_time": float("inf"),
            "worst_time": 0.0,
        }
        self.best_time = float("inf")

    def get_performance_summary(self) -> Dict[str, Any]:
        bt = self.stats["best_time"]
        return {
            "best_time": float(bt) if bt != float("inf") else None,
            "worst_time": float(self.stats["worst_time"]),
            "total_evaluations": int(self.stats["total_evaluations"]),
        }
