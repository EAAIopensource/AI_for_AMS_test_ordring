"""训练步挂钟耗时统计（各 RL trainer 共用）。"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional


class TrainingStepTimer:
    """累计记录每步 train_step 的 wall time。"""

    def __init__(self) -> None:
        self._t0: Optional[float] = None
        self.cumulative_sec: float = 0.0

    def start(self) -> None:
        self._t0 = time.perf_counter()

    def annotate(self, metrics: Dict[str, Any], *, step: int) -> Dict[str, Any]:
        if self._t0 is None:
            dt = float("nan")
        else:
            dt = time.perf_counter() - self._t0
            self.cumulative_sec += dt
        metrics["step"] = int(step)
        metrics["step_wall_time_sec"] = float(dt)
        metrics["cumulative_wall_time_sec"] = float(self.cumulative_sec)
        return metrics
