"""全局随机种子：训练 / 推理实验可复现。"""

from __future__ import annotations

import os
import random
import sys
from typing import Any, Dict, Optional

import numpy as np

# PyTorch/CuBLAS 推荐工作区配置（须在 import torch 且首次 CUDA 运算之前设置）
CUBLAS_WORKSPACE_CONFIG_VALUE = ":4096:8"


def bootstrap_cuda_deterministic_env(*, deterministic: bool | None = None) -> None:
    """
    为 CUDA/cuBLAS 确定性设置工作区环境变量。
    deterministic=None 时：未传 --no-seed-deterministic 则启用。
    """
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
        return
    if deterministic is None:
        deterministic = "--no-seed-deterministic" not in sys.argv
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG_VALUE


def set_global_seed(seed: int, *, deterministic: bool = True) -> int:
    """
    固定 Python / NumPy / PyTorch 随机源。

    deterministic=True 时启用 cuDNN 确定性（略慢，GPU 上更可复现）。
    """
    s = int(seed)
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)

    if deterministic:
        bootstrap_cuda_deterministic_env(deterministic=True)

    try:
        import torch

        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch, "use_deterministic_algorithms"):
                torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass

    return s


def resolve_experiment_seed(config: Any, cli_seed: Optional[int] = None) -> int:
    if cli_seed is not None:
        return int(cli_seed)
    return int(getattr(config, "SEED", 42))


def seed_deterministic_enabled(
    config: Any, cli_disable: bool = False
) -> bool:
    if cli_disable:
        return False
    return bool(getattr(config, "SEED_DETERMINISTIC", True))


def capture_rng_state() -> Dict[str, Any]:
    """保存 Python / NumPy / PyTorch 随机状态（用于 init 诊断后恢复）。"""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch

        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """恢复 capture_rng_state 保存的随机状态。"""
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    try:
        import torch

        if "torch" in state:
            torch.set_rng_state(state["torch"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
    except ImportError:
        pass


def reset_env_training_episode_state(env: Any) -> None:
    """
    训练循环开始前重置 episode / 重排缓存，避免 init 阶段评估污染 step0 的 test_items 顺序。
    """
    if env is None:
        return
    env.current_episode = 0
    env.last_shuffle_episode = -1
    env.training_step_count = 0
    env.training_progress = 0.0
    env.shuffled_test_items = None
    env.shuffled_constraints = None
    env._shuffle_cache_config_key = None
