"""RL 共用学习率与调度器（reinforce / ppo / gspo / grpo）。"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch


def resolve_rl_lr(config: Any) -> float:
    """读取统一初始学习率 RL_LR（兼容旧别名 PPO_LR / GSPO_LR / FINE_TUNE_LR）。"""
    for key in ("RL_LR", "PPO_LR", "GSPO_LR", "FINE_TUNE_LR"):
        val = getattr(config, key, None)
        if val is not None:
            try:
                lr = float(val)
            except (TypeError, ValueError):
                continue
            if lr > 0:
                return lr
    return 2e-4


def resolve_rl_lr_scheduler_settings(config: Any) -> dict[str, Any]:
    """读取统一 LR 调度器配置（兼容旧 PPO_/GSPO_ 前缀）。"""
    enabled = getattr(config, "RL_USE_LR_SCHEDULER", None)
    if enabled is None:
        enabled = getattr(config, "PPO_USE_LR_SCHEDULER", True)
        if enabled is None:
            enabled = getattr(config, "GSPO_USE_LR_SCHEDULER", True)
    sched_type = getattr(config, "RL_LR_SCHEDULER_TYPE", None)
    if sched_type is None:
        sched_type = getattr(
            config, "PPO_LR_SCHEDULER_TYPE", getattr(config, "GSPO_LR_SCHEDULER_TYPE", "cosine")
        )
    min_ratio = getattr(config, "RL_LR_MIN_RATIO", None)
    if min_ratio is None:
        min_ratio = getattr(
            config, "PPO_LR_MIN_RATIO", getattr(config, "GSPO_LR_MIN_RATIO", 0.1)
        )
    step_size = getattr(config, "RL_LR_STEP_SIZE", None)
    if step_size is None:
        step_size = getattr(
            config, "PPO_LR_STEP_SIZE", getattr(config, "GSPO_LR_STEP_SIZE", 500)
        )
    gamma = getattr(config, "RL_LR_GAMMA", None)
    if gamma is None:
        gamma = getattr(config, "PPO_LR_GAMMA", getattr(config, "GSPO_LR_GAMMA", 0.5))
    return {
        "enabled": bool(enabled),
        "scheduler_type": str(sched_type).strip().lower(),
        "min_ratio": float(min_ratio),
        "step_size": int(max(1, int(step_size))),
        "gamma": float(gamma),
    }


def build_rl_optimizer(
    parameters,
    config: Any,
    *,
    lr: float | None = None,
) -> torch.optim.AdamW:
    initial_lr = float(lr) if lr is not None else resolve_rl_lr(config)
    return torch.optim.AdamW(
        parameters,
        lr=initial_lr,
        weight_decay=float(getattr(config, "POLICY_WEIGHT_DECAY", 1e-5)),
    )


def build_rl_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    config: Any,
    num_steps: int,
    *,
    verbose: bool = True,
) -> Tuple[Optional[torch.optim.lr_scheduler.LRScheduler], float]:
    """
    构建 PyTorch LR 调度器。

    返回 (scheduler | None, initial_lr)。
    """
    initial_lr = float(optimizer.param_groups[0]["lr"])
    settings = resolve_rl_lr_scheduler_settings(config)
    if not settings["enabled"]:
        if verbose:
            print(f"ℹ️ 未启用学习率调度器，使用固定学习率: {initial_lr:.6f}")
        return None, initial_lr

    sch_type = settings["scheduler_type"]
    min_lr = initial_lr * settings["min_ratio"]

    if sch_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(num_steps)),
            eta_min=min_lr,
        )
        if verbose:
            print(
                f"✅ 余弦退火学习率: {initial_lr:.6f} -> {min_lr:.6f} "
                f"(T_max={num_steps})"
            )
    elif sch_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=settings["step_size"],
            gamma=settings["gamma"],
        )
        if verbose:
            print(
                f"✅ 阶梯学习率: 每 {settings['step_size']} 步衰减 "
                f"×{settings['gamma']}"
            )
    elif sch_type == "exponential":
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=settings["gamma"],
        )
        if verbose:
            print(f"✅ 指数学习率: 每步 ×{settings['gamma']:.6f}")
    else:
        if verbose:
            print(f"⚠️ 未知学习率调度器类型: {sch_type!r}，使用固定学习率")
        return None, initial_lr

    return scheduler, initial_lr


def step_rl_lr_scheduler(
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    optimizer: torch.optim.Optimizer,
    *,
    initial_lr: float,
) -> float:
    """执行一步调度并返回当前学习率。"""
    if scheduler is not None:
        scheduler.step()
        return float(optimizer.param_groups[0]["lr"])
    return float(initial_lr)
