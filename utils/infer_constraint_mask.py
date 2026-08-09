"""
约束开关：训练读 TRAIN_CONSTRAINT_MODE；推理 logits 兜底读 INFER_CONSTRAINT_MASK_FALLBACK。
"""

from __future__ import annotations

from typing import Any


def yaml_constraints_enabled_for_env(config: Any, *, mode: str) -> bool:
    """是否将 YAML 约束注入环境（constraints → create_mask / data.mask）。"""
    from utils.train_constraint_mode import train_env_constraints_enabled

    return train_env_constraints_enabled(config)


def resolve_infer_session_constraint_mask(config: Any) -> bool:
    """推理会话：环境是否启用约束（与 TRAIN_CONSTRAINT_MODE 一致）。"""
    return yaml_constraints_enabled_for_env(config, mode="inference")


def policy_applies_constraint_data_mask(config: Any) -> bool:
    sess = getattr(config, "INFER_SESSION_CONSTRAINT_MASK", None)
    if sess is not None:
        return bool(sess)
    from utils.train_constraint_mode import train_env_constraints_enabled

    return train_env_constraints_enabled(config)


def effective_policy_hard_data_mask(config: Any, apply_data_constraint_mask: Any = None) -> bool:
    """
    是否对策略 step logits 施加 data.mask 硬抑制。

    1. apply_data_constraint_mask 显式传入（训练 rollout）
    2. ROLLOUT_APPLY_DATA_CONSTRAINT_MASK（训练步课程：hard 二阶段掩码）
    3. INFER_CONSTRAINT_MASK_FALLBACK=always_hard 且环境有约束
    4. on_violation 首遍（逐步重试时首遍 False）
    5. TRAIN_CONSTRAINT_MODE=hard → True；soft/none → False
    """
    if apply_data_constraint_mask is not None:
        return bool(apply_data_constraint_mask)
    rollout_mask = getattr(config, "ROLLOUT_APPLY_DATA_CONSTRAINT_MASK", None)
    if rollout_mask is not None:
        return bool(rollout_mask)
    from utils.infer_step_constraint_retry import (
        get_infer_constraint_mask_fallback_mode,
        infer_constraint_env_enabled,
        infer_soft_first_hard_retry_enabled,
    )
    from utils.train_constraint_mode import train_policy_applies_hard_mask

    fb = get_infer_constraint_mask_fallback_mode(config)
    if fb == "always_hard" and infer_constraint_env_enabled(config):
        return True
    if infer_soft_first_hard_retry_enabled(
        config, apply_data_constraint_mask=apply_data_constraint_mask
    ):
        return False
    return train_policy_applies_hard_mask(config)


def clear_infer_session_constraint_mask(config: Any) -> None:
    if hasattr(config, "INFER_SESSION_CONSTRAINT_MASK"):
        try:
            delattr(config, "INFER_SESSION_CONSTRAINT_MASK")
        except Exception:
            pass
