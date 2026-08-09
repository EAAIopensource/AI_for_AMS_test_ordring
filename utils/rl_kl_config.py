"""
Light-GSPO 训练 KL 开关：单数据源默认关闭，多数据源由 unified_rl_train 在运行时开启。
"""

from __future__ import annotations

import os
from typing import Any


def sync_gspo_kl_flags(config: Any, enabled: bool) -> None:
    """统一写入 GSPO_ENABLE_KL / GRPO_ENABLE_KL，并同步 KL 系数（关闭时置 0）。"""
    on = bool(enabled)
    config.GSPO_ENABLE_KL = on
    config.GRPO_ENABLE_KL = on
    if on:
        coeff = getattr(config, "LIGHT_GSPO_KL_COEFF", None)
        if coeff is None or float(coeff) <= 0.0:
            coeff = getattr(config, "GSPO_KL_COEFF", 0.05)
        config.GSPO_KL_COEFF = float(coeff)
        config.GSPO_KL_MIN_COEFF = float(
            getattr(config, "LIGHT_GSPO_KL_MIN_COEFF", getattr(config, "GSPO_KL_MIN_COEFF", 0.001))
        )
        config.GSPO_KL_MAX_COEFF = float(
            getattr(config, "LIGHT_GSPO_KL_MAX_COEFF", getattr(config, "GSPO_KL_MAX_COEFF", 0.1))
        )
    else:
        config.GSPO_KL_COEFF = 0.0
        config.GSPO_KL_MIN_COEFF = 0.0
        config.GSPO_KL_MAX_COEFF = 0.0


def read_light_gspo_kl_enabled(config: Any) -> bool:
    """训练器读取 KL 开关（优先 unified 写入的 GSPO_ENABLE_KL）。"""
    if hasattr(config, "GSPO_ENABLE_KL"):
        return bool(getattr(config, "GSPO_ENABLE_KL"))
    # 未经过 unified 时：仅多数据源且显式许可才默认开启
    if not bool(getattr(config, "MULTI_SOURCE_TRAINING", False)):
        return False
    return bool(getattr(config, "LIGHT_GSPO_ENABLE_KL", True))


def light_gspo_kl_allowed(config: Any) -> bool:
    """多源增量 / 跨源热启动是否允许启用 KL（config 主开关）。"""
    return bool(
        getattr(
            config,
            "LIGHT_GSPO_ENABLE_KL",
            getattr(config, "GSPO_ENABLE_KL", False),
        )
    )


def resolve_light_gspo_incremental_kl(
    *,
    algorithm: str,
    load_pretrained: bool,
    multi_source_training: bool,
    reference_model_path: Any,
    kl_allowed: bool,
) -> bool:
    """多数据源 + 预训练权重时的跨源增量 KL（单数据源恒为 False）。"""
    if str(algorithm).lower().replace("-", "_") not in ("light_gspo", "light_grpo"):
        return False
    if not multi_source_training:
        return False
    if not load_pretrained or not kl_allowed:
        return False
    path = str(reference_model_path or "").strip()
    return bool(path) and os.path.isfile(path)
