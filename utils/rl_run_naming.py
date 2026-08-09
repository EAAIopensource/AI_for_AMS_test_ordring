"""RL 训练 run / checkpoint 命名（含多种子 session 与 seed 标签）。"""

from __future__ import annotations

import os
import re
from typing import Any, Optional

_SEED_TAG_RE = re.compile(r"_seed-?(\d+)_")
_SESSION_TAG_RE = re.compile(r"_ms-(\d{8}_\d{6})_")


def parse_seed_from_run_name(name: str) -> Optional[int]:
    m = _SEED_TAG_RE.search(name)
    return int(m.group(1)) if m else None


def parse_session_from_run_name(name: str) -> Optional[str]:
    m = _SESSION_TAG_RE.search(name)
    return m.group(1) if m else None


def format_seed_tag(seed: int, *, multi_run: bool, style: str = "hyphen") -> str:
    """多种子时返回 seed 标签；单种子默认不含（保持旧 run 兼容）。"""
    if not multi_run:
        return ""
    if style == "compact":
        return f"seed{int(seed)}_"
    return f"seed-{int(seed)}_"


def format_session_tag(session_id: Optional[str], *, multi_run: bool) -> str:
    if not multi_run or not session_id:
        return ""
    return f"ms-{session_id}_"


def build_rl_training_run_name(
    *,
    algorithm: str,
    policy_encoder_tag: str,
    decoder_tag: str,
    arch_tag: str,
    cstr_tag: str,
    source_tag: str,
    run_timestamp: str,
    exp_seed: int,
    multi_seed_run: bool,
    session_id: Optional[str] = None,
    config: Any = None,
    reward_mode_tag: str = "",
) -> str:
    """
    TensorBoard run 目录名。

    单种子: rl-{algo}_enc-..._src-{src}_{timestamp}
    多种子: ..._ms-{session}_seed-{seed}_{timestamp}
    """
    include_session = bool(
        multi_seed_run
        and session_id
        and getattr(config, "MULTI_SEED_RUN_NAME_INCLUDE_SESSION", True)
    )
    seed_style = str(getattr(config, "MULTI_SEED_RUN_NAME_SEED_STYLE", "hyphen"))
    session_tag = format_session_tag(session_id if include_session else None, multi_run=multi_seed_run)
    seed_tag = format_seed_tag(int(exp_seed), multi_run=multi_seed_run, style=seed_style)
    rw_tag = f"{reward_mode_tag}_" if reward_mode_tag else ""
    return (
        f"rl-{algorithm}_enc-{policy_encoder_tag}_dec-{decoder_tag}_"
        f"arch-{arch_tag}_{cstr_tag}_{rw_tag}src-{source_tag}_{session_tag}{seed_tag}{run_timestamp}"
    )


def get_rl_comparison_root(config: Any) -> str:
    """RL 算法对比实验日志根：logs/RL_comparison。"""
    log_root = str(getattr(config, "LOG_DIR", "./logs"))
    comp_dir = str(getattr(config, "RL_COMPARISON_LOG_DIRNAME", "RL_comparison"))
    return os.path.join(log_root, comp_dir)


def get_rl_comparison_session_dir(config: Any, session_id: str) -> str:
    """RL 算法对比单次 session：logs/RL_comparison/ms-{session_id}。"""
    return os.path.join(get_rl_comparison_root(config), f"ms-{session_id}")


def get_constraint_comparison_root(config: Any) -> str:
    """实验二约束对比日志根：logs/Constraint_comparison。"""
    log_root = str(getattr(config, "LOG_DIR", "./logs"))
    comp_dir = str(getattr(config, "CONSTRAINT_COMPARISON_LOG_DIRNAME", "Constraint_comparison"))
    return os.path.join(log_root, comp_dir)


def get_constraint_comparison_session_dir(config: Any, session_id: str) -> str:
    return os.path.join(get_constraint_comparison_root(config), f"ms-{session_id}")


def get_ablation_comparison_root(config: Any) -> str:
    """实验四消融日志根：logs/Ablation_comparison。"""
    log_root = str(getattr(config, "LOG_DIR", "./logs"))
    comp_dir = str(getattr(config, "ABLATION_COMPARISON_LOG_DIRNAME", "Ablation_comparison"))
    return os.path.join(log_root, comp_dir)


def get_ablation_comparison_session_dir(config: Any, session_id: str) -> str:
    return os.path.join(get_ablation_comparison_root(config), f"ms-{session_id}")


def get_comparison_session_dir(config: Any, session_id: str) -> str:
    """按 RL_TRAINING_LOG_LAYOUT 返回实验 session 目录。"""
    layout = str(getattr(config, "RL_TRAINING_LOG_LAYOUT", "default")).lower()
    if layout == "constraint_comparison":
        return get_constraint_comparison_session_dir(config, session_id)
    if layout == "ablation_comparison":
        return get_ablation_comparison_session_dir(config, session_id)
    return get_rl_comparison_session_dir(config, session_id)


def build_rl_training_log_dir(
    config: Any,
    run_name: str,
    *,
    session_id: Optional[str],
    multi_seed_run: bool,
    algorithm: Optional[str] = None,
    log_category: Optional[str] = None,
    exp_seed: Optional[int] = None,
) -> str:
    log_root = str(getattr(config, "LOG_DIR", "./logs"))
    layout = str(getattr(config, "RL_TRAINING_LOG_LAYOUT", "default")).lower()
    category = log_category or algorithm
    curriculum_tag = getattr(config, "RL_TRAINING_CURRICULUM_LOG_TAG", None)
    if (
        layout in ("rl_comparison", "constraint_comparison", "ablation_comparison")
        and multi_seed_run
        and session_id
        and category
        and exp_seed is not None
    ):
        parts = [
            get_comparison_session_dir(config, session_id),
            str(category),
        ]
        if curriculum_tag:
            parts.append(str(curriculum_tag))
        parts.append(f"seed-{int(exp_seed)}")
        return os.path.join(*parts)
    if (
        multi_seed_run
        and session_id
        and bool(getattr(config, "MULTI_SEED_USE_SESSION_SUBDIR", True))
    ):
        log_root = os.path.join(log_root, f"ms-{session_id}")
    return os.path.join(log_root, run_name)


def checkpoint_seed_session_kwargs(
    config: Any,
    *,
    exp_seed: int,
    multi_seed_run: bool,
    session_id: Optional[str],
) -> dict:
    """传给 format_policy_checkpoint_name 的 seed / session 参数。"""
    if not multi_seed_run:
        return {}
    out: dict = {"seed": int(exp_seed)}
    if session_id and bool(getattr(config, "MULTI_SEED_CHECKPOINT_INCLUDE_SESSION", True)):
        out["session_id"] = session_id
    return out
