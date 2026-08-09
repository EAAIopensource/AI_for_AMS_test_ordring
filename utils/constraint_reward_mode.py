"""
约束惩罚形式（软约束对照实验）：composite_time | fixed_weight | lagrangian。

与 TRAIN_CONSTRAINT_MODE（none/soft/hard）正交：
- none / hard（reward_mode=None）应关闭复合奖励，rollout 仅用 -total_time
- soft 下可选复合时间奖励、固定权重或拉格朗日增广奖励
"""

from __future__ import annotations

from typing import Any, Dict, Optional

CONSTRAINT_REWARD_MODES = frozenset({"composite_time", "fixed_weight", "lagrangian"})

CONSTRAINT_REWARD_MODE_ALIASES: Dict[str, str] = {
    "composite_time": "composite_time",
    "composite": "composite_time",
    "rw-composite": "composite_time",
    "time_composite": "composite_time",
    "fixed_weight": "fixed_weight",
    "fixed": "fixed_weight",
    "rw-fixed": "fixed_weight",
    "fixed-weight": "fixed_weight",
    "lagrangian": "lagrangian",
    "lag": "lagrangian",
    "rw-lag": "lagrangian",
    "lagrange": "lagrangian",
}

CONSTRAINT_REWARD_PRESETS: Dict[str, Dict[str, Any]] = {
    "composite_time": {
        "label": "复合时间奖励",
        "description": "R=-T_cur + scale×(-softplus(T_rand-T_cur)/Nc×n_vio)",
        "checkpoint_tag": "",
        "run_tag": "",
    },
    "fixed_weight": {
        "label": "固定权重惩罚",
        "description": "R=-T_cur + scale×(-w×n_vio)，w 为人工设定常数",
        "checkpoint_tag": "rw-fixed",
        "run_tag": "rw-fixed",
    },
    "lagrangian": {
        "label": "拉格朗日惩罚",
        "description": "R=-T_cur + scale×(-λ×n_vio)，λ 按 batch 违规量自适应更新",
        "checkpoint_tag": "rw-lag",
        "run_tag": "rw-lag",
    },
}


def normalize_constraint_reward_mode(value: Any) -> str:
    if value is None:
        return "composite_time"
    key = str(value).strip().lower()
    if key in CONSTRAINT_REWARD_MODES:
        return key
    if key in CONSTRAINT_REWARD_MODE_ALIASES:
        return CONSTRAINT_REWARD_MODE_ALIASES[key]
    raise ValueError(
        f"未知约束奖励模式 {value!r}；可选: {sorted(CONSTRAINT_REWARD_MODES)} "
        f"或 composite / fixed / lag / rw-*"
    )


def get_constraint_reward_mode(config: Any) -> str:
    raw = getattr(config, "CONSTRAINT_REWARD_MODE", None)
    if raw is not None and str(raw).strip():
        try:
            return normalize_constraint_reward_mode(raw)
        except ValueError:
            pass
    return "composite_time"


def get_constraint_reward_preset(config: Any) -> Dict[str, Any]:
    return CONSTRAINT_REWARD_PRESETS[get_constraint_reward_mode(config)]


def _fixed_weight_value(config: Any) -> float:
    return float(getattr(config, "CONSTRAINT_FIXED_WEIGHT", 10.0))


def get_constraint_reward_run_tag(config: Any) -> str:
    """日志 run 名后缀；composite_time 返回空串以保持旧目录兼容。"""
    mode = get_constraint_reward_mode(config)
    preset = CONSTRAINT_REWARD_PRESETS[mode]
    base = str(preset.get("run_tag") or "")
    if not base:
        return ""
    if mode == "fixed_weight":
        w = _fixed_weight_value(config)
        w_str = f"{w:g}".replace(".", "p")
        return f"{base}_w{w_str}"
    return base


def get_constraint_reward_checkpoint_tag(config: Any) -> str:
    """checkpoint 文件名中的奖励模式段；composite 返回空。"""
    return get_constraint_reward_run_tag(config)


def describe_constraint_reward_mode(config: Any) -> str:
    mode = get_constraint_reward_mode(config)
    preset = CONSTRAINT_REWARD_PRESETS[mode]
    extra = ""
    if mode == "fixed_weight":
        extra = f", w={_fixed_weight_value(config):g}"
    elif mode == "lagrangian":
        extra = (
            f", λ₀={float(getattr(config, 'CONSTRAINT_LAGRANGIAN_INITIAL_LAMBDA', 1.0)):g}"
            f", λ_lr={float(getattr(config, 'CONSTRAINT_LAGRANGIAN_LR', 0.01)):g}"
        )
    return f"{mode}（{preset['label']}{extra}）"


def sync_composite_reward_switch(config: Any, enabled: bool) -> None:
    """同步 GSPO / GRPO 复合时间奖励开关（避免实例级 GSPO 与类级 GRPO 别名不一致）。"""
    flag = bool(enabled)
    config.GSPO_USE_COMPOSITE_TIME_REWARD = flag
    config.GRPO_USE_COMPOSITE_TIME_REWARD = flag


def apply_constraint_reward_mode(
    config: Any,
    mode: Optional[Any] = None,
) -> str:
    resolved = (
        get_constraint_reward_mode(config)
        if mode is None
        else normalize_constraint_reward_mode(mode)
    )
    config.CONSTRAINT_REWARD_MODE = resolved
    sync_composite_reward_switch(config, True)
    return resolved


def apply_composite_time_rollout_reward(config: Any) -> str:
    """软约束对照：显式启用复合时间奖励（所有 RL 算法统一走 composite rollout）。"""
    return apply_constraint_reward_mode(config, "composite_time")


def apply_time_only_rollout_reward(config: Any) -> None:
    """关闭复合时间奖励，训练 rollout 仅用 -total_time（none / hard 对照组）。"""
    config.CONSTRAINT_REWARD_MODE = None
    sync_composite_reward_switch(config, False)


def use_composite_time_reward_for_training(config: Any) -> bool:
    """是否走 composite_rollout_reward（含约束惩罚项；课程学习通过 constraint_scale 控制）。"""
    raw_mode = getattr(config, "CONSTRAINT_REWARD_MODE", None)
    if raw_mode is None or (isinstance(raw_mode, str) and not str(raw_mode).strip()):
        return False

    mode = get_constraint_reward_mode(config)
    if mode not in ("composite_time", "fixed_weight", "lagrangian"):
        return False

    inst = getattr(config, "__dict__", {})
    if "GSPO_USE_COMPOSITE_TIME_REWARD" in inst:
        return bool(config.GSPO_USE_COMPOSITE_TIME_REWARD)
    if "GRPO_USE_COMPOSITE_TIME_REWARD" in inst:
        return bool(config.GRPO_USE_COMPOSITE_TIME_REWARD)
    return True


def build_constraint_reward_mode_entries() -> list:
    out = []
    for mode in ("composite_time", "fixed_weight", "lagrangian"):
        p = CONSTRAINT_REWARD_PRESETS[mode]
        out.append(
            {
                "id": mode if mode != "composite_time" else "rw-composite",
                "mode": mode,
                "label": p["label"],
                "description": p["description"],
            }
        )
    return out
