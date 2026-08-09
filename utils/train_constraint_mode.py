"""
训练/推理约束三档：none | soft | hard。

唯一配置项 TRAIN_CONSTRAINT_MODE（推理兜底见 INFER_CONSTRAINT_MASK_FALLBACK）。
旧键 ENABLE_CONSTRAINTS / POLICY_APPLY_DATA_CONSTRAINT_MASK / INFER_APPLY_CONSTRAINT_MASK 已移除，
合并旧 checkpoint 时由 migrate_legacy_constraint_keys_on_config 一次性迁移。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

TRAIN_CONSTRAINT_MODES = frozenset({"none", "soft", "hard"})

LEGACY_CONSTRAINT_KEYS = (
    "ENABLE_CONSTRAINTS",
    "ENABLE_HARD_CONSTRAINTS",
    "POLICY_APPLY_DATA_CONSTRAINT_MASK",
    "INFER_APPLY_CONSTRAINT_MASK",
    "INFER_SOFT_FIRST_HARD_RETRY",
)

TRAIN_CONSTRAINT_MODE_ALIASES: Dict[str, str] = {
    "none": "none",
    "no": "none",
    "off": "none",
    "cstr-none": "none",
    "soft": "soft",
    "cstr-soft": "soft",
    "hard": "hard",
    "cstr-hard": "hard",
}

TRAIN_CONSTRAINT_PRESETS: Dict[str, Dict[str, Any]] = {
    "none": {
        "label": "无约束学习",
        "description": "不加载 YAML 约束；无 data.mask、无约束边",
        "enable_constraints": False,
        "policy_apply_data_constraint_mask": False,
        "checkpoint_tag": "cstr-none",
    },
    "soft": {
        "label": "软约束学习",
        "description": "加载约束与 data.mask；策略 logits 不硬掩码，由复合时间奖励塑造",
        "enable_constraints": True,
        "policy_apply_data_constraint_mask": False,
        "checkpoint_tag": "cstr-soft",
    },
    "hard": {
        "label": "硬约束学习",
        "description": "加载约束与 data.mask；策略 logits 施加 data.mask 硬抑制",
        "enable_constraints": True,
        "policy_apply_data_constraint_mask": True,
        "checkpoint_tag": "cstr-hard",
    },
}


def normalize_train_constraint_mode(value: Any) -> str:
    if value is None:
        return "hard"
    key = str(value).strip().lower()
    if key in TRAIN_CONSTRAINT_MODES:
        return key
    if key in TRAIN_CONSTRAINT_MODE_ALIASES:
        return TRAIN_CONSTRAINT_MODE_ALIASES[key]
    raise ValueError(
        f"未知约束模式 {value!r}；可选: {sorted(TRAIN_CONSTRAINT_MODES)} "
        f"或 cstr-none / cstr-soft / cstr-hard"
    )


def _legacy_enable_constraints(config: Any) -> Optional[bool]:
    if "ENABLE_CONSTRAINTS" in getattr(config, "__dict__", {}):
        return bool(getattr(config, "ENABLE_CONSTRAINTS"))
    if "ENABLE_HARD_CONSTRAINTS" in getattr(config, "__dict__", {}):
        return bool(getattr(config, "ENABLE_HARD_CONSTRAINTS"))
    return None


def _legacy_policy_hard_mask(config: Any) -> Optional[bool]:
    if "POLICY_APPLY_DATA_CONSTRAINT_MASK" in getattr(config, "__dict__", {}):
        return bool(getattr(config, "POLICY_APPLY_DATA_CONSTRAINT_MASK"))
    return None


def infer_train_constraint_mode_from_legacy(config: Any) -> str:
    """从已合并的旧 checkpoint 字段推断三档（仅迁移用）。"""
    en = _legacy_enable_constraints(config)
    if en is False:
        return "none"
    hard = _legacy_policy_hard_mask(config)
    if hard is True:
        return "hard"
    if hard is False:
        return "soft"
    if en is True:
        return "hard"
    return "hard"


def get_train_constraint_mode(config: Any) -> str:
    raw = getattr(config, "TRAIN_CONSTRAINT_MODE", None)
    if raw is not None and str(raw).strip():
        try:
            return normalize_train_constraint_mode(raw)
        except ValueError:
            pass
    return infer_train_constraint_mode_from_legacy(config)


def get_train_constraint_preset(config: Any) -> Dict[str, Any]:
    return TRAIN_CONSTRAINT_PRESETS[get_train_constraint_mode(config)]


def train_env_constraints_enabled(config: Any) -> bool:
    """训练/推理环境是否加载 YAML 约束并生成 data.mask。"""
    return bool(get_train_constraint_preset(config)["enable_constraints"])


def train_policy_applies_hard_mask(config: Any) -> bool:
    """训练/推理策略 logits 是否默认施加 data.mask 硬抑制（不含 infer 兜底覆盖）。"""
    return bool(get_train_constraint_preset(config)["policy_apply_data_constraint_mask"])


def resolve_rollout_apply_data_constraint_mask(
    config: Any,
    curriculum: Any = None,
) -> bool:
    """
    当前训练 rollout 是否对策略 logits 施加 data.mask 硬抑制。

    - soft / none：恒为 False
    - hard + 课程启用：time_only→False，full→True
    - hard + 课程关闭：恒为 True（不推荐，exp2 应对 hard 开启课程）
    """
    mode = get_train_constraint_mode(config)
    if mode != "hard":
        return False
    if curriculum is not None and bool(getattr(curriculum, "enabled", False)):
        from RL.rl_curriculum import RLCurriculumController

        return str(getattr(curriculum, "phase", "")) == RLCurriculumController.PHASE_FULL
    return True


def sync_rollout_hard_mask_override(config: Any, curriculum: Any = None) -> bool:
    """写入 ROLLOUT_APPLY_DATA_CONSTRAINT_MASK，供采样/解码器读取。"""
    mask = resolve_rollout_apply_data_constraint_mask(config, curriculum)
    config.ROLLOUT_APPLY_DATA_CONSTRAINT_MASK = bool(mask)
    return mask


def clear_rollout_hard_mask_override(config: Any) -> None:
    if hasattr(config, "ROLLOUT_APPLY_DATA_CONSTRAINT_MASK"):
        try:
            delattr(config, "ROLLOUT_APPLY_DATA_CONSTRAINT_MASK")
        except Exception:
            pass


def rollout_constraint_mask_kwargs(config: Any) -> Dict[str, Any]:
    """
    训练 rollout 采样/回放显式传入 apply_data_constraint_mask。

    若未设置 ROLLOUT_APPLY_DATA_CONSTRAINT_MASK，解码器会走 INFER_CONSTRAINT_MASK_FALLBACK
    （默认 on_violation），在 soft 训练下逐步硬掩码重试，使序列恒可行、复合约束奖励失效。
    """
    if hasattr(config, "ROLLOUT_APPLY_DATA_CONSTRAINT_MASK"):
        return {"apply_data_constraint_mask": bool(config.ROLLOUT_APPLY_DATA_CONSTRAINT_MASK)}
    return {}


def get_train_constraint_checkpoint_tag(config: Any) -> str:
    return str(get_train_constraint_preset(config)["checkpoint_tag"])


def describe_train_constraint_mode(config: Any) -> str:
    preset = get_train_constraint_preset(config)
    return f"{get_train_constraint_mode(config)}（{preset['label']}）"


def strip_legacy_constraint_keys(config: Any) -> None:
    for key in LEGACY_CONSTRAINT_KEYS:
        if hasattr(config, key):
            try:
                delattr(config, key)
            except Exception:
                pass


def apply_train_constraint_mode(
    config: Any,
    mode: Optional[Any] = None,
) -> str:
    """仅写入 TRAIN_CONSTRAINT_MODE，并清除已废弃的冗余开关。

    课程学习（RL_CURRICULUM_ENABLED=None 时）随本模式自动开关：
    soft → 先 time_only 再引入约束奖励项；hard → 先无硬掩码再施加硬掩码；none → 关闭。
    """
    resolved = (
        get_train_constraint_mode(config)
        if mode is None
        else normalize_train_constraint_mode(mode)
    )
    config.TRAIN_CONSTRAINT_MODE = resolved
    strip_legacy_constraint_keys(config)
    return resolved


def migrate_legacy_constraint_keys_on_config(config: Any) -> str:
    """checkpoint 合并后：旧字段 → TRAIN_CONSTRAINT_MODE，并删除冗余键。"""
    if getattr(config, "TRAIN_CONSTRAINT_MODE", None):
        resolved = apply_train_constraint_mode(config, config.TRAIN_CONSTRAINT_MODE)
    else:
        resolved = apply_train_constraint_mode(
            config, infer_train_constraint_mode_from_legacy(config)
        )
    return resolved


def apply_train_constraint_mode_for_inference(config: Any, mode: Any) -> Dict[str, Any]:
    """泛化/推理 preset：写入 TRAIN_CONSTRAINT_MODE（与训练三档一致）。"""
    resolved = apply_train_constraint_mode(config, mode)
    preset = TRAIN_CONSTRAINT_PRESETS[resolved]
    return {
        "id": preset["checkpoint_tag"],
        "mode": resolved,
        "label": preset["label"],
        "description": preset["description"],
        **preset,
    }


def build_generalization_constraint_mode_entries() -> list:
    out = []
    for mode in ("soft", "hard", "none"):
        p = TRAIN_CONSTRAINT_PRESETS[mode]
        out.append(
            {
                "id": p["checkpoint_tag"],
                "mode": mode,
                "label": p["label"],
                "description": p["description"],
            }
        )
    return out
