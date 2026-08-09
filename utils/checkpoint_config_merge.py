"""
从 RL checkpoint 中恢复训练时的配置，并合并到推理用 Config 实例。

约束相关：合并后调用 train_constraint_mode.migrate_legacy_constraint_keys_on_config，
统一为 TRAIN_CONSTRAINT_MODE；不再使用 ENABLE_CONSTRAINTS / POLICY_APPLY_* 等冗余键。
"""

from __future__ import annotations

import copy
import numbers
from typing import Any, Dict, FrozenSet, List, Tuple

_INFERENCE_MASK_CONSTRAINT_RESTORE_KEYS: FrozenSet[str] = frozenset(
    {
        "TRAIN_CONSTRAINT_MODE",
    }
)

_CHECKPOINT_CONFIG_PRESERVE_AT_INFERENCE: FrozenSet[str] = frozenset(
    {
        "DEVICE",
        "TEST_CONFIG_PATH",
        "INFER_TEST_CONFIG_PATH",
        "SEED",
        "INSTRUMENT_CONFIG_PATH",
        "CONFIG_DIR",
        "SAVE_DIR",
        "LOG_DIR",
        "PRETRAINED_MODEL_PATH",
        "INFER_MODEL_PATH",
        "GSPO_REFERENCE_MODEL_PATH",
        "TB_LOG_ROOT",
        "INFER_APPLY_CHECKPOINT_TRAINING_CONFIG",
        "INFER_CONSTRAINT_MASK_FALLBACK",
    }
)

# 与已加载 policy_state_dict 结构绑定的键：合并 checkpoint 后不得用「代码快照」覆盖，否则与权重不一致。
# 其余键在「代码优先」实验模式下从 snapshot_runtime_config_public 恢复为 merge 前的值（即 config.py 口径）。
CHECKPOINT_ARCHITECTURE_BINDING_KEYS: FrozenSet[str] = frozenset(
    {
        "DECODER_TYPE",
        "POLICY_ENCODER_TYPE",
        "TRANSFORMER_DECODER_TGT_MODE",
        "POINTER_QUERY_GENERATOR",
        "GNN_INPUT_DIM",
        "GNN_HIDDEN_DIM",
        "GNN_OUTPUT_DIM",
        "GNN_NUM_LAYERS",
        "GNN_DROPOUT",
        "EDGE_FEATURE_DIM",
        "CONSTRAINT_CONTEXT_ENABLED",
        "CONSTRAINT_CONTEXT_DROPOUT",
        "CONSTRAINT_CONTEXT_USE_EDGE_DIR",
        "CONSTRAINT_CONTEXT_GATE_INIT",
        "TRANSFORMER_NHEADS",
        "TRANSFORMER_FF_DIM",
        "TRANSFORMER_DROPOUT",
        "TRANSFORMER_DECODER_LAYERS",
        "MAX_SEQUENCE_LENGTH",
        "POINTER_TRANSFORMER_LAYERS",
        "POINTER_TRANSFORMER_NHEADS",
        "POINTER_TRANSFORMER_FF_DIM",
        "POINTER_TRANSFORMER_DROPOUT",
        "POINTER_USE_GLIMPSE",
        "POINTER_GLIMPSE_HEADS",
        "POINTER_LOGIT_CLIP",
        "PPO_VALUE_HEAD_HIDDEN_DIM",
        "PPO_VALUE_HEAD_DROPOUT",
        "MAX_TEST_ITEMS",
        "AUTO_DETECTED_MAX_TEST_ITEMS",
    }
)


def _mergeable_value(v: Any) -> bool:
    if v is None:
        return True
    if callable(v):
        return False
    import types

    if isinstance(v, types.ModuleType):
        return False
    # 避免把类型对象写进配置
    if isinstance(v, type):
        return False
    # 常见可序列化标量 / 容器
    if isinstance(v, (bool, str)):
        return True
    if type(v).__name__ == "device":
        return True
    if isinstance(v, numbers.Number):
        return True
    if isinstance(v, (list, tuple)):
        return all(_mergeable_value(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) and _mergeable_value(val) for k, val in v.items())
    return False


def merge_training_config_for_inference(
    runtime_cfg: Any,
    saved_cfg: Dict[str, Any],
    *,
    verbose: bool = True,
) -> List[Tuple[str, Any]]:
    """
    将 checkpoint 中保存的训练 config 合并到 runtime_cfg。

    Returns:
        已写回的 (键, 新值) 列表，便于日志打印。
    """
    applied: List[Tuple[str, Any]] = []
    if not isinstance(saved_cfg, dict):
        return applied

    for key, value in saved_cfg.items():
        if key.startswith("_"):
            continue
        if key in _CHECKPOINT_CONFIG_PRESERVE_AT_INFERENCE:
            continue
        if key.startswith("INFER_"):
            continue
        if key.startswith("CORRECTION_"):
            continue
        if not _mergeable_value(value):
            if verbose:
                print(f"   [ckpt-config] 跳过不可合并项: {key} ({type(value).__name__})")
            continue
        try:
            setattr(runtime_cfg, key, value)
            applied.append((key, value))
        except Exception as exc:
            if verbose:
                print(f"   [ckpt-config] 跳过 {key}: {exc}")

    return applied


def restore_inference_mask_constraint_keys_from_class_if_ckpt_overwrote(
    runtime_cfg: Any,
    applied: List[Tuple[str, Any]],
    *,
    verbose: bool = True,
) -> List[str]:
    """
    在 merge_training_config_for_inference 之后调用。
    仅当某键出现在本次 applied 列表中（说明被 ckpt 写过）时，用 type(runtime_cfg) 上的类属性覆盖回当前代码里的默认值。
    """
    if not applied:
        return []
    if not bool(getattr(runtime_cfg, "INFER_RESTORE_MASK_CONSTRAINT_KEYS_IF_CKPT_OVERWROTE", True)):
        return []
    over = {k for k, _ in applied}
    cls = type(runtime_cfg)
    restored: List[str] = []
    for key in _INFERENCE_MASK_CONSTRAINT_RESTORE_KEYS:
        if key not in over:
            continue
        if not hasattr(cls, key):
            continue
        val = getattr(cls, key)
        if callable(val):
            continue
        setattr(runtime_cfg, key, val)
        restored.append(key)
    if verbose and restored:
        print(
            "\n📎 推理硬掩码/约束：以下键曾被 checkpoint 覆盖，已恢复为当前 Config 类默认值（与 config.py 一致）："
        )
        for k in restored:
            print(f"   - {k} = {repr(getattr(runtime_cfg, k))}")
    return restored


def snapshot_runtime_config_public(cfg: Any) -> Dict[str, Any]:
    """
    为「代码优先于 checkpoint」模式拍摄当前 Config 快照（merge 之前调用）。

    - 先收集 Config 类上定义的可序列化属性；
    - 再用实例 __dict__ 覆盖（保留 Config.__init__ 写入的 MAX_TEST_ITEMS 等）。
    """
    cls = type(cfg)
    snap: Dict[str, Any] = {}
    cls_dict = getattr(cls, "__dict__", None) or {}
    for name in cls_dict.keys():
        if name.startswith("_") or name.startswith("__"):
            continue
        try:
            cur = getattr(cfg, name)
        except Exception:
            continue
        if callable(cur):
            continue
        try:
            snap[name] = copy.deepcopy(cur)
        except Exception:
            snap[name] = cur
    inst = getattr(cfg, "__dict__", None) or {}
    for k, v in inst.items():
        if k.startswith("_"):
            continue
        try:
            snap[k] = copy.deepcopy(v)
        except Exception:
            snap[k] = v
    return snap


def reapply_runtime_config_from_baseline_except_architecture_keys(
    runtime_cfg: Any,
    baseline: Dict[str, Any],
    *,
    verbose: bool = True,
) -> List[str]:
    """
    将 baseline（merge 前快照）写回 runtime_cfg，但不覆盖 CHECKPOINT_ARCHITECTURE_BINDING_KEYS。

    用于跨源对比等实验：checkpoint 与当前 config.py 不一致时，除结构绑定项外一律沿用代码侧配置。
    """
    reapplied: List[str] = []
    for key, val in baseline.items():
        if key.startswith("_"):
            continue
        if key in CHECKPOINT_ARCHITECTURE_BINDING_KEYS:
            continue
        try:
            setattr(runtime_cfg, key, copy.deepcopy(val))
            reapplied.append(key)
        except Exception as exc:
            if verbose:
                print(f"   [code-preference] 跳过写回 {key}: {exc}")
    if verbose and reapplied:
        print(
            f"\n📎 代码优先：已用 merge 前快照恢复 {len(reapplied)} 项；"
            f"结构绑定键（仍沿用 checkpoint 合并结果）共 {len(CHECKPOINT_ARCHITECTURE_BINDING_KEYS)} 个，见 "
            f"utils/checkpoint_config_merge.CHECKPOINT_ARCHITECTURE_BINDING_KEYS"
        )
    return reapplied


def print_applied_checkpoint_config(applied: List[Tuple[str, Any]], *, max_items: int = 48) -> None:
    if not applied:
        return
    print(f"\n📌 已从 checkpoint 恢复训练配置项: {len(applied)} 个（以下为部分列表）")
    for i, (k, v) in enumerate(applied[:max_items]):
        s = repr(v)
        if len(s) > 100:
            s = s[:97] + "..."
        print(f"   - {k} = {s}")
    if len(applied) > max_items:
        print(f"   ... 另有 {len(applied) - max_items} 项未列出")
