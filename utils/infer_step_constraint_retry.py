"""
推理逐步约束兜底：由 config.INFER_CONSTRAINT_MASK_FALLBACK 控制（none / always_hard / on_violation）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

INFER_CONSTRAINT_MASK_FALLBACK_MODES = frozenset({"none", "always_hard", "on_violation"})

_INFER_CONSTRAINT_MASK_FALLBACK_LABELS: Dict[str, str] = {
    "none": "无兜底",
    "always_hard": "全程硬掩码兜底",
    "on_violation": "出错时兜底（软采样→违规步硬掩码重选）",
}


def get_infer_constraint_mask_fallback_mode(config: Any) -> str:
    """解析推理硬掩码兜底模式（三选一）。"""
    raw = getattr(config, "INFER_CONSTRAINT_MASK_FALLBACK", None)
    if raw is not None and str(raw).strip():
        mode = str(raw).strip().lower()
        if mode in INFER_CONSTRAINT_MASK_FALLBACK_MODES:
            return mode

    legacy = getattr(config, "INFER_SOFT_FIRST_HARD_RETRY", None)
    if legacy is True:
        return "on_violation"
    if legacy is False:
        return "none"
    return "on_violation"


def describe_infer_constraint_mask_fallback(config: Any) -> str:
    mode = get_infer_constraint_mask_fallback_mode(config)
    label = _INFER_CONSTRAINT_MASK_FALLBACK_LABELS.get(mode, mode)
    return f"{mode}（{label}）"


def infer_constraint_env_enabled(config: Any) -> bool:
    from utils.train_constraint_mode import train_env_constraints_enabled

    return train_env_constraints_enabled(config)


def _policy_hard_mask_from_config(config: Any, apply_data_constraint_mask: Any = None) -> bool:
    """训练策略是否对 logits 硬掩码（含课程 ROLLOUT；不含 on_violation 首遍逻辑）。"""
    if apply_data_constraint_mask is not None:
        return bool(apply_data_constraint_mask)
    rollout_mask = getattr(config, "ROLLOUT_APPLY_DATA_CONSTRAINT_MASK", None)
    if rollout_mask is not None:
        return bool(rollout_mask)
    from utils.train_constraint_mode import train_policy_applies_hard_mask

    return train_policy_applies_hard_mask(config)


def infer_soft_first_hard_retry_enabled(
    config: Any,
    *,
    apply_data_constraint_mask: Any = None,
) -> bool:
    """on_violation 且环境有约束、策略非全程硬掩码时启用逐步重试。"""
    if apply_data_constraint_mask is not None:
        return False
    # 训练 rollout 已由课程写入 ROLLOUT_APPLY_DATA_CONSTRAINT_MASK 时：
    # 不要再走推理 on_violation 兜底（否则 hard 一阶段也会被硬掩码修成可行）。
    if getattr(config, "ROLLOUT_APPLY_DATA_CONSTRAINT_MASK", None) is not None:
        return False
    if get_infer_constraint_mask_fallback_mode(config) != "on_violation":
        return False
    if not infer_constraint_env_enabled(config):
        return False
    if _policy_hard_mask_from_config(config):
        return False
    return True


def resolve_step_mask_attempts(
    config: Any,
    *,
    apply_data_constraint_mask: Any = None,
) -> List[bool]:
    """返回本步是否对 logits 施加 data.mask 硬抑制的尝试序列。"""
    if apply_data_constraint_mask is not None:
        return [bool(apply_data_constraint_mask)]

    # 课程/训练步已显式写入 rollout 覆盖：单一决策，不做 on_violation 双试
    if getattr(config, "ROLLOUT_APPLY_DATA_CONSTRAINT_MASK", None) is not None:
        return [bool(config.ROLLOUT_APPLY_DATA_CONSTRAINT_MASK)]

    mode = get_infer_constraint_mask_fallback_mode(config)
    if mode == "always_hard" and infer_constraint_env_enabled(config):
        return [True]
    if infer_soft_first_hard_retry_enabled(
        config, apply_data_constraint_mask=apply_data_constraint_mask
    ):
        return [False, True]
    return [_policy_hard_mask_from_config(config, apply_data_constraint_mask)]


def apply_data_constraint_mask_to_logits(
    step_logits: torch.Tensor,
    data: Any,
    *,
    batch_size: int,
    actual_num_tests: int,
    device: torch.device,
) -> None:
    """就地：将 data.mask 中为 False 的位置在 step_logits 上置 -1e8。"""
    if data is None or not hasattr(data, "mask") or data.mask is None:
        return
    constraint_mask = data.mask
    if not isinstance(constraint_mask, torch.Tensor) or constraint_mask.numel() == 0:
        return
    constraint_mask_device = constraint_mask.to(device)
    mask_total_len = constraint_mask_device.shape[0]
    expected_batched_len = batch_size * actual_num_tests
    width = int(step_logits.shape[1])
    if batch_size > 1 and mask_total_len >= expected_batched_len:
        for b in range(batch_size):
            start = b * actual_num_tests
            end = start + actual_num_tests
            sample_mask = constraint_mask_device[start:end]
            if sample_mask.numel() < actual_num_tests:
                continue
            invalid_positions = ~sample_mask.bool()
            if invalid_positions.any():
                step_logits[b, :actual_num_tests][invalid_positions] = -1e8
    else:
        mask_len = min(mask_total_len, actual_num_tests, width)
        shared_mask = constraint_mask_device[:mask_len]
        invalid_positions = ~shared_mask.bool()
        if invalid_positions.any():
            for b in range(batch_size):
                step_logits[b, :mask_len][invalid_positions] = -1e8


def action_allowed_by_data_mask(
    data: Any,
    action: torch.Tensor,
    *,
    batch_idx: int = 0,
    actual_num_tests: int,
) -> bool:
    """action 在 data.mask 中是否为 True（无 mask 时视为允许）。"""
    if data is None or not hasattr(data, "mask") or data.mask is None:
        return True
    cm = data.mask
    if not isinstance(cm, torch.Tensor) or cm.numel() == 0:
        return True
    a = int(action[batch_idx].item() if action.dim() > 0 else action.item())
    if a < 0 or a >= actual_num_tests:
        return False
    flat = cm.reshape(-1)
    if flat.numel() >= actual_num_tests * (batch_idx + 1):
        idx = batch_idx * actual_num_tests + a
        if idx < flat.numel():
            return bool(flat[idx].item())
    if a < flat.numel():
        return bool(flat[a].item())
    return True


def sample_action_from_step_logits(
    step_logits: torch.Tensor,
    *,
    temperature: float,
    top_k: Optional[int],
    greedy: bool,
    batch_size: int,
    actual_num_tests: int,
    device: torch.device,
    disable_relax: bool,
    violation_retry_mode: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool, torch.Tensor]:
    """
    从单步 logits 采样动作。

    Returns:
        action, log_prob, step_probs, should_break, step_logits_for_prob
    """
    logits = step_logits
    if temperature != 1.0:
        safe_temp = max(abs(temperature), 1e-8)
        logits_temp = logits / safe_temp
    else:
        logits_temp = logits

    if top_k is not None and not greedy:
        top_k_val = min(top_k, actual_num_tests)
        topk_values, topk_indices = torch.topk(logits_temp, top_k_val, dim=-1)
        valid_mask_topk = topk_indices < actual_num_tests
        logits_sampled = torch.ones_like(logits_temp) * (-1e8)
        for b in range(batch_size):
            b_mask = valid_mask_topk[b]
            if b_mask.any():
                logits_sampled[b].scatter_(0, topk_indices[b][b_mask], topk_values[b][b_mask])
        logits_temp = logits_sampled

    step_logits_clean = logits_temp.clone()
    step_logits_clean[torch.isnan(step_logits_clean) | torch.isinf(step_logits_clean)] = -1e8

    valid_mask = step_logits_clean > -1e7
    step_logits_max = torch.zeros(batch_size, 1, device=device)
    for b in range(batch_size):
        if valid_mask[b].any():
            step_logits_max[b] = step_logits_clean[b][valid_mask[b]].max()

    step_logits_stable = step_logits_clean - step_logits_max
    step_probs = F.softmax(step_logits_stable, dim=-1)

    if torch.isnan(step_probs).any():
        step_probs_fixed = step_probs.clone()
        for b in range(batch_size):
            if torch.isnan(step_probs_fixed[b]).any():
                unselected = torch.where(step_logits_clean[b] > -1e7)[0]
                if len(unselected) > 0:
                    vl = step_logits_clean[b, unselected]
                    vp = F.softmax(vl - vl.max(), dim=-1)
                    step_probs_fixed[b, :] = 0.0
                    step_probs_fixed[b, unselected] = vp
                else:
                    step_probs_fixed[b, :] = 1.0 / step_probs.shape[1]
        step_probs = step_probs_fixed

    max_valid_action = min(actual_num_tests - 1, step_logits.shape[1] - 1)
    step_logits_relaxed = step_logits.clone()
    should_break = False
    action: Optional[torch.Tensor] = None

    if greedy:
        unselected = torch.where(step_logits_clean[0] > -1e7)[0]
        if len(unselected) == 0:
            if disable_relax and not violation_retry_mode:
                should_break = True
            elif not violation_retry_mode:
                relaxed_candidates = torch.where(step_logits_relaxed[0] > -1e7)[0]
                if len(relaxed_candidates) > 0:
                    relaxed_action = relaxed_candidates[
                        step_logits_relaxed[0, relaxed_candidates].argmax()
                    ]
                    action = relaxed_action.unsqueeze(0).expand(batch_size).long()
                else:
                    should_break = True
            else:
                should_break = True
        else:
            action = torch.argmax(step_probs, dim=-1)
            action = torch.clamp(action, 0, max_valid_action)
    else:
        unselected = torch.where(step_logits_clean[0] > -1e7)[0]
        if len(unselected) == 0:
            if disable_relax and not violation_retry_mode:
                should_break = True
            elif not violation_retry_mode:
                relaxed_candidates = torch.where(step_logits_relaxed[0] > -1e7)[0]
                if len(relaxed_candidates) > 0:
                    relaxed_logits = step_logits_relaxed[:, : max_valid_action + 1].clone()
                    relaxed_logits[relaxed_logits <= -1e7] = -1e8
                    relaxed_probs = F.softmax(relaxed_logits, dim=-1)
                    relaxed_prob_sums = relaxed_probs.sum(dim=1, keepdim=True)
                    relaxed_probs = relaxed_probs / torch.clamp(relaxed_prob_sums, min=1e-8)
                    dist = torch.distributions.Categorical(relaxed_probs)
                    action = dist.sample()
                else:
                    should_break = True
            else:
                should_break = True
        else:
            valid_probs = step_probs[:, : max_valid_action + 1].clone()
            for b in range(batch_size):
                if torch.isnan(valid_probs[b]).any():
                    unsel = torch.where(step_logits_clean[b] > -1e7)[0]
                    if len(unsel) > 0:
                        vl = step_logits_clean[b, unsel]
                        vp = F.softmax(vl - vl.max(), dim=-1)
                        new_valid = torch.zeros(max_valid_action + 1, device=device)
                        for idx, a_idx in enumerate(unsel):
                            if a_idx <= max_valid_action:
                                new_valid[a_idx] = vp[idx]
                        valid_probs[b, :] = new_valid
                    else:
                        valid_probs[b, :] = 1.0 / (max_valid_action + 1)
            prob_sums = valid_probs.sum(dim=1, keepdim=True)
            prob_sums = torch.where(
                prob_sums > 0,
                prob_sums,
                torch.ones_like(prob_sums) * (max_valid_action + 1),
            )
            valid_probs = valid_probs / prob_sums
            if torch.isnan(valid_probs).any():
                uniform_prob = 1.0 / (max_valid_action + 1)
                for b in range(batch_size):
                    if torch.isnan(valid_probs[b]).any():
                        valid_probs[b, :] = uniform_prob
            dist = torch.distributions.Categorical(valid_probs)
            action = dist.sample()

    if should_break or action is None:
        empty_action = torch.zeros(batch_size, dtype=torch.long, device=device)
        empty_lp = torch.zeros(batch_size, device=device)
        return empty_action, empty_lp, step_probs, True, step_logits

    action = torch.clamp(action, 0, max_valid_action)

    step_logits_for_prob = step_logits
    for b in range(batch_size):
        a = int(action[b].item())
        strict_invalid = not (0 <= a < step_logits.shape[1]) or bool(step_logits[b, a] <= -1e7)
        relaxed_valid = (0 <= a < step_logits_relaxed.shape[1]) and bool(
            step_logits_relaxed[b, a] > -1e7
        )
        if strict_invalid and relaxed_valid:
            step_logits_for_prob = step_logits_relaxed
            break

    step_probs_for_prob = F.softmax(step_logits_for_prob, dim=-1)
    log_prob = torch.log(
        step_probs_for_prob.gather(1, action.unsqueeze(1)) + 1e-8
    ).squeeze(1)

    return action, log_prob, step_probs, False, step_logits_for_prob
