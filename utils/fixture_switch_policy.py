"""
测试夹具「切换」识别（用于 JSON 导出：从 YAML 原样保留动作全部参数）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def is_fixture_switch_operation(
    *,
    inst_type: Optional[str] = None,
    action: Optional[str] = None,
    instrument: Optional[str] = None,
    op: Optional[Dict[str, Any]] = None,
) -> bool:
    """是否为测试夹具的「切换」动作。"""
    if op is not None:
        action = action or op.get("action")
        instrument = instrument or op.get("instrument")

    if str(action or "").strip() != "切换":
        return False

    if str(inst_type or "").strip() == "test_fixture":
        return True

    inst_text = str(instrument or "").strip()
    if inst_text == "测试夹具" or inst_text.startswith("测试夹具"):
        return True

    return False


def is_fixture_marker_operation(marker: Any) -> bool:
    """stage.marker_operation 是否为夹具切换 marker。"""
    if not isinstance(marker, dict):
        return False
    if marker.get("marker_type") != "fixture":
        return False
    return is_fixture_switch_operation(
        action=marker.get("action"),
        instrument=marker.get("instrument"),
    )


def merged_fixture_switch_params_for_stage(stage: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    将同一 stage 内 setup 夹具切换 + fixture marker 的参数合并为一条（marker 覆盖同名字段）。
    对应平台 UI 中单条「测试夹具 / 切换」。
    """
    params: Dict[str, Any] = {}
    found = False
    for op in stage.get("setup_operations", []) or []:
        if isinstance(op, dict) and is_fixture_switch_operation(
            action=op.get("action"),
            instrument=op.get("instrument"),
        ):
            raw = op.get("parameters") or {}
            if isinstance(raw, dict):
                params.update(raw)
            found = True
    marker = stage.get("marker_operation")
    if is_fixture_marker_operation(marker):
        raw = marker.get("parameters") or {}
        if isinstance(raw, dict):
            params.update(raw)
        found = True
    return params if found else None


def _stage_index(stages: List[Dict[str, Any]], stage: Dict[str, Any]) -> int:
    target_id = stage.get("stage_id")
    for i, st in enumerate(stages or []):
        if st is stage:
            return i
        if target_id is not None and st.get("stage_id") == target_id:
            return i
    return 0


def enrich_fixture_switch_params(
    params: Dict[str, Any],
    stages: List[Dict[str, Any]],
    *,
    from_stage_index: int = 0,
) -> Dict[str, Any]:
    """
    用同测试项后续 stage 中更完整的夹具参数补全缺失字段（如 型号、操作后延时）。
    XML/YAML 常把 测量模式 写在首 stage setup，型号写在后续 fixture marker。
    """
    result = dict(params or {})
    target_mode = str(result.get("测量模式", "")).strip()

    for st in (stages or [])[from_stage_index:]:
        other = merged_fixture_switch_params_for_stage(st)
        if not other:
            continue
        other_mode = str(other.get("测量模式", "")).strip()
        if target_mode and other_mode and target_mode != other_mode:
            continue
        for key, val in other.items():
            if val is None or str(val).strip() in ("", "-"):
                continue
            if key not in result or str(result.get(key, "")).strip() in ("", "-"):
                result[key] = val
        if other_mode:
            if not target_mode:
                target_mode = other_mode
            if target_mode == other_mode:
                result.update(other)
    return result


def resolve_fixture_switch_params_for_stage(
    stage: Dict[str, Any],
    stages: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """单 stage 夹具参数：stage 内合并 + 同测试项后续 stage 补全。"""
    merged = merged_fixture_switch_params_for_stage(stage)
    if not merged:
        return None
    idx = _stage_index(stages, stage)
    return enrich_fixture_switch_params(merged, stages, from_stage_index=idx)


def list_merged_fixture_params_by_stage(stages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 stage 顺序返回应导出的合并夹具切换参数（每 stage 至多一条，参数已补全）。"""
    out: List[Dict[str, Any]] = []
    for st in stages or []:
        merged = resolve_fixture_switch_params_for_stage(st, stages)
        if merged:
            out.append(merged)
    return out


def iter_yaml_fixture_switch_ops(stages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """按 stage 顺序收集 YAML 中全部夹具「切换」（setup + fixture marker）。"""
    out: List[Dict[str, Any]] = []
    for st in stages or []:
        for op in st.get("setup_operations", []) or []:
            if isinstance(op, dict) and is_fixture_switch_operation(
                action=op.get("action"),
                instrument=op.get("instrument"),
            ):
                out.append(op)
        marker = st.get("marker_operation")
        if is_fixture_marker_operation(marker):
            out.append(marker)
    return out


def stage_has_explicit_fixture_switch(stages: List[Dict[str, Any]]) -> bool:
    """stages 中是否显式包含夹具「切换」（非继承态）。"""
    for st in stages or []:
        for op in st.get("setup_operations", []) or []:
            if isinstance(op, dict) and is_fixture_switch_operation(
                action=op.get("action"),
                instrument=op.get("instrument"),
            ):
                return True
        if is_fixture_marker_operation(st.get("marker_operation")):
            return True
    return False


def fixture_target_params_match_current(
    merged_yaml_params: Dict[str, Any],
    current_params: Dict[str, Any],
) -> bool:
    """夹具切换目标与当前仪器状态一致（继承态无需再切换）。"""
    return not fixture_switch_would_change_state(merged_yaml_params, current_params)


def fixture_switch_would_change_state(
    merged_yaml_params: Dict[str, Any],
    current_params: Dict[str, Any],
) -> bool:
    """
    相对当前（含前一测试项继承）状态，夹具切换是否会改变有效状态。
    目前仪器状态以 measurement_mode 为准。
    """
    if not merged_yaml_params:
        return False
    target_mode = str(merged_yaml_params.get("测量模式", "")).strip()
    if not target_mode:
        return True
    current_mode = str((current_params or {}).get("measurement_mode", "")).strip()
    return target_mode != current_mode


def fixture_instrument_id_from_stage(stage: Dict[str, Any]) -> Optional[int]:
    """从 stage 中解析测试夹具 instrument_id。"""
    for op in stage.get("setup_operations", []) or []:
        if isinstance(op, dict) and is_fixture_switch_operation(
            action=op.get("action"),
            instrument=op.get("instrument"),
        ):
            inst_id = op.get("instrument_id")
            if inst_id is not None:
                return int(inst_id)
    marker = stage.get("marker_operation")
    if is_fixture_marker_operation(marker) and isinstance(marker, dict):
        inst_id = marker.get("instrument_id")
        if inst_id is not None:
            return int(inst_id)
    return None


def apply_fixture_redundancy_to_simplified_stage(
    original_stage: Dict[str, Any],
    simplified_stage: Dict[str, Any],
    current_fixture_params: Dict[str, Any],
    all_stages: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    根据继承/滚动状态精简 stage 内夹具操作：
    - 参数无变化：删除该 stage 全部夹具切换（setup + marker）
    - 参数有变化：保留 marker（或 setup 源），setup 中夹具条目剔除（由 JSP 边界插入）
    返回更新后的 current_fixture_params（若保留切换则模拟应用 measurement_mode）。
    """
    merged = merged_fixture_switch_params_for_stage(original_stage)
    if not merged:
        return current_fixture_params

    stages_ctx = all_stages if all_stages else [original_stage]
    resolved = enrich_fixture_switch_params(
        merged,
        stages_ctx,
        from_stage_index=_stage_index(stages_ctx, original_stage),
    )

    would_change = fixture_switch_would_change_state(resolved, current_fixture_params)
    simplified_stage["setup_operations"] = [
        op
        for op in simplified_stage.get("setup_operations", []) or []
        if not (
            isinstance(op, dict)
            and is_fixture_switch_operation(
                action=op.get("action"),
                instrument=op.get("instrument"),
            )
        )
    ]

    if not would_change:
        if is_fixture_marker_operation(simplified_stage.get("marker_operation")):
            simplified_stage["marker_operation"] = None
        return current_fixture_params

    marker = original_stage.get("marker_operation")
    if is_fixture_marker_operation(marker):
        enriched_marker = dict(marker) if isinstance(marker, dict) else marker
        if isinstance(enriched_marker, dict):
            enriched_marker["parameters"] = dict(resolved)
            simplified_stage["marker_operation"] = enriched_marker
        else:
            simplified_stage["marker_operation"] = marker
    else:
        setup_fixture = next(
            (
                op
                for op in original_stage.get("setup_operations", []) or []
                if isinstance(op, dict)
                and is_fixture_switch_operation(
                    action=op.get("action"),
                    instrument=op.get("instrument"),
                )
            ),
            None,
        )
        if isinstance(setup_fixture, dict):
            simplified_stage.setdefault("setup_operations", []).append(
                copy_fixture_setup_source(setup_fixture, resolved)
            )

    target_mode = str(resolved.get("测量模式", "")).strip()
    if target_mode:
        updated = dict(current_fixture_params or {})
        updated["measurement_mode"] = target_mode
        return updated
    return current_fixture_params


def copy_fixture_setup_source(
    setup_fixture: Dict[str, Any],
    merged_params: Dict[str, Any],
) -> Dict[str, Any]:
    """保留 setup 源操作供 JSP 合并参数，但不参与 setup 调度顺序。"""
    return {
        "instrument_id": setup_fixture.get("instrument_id"),
        "instrument": setup_fixture.get("instrument", "测试夹具"),
        "action": "切换",
        "operation_index": setup_fixture.get("operation_index"),
        "parameters": dict(merged_params),
        "fixture_boundary_source": True,
    }


def normalize_fixture_yaml_params(params: Dict[str, Any]) -> Dict[str, str]:
    """规范化夹具切换 YAML 参数字典（保留平台侧全部字段）。"""
    out: Dict[str, str] = {}
    if not isinstance(params, dict):
        return out
    for key, val in params.items():
        if val is None:
            continue
        text = str(val).strip()
        if text in ("", "-"):
            continue
        out[str(key)] = text
    return out


def consolidate_fixture_operations_in_stages(stages: List[Dict[str, Any]]) -> None:
    """
    合并同一 stage 内分散的夹具切换为单条完整参数。

    来源问题：instrument_requirements 补充逻辑曾把 measurement_mode 写入 setup，
    而 XML 原始夹具切换作为 stage marker 含完整参数，导致同一 stage 参数被拆成两条。
    """
    for stage in stages or []:
        merged = merged_fixture_switch_params_for_stage(stage)
        if not merged:
            continue

        setup_ops = stage.get("setup_operations", []) or []
        marker = stage.get("marker_operation")
        has_setup = any(
            isinstance(op, dict)
            and is_fixture_switch_operation(
                action=op.get("action"),
                instrument=op.get("instrument"),
            )
            for op in setup_ops
        )
        has_marker = is_fixture_marker_operation(marker)
        if not has_setup and not has_marker:
            continue

        full_params = normalize_fixture_yaml_params(merged)
        stage["setup_operations"] = [
            op
            for op in setup_ops
            if not (
                isinstance(op, dict)
                and is_fixture_switch_operation(
                    action=op.get("action"),
                    instrument=op.get("instrument"),
                )
            )
        ]

        if has_marker and isinstance(marker, dict):
            consolidated_marker = dict(marker)
            consolidated_marker["parameters"] = dict(full_params)
            stage["marker_operation"] = consolidated_marker
        elif has_setup:
            template = next(
                (
                    op
                    for op in setup_ops
                    if isinstance(op, dict)
                    and is_fixture_switch_operation(
                        action=op.get("action"),
                        instrument=op.get("instrument"),
                    )
                ),
                None,
            )
            inst_id = fixture_instrument_id_from_stage(stage)
            if template is None and inst_id is not None:
                template = {
                    "instrument_id": inst_id,
                    "instrument": "测试夹具",
                    "operation_index": 0,
                }
            if isinstance(template, dict):
                stage["setup_operations"].append(
                    copy_fixture_setup_source(template, full_params)
                )


def inherited_fixture_parameters_from_requirements(
    instrument_requirements: List[Dict[str, Any]],
    fixture_inst_id: int = 2,
) -> Optional[Dict[str, str]]:
    """从 instrument_requirements 读取继承的完整夹具 YAML 参数。"""
    for req in instrument_requirements or []:
        if req.get("instrument_id") != fixture_inst_id:
            continue
        fp = req.get("fixture_parameters")
        if isinstance(fp, dict) and fp:
            return normalize_fixture_yaml_params(fp)
    return None
