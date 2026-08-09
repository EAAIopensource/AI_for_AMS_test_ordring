"""
将 YAML + 测试项 ID 序列转为内容 JSON（testInfo / testSequence / type）。

对齐平台内容 JSON 口径（如 8055常温.json），复用 XML 转换逻辑避免漏操作。
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Union

import yaml

from config import Config
from environment.test_env import ConfigDrivenTestEnvironment
from utils.fixture_switch_policy import (
    is_fixture_marker_operation,
    is_fixture_switch_operation,
    list_merged_fixture_params_by_stage,
    merged_fixture_switch_params_for_stage,
    resolve_fixture_switch_params_for_stage,
)
from utils.yaml_to_xml_converter import YAMLToXMLConverter

PARAM_KEYWORD_MAP = {
    "标识符": "unique",
    "输出": "output",
    "保留小数位数": "decimal",
    "单位": "unit",
    "时间": "time",
    "电压": "V",
    "电流": "I",
    "通道": "channel",
    "测量模式": "measure_mode",
    "操作后延时": "delay_after",
    "最大值": "max",
    "最小值": "min",
    "典型值": "typical",
    "内控最大值": "inner_max",
    "内控最小值": "inner_min",
    "公式": "formula",
    "符号": "symbol",
    "型号": "type",
    "触发模式": "set_Trigger_DSO_dir",
    "触发电平": "set_Trigger_DSO_Level",
    "时基范围": "set_Time_DOS",
    "采样率": "sampleRate",
    "耦合": "AC/DC",
    "幅值": "普通示波器幅值",
    "偏置": "OFFSet",
}

ACTION_KEYWORD_MAP = {
    "切换": "switch_fixture",
    "设置通道": "set_channel_source",
    "设置电压": "set_V_source",
    "设置电流": "set_current_source",
    "设置保护电压": "limit_V_source",
    "设置保护电流": "limit_I_source",
    "清空OCP过流保护": "clear_current_pro_source",
    "清空OVP过压保护": "clear_voltage_pro_source",
    "开机": "power_on_source",
    "关机": "power_off_source",
    "获取输出电流": "measure_I_source",
    "采集直流电压": "measure_V_multimeter",
    "设置方波": "set_square_wave",
    "采集直流电流": "measure_I_multimeter",
    "示波器_采集峰峰值": "示波器_采集峰峰值",
    "时间测试_幅值设置": "TimeTest_setAmplitude",
    "时间测试_时基设置": "TimeTest_setTime",
    "时间测试_触发设置": "TimeTest_setTrigger",
    "延时": "delay",
    "计算": "calculate_formula",
    "合格/不合格": "qualified_or_not_criterion",
}


def parse_sequence_ids(raw: Union[str, List[int]]) -> List[int]:
    """解析逗号分隔 ID 字符串或 ID 列表。"""
    if isinstance(raw, list):
        return [int(x) for x in raw]
    parts = [x.strip() for x in str(raw).split(",") if x.strip()]
    return [int(x) for x in parts]


def resolve_optimized_json_output_path(
    yaml_path: str,
    output_json: Optional[str] = None,
    *,
    output_dir: Optional[str] = None,
) -> str:
    """根据 YAML 路径推断优化后内容 JSON 的默认输出路径。"""
    if output_json and str(output_json).strip():
        return os.path.abspath(os.path.normpath(str(output_json)))
    base = os.path.splitext(os.path.basename(yaml_path))[0]
    out_dir = output_dir or os.path.join("output", "infer")
    return os.path.abspath(os.path.join(out_dir, f"{base}_optimized.json"))


def _build_id_to_index(env: ConfigDrivenTestEnvironment) -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    for idx, item in enumerate(getattr(env, "test_items", [])):
        mapping[int(item.get("id", idx))] = idx
    return mapping


def _get_xml_instrument_name(inst_id: int, yaml_cfg: Dict[str, Any], fallback: str) -> str:
    mapping = yaml_cfg.get("instrument_id_mapping", {}) or {}
    inst_map = mapping.get(inst_id, {}) if isinstance(mapping, dict) else {}
    xml_name = inst_map.get("xml_name")
    if isinstance(xml_name, str) and xml_name:
        return xml_name
    return fallback


def _normalize_params(op_params: Dict[str, Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if not isinstance(op_params, dict):
        return out
    for k, v in op_params.items():
        key_cn = str(k)
        out.append(
            {
                "keyword": PARAM_KEYWORD_MAP.get(key_cn, key_cn),
                "name": key_cn,
                "value": "" if v is None else str(v),
            }
        )
    return out


def _normalize_action_instrument(inst_text: str) -> str:
    if not isinstance(inst_text, str):
        return str(inst_text)
    return re.sub(r"_\d+$", "", inst_text)


def _xml_op_to_action(op_xml: Any) -> Dict[str, Any]:
    instrument_elem = op_xml.find("仪器")
    action_elem = op_xml.find("动作")
    params_elem = op_xml.find("参数")

    instrument = _normalize_action_instrument(instrument_elem.text if instrument_elem is not None else "")
    action_name = action_elem.text if action_elem is not None else ""
    params_dict: Dict[str, Any] = {}
    if params_elem is not None:
        for p in list(params_elem):
            params_dict[p.tag] = p.text if p.text is not None else ""

    return {
        "instrument": instrument,
        "keyword": ACTION_KEYWORD_MAP.get(action_name, action_name),
        "name": action_name,
        "parameters": _normalize_params(params_dict),
    }


def _stage_op_to_action(stage_op: Dict[str, Any]) -> Dict[str, Any]:
    instrument = _normalize_action_instrument(str(stage_op.get("instrument", "")))
    action_name = str(stage_op.get("action", ""))
    op_params = stage_op.get("parameters", {})
    if not isinstance(op_params, dict):
        op_params = {}
    return {
        "instrument": instrument,
        "keyword": ACTION_KEYWORD_MAP.get(action_name, action_name),
        "name": action_name,
        "parameters": _normalize_params(op_params),
    }


def _action_signature(action: Dict[str, Any]) -> str:
    params = action.get("parameters", []) if isinstance(action, dict) else []
    if not isinstance(params, list):
        params = []
    norm_params = []
    for p in params:
        if isinstance(p, dict):
            norm_params.append((str(p.get("name", "")), str(p.get("value", ""))))
    norm_params.sort()
    return f"{action.get('instrument','')}|{action.get('name','')}|{norm_params}"


def _param_value_by_name(action: Dict[str, Any], name: str) -> Optional[str]:
    for p in action.get("parameters", []) or []:
        if isinstance(p, dict) and p.get("name") == name:
            return str(p.get("value", ""))
    return None


def _is_fixture_switch(action: Dict[str, Any]) -> bool:
    return is_fixture_switch_operation(
        action=action.get("name"),
        instrument=action.get("instrument"),
    )


def _make_fixture_switch_action(params: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "instrument": "测试夹具",
        "keyword": "switch_fixture",
        "name": "切换",
        "parameters": _normalize_params(params),
    }


def _params_dict_from_action(action: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for p in action.get("parameters", []) or []:
        if isinstance(p, dict) and p.get("name"):
            out[str(p["name"])] = "" if p.get("value") is None else str(p["value"])
    return out


def _assign_fixture_specs_to_actions(
    actions: List[Dict[str, Any]],
    fixture_indices: List[int],
    specs: List[Dict[str, Any]],
) -> List[int]:
    """按 schedule 顺序，将每条夹具切换映射到 YAML stage 合并 spec 下标。"""
    assignments: List[int] = []
    last_spec_idx = -1
    for fi in fixture_indices:
        mode = _param_value_by_name(actions[fi], "测量模式")
        assigned: Optional[int] = None
        for si in range(last_spec_idx + 1, len(specs)):
            if str(specs[si].get("测量模式", "")) == str(mode or ""):
                assigned = si
                break
        if assigned is None:
            used = set(assignments)
            for si, spec in enumerate(specs):
                if si in used:
                    continue
                if str(spec.get("测量模式", "")) == str(mode or ""):
                    assigned = si
                    break
        if assigned is None and last_spec_idx + 1 < len(specs):
            assigned = last_spec_idx + 1
        elif assigned is None and specs:
            assigned = len(specs) - 1
        if assigned is None:
            assigned = 0
        assignments.append(assigned)
        last_spec_idx = max(last_spec_idx, assigned)
    return assignments


def _finalize_fixture_switch_actions(
    actions: List[Dict[str, Any]],
    test_item: Dict[str, Any],
    *,
    stages: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """
    夹具「切换」：YAML 中同一 stage 的 setup + marker 在平台侧为一条动作。
    schedule 常把二者拆到 stage 首尾（中间夹电源/负载），此处按 stage 合并 spec，
    每个 spec 只保留最后一次出现的夹具切换（setup 完成后 / marker 位置），
    parameters 为 setup+marker 并集。
    """
    stage_list = stages if stages is not None else test_item.get("stages") or []
    specs = list(list_merged_fixture_params_by_stage(stage_list))
    if not specs:
        return

    fixture_indices = [i for i, action in enumerate(actions) if _is_fixture_switch(action)]
    if not fixture_indices:
        return

    spec_for_fixture = _assign_fixture_specs_to_actions(actions, fixture_indices, specs)
    fi_to_spec = dict(zip(fixture_indices, spec_for_fixture))
    last_fi_for_spec: Dict[int, int] = {}
    for fi in fixture_indices:
        last_fi_for_spec[fi_to_spec[fi]] = fi
    keep_fixture_indices = set(last_fi_for_spec.values())

    merged_actions: List[Dict[str, Any]] = []
    for i, action in enumerate(actions):
        if not _is_fixture_switch(action):
            merged_actions.append(action)
            continue
        if i not in keep_fixture_indices:
            continue
        merged_actions.append(_make_fixture_switch_action(specs[fi_to_spec[i]]))

    actions[:] = merged_actions


def convert_yaml_sequence_to_content_json(
    yaml_path: str,
    seq_ids: List[int],
    output_json: str,
    *,
    config: Optional[Config] = None,
    yaml_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    将 YAML 与测试项 ID 序列转为内容 JSON 并写入文件。

    Returns:
        含 output_json、num_test_items、sequence_ids 的摘要字典。
    """
    if yaml_cfg is None:
        with open(yaml_path, "r", encoding="utf-8") as f:
            yaml_cfg = yaml.safe_load(f) or {}
    elif not isinstance(yaml_cfg, dict):
        yaml_cfg = {}

    cfg = config if config is not None else Config()
    if not hasattr(cfg, "EXECUTION_TIME_NOISE_ENABLED"):
        cfg.EXECUTION_TIME_NOISE_ENABLED = False
    else:
        cfg.EXECUTION_TIME_NOISE_ENABLED = False

    env = ConfigDrivenTestEnvironment(cfg, mode="inference")
    env.reset(test_config=yaml_cfg)
    id_to_idx = _build_id_to_index(env)
    helper = YAMLToXMLConverter()

    meta = yaml_cfg.get("test_case_metadata", {}) or {}
    instr_cfg = {}
    instrument_channel = []
    for inst in yaml_cfg.get("instrument_instances", []) or []:
        inst_id = int(inst.get("id", -1))
        if inst_id < 0:
            continue
        inst_name = _get_xml_instrument_name(inst_id, yaml_cfg, str(inst.get("name", f"仪器_{inst_id}")))
        instr_cfg[inst_name] = {"workplaces": [[{"instrument": inst_id, "channel": 0}]]}
        instrument_channel.append(
            {"channel": [], "instrument": _normalize_action_instrument(inst_name), "unique": "1"}
        )

    output: Dict[str, Any] = {
        "testInfo": {
            "breakCondition": 3,
            "channelSplit": False,
            "conclusion": meta.get("test_conclusion", "合格品/不合格品"),
            "description": "",
            "enableSorter": False,
            "instrumentChannel": instrument_channel,
            "instrumentConfig": instr_cfg,
            "multistationMode": "单工位",
            "multistationNumber": 1,
            "name": yaml_cfg.get("test_suite", "测试用例"),
            "productModel": meta.get("product_model", ""),
            "productType": meta.get("product_type", ""),
            "temperature": meta.get("test_temperature", "常温"),
            "testPhase": meta.get("test_stage", ""),
            "testplaceNumber": 1,
            "version": 1,
        },
        "testSequence": [],
        "type": "测试",
    }

    used_ids: List[int] = []
    for seq_id in seq_ids:
        if seq_id not in id_to_idx:
            continue
        used_ids.append(int(seq_id))
        idx = id_to_idx[seq_id]
        test_item = env.test_items[idx]
        simplified_stages = env._simplify_stages_by_current_state(test_item)
        schedule, estimated_time = env.jsp_solver.solve(
            test_item,
            env.instrument_instances,
            env.current_time,
            simplified_stages=simplified_stages,
        )
        op_xml_list = helper._convert_schedule_to_operations(
            test_item,
            schedule,
            simplified_stages,
            yaml_cfg.get("instrument_id_mapping", {}) or {},
        )
        actions: List[Dict[str, Any]] = [_xml_op_to_action(x) for x in op_xml_list]

        existing = set(_action_signature(a) for a in actions)
        stage_actions_in_order: List[Dict[str, Any]] = []
        for st in simplified_stages:
            for sop in st.get("setup_operations", []) or []:
                if isinstance(sop, dict) and is_fixture_switch_operation(
                    action=sop.get("action"),
                    instrument=sop.get("instrument"),
                ):
                    continue
                stage_actions_in_order.append(_stage_op_to_action(sop))
            marker = st.get("marker_operation")
            if isinstance(marker, dict):
                if is_fixture_marker_operation(marker):
                    continue
                stage_actions_in_order.append(_stage_op_to_action(marker))
            merged_fixture = resolve_fixture_switch_params_for_stage(st, simplified_stages)
            if merged_fixture:
                stage_actions_in_order.append(_make_fixture_switch_action(merged_fixture))

        missing_stage_actions: List[Dict[str, Any]] = []
        for sa in stage_actions_in_order:
            sig = _action_signature(sa)
            if sig not in existing:
                missing_stage_actions.append(sa)
                existing.add(sig)

        if missing_stage_actions:
            for ma in missing_stage_actions:
                if ma.get("name") in ("计算", "延时"):
                    inserted = False
                    for i, act in enumerate(actions):
                        if act.get("name") == "合格/不合格":
                            actions.insert(i, ma)
                            inserted = True
                            break
                    if not inserted:
                        actions.append(ma)
                else:
                    actions.append(ma)

        _finalize_fixture_switch_actions(
            actions,
            test_item,
            stages=simplified_stages,
        )

        metadata = test_item.get("metadata", {}) or {}
        compensation = metadata.get("compensation", 0)
        try:
            compensation = float(compensation)
            if compensation.is_integer():
                compensation = int(compensation)
        except Exception:
            compensation = 0

        output["testSequence"].append(
            {
                "actions": actions,
                "channel": str(metadata.get("channel", "1")),
                "compensation": compensation,
                "condition": metadata.get("condition", ""),
                "enable": True,
                "keyword": metadata.get("symbol", test_item.get("name", f"Test_{seq_id}")),
                "name": test_item.get("name", f"Test_{seq_id}"),
                "source": metadata.get("power", ""),
                "symbol": metadata.get("symbol", test_item.get("name", f"Test_{seq_id}")),
                "unit": metadata.get("unit", ""),
                "estimatedTime": float(estimated_time),
            }
        )

        env.step(idx)

    out_path = os.path.abspath(os.path.normpath(output_json))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, separators=(",", ":"))

    return {
        "output_json": out_path,
        "num_test_items": len(output["testSequence"]),
        "sequence_ids": used_ids,
    }
