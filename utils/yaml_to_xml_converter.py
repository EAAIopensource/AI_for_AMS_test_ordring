"""
YAML配置转XML测试用例转换器

功能：
1. 从测试排序（测试项ID列表）还原XML格式的测试用例
2. 对每个测试项执行JSP优化，获取操作序列
3. 将JSP优化的操作序列转换成XML格式

使用方法:
    python utils/yaml_to_xml_converter.py <yaml_config> <test_order> [output_xml]
    
示例:
    python utils/yaml_to_xml_converter.py configs/HCE4644_MB.yaml "0,1,2,3" output.xml
"""
import xml.etree.ElementTree as ET
from xml.dom import minidom
import yaml
import json
from typing import Dict, List, Any, Optional
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from environment.config_loader import InstrumentConfigLoader, TestConfigLoader
from environment.test_env import ConfigDrivenTestEnvironment
from environment.jsp_solver import ConfigDrivenJSPSolver
from config import Config
import os


class YAMLToXMLConverter:
    """YAML配置转XML测试用例转换器"""
    
    # 仪器类型反向映射（英文 -> 中文）
    INSTRUMENT_TYPE_REVERSE_MAPPING = {
        'dc_power_supply': '供电电源',
        'dc_electronic_load': '直流电子负载',
        'multimeter': '万用表',
        'oscilloscope': '示波器',
        'test_fixture': '测试夹具',
        'signal_generator': '信号源',
    }
    
    # 操作名称反向映射（英文操作名 -> 中文动作名）
    # 这个映射需要从instruments_config.yaml中获取，但为了简化，我们使用description字段
    def __init__(self, instrument_config_path: str = "configs/instruments_config.yaml"):
        self.instrument_config_path = instrument_config_path
        self.instrument_loader = InstrumentConfigLoader(instrument_config_path)
        self.config = Config()
        
    def convert_test_order_to_xml(self, yaml_config_path: str, test_order: List[int], 
                                  output_xml_path: str):
        """
        将测试排序转换为XML格式的测试用例
        
        Args:
            yaml_config_path: YAML配置文件路径
            test_order: 测试项ID列表（排序后的）
            output_xml_path: 输出XML文件路径
        """
        # 1. 加载YAML配置
        with open(yaml_config_path, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f)
        
        # 2. 初始化环境（用于JSP优化，推理模式）
        env = ConfigDrivenTestEnvironment(self.config, mode='inference')
        env.reset(test_config=yaml_config)
        
        # 3. 获取测试用例元数据
        test_case_metadata = yaml_config.get('test_case_metadata', {})
        instrument_id_mapping = yaml_config.get('instrument_id_mapping', {})
        
        # 4. 创建XML根元素
        root = ET.Element('测试用例')
        
        # 5. 创建测试用例信息
        test_case_info = self._create_test_case_info(yaml_config, test_case_metadata)
        root.append(test_case_info)
        
        # 6. 创建测试序列
        test_sequence = ET.Element('测试序列')
        
        # 7. 按顺序处理每个测试项
        for test_item_id in test_order:
            if test_item_id >= len(env.test_items):
                print(f"警告: 测试项ID {test_item_id} 超出范围，跳过")
                continue
            
            test_item = env.test_items[test_item_id]
            
            # 7.1 对测试项执行JSP优化
            simplified_stages = env._simplify_stages_by_current_state(test_item)
            schedule, estimated_time = env.jsp_solver.solve(
                test_item,
                env.instrument_instances,
                env.current_time,
                simplified_stages=simplified_stages
            )
            
            # 7.2 将JSP优化的操作序列转换成XML测试项
            test_item_xml = self._convert_test_item_to_xml(
                test_item, schedule, simplified_stages, instrument_id_mapping
            )
            test_sequence.append(test_item_xml)
            
            # 7.3 更新环境状态（模拟执行）
            env.step(test_item_id)
        
        root.append(test_sequence)
        
        # 8. 美化XML并保存
        self._save_xml(root, output_xml_path)
        
        print(f"转换完成！输出文件: {output_xml_path}")
        print(f"共转换 {len(test_order)} 个测试项")
    
    def append_test_items_to_xml(self, yaml_config_path: str, test_order: List[int],
                                 output_xml_path: str):
        """
        将测试项追加到现有XML文件（支持可变序列长度）
        
        Args:
            yaml_config_path: YAML配置文件路径
            test_order: 要追加的测试项ID列表（可变长度）
            output_xml_path: 输出XML文件路径（如果不存在则创建，存在则追加）
        """
        # 1. 加载YAML配置
        with open(yaml_config_path, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f)
        
        # 2. 检查输出文件是否存在
        import os
        if os.path.exists(output_xml_path):
            # 追加模式：读取现有XML
            tree = ET.parse(output_xml_path)
            root = tree.getroot()
            test_sequence = root.find('测试序列')
            if test_sequence is None:
                # 如果没有测试序列，创建新的
                test_sequence = ET.Element('测试序列')
                root.append(test_sequence)
        else:
            # 创建新XML
            root = ET.Element('测试用例')
            test_case_metadata = yaml_config.get('test_case_metadata', {})
            test_case_info = self._create_test_case_info(yaml_config, test_case_metadata)
            root.append(test_case_info)
            test_sequence = ET.Element('测试序列')
            root.append(test_sequence)
        
        # 3. 初始化环境（用于JSP优化）
        env = ConfigDrivenTestEnvironment(self.config, mode='inference')
        env.reset(test_config=yaml_config)
        
        # 4. 获取仪器ID映射
        instrument_id_mapping = yaml_config.get('instrument_id_mapping', {})
        
        # 5. 恢复环境状态（从现有XML中已执行的测试项推断）
        # 这里简化处理：假设环境状态已经正确（由调用者保证）
        
        # 6. 按顺序处理每个测试项并追加
        for test_item_id in test_order:
            if test_item_id >= len(env.test_items):
                print(f"警告: 测试项ID {test_item_id} 超出范围，跳过")
                continue
            
            test_item = env.test_items[test_item_id]
            
            # 6.1 对测试项执行JSP优化
            simplified_stages = env._simplify_stages_by_current_state(test_item)
            schedule, estimated_time = env.jsp_solver.solve(
                test_item,
                env.instrument_instances,
                env.current_time,
                simplified_stages=simplified_stages
            )
            
            # 6.2 将JSP优化的操作序列转换成XML测试项
            test_item_xml = self._convert_test_item_to_xml(
                test_item, schedule, simplified_stages, instrument_id_mapping
            )
            test_sequence.append(test_item_xml)
            
            # 6.3 更新环境状态（模拟执行）
            env.step(test_item_id)
        
        # 7. 保存XML
        self._save_xml(root, output_xml_path)
        
        print(f"追加完成！输出文件: {output_xml_path}")
        print(f"共追加 {len(test_order)} 个测试项")
    
    def append_single_test_item_to_xml(self, yaml_config_path: str, test_item_id: int,
                                       output_xml_path: str):
        """
        将单个测试项追加到现有XML文件（逐项接收方式）
        
        Args:
            yaml_config_path: YAML配置文件路径
            test_item_id: 要追加的测试项ID
            output_xml_path: 输出XML文件路径（如果不存在则创建，存在则追加）
        """
        # 调用append_test_items_to_xml，传入单个测试项
        self.append_test_items_to_xml(yaml_config_path, [test_item_id], output_xml_path)

    def convert_test_order_to_json(self, yaml_config_path: str, test_order: List[int],
                                   output_json_path: str):
        """
        将测试排序转换为JSON格式的测试用例。
        """
        with open(yaml_config_path, 'r', encoding='utf-8') as f:
            yaml_config = yaml.safe_load(f)

        env = ConfigDrivenTestEnvironment(self.config, mode='inference')
        env.reset(test_config=yaml_config)

        instrument_id_mapping = yaml_config.get('instrument_id_mapping', {})
        test_case_metadata = yaml_config.get('test_case_metadata', {})

        payload: Dict[str, Any] = {
            'test_suite': yaml_config.get('test_suite', ''),
            'version': yaml_config.get('version', ''),
            'test_case_metadata': test_case_metadata,
            'instrument_instances': yaml_config.get('instrument_instances', []),
            'test_sequence': []
        }

        for test_item_id in test_order:
            if test_item_id >= len(env.test_items):
                print(f"警告: 测试项ID {test_item_id} 超出范围，跳过")
                continue

            test_item = env.test_items[test_item_id]
            simplified_stages = env._simplify_stages_by_current_state(test_item)
            schedule, estimated_time = env.jsp_solver.solve(
                test_item,
                env.instrument_instances,
                env.current_time,
                simplified_stages=simplified_stages
            )

            operations_xml = self._convert_schedule_to_operations(
                test_item, schedule, simplified_stages, instrument_id_mapping
            )
            operations_json = [self._xml_operation_to_dict(op_xml) for op_xml in operations_xml]

            payload['test_sequence'].append({
                'test_item_id': int(test_item.get('id', test_item_id)),
                'test_item_name': test_item.get('name', f"Test_{test_item_id}"),
                'estimated_time': float(estimated_time),
                'operations': operations_json
            })

            env.step(test_item_id)

        os.makedirs(os.path.dirname(output_json_path) or '.', exist_ok=True)
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        print(f"转换完成！输出JSON文件: {output_json_path}")
        print(f"共转换 {len(payload['test_sequence'])} 个测试项")
    
    def _create_test_case_info(self, yaml_config: Dict, test_case_metadata: Dict) -> ET.Element:
        """创建测试用例信息元素"""
        test_case_info = ET.Element('测试用例信息')
        
        # 产品型号
        if 'product_model' in test_case_metadata:
            product_model = ET.SubElement(test_case_info, '产品型号')
            product_model.text = test_case_metadata['product_model']
        
        # 产品类型
        if 'product_type' in test_case_metadata:
            product_type = ET.SubElement(test_case_info, '产品类型')
            product_type.text = test_case_metadata['product_type']
        
        # 测试温度
        if 'test_temperature' in test_case_metadata:
            test_temperature = ET.SubElement(test_case_info, '测试温度')
            test_temperature.text = test_case_metadata['test_temperature']
        
        # 测试阶段
        if 'test_stage' in test_case_metadata:
            test_stage = ET.SubElement(test_case_info, '测试阶段')
            test_stage.text = test_case_metadata['test_stage']
        
        # 测试结论
        if 'test_conclusion' in test_case_metadata:
            test_conclusion = ET.SubElement(test_case_info, '测试结论')
            test_conclusion.text = test_case_metadata['test_conclusion']
        
        # 仪器配置
        instrument_config = ET.SubElement(test_case_info, '仪器配置')
        instrument_instances = yaml_config.get('instrument_instances', [])
        
        for inst in instrument_instances:
            instrument_elem = ET.SubElement(instrument_config, '仪器')
            name_elem = ET.SubElement(instrument_elem, 'name')
            
            # 从instrument_id_mapping获取原始XML名称
            inst_id = inst['id']
            inst_mapping = yaml_config.get('instrument_id_mapping', {}).get(inst_id, {})
            xml_name = inst_mapping.get('xml_name', inst.get('name', f"Instrument_{inst_id}"))
            
            name_elem.text = xml_name
        
        return test_case_info
    
    def _convert_test_item_to_xml(self, test_item: Dict, schedule: List[Dict],
                                  simplified_stages: List[Dict],
                                  instrument_id_mapping: Dict) -> ET.Element:
        """
        将测试项和JSP调度结果转换为XML格式
        
        Args:
            test_item: 测试项配置
            schedule: JSP调度结果（操作序列）
            instrument_id_mapping: 仪器ID映射信息
            
        Returns:
            XML测试项元素
        """
        test_item_xml = ET.Element('测试项')
        
        # 基本信息
        enable_elem = ET.SubElement(test_item_xml, '使能')
        enable_elem.text = '是'
        
        # 元数据
        metadata = test_item.get('metadata', {})
        if 'unit' in metadata:
            unit_elem = ET.SubElement(test_item_xml, '单位')
            unit_elem.text = metadata['unit']
        
        name_elem = ET.SubElement(test_item_xml, '指标')
        name_elem.text = test_item.get('name', f"Test_{test_item['id']}")
        
        if 'condition' in metadata:
            condition_elem = ET.SubElement(test_item_xml, '条件')
            condition_elem.text = metadata['condition']
        
        # 测试流程
        test_flow = ET.SubElement(test_item_xml, '测试流程')
        
        # 将JSP调度转换为XML操作序列
        # 注意：需要按照schedule的顺序，但使用simplified_stages中的完整操作信息
        operations_xml = self._convert_schedule_to_operations(
            test_item, schedule, simplified_stages, instrument_id_mapping
        )
        
        for op_xml in operations_xml:
            test_flow.append(op_xml)
        
        # 其他元数据
        if 'power' in metadata:
            power_elem = ET.SubElement(test_item_xml, '电源')
            power_elem.text = metadata['power']
        
        if 'symbol' in metadata:
            symbol_elem = ET.SubElement(test_item_xml, '符号')
            symbol_elem.text = metadata['symbol']
        
        if 'compensation' in metadata:
            compensation_elem = ET.SubElement(test_item_xml, '补偿')
            compensation_elem.text = metadata['compensation']
        
        if 'channel' in metadata:
            channel_elem = ET.SubElement(test_item_xml, '通道')
            channel_elem.text = metadata['channel']
        
        return test_item_xml
    
    def _convert_schedule_to_operations(self, test_item: Dict, schedule: List[Dict],
                                       simplified_stages: List[Dict],
                                       instrument_id_mapping: Dict) -> List[ET.Element]:
        """
        将JSP调度结果转换为XML操作序列
        
        策略：
        1. 从test_item的stages中获取完整的操作信息（包括所有参数）
        2. 根据JSP调度的顺序重新组织操作
        3. 保留所有原始参数（包括操作后延时、单位等）
        
        Args:
            test_item: 测试项配置
            schedule: JSP调度结果
            instrument_id_mapping: 仪器ID映射信息
            
        Returns:
            XML操作元素列表
        """
        operations_xml = []
        
        # 1. 从simplified_stages中收集所有操作，建立操作匹配映射
        # 使用simplified_stages而不是原始stages，因为这是JSP优化时使用的
        operation_map = {}  # {(instrument_id, action): operation_info}
        
        for stage in simplified_stages:
            # 处理setup_operations
            for setup_op in stage.get('setup_operations', []):
                inst_id = setup_op.get('instrument_id')
                action = setup_op.get('action', '')
                if inst_id is not None and action:
                    key = (inst_id, action)
                    # 如果有多个相同操作，使用列表
                    if key not in operation_map:
                        operation_map[key] = []
                    operation_map[key].append(setup_op)
            
            # 处理marker_operation
            marker_op = stage.get('marker_operation')
            if marker_op:
                inst_id = marker_op.get('instrument_id')
                action = marker_op.get('action', '')
                if action:  # marker_operation的instrument_id可能为None（如判别）
                    key = (inst_id, action) if inst_id is not None else (None, action)
                    if key not in operation_map:
                        operation_map[key] = []
                    operation_map[key].append(marker_op)
        
        # 2. 按JSP调度顺序转换操作，匹配到simplified_stages中的操作
        used_operations = {}  # 跟踪已使用的操作，避免重复
        
        for schedule_op in schedule:
            inst_id = schedule_op.get('instrument_id')
            action = schedule_op.get('action', '')
            
            # 跳过执行操作（execute_test）
            if schedule_op.get('operation_name') == 'execute_test':
                continue
            
            # 查找匹配的stage操作
            matched_op = None
            if inst_id is not None and action:
                key = (inst_id, action)
                if key in operation_map:
                    candidates = operation_map[key]
                    is_exec = bool(schedule_op.get('execution_operation', False))
                    is_setup = bool(schedule_op.get('setup_operation', False))
                    if is_exec and not is_setup:
                        # JSP marker：优先匹配 marker_operation（含型号等完整参数）
                        ordered_candidates = sorted(
                            candidates,
                            key=lambda op: 0 if op.get('marker_type') == 'fixture' else 1,
                        )
                    elif is_setup and not is_exec:
                        ordered_candidates = sorted(
                            candidates,
                            key=lambda op: 1 if op.get('marker_type') == 'fixture' else 0,
                        )
                    else:
                        ordered_candidates = candidates
                    for op in ordered_candidates:
                        op_key = (op.get('instrument_id'), op.get('action'), id(op))
                        if op_key not in used_operations:
                            matched_op = op
                            used_operations[op_key] = True
                            break
            elif action:  # 特殊操作（如判别，instrument_id为None）
                key = (None, action)
                if key in operation_map:
                    for op in operation_map[key]:
                        op_key = (op.get('instrument_id'), op.get('action'),
                                 id(op))
                        if op_key not in used_operations:
                            matched_op = op
                            used_operations[op_key] = True
                            break
            
            if matched_op:
                # 使用stages中的完整信息
                op_xml = self._convert_stage_operation_to_xml(
                    matched_op, instrument_id_mapping
                )
            else:
                # 如果没有匹配，使用schedule中的信息（fallback）
                op_xml = self._convert_operation_to_xml(
                    schedule_op, instrument_id_mapping
                )
            
            if op_xml is not None:
                operations_xml.append(op_xml)
        
        # 3. 添加未在schedule中但存在于stages中的操作（如判别操作）
        # 这些操作可能不在JSP调度中，但需要保留在XML中
        for stage in simplified_stages:
            marker_op = stage.get('marker_operation')
            if marker_op:
                marker_key = (marker_op.get('instrument_id'), 
                            marker_op.get('action'), id(marker_op))
                if marker_key not in used_operations:
                    marker_type = marker_op.get('marker_type')
                    if marker_type in ('judgment', 'fixture'):
                        op_xml = self._convert_stage_operation_to_xml(
                            marker_op, instrument_id_mapping
                        )
                        if op_xml is not None:
                            operations_xml.append(op_xml)
                            used_operations[marker_key] = True
        
        return operations_xml
    
    def _convert_stage_operation_to_xml(self, stage_op: Dict,
                                       instrument_id_mapping: Dict) -> Optional[ET.Element]:
        """
        从stages中的操作信息转换为XML格式（保留所有原始参数）
        
        Args:
            stage_op: stages中的操作信息
            instrument_id_mapping: 仪器ID映射信息
            
        Returns:
            XML操作元素
        """
        op_xml = ET.Element('操作')
        
        # 获取仪器信息
        inst_id = stage_op.get('instrument_id')
        if inst_id is None:
            # 特殊操作（如判别）
            instrument_name = stage_op.get('instrument', '')
            if not instrument_name:
                return None
        else:
            # 从instrument_id_mapping获取原始XML信息
            inst_mapping = instrument_id_mapping.get(inst_id, {})
            xml_type = inst_mapping.get('xml_type', '')
            xml_identifier = inst_mapping.get('xml_identifier', '1')
            
            # 构建仪器名称
            if xml_type:
                instrument_name = f"{xml_type}_{xml_identifier}" if xml_identifier else xml_type
            else:
                instrument_name = stage_op.get('instrument', '')
        
        # 仪器元素
        instrument_elem = ET.SubElement(op_xml, '仪器')
        instrument_elem.text = instrument_name
        
        # 动作元素
        action_elem = ET.SubElement(op_xml, '动作')
        action_elem.text = stage_op.get('action', '')
        
        # 参数元素（保留所有原始参数）
        params = stage_op.get('parameters', {})
        if params:
            params_elem = ET.SubElement(op_xml, '参数')
            
            # 添加所有参数（保持原始顺序和值）
            for param_name, param_value in params.items():
                param_elem = ET.SubElement(params_elem, param_name)
                param_elem.text = str(param_value) if param_value is not None else ''
        
        return op_xml
    
    def _convert_operation_to_xml(self, operation: Dict, 
                                 instrument_id_mapping: Dict) -> Optional[ET.Element]:
        """
        将单个操作转换为XML格式
        
        Args:
            operation: 操作字典（来自JSP调度）
            instrument_id_mapping: 仪器ID映射信息
            
        Returns:
            XML操作元素
        """
        op_xml = ET.Element('操作')
        
        # 获取仪器信息
        inst_id = operation.get('instrument_id')
        if inst_id is None or inst_id < 0:
            # 特殊操作（如execute_test），可能需要特殊处理
            if operation.get('operation_name') == 'execute_test':
                return None  # 执行操作不转换为XML操作
            return None
        
        # 从instrument_id_mapping获取原始XML信息
        inst_mapping = instrument_id_mapping.get(inst_id, {})
        xml_type = inst_mapping.get('xml_type', '')
        xml_identifier = inst_mapping.get('xml_identifier', '1')
        
        # 构建仪器名称（如"供电电源_1"）
        if xml_type:
            instrument_name = f"{xml_type}_{xml_identifier}" if xml_identifier else xml_type
        else:
            # 如果没有映射，使用类型反向映射
            inst_type = operation.get('instrument_type', '')
            xml_type = self.INSTRUMENT_TYPE_REVERSE_MAPPING.get(inst_type, inst_type)
            instrument_name = f"{xml_type}_{xml_identifier}" if xml_identifier else xml_type
        
        # 仪器元素
        instrument_elem = ET.SubElement(op_xml, '仪器')
        instrument_elem.text = instrument_name
        
        # 动作元素
        action_elem = ET.SubElement(op_xml, '动作')
        action = operation.get('action', '')  # 中文动作名（从stages中保留的）
        if not action:
            # 如果没有中文动作名，从operation_name查找
            op_name = operation.get('operation_name', '')
            action = self._get_action_name_from_operation(op_name, operation.get('instrument_type', ''))
        action_elem.text = action
        
        # 参数元素
        params_elem = ET.SubElement(op_xml, '参数')
        
        # 添加标识符
        identifier_elem = ET.SubElement(params_elem, '标识符')
        identifier_elem.text = xml_identifier
        
        # 从operation的parameters中提取参数（英文参数名 -> 中文参数名）
        op_params = operation.get('parameters', {})
        param_mapping = self._get_parameter_mapping(operation.get('instrument_type', ''))
        
        for param_name_en, param_value in op_params.items():
            param_name_cn = param_mapping.get(param_name_en, param_name_en)
            param_elem = ET.SubElement(params_elem, param_name_cn)
            param_elem.text = str(param_value)
        
        # 如果有原始stages信息，保留其他参数（如操作后延时、单位等）
        # 这里我们需要从test_item的stages中查找对应的操作来获取完整参数
        # 为了简化，我们暂时只转换基本参数
        
        return op_xml
    
    def _get_action_name_from_operation(self, operation_name: str, inst_type: str) -> str:
        """从操作名称获取中文动作名"""
        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
        all_operations = inst_config.get('operations', {})
        
        op_config = all_operations.get(operation_name, {})
        return op_config.get('description', operation_name)
    
    def _get_parameter_mapping(self, inst_type: str) -> Dict[str, str]:
        """获取参数名映射（英文 -> 中文）"""
        return {
            'voltage': '电压',
            'current_limit': '电流',
            'current': '电流',
            'protection_current': '电流',
            'protection_voltage': '电压',
            'channel': '通道',
            'measurement_mode': '测量模式',
            'vertical_scale': '垂直幅度',
            'horizontal_scale': '水平时基',
            'trigger_level': '触发电平',
            'trigger_mode': '触发模式',
            'coupling': '耦合',
            'offset': '偏移',
            'timebase_range': '时基范围',
            'sampling_rate': '采样率',
        }
    
    def _save_xml(self, root: ET.Element, output_path: str):
        """保存XML文件（美化格式）"""
        # 转换为字符串
        rough_string = ET.tostring(root, encoding='utf-8')
        
        # 解析并美化
        reparsed = minidom.parseString(rough_string)
        pretty_xml = reparsed.toprettyxml(indent="  ", encoding='utf-8')
        
        # 保存
        with open(output_path, 'wb') as f:
            f.write(pretty_xml)

    def _xml_operation_to_dict(self, op_xml: ET.Element) -> Dict[str, Any]:
        """将单个XML操作元素转为字典。"""
        result: Dict[str, Any] = {}
        instrument_elem = op_xml.find('仪器')
        action_elem = op_xml.find('动作')
        params_elem = op_xml.find('参数')

        result['instrument'] = instrument_elem.text if instrument_elem is not None else ''
        result['action'] = action_elem.text if action_elem is not None else ''
        params: Dict[str, Any] = {}
        if params_elem is not None:
            for p in list(params_elem):
                params[p.tag] = p.text if p.text is not None else ''
        result['parameters'] = params
        return result


def main():
    """主函数"""
    if len(sys.argv) < 3:
        print("用法: python utils/yaml_to_xml_converter.py <yaml_config> <test_order> [output_xml]")
        print("示例: python utils/yaml_to_xml_converter.py configs/HCE4644_MB.yaml \"0,1,2,3\" output.xml")
        sys.exit(1)
    
    yaml_config_path = sys.argv[1]
    test_order_str = sys.argv[2]
    
    # 解析测试排序
    test_order = [int(x.strip()) for x in test_order_str.split(',')]
    
    # 输出路径
    if len(sys.argv) >= 4:
        output_xml_path = sys.argv[3]
    else:
        base_name = os.path.splitext(os.path.basename(yaml_config_path))[0]
        output_xml_path = f"{base_name}_还原.xml"
    
    if not os.path.exists(yaml_config_path):
        print(f"错误: YAML配置文件不存在: {yaml_config_path}")
        sys.exit(1)
    
    converter = YAMLToXMLConverter()
    if str(output_xml_path).lower().endswith('.json'):
        converter.convert_test_order_to_json(yaml_config_path, test_order, output_xml_path)
    else:
        converter.convert_test_order_to_xml(yaml_config_path, test_order, output_xml_path)


if __name__ == '__main__':
    main()

