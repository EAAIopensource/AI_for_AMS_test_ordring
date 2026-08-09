"""
配置驱动的JSP求解器
"""
import numpy as np
import random
import time
from typing import List, Dict, Tuple, Any, Optional
from environment.config_loader import InstrumentConfigLoader
from utils.fixture_switch_policy import (
    is_fixture_marker_operation,
    is_fixture_switch_operation,
    resolve_fixture_switch_params_for_stage,
)

class ConfigDrivenJSPSolver:
    """基于配置的JSP求解器"""
    
    def __init__(self, config, instrument_loader: InstrumentConfigLoader):
        self.config = config
        self.instrument_loader = instrument_loader
        
        # 优先规则
        self.priority_rules = [
            self.most_remaining_ops,
            self.earliest_start_time,
            self.shortest_setup_time,
            self.highest_failure_rate
        ]
    
    def solve(self, test_item: Dict, instrument_instances: List[Dict], 
              current_time: float = 0.0, simplified_stages: List[Dict] = None) -> Tuple[List[Dict], float]:
        """
        为测试项生成操作调度
        
        Args:
            test_item: 测试项配置
            instrument_instances: 仪器实例列表（会在调度过程中动态更新）
            current_time: 当前时间
            simplified_stages: 精简后的stages列表（如果提供，优先使用）
            
        Returns:
            schedule: 操作调度列表
            total_time: 预估总时间
        """
        start_time = time.time()
        
        # 🆕 修复：确保current_time是浮点数（防止类型错误）
        if isinstance(current_time, str):
            try:
                current_time = float(current_time)
            except (ValueError, TypeError):
                current_time = 0.0
        else:
            current_time = float(current_time)
        
        # 永久固定：单测试项局部时基（0.0），不受全局时间影响
        # 每个测试项耗时仅由“该项操作 + 当前仪器参数状态”决定
        schedule_anchor_time = 0.0

        # 🆕 1. 从精简后的stages生成操作（如果提供）
        if simplified_stages:
            operations = self.generate_operations_from_stages(
                test_item, instrument_instances, simplified_stages, schedule_anchor_time
            )
        else:
            # 回退到原有方法
            operations = self.generate_operations(test_item, instrument_instances, schedule_anchor_time)
        
        if not operations:
            return [], 0.0
        
        # 🆕 2. 使用优先规则生成初始调度（动态更新仪器状态）
        init_schedule = self.generate_initial_schedule_with_state_update(
            operations, instrument_instances, schedule_anchor_time
        )

        # 若操作携带stage_id，则严格保持阶段顺序，不做跨阶段退火重排
        has_stage_order = any(op.get('stage_id') is not None for op in operations)
        if has_stage_order:
            best_schedule = init_schedule
        else:
            # 🆕 3. 模拟退火优化（动态更新仪器状态）
            best_schedule = self.simulated_annealing_with_state_update(
                init_schedule, operations, instrument_instances, schedule_anchor_time
            )
        
        # 🆕 4. 最终更新仪器状态（基于最优调度）
        self._update_instrument_states_from_schedule(
            best_schedule, instrument_instances
        )
        
        # 5. 计算总时间（相对于调度时基的增量时间）
        total_time_absolute = self.calculate_makespan(best_schedule)
        # 🆕 修复：确保total_time_absolute是浮点数
        total_time_absolute = float(total_time_absolute) if isinstance(total_time_absolute, (int, float)) else float(0.0)
        total_time = max(0.0, float(total_time_absolute) - float(schedule_anchor_time))
        
        # 检查时间限制
        elapsed = time.time() - start_time
        if elapsed > self.config.JSP_TIME_LIMIT:
            print(f"JSP求解超时: {elapsed:.3f}s，使用初始调度")
            best_schedule = init_schedule
            # 🆕 同样需要减去调度时基
            total_time_absolute = self.calculate_makespan(init_schedule)
            # 🆕 修复：确保total_time_absolute是浮点数
            total_time_absolute = float(total_time_absolute) if isinstance(total_time_absolute, (int, float)) else float(0.0)
            total_time = max(0.0, float(total_time_absolute) - float(schedule_anchor_time))
        
        return best_schedule, float(total_time)  # 🆕 确保返回浮点数
    
    def generate_operations(self, test_item: Dict, instrument_instances: List[Dict],
                           current_time: float) -> List[Dict]:
        """为测试项生成仪器操作"""
        operations = []
        requirements = test_item.get('instrument_requirements', [])
        
        for req_idx, req in enumerate(requirements):
            inst_id = req.get('instrument_id')
            if inst_id >= len(instrument_instances):
                continue
                
            instrument = instrument_instances[inst_id]
            inst_type = instrument['type']
            
            # 检查是否有具体操作序列
            required_ops = req.get('required_operations', [])
            
            if required_ops:
                # 使用指定的操作序列
                for op_idx, op_config in enumerate(required_ops):
                    op_name = op_config.get('operation')
                    if not op_name:
                        continue
                    
                    op_time = self.instrument_loader.get_operation_time(inst_type, op_name)
                    # 🆕 修复：确保op_time是浮点数（防止类型错误）
                    if isinstance(op_time, str):
                        try:
                            op_time = float(op_time)
                        except (ValueError, TypeError):
                            op_time = 0.1
                    else:
                        op_time = float(op_time)
                    
                    operation = {
                        'id': f"{test_item['id']}_{inst_id}_{op_idx}",
                        'test_id': test_item['id'],
                        'instrument_id': inst_id,
                        'instrument_type': inst_type,
                        'operation_name': op_name,
                        'parameters': op_config.get('parameters', {}),
                        'time_cost': op_time,
                        'ready_time': current_time,
                        'instrument_specific': True,
                        'setup_operation': True,
                        'execution_operation': False
                    }
                    operations.append(operation)
            elif 'required_parameters' in req:
                # 基于参数需求生成操作（连续参数模式）
                required_params = req.get('required_parameters', {})
                current_params = instrument.get('current_parameters', {})
                inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                all_operations = inst_config.get('operations', {})
                
                for param_name, target_value in required_params.items():
                    if param_name not in inst_config.get('parameters', {}):
                        continue
                    
                    current_value = current_params.get(
                        param_name,
                        inst_config['parameters'][param_name].get('default', 0.0)
                    )
                    
                    # 如果参数值需要改变，查找对应的操作
                    if current_value != target_value:
                        for op_name, op_config in all_operations.items():
                            op_params = op_config.get('parameters', [])
                            if param_name in op_params:
                                # 🆕 恢复：基于参数距离计算操作时间
                                param_config = inst_config['parameters'][param_name]
                                distance = self.instrument_loader.calculate_parameter_distance(
                                    param_config, current_value, target_value
                                )
                                
                                # 基础时间（从配置读取）
                                base_time = op_config.get('time_cost', 0.1)
                                # 🆕 修复：确保base_time是浮点数（YAML配置可能是字符串）
                                if isinstance(base_time, str):
                                    try:
                                        base_time = float(base_time)
                                    except (ValueError, TypeError):
                                        base_time = 0.1
                                else:
                                    base_time = float(base_time)
                                
                                # 根据参数距离动态计算时间：距离越大，设置时间越长
                                # 公式：base_time * (1.0 + distance * 2.0)
                                # 当distance=0时，时间为base_time；当distance=1时，时间为base_time*3
                                op_time = base_time * (1.0 + distance * 2.0)
                                
                                operations.append({
                                    'id': f"{test_item['id']}_{inst_id}_{op_name}_{param_name}",
                                    'test_id': test_item['id'],
                                    'instrument_id': inst_id,
                                    'instrument_type': inst_type,
                                    'operation_name': op_name,
                                    'parameters': {param_name: target_value},
                                    'time_cost': op_time,
                                    'ready_time': current_time,
                                    'instrument_specific': True,
                                    'setup_operation': True,
                                    'execution_operation': False
                                })
                                break
            else:
                # 如果没有required_parameters或required_operations，跳过
                print(f"警告: 测试项{test_item.get('id')}的仪器要求缺少required_parameters或required_operations")
        
        # 添加测试执行操作
        exec_time = test_item.get('execution', {}).get('measurement_time', 1.0)
        # 🆕 修复：确保exec_time是浮点数（YAML配置可能是字符串）
        if isinstance(exec_time, str):
            try:
                exec_time = float(exec_time)
            except (ValueError, TypeError):
                exec_time = 1.0
        else:
            exec_time = float(exec_time)
        exec_operation = {
            'id': f"{test_item['id']}_execution",
            'test_id': test_item['id'],
            'instrument_id': -1,  # 不特定于仪器
            'instrument_type': 'execution',
            'operation_name': 'execute_test',
            'parameters': {},
            'time_cost': exec_time,
            'ready_time': current_time,
            'instrument_specific': False,
            'setup_operation': False,
            'execution_operation': True
        }
        operations.append(exec_operation)
        
        return operations
    
    def generate_operations_from_stages(self, test_item: Dict, instrument_instances: List[Dict],
                                       simplified_stages: List[Dict], current_time: float) -> List[Dict]:
        """
        从精简后的stages生成操作
        
        Args:
            test_item: 测试项配置
            instrument_instances: 仪器实例列表
            simplified_stages: 精简后的stages列表
            current_time: 当前时间
            
        Returns:
            操作列表
        """
        operations = []
        
        for stage in simplified_stages:
            # 处理setup_operations
            setup_ops = stage.get('setup_operations', [])
            for op in setup_ops:
                inst_id = op.get('instrument_id')
                if inst_id is None or inst_id < 0 or inst_id >= len(instrument_instances):
                    continue
                
                instrument = instrument_instances[inst_id]
                inst_type = instrument['type']
                action = op.get('action', '')
                if is_fixture_switch_operation(action=action, instrument=op.get('instrument')):
                    continue
                op_params = op.get('parameters', {})
                
                # 查找对应的操作名称（从配置中）
                op_name = self._find_operation_name_by_action(inst_type, action)
                if not op_name:
                    # 如果找不到，使用action作为操作名
                    op_name = action
                
                # 提取参数值（转换为英文参数名）
                param_values = self._extract_parameters_from_operation(
                    inst_type, action, op_params
                )
                
                # 🆕 恢复：基于参数距离计算操作时间
                inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                op_config = inst_config.get('operations', {}).get(op_name, {})
                base_time = op_config.get('time_cost', 0.1)
                # 🆕 修复：确保base_time是浮点数（YAML配置可能是字符串）
                if isinstance(base_time, str):
                    try:
                        base_time = float(base_time)
                    except (ValueError, TypeError):
                        base_time = 0.1
                else:
                    base_time = float(base_time)
                
                # 计算参数变化的时间成本
                op_time = base_time  # 默认使用基础时间
                if param_values:
                    # 获取当前仪器参数
                    current_params = instrument.get('current_parameters', {})
                    
                    # 计算所有参数变化的距离总和
                    total_distance = 0.0
                    param_count = 0
                    
                    for param_name, target_value in param_values.items():
                        if param_name in inst_config.get('parameters', {}):
                            param_config = inst_config['parameters'][param_name]
                            current_value = current_params.get(
                                param_name,
                                param_config.get('default', 0.0)
                            )
                            
                            # 如果参数值需要改变，计算距离
                            if current_value != target_value:
                                distance = self.instrument_loader.calculate_parameter_distance(
                                    param_config, current_value, target_value
                                )
                                total_distance += distance
                                param_count += 1
                    
                    # 如果有参数变化，根据距离动态计算时间
                    if param_count > 0:
                        avg_distance = total_distance / param_count
                        # 公式：base_time * (1.0 + avg_distance * 2.0)
                        op_time = base_time * (1.0 + avg_distance * 2.0)
                        op_time = self._apply_param_change_time_noise(op_time)

                delay_before_s = self._extract_operation_delay_seconds(op_params, key='操作前延时') or 0.0
                delay_after_s = self._extract_operation_delay_seconds(op_params, key='操作后延时') or 0.0

                # 业务规则：测试夹具“切换”优先使用XML中的“操作后延时”（0ms补5ms通信开销）
                # 同时叠加“操作前延时”，避免延时沉淀在测试项级别。
                if inst_type == 'test_fixture' and action == '切换':
                    switch_after_s = self._extract_operation_delay_seconds(
                        op_params, key='操作后延时', apply_zero_ms_comm_floor=True
                    )
                    if switch_after_s is not None:
                        op_time = switch_after_s
                    op_time += delay_before_s
                else:
                    # 通用规则：延时计入操作级time_cost；操作被删除时延时自然随之删除
                    op_time += (delay_before_s + delay_after_s)
                
                operation = {
                    'id': f"{test_item['id']}_{inst_id}_{op.get('operation_index', len(operations))}",
                    'test_id': test_item['id'],
                    'instrument_id': inst_id,
                    'instrument_type': inst_type,
                    'operation_name': op_name,
                    'action': action,  # 保留原始action（中文）
                    'parameters': param_values,  # 英文参数名
                    'time_cost': op_time,  # 🆕 使用配置中的time_cost
                    'ready_time': current_time,
                    'instrument_specific': True,
                    'setup_operation': True,
                    'execution_operation': False,
                    'stage_id': stage.get('stage_id')
                }
                operations.append(operation)
            
            # 处理marker_operation
            marker_op = stage.get('marker_operation', {}) or {}
            merged_fixture_params = resolve_fixture_switch_params_for_stage(
                stage, simplified_stages
            )
            setup_fixture_op = self._setup_fixture_op_from_stage(stage)
            marker_is_fixture = is_fixture_marker_operation(marker_op)

            if merged_fixture_params:
                template_op = marker_op if marker_is_fixture else (setup_fixture_op or marker_op)
                if isinstance(template_op, dict) and template_op:
                    self._append_fixture_boundary_operation(
                        test_item,
                        stage,
                        instrument_instances,
                        operations,
                        current_time,
                        merged_fixture_params,
                        template_op,
                    )

            if marker_op and not marker_is_fixture:
                inst_id = marker_op.get('instrument_id')
                action = marker_op.get('action', '')
                op_params = marker_op.get('parameters', {})

                # 有效仪器marker：沿用原有仪器参数/时间逻辑
                if inst_id is not None and inst_id >= 0 and inst_id < len(instrument_instances):
                    instrument = instrument_instances[inst_id]
                    inst_type = instrument['type']

                    # 查找对应的操作名称
                    op_name = self._find_operation_name_by_action(inst_type, action)
                    if not op_name:
                        op_name = action

                    # 提取参数值
                    param_values = self._extract_parameters_from_operation(
                        inst_type, action, op_params
                    )

                    # 🆕 恢复：基于参数距离计算操作时间（marker操作）
                    inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                    op_config = inst_config.get('operations', {}).get(op_name, {})
                    base_time = op_config.get('time_cost', 0.3)  # marker操作默认0.3秒

                    # 计算参数变化的时间成本
                    op_time = base_time  # 默认使用基础时间
                    if param_values:
                        # 获取当前仪器参数
                        current_params = instrument.get('current_parameters', {})

                        # 计算所有参数变化的距离总和
                        total_distance = 0.0
                        param_count = 0

                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                param_config = inst_config['parameters'][param_name]
                                current_value = current_params.get(
                                    param_name,
                                    param_config.get('default', 0.0)
                                )

                                # 如果参数值需要改变，计算距离
                                if current_value != target_value:
                                    distance = self.instrument_loader.calculate_parameter_distance(
                                        param_config, current_value, target_value
                                    )
                                    total_distance += distance
                                    param_count += 1

                        # 如果有参数变化，根据距离动态计算时间
                        if param_count > 0:
                            avg_distance = total_distance / param_count
                            # 公式：base_time * (1.0 + avg_distance * 2.0)
                            op_time = base_time * (1.0 + avg_distance * 2.0)
                            op_time = self._apply_param_change_time_noise(op_time)

                    delay_before_s = self._extract_operation_delay_seconds(op_params, key='操作前延时') or 0.0
                    delay_after_s = self._extract_operation_delay_seconds(op_params, key='操作后延时') or 0.0

                    # 业务规则：测试夹具“切换”优先使用XML中的“操作后延时”（0ms补5ms通信开销）
                    if inst_type == 'test_fixture' and action == '切换':
                        switch_after_s = self._extract_operation_delay_seconds(
                            op_params, key='操作后延时', apply_zero_ms_comm_floor=True
                        )
                        if switch_after_s is not None:
                            op_time = switch_after_s
                        op_time += delay_before_s
                    else:
                        op_time += (delay_before_s + delay_after_s)

                    operation = {
                        'id': f"{test_item['id']}_{inst_id}_marker_{stage.get('stage_id')}",
                        'test_id': test_item['id'],
                        'instrument_id': inst_id,
                        'instrument_type': inst_type,
                        'operation_name': op_name,
                        'action': action,
                        'parameters': param_values,
                        'time_cost': op_time,
                        'ready_time': current_time,
                        'instrument_specific': True,
                        'setup_operation': False,
                        'execution_operation': True,
                        'marker_type': marker_op.get('marker_type'),
                        'stage_id': stage.get('stage_id')
                    }
                    operations.append(operation)
                else:
                    # 非仪器marker（如“判别”）：也作为该阶段执行操作，保证阶段完整
                    delay_before_s = self._extract_operation_delay_seconds(op_params, key='操作前延时') or 0.0
                    delay_after_s = self._extract_operation_delay_seconds(op_params, key='操作后延时') or 0.0
                    op_time = delay_before_s + delay_after_s
                    operations.append({
                        'id': f"{test_item['id']}_marker_{stage.get('stage_id')}",
                        'test_id': test_item['id'],
                        'instrument_id': -1,
                        'instrument_type': 'marker',
                        'operation_name': action if action else 'stage_marker',
                        'action': action,
                        'parameters': {},
                        'time_cost': float(op_time),
                        'ready_time': current_time,
                        'instrument_specific': False,
                        'setup_operation': False,
                        'execution_operation': True,
                        'marker_type': marker_op.get('marker_type'),
                        'stage_id': stage.get('stage_id')
                    })
        
        # 如果没有从stages生成任何操作，添加测试执行操作
        if not operations:
            exec_time = test_item.get('execution', {}).get('measurement_time', 1.0)
            exec_operation = {
                'id': f"{test_item['id']}_execution",
                'test_id': test_item['id'],
                'instrument_id': -1,
                'instrument_type': 'execution',
                'operation_name': 'execute_test',
                'parameters': {},
                'time_cost': exec_time,
                'ready_time': current_time,
                'instrument_specific': False,
                'setup_operation': False,
                'execution_operation': True
            }
            operations.append(exec_operation)
        
        return operations

    def _extract_operation_delay_seconds(self, op_params: Dict, key: str = '操作后延时',
                                         apply_zero_ms_comm_floor: bool = False) -> Optional[float]:
        """从操作参数中提取延时(ms)，并转换为秒。"""
        if not isinstance(op_params, dict):
            return None
        raw = op_params.get(key)
        if raw is None:
            return None
        try:
            ms = float(str(raw).strip())
        except (TypeError, ValueError):
            return None
        if ms < 0:
            ms = 0.0
        # 业务规则：部分操作（如夹具切换）若配置为0ms，补最小通信耗时5ms
        if apply_zero_ms_comm_floor and ms == 0.0:
            ms = 5.0
        return ms / 1000.0

    def _apply_param_change_time_noise(self, time_cost: float) -> float:
        """
        对“参数变化耗时”施加轻微随机扰动，提升组内奖励分辨率，缓解全零优势。
        仅影响参数变化部分，不影响操作前/后延时叠加逻辑。
        """
        if not bool(getattr(self.config, 'PARAM_CHANGE_TIME_NOISE_ENABLED', False)):
            return float(time_cost)
        low = float(getattr(self.config, 'PARAM_CHANGE_TIME_NOISE_LOW', 0.98))
        high = float(getattr(self.config, 'PARAM_CHANGE_TIME_NOISE_HIGH', 1.02))
        if high < low:
            low, high = high, low
        factor = float(np.random.uniform(low, high))
        return float(time_cost) * factor
    
    def _find_operation_name_by_action(self, inst_type: str, action: str) -> str:
        """根据动作名称（中文）查找操作名称（英文）"""
        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
        all_operations = inst_config.get('operations', {})
        
        for op_name, op_config in all_operations.items():
            if op_config.get('description') == action:
                return op_name
        
        return None
    
    def _extract_parameters_from_operation(self, inst_type: str, action: str, 
                                          parameters: Dict) -> Dict:
        """
        从操作中提取参数值（转换为英文参数名）
        
        Args:
            inst_type: 仪器类型
            action: 操作名称（中文）
            parameters: 参数字典（中文键名）
            
        Returns:
            参数字典 {param_name: value}（英文键名）
        """
        param_values = {}
        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
        all_operations = inst_config.get('operations', {})
        
        # 查找对应的操作配置
        op_config = None
        for op_name, op_cfg in all_operations.items():
            if op_cfg.get('description') == action:
                op_config = op_cfg
                break
        
        if not op_config:
            return param_values
        
        # 获取操作需要的参数列表
        op_param_names = op_config.get('parameters', [])
        
        # 参数名映射（中文 -> 英文）
        # 注意：对电源“保护”动作，XML常用键仍是“电压/电流”，需结合action判别目标参数。
        param_name_mapping = {
            '电压': 'voltage',
            '电流': 'current_limit' if inst_type == 'dc_power_supply' else 'current',
            '保护电流': 'protection_current',
            '保护电压': 'protection_voltage',
            '通道': 'channel',
            '测量模式': 'measurement_mode',
            '垂直幅度': 'vertical_scale',
            '水平时基': 'horizontal_scale',
            '触发电平': 'trigger_level',
            '触发模式': 'trigger_mode',
            '耦合': 'coupling'
        }
        
        # 提取参数值
        for chinese_name, value_str in parameters.items():
            if chinese_name in ['标识符', '单位', '操作前延时', '操作后延时', '保留小数位数', 
                              '符号', '输出', '典型值', '最大值', '最小值', 
                              '内控最大值', '内控最小值', '型号']:
                continue  # 跳过元数据参数
            
            # 映射到英文参数名（保护动作做专门分流）
            if inst_type == 'dc_power_supply' and chinese_name == '电流':
                param_name = 'protection_current' if '保护' in action else 'current_limit'
            elif inst_type == 'dc_power_supply' and chinese_name == '电压':
                param_name = 'protection_voltage' if '保护' in action else 'voltage'
            else:
                param_name = param_name_mapping.get(chinese_name)
            if not param_name or param_name not in op_param_names:
                continue
            
            # 转换值
            try:
                if inst_type == 'test_fixture' and param_name == 'measurement_mode':
                    param_values[param_name] = str(value_str)
                else:
                    param_values[param_name] = float(value_str)
            except (ValueError, TypeError):
                continue
        
        return param_values
    
    def _setup_fixture_op_from_stage(self, stage: Dict) -> Optional[Dict]:
        for op in stage.get("setup_operations", []) or []:
            if isinstance(op, dict) and is_fixture_switch_operation(
                action=op.get("action"),
                instrument=op.get("instrument"),
            ):
                return op
        return None

    def _append_fixture_boundary_operation(
        self,
        test_item: Dict,
        stage: Dict,
        instrument_instances: List[Dict],
        operations: List[Dict],
        current_time: float,
        merged_yaml_params: Dict[str, Any],
        template_op: Dict,
    ) -> None:
        """夹具切换作为 stage 边界：setup 全部完成后再执行，不参与 setup 排序。"""
        inst_id = template_op.get("instrument_id")
        if inst_id is None or inst_id < 0 or inst_id >= len(instrument_instances):
            return

        instrument = instrument_instances[inst_id]
        inst_type = instrument["type"]
        action = "切换"
        op_name = self._find_operation_name_by_action(inst_type, action) or action
        op_params = merged_yaml_params if isinstance(merged_yaml_params, dict) else {}

        param_values = self._extract_parameters_from_operation(inst_type, action, op_params)

        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
        op_config = inst_config.get("operations", {}).get(op_name, {})
        base_time = op_config.get("time_cost", 0.3)
        if isinstance(base_time, str):
            try:
                base_time = float(base_time)
            except (ValueError, TypeError):
                base_time = 0.3
        else:
            base_time = float(base_time)

        op_time = base_time
        if param_values:
            current_params = instrument.get("current_parameters", {})
            total_distance = 0.0
            param_count = 0
            for param_name, target_value in param_values.items():
                if param_name in inst_config.get("parameters", {}):
                    param_config = inst_config["parameters"][param_name]
                    current_value = current_params.get(
                        param_name,
                        param_config.get("default", 0.0),
                    )
                    if current_value != target_value:
                        distance = self.instrument_loader.calculate_parameter_distance(
                            param_config, current_value, target_value
                        )
                        total_distance += distance
                        param_count += 1
            if param_count > 0:
                avg_distance = total_distance / param_count
                op_time = base_time * (1.0 + avg_distance * 2.0)
                op_time = self._apply_param_change_time_noise(op_time)

        delay_before_s = self._extract_operation_delay_seconds(op_params, key="操作前延时") or 0.0
        switch_after_s = self._extract_operation_delay_seconds(
            op_params, key="操作后延时", apply_zero_ms_comm_floor=True
        )
        if switch_after_s is not None:
            op_time = switch_after_s
        op_time += delay_before_s

        operations.append(
            {
                "id": f"{test_item['id']}_{inst_id}_fixture_{stage.get('stage_id')}",
                "test_id": test_item["id"],
                "instrument_id": inst_id,
                "instrument_type": inst_type,
                "operation_name": op_name,
                "action": action,
                "parameters": param_values,
                "time_cost": op_time,
                "ready_time": current_time,
                "instrument_specific": True,
                "setup_operation": False,
                "execution_operation": True,
                "marker_type": "fixture",
                "operation_index": template_op.get("operation_index", 10**9),
                "stage_id": stage.get("stage_id"),
            }
        )

    def generate_initial_schedule_with_state_update(self, operations: List[Dict], 
                                                    instrument_instances: List[Dict],
                                                    current_time: float):
        """
        使用优先规则生成初始调度，并在调度过程中动态更新仪器状态
        
        Args:
            operations: 操作列表
            instrument_instances: 仪器实例列表（会被动态更新）
            current_time: 当前时间
            
        Returns:
            调度列表
        """
        if not operations:
            return []
        
        # 选择优先规则
        rule = random.choice(self.priority_rules)
        
        has_stage_order = any(op.get('stage_id') is not None for op in operations)
        if has_stage_order:
            # 阶段化调度：严格按stage_id顺序执行，每个stage内先setup后marker(exec)
            stage_ops = {}
            for op in operations:
                sid = op.get('stage_id')
                # 无stage_id的操作放到最后
                sid_key = sid if sid is not None else 10**9
                stage_ops.setdefault(sid_key, []).append(op)

            ordered_stage_ids = sorted(stage_ops.keys())
            schedule = []
            for sid in ordered_stage_ids:
                ops_in_stage = stage_ops[sid]
                stage_setup_ops = [op for op in ops_in_stage if op.get('setup_operation', False)]
                stage_exec_ops = [op for op in ops_in_stage if op.get('execution_operation', False)]
                # 每阶段内允许setup局部排序，但不跨stage
                stage_setup_sorted = rule(stage_setup_ops, current_time) if stage_setup_ops else []
                # marker/exec保持XML原始顺序（operation_index）
                stage_exec_sorted = sorted(
                    stage_exec_ops, key=lambda op: op.get('operation_index', 10**9)
                )
                schedule.extend(stage_setup_sorted)
                schedule.extend(stage_exec_sorted)
        else:
            # 非阶段化数据：保持原先逻辑
            setup_ops = [op for op in operations if op.get('setup_operation', False)]
            exec_ops = [op for op in operations if op.get('execution_operation', False)]
            sorted_setup_ops = rule(setup_ops, current_time)
            schedule = sorted_setup_ops.copy()
            # 安排执行操作在所有设置操作之后
            schedule.extend(exec_ops)
        
        # 🆕 为每个操作计算开始时间，并动态更新仪器状态
        if has_stage_order:
            # 阶段模式：同一stage内setup可按仪器并行；marker需等待stage内setup完成
            instrument_last_time = {}
            stage_start_time = float(current_time)
            stage_ids = sorted({op.get('stage_id') for op in schedule if op.get('stage_id') is not None})
            for sid in stage_ids:
                stage_ops = [op for op in schedule if op.get('stage_id') == sid]
                stage_setup_ops = [op for op in stage_ops if op.get('setup_operation', False)]
                stage_exec_ops = [op for op in stage_ops if op.get('execution_operation', False)]

                stage_setup_end = float(stage_start_time)
                for op in stage_setup_ops:
                    time_cost = op.get('time_cost', 0.0)
                    if isinstance(time_cost, str):
                        try:
                            time_cost = float(time_cost)
                        except (ValueError, TypeError):
                            time_cost = 0.0
                    else:
                        time_cost = float(time_cost)
                    op['time_cost'] = time_cost

                    inst_id = op.get('instrument_id', -1)
                    if inst_id is not None and inst_id >= 0:
                        last_time = float(instrument_last_time.get(inst_id, stage_start_time))
                        op['start_time'] = max(float(stage_start_time), last_time)
                        op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                        instrument_last_time[inst_id] = float(op['end_time'])
                        self._update_instrument_state_from_operation(op, instrument_instances)
                    else:
                        # 非仪器setup默认作为stage内阻塞操作（保守）
                        op['start_time'] = float(stage_start_time)
                        op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                    stage_setup_end = max(float(stage_setup_end), float(op['end_time']))

                stage_end = float(stage_setup_end)
                # marker/exec按原有顺序执行（通常每stage仅1个marker）
                for op in stage_exec_ops:
                    time_cost = op.get('time_cost', 0.0)
                    if isinstance(time_cost, str):
                        try:
                            time_cost = float(time_cost)
                        except (ValueError, TypeError):
                            time_cost = 0.0
                    else:
                        time_cost = float(time_cost)
                    op['time_cost'] = time_cost

                    inst_id = op.get('instrument_id', -1)
                    if inst_id is not None and inst_id >= 0:
                        last_time = float(instrument_last_time.get(inst_id, stage_end))
                        op['start_time'] = max(float(stage_end), last_time)
                        op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                        instrument_last_time[inst_id] = float(op['end_time'])
                        self._update_instrument_state_from_operation(op, instrument_instances)
                    else:
                        op['start_time'] = float(stage_end)
                        op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                    stage_end = max(float(stage_end), float(op['end_time']))

                stage_start_time = float(stage_end)
        else:
            time_accumulator = float(current_time)  # 🆕 确保是浮点数
            instrument_last_time = {}
            for op in schedule:
                # 🆕 修复：确保time_cost是浮点数（防止类型错误）
                time_cost = op.get('time_cost', 0.0)
                if isinstance(time_cost, str):
                    try:
                        time_cost = float(time_cost)
                    except (ValueError, TypeError):
                        time_cost = 0.0
                else:
                    time_cost = float(time_cost)
                op['time_cost'] = time_cost
                
                inst_id = op['instrument_id']
                
                if inst_id >= 0:  # 仪器特定操作
                    last_time = instrument_last_time.get(inst_id, time_accumulator)
                    # 🆕 修复：确保last_time和time_accumulator是浮点数
                    last_time = float(last_time) if isinstance(last_time, (int, float)) else float(time_accumulator)
                    time_accumulator = float(time_accumulator)
                    op['start_time'] = max(last_time, time_accumulator)
                    op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                    op['end_time'] = float(op['end_time'])
                    instrument_last_time[inst_id] = op['end_time']
                    
                    # 🆕 动态更新仪器状态
                    self._update_instrument_state_from_operation(
                        op, instrument_instances
                    )
                else:
                    # 非仪器特定操作（如执行）
                    op['start_time'] = float(time_accumulator)
                    op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                    op['end_time'] = float(op['end_time'])
                
                time_accumulator = max(float(time_accumulator), float(op['end_time']))
        
        return schedule
    
    def _update_instrument_state_from_operation(self, operation: Dict, 
                                               instrument_instances: List[Dict]):
        """
        根据操作更新仪器状态
        
        Args:
            operation: 操作字典
            instrument_instances: 仪器实例列表（会被更新）
        """
        inst_id = operation.get('instrument_id')
        if inst_id < 0 or inst_id >= len(instrument_instances):
            return
        
        instrument = instrument_instances[inst_id]
        op_params = operation.get('parameters', {})
        
        if not op_params:
            return
        
        # 更新仪器参数
        if 'current_parameters' not in instrument:
            instrument['current_parameters'] = {}
        
        for param_name, param_value in op_params.items():
            instrument['current_parameters'][param_name] = param_value
    
    def simulated_annealing_with_state_update(self, init_schedule, operations, 
                                             instrument_instances, schedule_anchor_time: float = 0.0):
        """
        模拟退火优化（考虑仪器状态更新）
        
        Args:
            init_schedule: 初始调度
            operations: 操作列表
            instrument_instances: 仪器实例列表（会被动态更新）
            
        Returns:
            最优调度
        """
        if len(init_schedule) <= 1:
            return init_schedule
        
        # 保存初始仪器状态
        initial_states = {}
        for inst in instrument_instances:
            inst_id = inst['id']
            initial_states[inst_id] = inst.get('current_parameters', {}).copy()
        
        current = init_schedule.copy()
        # 🆕 恢复初始状态并重新计算
        self._restore_instrument_states(instrument_instances, initial_states)
        self._recalculate_schedule_with_state_update(
            current, instrument_instances, schedule_anchor_time
        )
        current_cost = self.calculate_makespan(current)
        # 🆕 修复：确保current_cost是浮点数
        current_cost = float(current_cost) if isinstance(current_cost, (int, float)) else float(0.0)
        
        best = current.copy()
        best_cost = float(current_cost)  # 🆕 确保是浮点数
        
        T = 1.0  # 初始温度
        T_min = 0.05  # 🆕 优化：提高最低温度，减少迭代次数（从0.01提高到0.05）
        alpha = 0.90  # 🆕 优化：加快冷却速度（从0.95加快到0.90）
        iterations_per_temp = 20  # 🆕 优化：减少每温度迭代次数（从50减少到20）
        max_no_improvement = 5  # 🆕 提前终止：连续5次温度无改善则提前终止
        
        no_improvement_count = 0  # 🆕 提前终止计数器
        
        while T > T_min:
            temp_improved = False  # 🆕 标记当前温度是否有改善
            
            for _ in range(iterations_per_temp):
                # 生成邻域解
                neighbor = self.generate_neighbor(current, operations)
                
                # 🆕 恢复初始状态并重新计算
                self._restore_instrument_states(instrument_instances, initial_states)
                self._recalculate_schedule_with_state_update(
                    neighbor, instrument_instances, schedule_anchor_time
                )
                neighbor_cost = self.calculate_makespan(neighbor)
                # 🆕 修复：确保neighbor_cost是浮点数
                neighbor_cost = float(neighbor_cost) if isinstance(neighbor_cost, (int, float)) else float(0.0)
                
                # 计算成本差
                # 🆕 修复：确保两个值都是浮点数
                delta = float(neighbor_cost) - float(current_cost)
                
                # 接受准则
                if delta < 0 or random.random() < np.exp(-delta / T):
                    current = neighbor
                    current_cost = neighbor_cost
                    
                    if current_cost < best_cost:
                        best = current.copy()
                        best_cost = current_cost
                        temp_improved = True  # 🆕 标记有改善
            
            # 🆕 提前终止逻辑
            if not temp_improved:
                no_improvement_count += 1
                if no_improvement_count >= max_no_improvement:
                    break  # 连续多次温度无改善，提前终止
            else:
                no_improvement_count = 0  # 有改善，重置计数器
            
            T *= alpha  # 降温
        
        # 🆕 恢复初始状态并重新计算最优调度
        self._restore_instrument_states(instrument_instances, initial_states)
        self._recalculate_schedule_with_state_update(
            best, instrument_instances, schedule_anchor_time
        )
        
        return best
    
    def _restore_instrument_states(self, instrument_instances: List[Dict], 
                                  initial_states: Dict):
        """恢复仪器初始状态"""
        for inst in instrument_instances:
            inst_id = inst['id']
            if inst_id in initial_states:
                inst['current_parameters'] = initial_states[inst_id].copy()
    
    def _recalculate_schedule_with_state_update(self, schedule: List[Dict],
                                               instrument_instances: List[Dict],
                                               schedule_anchor_time: float = 0.0):
        """
        重新计算调度时间，并在过程中动态更新仪器状态
        
        Args:
            schedule: 调度列表（会被更新start_time和end_time）
            instrument_instances: 仪器实例列表（会被动态更新）
        """
        if not schedule:
            return
        
        has_stage_order = any(op.get('stage_id') is not None for op in schedule)
        if has_stage_order:
            instrument_last_time = {}
            stage_start_time = float(schedule_anchor_time)
            stage_ids = sorted({op.get('stage_id') for op in schedule if op.get('stage_id') is not None})
            for sid in stage_ids:
                stage_ops = [op for op in schedule if op.get('stage_id') == sid]
                stage_setup_ops = [op for op in stage_ops if op.get('setup_operation', False)]
                stage_exec_ops = [op for op in stage_ops if op.get('execution_operation', False)]

                stage_setup_end = float(stage_start_time)
                for op in stage_setup_ops:
                    time_cost = op.get('time_cost', 0.0)
                    if isinstance(time_cost, str):
                        try:
                            time_cost = float(time_cost)
                        except (ValueError, TypeError):
                            time_cost = 0.0
                    else:
                        time_cost = float(time_cost)
                    op['time_cost'] = time_cost

                    inst_id = op.get('instrument_id')
                    if inst_id is not None and inst_id >= 0:
                        last_time = float(instrument_last_time.get(inst_id, stage_start_time))
                        op['start_time'] = max(float(stage_start_time), last_time)
                        op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                        instrument_last_time[inst_id] = float(op['end_time'])
                        self._update_instrument_state_from_operation(op, instrument_instances)
                    else:
                        op['start_time'] = float(stage_start_time)
                        op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                    stage_setup_end = max(float(stage_setup_end), float(op['end_time']))

                stage_end = float(stage_setup_end)
                for op in stage_exec_ops:
                    time_cost = op.get('time_cost', 0.0)
                    if isinstance(time_cost, str):
                        try:
                            time_cost = float(time_cost)
                        except (ValueError, TypeError):
                            time_cost = 0.0
                    else:
                        time_cost = float(time_cost)
                    op['time_cost'] = time_cost

                    inst_id = op.get('instrument_id')
                    if inst_id is not None and inst_id >= 0:
                        last_time = float(instrument_last_time.get(inst_id, stage_end))
                        op['start_time'] = max(float(stage_end), last_time)
                        op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                        instrument_last_time[inst_id] = float(op['end_time'])
                        self._update_instrument_state_from_operation(op, instrument_instances)
                    else:
                        op['start_time'] = float(stage_end)
                        op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                    stage_end = max(float(stage_end), float(op['end_time']))

                stage_start_time = float(stage_end)
        else:
            time_accumulator = float(schedule_anchor_time)
            instrument_last_time = {}
            for op in schedule:
                # 🆕 修复：确保time_cost是浮点数（防止类型错误）
                time_cost = op.get('time_cost', 0.0)
                if isinstance(time_cost, str):
                    try:
                        time_cost = float(time_cost)
                    except (ValueError, TypeError):
                        time_cost = 0.0
                else:
                    time_cost = float(time_cost)
                op['time_cost'] = time_cost
                
                inst_id = op.get('instrument_id')
                
                if inst_id >= 0:  # 仪器特定操作
                    last_time = instrument_last_time.get(inst_id, time_accumulator)
                    # 🆕 修复：确保last_time和time_accumulator是浮点数
                    last_time = float(last_time) if isinstance(last_time, (int, float)) else float(time_accumulator)
                    time_accumulator = float(time_accumulator)
                    op['start_time'] = max(last_time, time_accumulator)
                    op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                    op['end_time'] = float(op['end_time'])
                    instrument_last_time[inst_id] = op['end_time']
                    
                    # 🆕 动态更新仪器状态
                    self._update_instrument_state_from_operation(
                        op, instrument_instances
                    )
                else:
                    # 非仪器特定操作
                    op['start_time'] = float(time_accumulator)
                    op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                    op['end_time'] = float(op['end_time'])
                
                time_accumulator = max(float(time_accumulator), float(op['end_time']))
    
    def _update_instrument_states_from_schedule(self, schedule: List[Dict],
                                                instrument_instances: List[Dict]):
        """
        根据最终调度更新所有仪器状态
        
        Args:
            schedule: 最终调度列表
            instrument_instances: 仪器实例列表（会被更新）
        """
        for op in schedule:
            self._update_instrument_state_from_operation(op, instrument_instances)
    
    def generate_initial_schedule(self, operations: List[Dict], current_time: float):
        """使用优先规则生成初始调度"""
        if not operations:
            return []
        
        # 选择优先规则
        rule = random.choice(self.priority_rules)
        
        # 分离设置操作和执行操作
        setup_ops = [op for op in operations if op.get('setup_operation', False)]
        exec_ops = [op for op in operations if op.get('execution_operation', False)]
        
        # 对设置操作排序
        sorted_setup_ops = rule(setup_ops, current_time)
        
        # 安排执行操作在所有设置操作之后
        schedule = sorted_setup_ops.copy()
        
        # 为每个操作计算开始时间
        time_accumulator = float(current_time)  # 🆕 确保是浮点数
        instrument_last_time = {}
        
        for op in schedule:
            # 🆕 修复：确保time_cost是浮点数（防止类型错误）
            time_cost = op.get('time_cost', 0.0)
            if isinstance(time_cost, str):
                try:
                    time_cost = float(time_cost)
                except (ValueError, TypeError):
                    time_cost = 0.0
            else:
                time_cost = float(time_cost)
            op['time_cost'] = time_cost
            
            inst_id = op['instrument_id']
            
            if inst_id >= 0:  # 仪器特定操作
                last_time = instrument_last_time.get(inst_id, time_accumulator)
                # 🆕 修复：确保last_time和time_accumulator是浮点数
                last_time = float(last_time) if isinstance(last_time, (int, float)) else float(time_accumulator)
                time_accumulator = float(time_accumulator)
                op['start_time'] = max(last_time, time_accumulator)
                op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                op['end_time'] = float(op['end_time'])
                instrument_last_time[inst_id] = op['end_time']
            else:
                # 非仪器特定操作（如执行）
                op['start_time'] = float(time_accumulator)
                op['end_time'] = float(op['start_time']) + float(op['time_cost'])
                op['end_time'] = float(op['end_time'])
            
            time_accumulator = max(float(time_accumulator), float(op['end_time']))
        
        # 添加执行操作
        for exec_op in exec_ops:
            # 🆕 修复：确保exec_op的time_cost是浮点数
            exec_time_cost = exec_op.get('time_cost', 0.0)
            if isinstance(exec_time_cost, str):
                try:
                    exec_time_cost = float(exec_time_cost)
                except (ValueError, TypeError):
                    exec_time_cost = 0.0
            else:
                exec_time_cost = float(exec_time_cost)
            exec_op['time_cost'] = exec_time_cost
            
            exec_op['start_time'] = float(time_accumulator)
            exec_op['end_time'] = float(exec_op['start_time']) + float(exec_op['time_cost'])
            exec_op['end_time'] = float(exec_op['end_time'])
            schedule.append(exec_op)
            time_accumulator = float(exec_op['end_time'])
        
        return schedule
    
    def most_remaining_ops(self, operations, current_time):
        """最多剩余操作优先"""
        # 按测试ID分组，计算每个测试的剩余操作
        test_op_counts = {}
        for op in operations:
            test_id = op['test_id']
            test_op_counts[test_id] = test_op_counts.get(test_id, 0) + 1
        
        # 按剩余操作数排序
        return sorted(operations, 
                     key=lambda op: -test_op_counts.get(op['test_id'], 0))
    
    def earliest_start_time(self, operations, current_time):
        """最早开始时间优先"""
        # 🆕 修复：确保current_time是浮点数，并在排序时处理ready_time的类型
        current_time = float(current_time) if isinstance(current_time, (int, float)) else float(0.0)
        
        def get_ready_time(op):
            ready_time = op.get('ready_time', current_time)
            # 🆕 修复：确保ready_time是浮点数
            if isinstance(ready_time, str):
                try:
                    return float(ready_time)
                except (ValueError, TypeError):
                    return current_time
            else:
                return float(ready_time) if isinstance(ready_time, (int, float)) else current_time
        
        return sorted(operations, key=get_ready_time)
    
    def shortest_setup_time(self, operations, current_time):
        """最短设置时间优先"""
        return sorted(operations, key=lambda op: op.get('time_cost', 0.1))
    
    def highest_failure_rate(self, operations, current_time):
        """最高失败率优先"""
        # 这里需要测试项的失败率信息
        # 简化：随机排序
        random.shuffle(operations)
        return operations
    
    def simulated_annealing(self, init_schedule, operations, max_iter=500):
        """模拟退火优化"""
        if len(init_schedule) <= 1:
            return init_schedule
        
        current = init_schedule.copy()
        current_cost = self.calculate_makespan(current)
        # 🆕 修复：确保current_cost是浮点数
        current_cost = float(current_cost) if isinstance(current_cost, (int, float)) else float(0.0)
        
        best = current.copy()
        best_cost = float(current_cost)  # 🆕 确保是浮点数
        
        T = 1.0  # 初始温度
        T_min = 0.01
        alpha = 0.95  # 冷却率
        
        while T > T_min:
            for _ in range(50):  # 每个温度迭代次数
                # 生成邻域解
                neighbor = self.generate_neighbor(current, operations)
                neighbor_cost = self.calculate_makespan(neighbor)
                # 🆕 修复：确保neighbor_cost是浮点数
                neighbor_cost = float(neighbor_cost) if isinstance(neighbor_cost, (int, float)) else float(0.0)
                
                # 计算成本差
                # 🆕 修复：确保两个值都是浮点数
                delta = float(neighbor_cost) - float(current_cost)
                
                # 接受准则
                if delta < 0 or random.random() < np.exp(-delta / T):
                    current = neighbor
                    current_cost = neighbor_cost
                    
                    if current_cost < best_cost:
                        best = current.copy()
                        best_cost = current_cost
            
            T *= alpha  # 降温
        
        return best
    
    def generate_neighbor(self, schedule, operations):
        """生成邻域解"""
        if len(schedule) < 2:
            return schedule.copy()
        
        neighbor = schedule.copy()
        
        # 选择两个不同仪器的操作进行交换
        instrument_ops = {}
        for i, op in enumerate(neighbor):
            inst_id = op['instrument_id']
            if inst_id >= 0:
                if inst_id not in instrument_ops:
                    instrument_ops[inst_id] = []
                instrument_ops[inst_id].append(i)
        
        # 找到有多个操作的仪器
        valid_instruments = [inst_id for inst_id, ops in instrument_ops.items() 
                           if len(ops) >= 2]
        
        if valid_instruments:
            inst_id = random.choice(valid_instruments)
            i, j = random.sample(instrument_ops[inst_id], 2)
            neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
        
        return neighbor
    
    def calculate_makespan(self, schedule):
        """计算调度总时间"""
        if not schedule:
            return 0.0
        
        end_times = []
        for op in schedule:
            end_time = op.get('end_time', 0.0)
            # 🆕 修复：确保end_time是浮点数（可能是字符串）
            if isinstance(end_time, str):
                try:
                    end_time = float(end_time)
                except (ValueError, TypeError):
                    end_time = 0.0
            else:
                end_time = float(end_time)
            end_times.append(end_time)
        
        result = max(end_times) if end_times else 0.0
        # 🆕 修复：确保返回值是浮点数
        return float(result) if isinstance(result, (int, float)) else 0.0