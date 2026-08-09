"""
配置驱动的图构建器
"""
import torch
import numpy as np
from torch_geometric.data import Data
from typing import Dict, List, Tuple, Optional
from environment.config_loader import InstrumentConfigLoader


def _iter_constraint_id_pairs(raw_pairs) -> List[Tuple]:
    """跳过 YAML 中空的或格式错误的约束对（如 sequential: [[]]）。"""
    pairs: List[Tuple] = []
    for item in raw_pairs or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            pairs.append((item[0], item[1]))
    return pairs


class ConfigDrivenGraphBuilder:
    """配置驱动的图构建器 - 增强连续参数编码"""
    
    def _encode_instrument(self, instrument, current_time, previous_params=None):
        """编码仪器特征 - 增强版（根据建议：增强状态变化编码）"""
        features = []
        inst_type = instrument['type']
        current_params = instrument.get('current_parameters', {})
        
        # 1. 仪器类型特征
        type_features = self.instrument_loader.get_instrument_type_features(inst_type)
        features.extend(type_features.tolist())
        
        # 2. 🎯 当前参数编码（连续参数）
        param_features = self._encode_continuous_parameters(
            inst_type, current_params
        )
        features.extend(param_features)
        
        # 🆕 3. 参数变化特征（如果提供了previous_params，使状态变化更容易被网络捕捉）
        if previous_params is not None:
            # 计算参数变化
            has_param_change = float(current_params != previous_params)
            num_params_changed = 0.0
            total_change_distance = 0.0
            
            if previous_params:
                inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                param_configs = inst_config.get('parameters', {})
                
                for param_name, prev_value in previous_params.items():
                    if param_name in current_params:
                        curr_value = current_params[param_name]
                        if curr_value != prev_value:
                            num_params_changed += 1.0
                            # 🆕 修复：使用calculate_parameter_distance方法（正确处理字符串、枚举等类型）
                            if param_name in param_configs:
                                param_config = param_configs[param_name]
                                try:
                                    change_distance = self.instrument_loader.calculate_parameter_distance(
                                        param_config, prev_value, curr_value
                                    )
                                    total_change_distance += min(change_distance, 1.0)  # 已经是0-1范围
                                except (ValueError, TypeError):
                                    # 如果计算失败，使用简单的变化标志（1.0表示有变化）
                                    total_change_distance += 1.0
                            else:
                                # 没有参数配置，使用简单的变化标志
                                total_change_distance += 1.0
            
            features.extend([
                has_param_change,  # 是否有参数变化（0.0 或 1.0）
                num_params_changed / max(len(current_params), 1),  # 变化参数比例
                total_change_distance / max(num_params_changed, 1) if num_params_changed > 0 else 0.0,  # 平均变化距离
            ])
        else:
            # 没有历史，填充零
            features.extend([0.0, 0.0, 0.0])
        
        # 4. 运行状态特征（增强版）
        features.extend([
            float(instrument.get('is_busy', False)),
            (current_time - instrument.get('last_used_time', 0.0)) / 3600.0,
            instrument.get('temperature', 25.0) / 100.0,
            instrument.get('stability_score', 1.0),  # 参数稳定性
            float(len(current_params) > 0),  # 是否有参数设置
        ])
        
        # 填充或截断到目标维度
        if len(features) < self.config.GNN_INPUT_DIM:
            features.extend([0.0] * (self.config.GNN_INPUT_DIM - len(features)))
        elif len(features) > self.config.GNN_INPUT_DIM:
            features = features[:self.config.GNN_INPUT_DIM]
        
        return torch.tensor(features, dtype=torch.float32)
    
    def _encode_param_type(self, param_config: Dict) -> List[float]:
        """编码参数类型信息（使模型能区分不同参数）"""
        param_type = param_config.get('type', 'float')  # float, enum, bool, int
        encoding = param_config.get('encoding', 'linear')  # linear, log, onehot
        
        # 参数类型one-hot编码
        type_onehot = [0.0] * 4
        type_mapping = {'float': 0, 'int': 1, 'enum': 2, 'bool': 3}
        type_idx = type_mapping.get(param_type, 0)
        type_onehot[type_idx] = 1.0
        
        # 编码方式one-hot编码
        encoding_onehot = [0.0] * 3
        encoding_mapping = {'linear': 0, 'log': 1, 'onehot': 2}
        encoding_idx = encoding_mapping.get(encoding, 0)
        encoding_onehot[encoding_idx] = 1.0
        
        # 参数重要性（如果有配置）
        importance = param_config.get('importance', 0.5)
        
        # 返回：类型特征(4) + 编码特征(3) + 重要性(1) = 8维
        return type_onehot + encoding_onehot + [importance]
    
    def _encode_param_name(self, inst_type: str, param_name: str) -> List[float]:
        """编码参数名称（使模型能区分不同参数名称，结合仪器类型）"""
        # 使用参数名称和仪器类型生成稳定的特征
        name_key = f"{inst_type}_{param_name}"
        
        # 使用哈希值生成稳定的特征（确保相同参数总是得到相同特征）
        name_hash = abs(hash(name_key)) % 10000
        
        # 生成3维特征
        return [
            (name_hash % 100) / 100.0,              # 哈希特征1 (0-1)
            ((name_hash // 100) % 10) / 10.0,       # 哈希特征2 (0-1)
            min(len(param_name) / 30.0, 1.0),      # 名称长度归一化 (0-1)
        ]
    
    def _encode_continuous_parameters(self, inst_type: str, 
                                    current_params: Dict) -> List[float]:
        """编码连续参数（增强版：明确区分不同仪器的参数）"""
        features = []
        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
        param_configs = inst_config.get('parameters', {})
        
        if not param_configs:
            # 如果没有参数配置，返回空特征
            return [0.0] * 25  # 增加默认维度以适应新特征
        
        # 🆕 获取仪器类型ID（使参数知道它属于哪个仪器类型）
        all_types = list(self.instrument_loader.instrument_types.keys())
        inst_type_idx = all_types.index(inst_type) if inst_type in all_types else 0
        inst_type_id = inst_type_idx / max(len(all_types), 1)  # 归一化仪器类型ID
        
        param_stats = {
            'total_distance': 0.0,
            'max_distance': 0.0,
            'num_changes': 0,
            'log_changes': 0.0,
            'major_changes': 0
        }
        
        # 🆕 固定参数顺序（确保每个参数的位置一致，但不使用位置ID）
        param_names = sorted(param_configs.keys())
        
        # 编码每个参数（包含仪器类型和参数标识，但不包含位置ID）
        for param_name in param_names:
            param_config = param_configs[param_name]
            
            # 获取当前值
            if param_name in current_params:
                value = current_params[param_name]
            else:
                value = param_config.get('default', 0.0)
            
            # 1. 🆕 仪器类型ID（使参数知道它属于哪个仪器类型）
            # 2. 🆕 参数名称特征（使模型能区分不同参数名称，基于仪器类型+参数名称，稳定且唯一）
            param_name_features = self._encode_param_name(inst_type, param_name)
            
            # 3. 参数类型特征（使模型能区分参数类型和编码方式）
            param_type_features = self._encode_param_type(param_config)
            
            # 4. 参数值编码（原有的值编码）
            param_value_features = self.instrument_loader.encode_parameter(
                param_config, value
            )
            
            # 5. 组合特征：[仪器类型ID(1) + 名称特征(3) + 类型特征(8) + 值特征(3-4)]
            # 注意：移除了位置ID，因为参数名称特征已经能够唯一标识参数，且不受参数顺序变化影响
            features.extend([
                inst_type_id,           # 🆕 1维：仪器类型标识
            ])
            features.extend(param_name_features)  # 🆕 3维：参数名称特征（稳定且唯一）
            features.extend(param_type_features)  # 8维：类型和编码方式
            features.extend(param_value_features)  # 3-4维：参数值特征
            
            # 统计信息（用于全局特征）
            if len(param_value_features) >= 3:
                param_stats['total_distance'] += param_value_features[0]  # 归一化值作为距离
                param_stats['max_distance'] = max(param_stats['max_distance'], 
                                                 param_value_features[0])
                if param_value_features[0] > 0.1:  # 显著偏离默认值
                    param_stats['num_changes'] += 1
        
        # 添加全局参数统计特征
        features.extend([
            param_stats['total_distance'] / max(len(param_configs), 1),
            param_stats['max_distance'],
            param_stats['num_changes'] / max(len(param_configs), 1),
            len(current_params) / max(len(param_configs), 1),  # 已设置参数比例
            1.0 if param_stats['num_changes'] > 0 else 0.0,    # 是否有变化
        ])
        
        return features
    
    def _encode_test_item(self, test_item, instrument_instances, 
                         is_completed, current_time, completed_tests=None, completion_history=None):
        """编码测试项特征 - 增强版（根据建议：增强完成状态编码）"""
        features = []
        
        # 🆕 增强完成状态编码（使状态变化更容易被网络捕捉）
        completion_status = float(is_completed)
        completion_order = 0.0  # 完成顺序（归一化到0-1）
        completion_time_ratio = 0.0  # 完成时间比例（归一化到0-1）
        
        if is_completed and completed_tests is not None:
            # 如果是已完成的测试项，计算完成顺序
            test_id = test_item.get('id')
            if test_id in completed_tests:
                completion_order = (completed_tests.index(test_id) + 1) / max(len(completed_tests), 1)
            
            # 计算完成时间比例
            if completion_history is not None and test_id in completion_history:
                completion_time = completion_history[test_id]
                completion_time_ratio = min(completion_time / max(current_time, 1.0), 1.0)
        
        # 1. 基本特征（增强版）
        features.extend([
            test_item.get('fail_rate', 0.01),
            test_item.get('execution', {}).get('measurement_time', 1.0) / 10.0,
            completion_status,  # 0.0 或 1.0（是否完成）
            completion_order,   # 0.0-1.0（完成顺序，第几个完成）
            completion_time_ratio,  # 0.0-1.0（完成时间比例）
            test_item.get('priority', 1) / 5.0,
        ])
        
        # 2. 测试类型编码
        type_one_hot = self._encode_test_type(test_item.get('type', 'other'))
        features.extend(type_one_hot)
        
        # 3. 🎯 参数需求特征（测前需求）
        param_demand_features = self._encode_parameter_demands(
            test_item, instrument_instances
        )
        features.extend(param_demand_features)
        
        # 4. 🆕 测后状态特征（前瞻信息）
        resulting_features = self._encode_resulting_parameters(
            test_item, instrument_instances
        )
        features.extend(resulting_features)
        
        # 5. 状态切换成本预估（基于参数距离）
        setup_cost = self._estimate_parameter_setup_cost(
            test_item, instrument_instances
        )
        features.append(setup_cost)
        
        # 6. 依赖特征
        deps = test_item.get('dependencies', [])
        features.append(len(deps) / 5.0)
        
        # 填充到目标维度
        if len(features) < self.test_feature_dim:
            features.extend([0.0] * (self.test_feature_dim - len(features)))
        elif len(features) > self.test_feature_dim:
            features = features[:self.test_feature_dim]
        
        return torch.tensor(features, dtype=torch.float32)
    
    def _encode_parameter_demands(self, test_item, instrument_instances) -> List[float]:
        """编码测试项的参数需求（仅支持required_parameters）"""
        features = []
        requirements = test_item.get('instrument_requirements', [])
        
        if not requirements:
            return [0.0] * 10
        
        total_param_distance = 0.0
        max_param_distance = 0.0
        num_params = 0
        complexity_score = 0.0
        
        for req in requirements:
            inst_id = req.get('instrument_id')
            if inst_id >= len(instrument_instances):
                continue
                
            inst = instrument_instances[inst_id]
            inst_type = inst['type']
            inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
            
            current_params = inst.get('current_parameters', {})
            required_params = req.get('required_parameters', {})
            
            if required_params:
                for param_name, target_value in required_params.items():
                    if param_name in inst_config.get('parameters', {}):
                        param_config = inst_config['parameters'][param_name]
                        
                        # 获取当前值
                        current_value = current_params.get(
                            param_name, 
                            param_config.get('default', 0.0)
                        )
                        
                        # 计算参数距离
                        distance = self.instrument_loader.calculate_parameter_distance(
                            param_config, current_value, target_value
                        )
                        
                        total_param_distance += distance
                        max_param_distance = max(max_param_distance, distance)
                        num_params += 1
                        
                        # 复杂度评分（距离越大，复杂度越高）
                        complexity_score += distance * param_config.get('importance', 0.5)
        
        # 生成需求特征
        features.extend([
            total_param_distance / max(num_params, 1) if num_params > 0 else 0.0,  # 平均距离
            max_param_distance,                         # 最大距离
            complexity_score / max(num_params, 1) if num_params > 0 else 0.0,      # 平均复杂度
            num_params / 10.0,                          # 参数数量
            len(requirements) / 5.0,                    # 仪器数量
        ])
        
        # 添加其他统计特征（保持长度一致）
        features.extend([0.0] * 5)
        
        return features
    
    def _encode_resulting_parameters(self, test_item, instrument_instances) -> List[float]:
        """
        编码测试项的测后状态（resulting_parameters）
        
        测后状态表示测试项完成后，仪器将处于的确定状态。
        这为模型提供前瞻信息，帮助预测未来状态。
        """
        features = []
        requirements = test_item.get('instrument_requirements', [])
        
        if not requirements:
            return [0.0] * 10
        
        total_resulting_distance = 0.0
        max_resulting_distance = 0.0
        num_resulting_params = 0
        resulting_complexity = 0.0
        has_resulting_state = 0.0  # 是否有明确的测后状态
        
        for req in requirements:
            inst_id = req.get('instrument_id')
            if inst_id >= len(instrument_instances):
                continue
                
            inst = instrument_instances[inst_id]
            inst_type = inst['type']
            inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
            
            current_params = inst.get('current_parameters', {})
            
            # 🆕 优先使用 resulting_parameters，如果没有则使用 required_parameters
            if 'resulting_parameters' in req:
                resulting_params = req['resulting_parameters']
                has_resulting_state = 1.0  # 有明确的测后状态
            elif 'required_parameters' in req:
                # 如果没有测后状态，假设测后状态等于测前需求（默认行为）
                resulting_params = req['required_parameters']
            else:
                continue
            
            if resulting_params:
                for param_name, resulting_value in resulting_params.items():
                    if param_name in inst_config.get('parameters', {}):
                        param_config = inst_config['parameters'][param_name]
                        
                        # 获取当前值
                        current_value = current_params.get(
                            param_name, 
                            param_config.get('default', 0.0)
                        )
                        
                        # 计算测后状态与当前状态的距离（前瞻信息）
                        distance = self.instrument_loader.calculate_parameter_distance(
                            param_config, current_value, resulting_value
                        )
                        
                        total_resulting_distance += distance
                        max_resulting_distance = max(max_resulting_distance, distance)
                        num_resulting_params += 1
                        
                        # 复杂度评分
                        resulting_complexity += distance * param_config.get('importance', 0.5)
        
        # 生成测后状态特征
        features.extend([
            total_resulting_distance / max(num_resulting_params, 1) if num_resulting_params > 0 else 0.0,  # 平均距离
            max_resulting_distance,                         # 最大距离
            resulting_complexity / max(num_resulting_params, 1) if num_resulting_params > 0 else 0.0,  # 平均复杂度
            num_resulting_params / 10.0,                    # 参数数量
            has_resulting_state,                           # 是否有明确的测后状态
        ])
        
        # 添加其他统计特征（保持长度一致）
        features.extend([0.0] * 5)
        
        return features
    
    def _estimate_parameter_setup_cost(self, test_item, instrument_instances) -> float:
        """基于参数距离估计设置成本（仅支持required_parameters）"""
        total_cost = 0.0
        requirements = test_item.get('instrument_requirements', [])
        
        for req in requirements:
            inst_id = req.get('instrument_id')
            if inst_id >= len(instrument_instances):
                continue
                
            inst = instrument_instances[inst_id]
            inst_type = inst['type']
            inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
            
            current_params = inst.get('current_parameters', {})
            required_params = req.get('required_parameters', {})
            
            if required_params:
                for param_name, target_value in required_params.items():
                    if param_name in inst_config.get('parameters', {}):
                        param_config = inst_config['parameters'][param_name]
                        
                        current_value = current_params.get(
                            param_name, 
                            param_config.get('default', 0.0)
                        )
                        
                        # 参数距离
                        distance = self.instrument_loader.calculate_parameter_distance(
                            param_config, current_value, target_value
                        )
                        
                        # 基础成本 + 距离相关成本
                        base_cost = 0.1
                        distance_cost = distance * 0.3
                        total_cost += base_cost + distance_cost
        
        return min(total_cost, 2.0)  # 限制最大成本
    
    def _compute_use_edge_feature(self, test_item, requirement, instrument):
        """计算使用边的特征 - 增强版（基于参数）"""
        inst_type = instrument['type']
        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
        
        current_params = instrument.get('current_parameters', {})
        required_params = requirement.get('required_parameters', {})
        
        # 计算参数统计
        total_distance = 0.0
        max_distance = 0.0
        num_params_changed = 0
        has_major_change = 0.0
        has_log_change = 0.0  # 🆕 是否有对数尺度变化
        
        if required_params:
            for param_name, target_value in required_params.items():
                if param_name in inst_config.get('parameters', {}):
                    param_config = inst_config['parameters'][param_name]
                    
                    current_value = current_params.get(
                        param_name, 
                        param_config.get('default', 0.0)
                    )
                    
                    # 计算距离
                    distance = self.instrument_loader.calculate_parameter_distance(
                        param_config, current_value, target_value
                    )
                    
                    total_distance += distance
                    max_distance = max(max_distance, distance)
                    
                    if distance > 0.01:
                        num_params_changed += 1
                        
                        if distance > 0.3:
                            has_major_change = 1.0
                        
                        # 检查是否是对数参数的大变化
                        if param_config.get('encoding') == 'log' and distance > 0.5:
                            has_log_change = 1.0
        
        # 预估设置时间（基于参数距离）
        if required_params:
            estimated_time = 0.2 + total_distance * 0.5  # 基础时间 + 距离相关时间
            num_params = len(required_params)
        else:
            # 如果没有参数，使用默认时间
            estimated_time = 0.2
            num_params = 1
        
        return torch.tensor([
            total_distance / max(num_params, 1),  # 平均参数距离
            max_distance,                                   # 最大参数距离
            num_params_changed / max(num_params, 1),  # 变化比例
            has_major_change,                               # 重大变化标志
            has_log_change,                                 # 🆕 对数变化标志
            estimated_time                                  # 预估时间
        ], dtype=torch.float32)

    def _compose_edge_feature(self, edge_type: str, numeric_feature: torch.Tensor = None) -> torch.Tensor:
        """
        统一构造边特征：
        [type_onehot(5), numeric(6)] -> 默认总维度 11（受 config.EDGE_FEATURE_DIM 控制）
        type 顺序：uses / sequential / binding / adjacent / fixed_position
        """
        type_to_idx = {
            'uses': 0,
            'sequential': 1,
            'binding': 2,
            'adjacent': 3,
            'fixed_position': 4,
        }

        feat = torch.zeros(self.edge_feature_dim, dtype=torch.float32)
        type_dim = 5
        numeric_dim = 6

        # 1) 类型 one-hot（前5维）
        t_idx = type_to_idx.get(edge_type, None)
        if t_idx is not None and t_idx < min(type_dim, self.edge_feature_dim):
            feat[t_idx] = 1.0

        # 2) 数值特征（后6维，仅 uses 边通常非零）
        if numeric_feature is None:
            numeric_feature = torch.zeros(numeric_dim, dtype=torch.float32)
        else:
            numeric_feature = numeric_feature.to(dtype=torch.float32).flatten()
            if numeric_feature.numel() < numeric_dim:
                pad = torch.zeros(numeric_dim - numeric_feature.numel(), dtype=torch.float32)
                numeric_feature = torch.cat([numeric_feature, pad], dim=0)
            elif numeric_feature.numel() > numeric_dim:
                numeric_feature = numeric_feature[:numeric_dim]

        numeric_start = type_dim
        numeric_end = min(self.edge_feature_dim, numeric_start + numeric_dim)
        if numeric_end > numeric_start:
            feat[numeric_start:numeric_end] = numeric_feature[:numeric_end - numeric_start]

        return feat
    
    def __init__(self, config, instrument_config_path: str):
        """初始化图构建器"""
        self.config = config
        self.instrument_loader = InstrumentConfigLoader(instrument_config_path)
        
        # 特征维度配置
        self.test_feature_dim = config.GNN_INPUT_DIM
        self.inst_feature_dim = config.GNN_INPUT_DIM
        self.edge_feature_dim = int(getattr(config, 'EDGE_FEATURE_DIM', 11))
    
    def build_graph_from_config(self, test_suite_config: Dict, 
                               completed_tests: List[int] = None,
                               current_time: float = 0.0) -> Tuple[Data, Dict]:
        """
        从配置构建图
        
        Args:
            test_suite_config: 测试套件配置
            completed_tests: 已完成的测试项ID列表
            current_time: 当前时间
            
        Returns:
            data: 图数据
            meta_info: 元信息
        """
        if completed_tests is None:
            completed_tests = []
        
        test_items = test_suite_config['test_items']
        # memory 第 i 列对应 env.test_items[i]（与当前 test_items 顺序一致）
        temp_index_to_id = {idx: test_item.get('id', idx) for idx, test_item in enumerate(test_items)}
        completed_test_ids = [temp_index_to_id.get(idx, idx) for idx in completed_tests]

        instrument_instances = test_suite_config['instrument_instances']
        
        num_tests = len(test_items)
        num_instruments = len(instrument_instances)
        num_nodes = num_tests + num_instruments
        
        # 1. 构建节点特征（传入状态历史）
        previous_params = test_suite_config.get('previous_params', {})
        completion_history = test_suite_config.get('completion_history', {})
        node_features, node_info = self._build_node_features(
            test_items, instrument_instances, completed_test_ids, current_time,  # 🔧 使用completed_test_ids
            previous_params=previous_params, completion_history=completion_history
        )
        
        # 2. 构建边和边特征
        edge_index, edge_attr, edge_info = self._build_edges(
            test_items, instrument_instances, test_suite_config.get('constraints', {}),
            completed_test_ids, num_tests  # 🔧 使用completed_test_ids
        )
        
        # 3. 节点类型标签
        node_type = torch.cat([
            torch.zeros(num_tests, dtype=torch.long),      # 测试项节点: 0
            torch.ones(num_instruments, dtype=torch.long)  # 仪器节点: 1
        ])
        
        # 4. 创建Data对象
        data = Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            node_type=node_type,
            num_nodes=num_nodes,
            num_tests=num_tests,
            num_instruments=num_instruments
        )
        
        # 🆕 将node_info存储在data对象中，以便GNN编码器排序时同步更新
        # 注意：PyG的Data对象可以存储任意自定义属性
        data.node_info = node_info
        
        # 5. 元信息
        meta_info = {
            'node_info': node_info,
            'edge_info': edge_info,
            'test_items': test_items,
            'instrument_instances': instrument_instances,
            'completed_tests': completed_tests,
            'current_time': current_time,
        }
        
        return data, meta_info
    
    def _build_node_features(self, test_items, instrument_instances, 
                            completed_tests, current_time, 
                            previous_params=None, completion_history=None):
        """构建节点特征（根据建议：增强状态变化编码）"""
        node_features_list = []
        node_info = []
        
        if previous_params is None:
            previous_params = {}
        if completion_history is None:
            completion_history = {}
        
        # 测试项节点特征
        for i, test_item in enumerate(test_items):
            # 🔧 修复：completed_tests现在包含的是ID，而不是索引
            # 检查当前测试项的ID是否在completed_tests中
            test_item_id = test_item.get('id', i)
            is_completed = test_item_id in completed_tests  # 🔧 检查ID是否在completed_tests中
            
            features = self._encode_test_item(
                test_item, instrument_instances, 
                is_completed, current_time,  # 🔧 使用is_completed
                completed_tests=completed_tests if isinstance(completed_tests, list) else None,
                completion_history=completion_history
            )
            node_features_list.append(features)
            
            node_info.append({
                'id': test_item['id'],
                'name': test_item.get('name', f'Test_{i}'),
                'type': 'test_item',
                'original_idx': i
            })
        
        # 仪器节点特征（传入历史参数）
        for i, inst in enumerate(instrument_instances):
            inst_id = inst.get('id', i)
            prev_params = previous_params.get(inst_id, None)
            features = self._encode_instrument(inst, current_time, previous_params=prev_params)
            node_features_list.append(features)
            
            node_info.append({
                'id': inst['id'],
                'name': inst.get('name', f'Instrument_{i}'),
                'type': 'instrument',
                'inst_type': inst['type'],
                'original_idx': i
            })
        
        node_features = torch.stack(node_features_list)
        return node_features, node_info
    
    def _encode_test_type(self, test_type):
        """编码测试类型"""
        type_mapping = {
            'power': 0, 'voltage': 1, 'current': 2,
            'timing': 3, 'frequency': 4, 'protection': 5,
            'signal': 6, 'other': 7
        }
        one_hot = [0] * 8
        idx = type_mapping.get(test_type.lower() if isinstance(test_type, str) else 'other', 7)
        one_hot[idx] = 1
        return one_hot
    
    def _build_edges(self, test_items, instrument_instances, constraints, 
                    completed_tests, num_tests):
        """构建边"""
        edges = []
        edge_attrs = []
        edge_info = []
        
        # 1. 测试项-仪器边（使用关系）
        for test_idx, test_item in enumerate(test_items):
            # 🔧 修复：completed_tests现在包含的是ID，而不是索引
            # 检查当前测试项的ID是否在completed_tests中
            test_item_id = test_item.get('id', test_idx)
            if test_item_id in completed_tests:  # 🔧 检查ID是否在completed_tests中
                continue
            
            # 收集所有使用的仪器ID（去重）
            used_instruments = set()
            
            # 1.1 从 instrument_requirements 中提取
            for req in test_item.get('instrument_requirements', []):
                inst_id = req.get('instrument_id')
                # 检查 inst_id 是否为有效整数（不是 None）
                if inst_id is not None and isinstance(inst_id, (int, float)) and inst_id < len(instrument_instances):
                    used_instruments.add(int(inst_id))
            
            # 1.2 从 stages 中提取（包括 setup_operations 和 marker_operation）
            stages = test_item.get('stages', [])
            for stage in stages:
                # 从 setup_operations 中提取
                for setup_op in stage.get('setup_operations', []):
                    inst_id = setup_op.get('instrument_id')
                    if inst_id is not None and isinstance(inst_id, (int, float)) and inst_id < len(instrument_instances):
                        used_instruments.add(int(inst_id))
                
                # 从 marker_operation 中提取
                marker_op = stage.get('marker_operation', {})
                if marker_op:
                    inst_id = marker_op.get('instrument_id')
                    if inst_id is not None and isinstance(inst_id, (int, float)) and inst_id < len(instrument_instances):
                        used_instruments.add(int(inst_id))
            
            # 1.3 为每个使用的仪器创建边
            for inst_id in used_instruments:
                inst_idx = num_tests + inst_id
                
                # 检查边是否已存在（避免重复）
                if [test_idx, inst_idx] not in edges:
                    edges.append([test_idx, inst_idx])
                    
                    # 尝试从 instrument_requirements 中获取对应的 req 来计算边特征
                    req = None
                    for r in test_item.get('instrument_requirements', []):
                        if r.get('instrument_id') == inst_id:
                            req = r
                            break
                    
                    # 如果有对应的 req，使用它计算边特征；否则使用默认特征
                    if req is not None:
                        use_numeric_feature = self._compute_use_edge_feature(
                            test_item, req, instrument_instances[inst_id]
                        )
                        edge_feature = self._compose_edge_feature('uses', use_numeric_feature)
                    else:
                        # 对于没有在 instrument_requirements 中声明的仪器（如万用表、示波器）
                        # 使用默认 uses 类型 + 全零数值特征
                        edge_feature = self._compose_edge_feature('uses')
                    
                    edge_attrs.append(edge_feature)
                    
                    edge_info.append({
                        'type': 'uses',
                        'from': test_idx,
                        'to': inst_idx,
                        'test_id': test_item['id'],
                        'instrument_id': inst_id
                    })
        
        # 2. 约束边：由 TRAIN_CONSTRAINT_MODE 决定是否加载 constraints
        # 仍可能传入非空 constraints，此时须建约束边以与 data.mask / GNN 一致。
        _yaml_cons = constraints if isinstance(constraints, dict) else {}
        from utils.train_constraint_mode import train_env_constraints_enabled

        _cons_from_config = train_env_constraints_enabled(self.config)
        _cons_from_dict = any(
            bool(_yaml_cons.get(k))
            for k in ('sequential', 'adjacent', 'bindings', 'fixed_position')
        )
        if _cons_from_config or _cons_from_dict:
            # 顺序约束
            for src_id, dst_id in _iter_constraint_id_pairs(_yaml_cons.get('sequential', [])):
                src_idx = self._find_test_index(test_items, src_id)
                dst_idx = self._find_test_index(test_items, dst_id)
                
                if src_idx is not None and dst_idx is not None:
                    edges.append([src_idx, dst_idx])
                    edge_attrs.append(self._compose_edge_feature('sequential'))
                    edge_info.append({
                        'type': 'sequential',
                        'from': src_idx,
                        'to': dst_idx
                    })
            
            # 绑定约束（双向边）
            for test1_id, test2_id in _iter_constraint_id_pairs(_yaml_cons.get('bindings', [])):
                idx1 = self._find_test_index(test_items, test1_id)
                idx2 = self._find_test_index(test_items, test2_id)
                
                if idx1 is not None and idx2 is not None:
                    # 双向边
                    edges.append([idx1, idx2])
                    edges.append([idx2, idx1])
                    
                    bind_feature = self._compose_edge_feature('binding')
                    edge_attrs.extend([bind_feature, bind_feature])
                    
                    edge_info.extend([
                        {'type': 'binding', 'from': idx1, 'to': idx2},
                        {'type': 'binding', 'from': idx2, 'to': idx1}
                    ])
            
            # 紧邻约束边（before → after，表示 after 必须紧跟 before 执行）
            adj_feature = self._compose_edge_feature('adjacent')
            for ac in _yaml_cons.get('adjacent', []):
                before_id = ac.get('before')
                after_id = ac.get('after')
                before_idx = self._find_test_index(test_items, before_id)
                after_idx = self._find_test_index(test_items, after_id)
                if before_idx is not None and after_idx is not None:
                    edges.append([before_idx, after_idx])
                    edge_attrs.append(adj_feature)
                    edge_info.append({
                        'type': 'adjacent',
                        'from': before_idx, 'to': after_idx
                    })

            # 固定位置约束边（first/last 转换为方向性约束，帮助 GNN 理解位置语义）
            for fc in _yaml_cons.get('fixed_position', []):
                test_id = fc.get('test_id')
                position = fc.get('position')
                target_idx = self._find_test_index(test_items, test_id)
                if target_idx is None:
                    continue

                fp_feature = self._compose_edge_feature('fixed_position')

                if position == 'first':
                    for other_idx in range(num_tests):
                        if other_idx != target_idx:
                            edges.append([target_idx, other_idx])
                            edge_attrs.append(fp_feature)
                            edge_info.append({
                                'type': 'fixed_position', 'position': 'first',
                                'from': target_idx, 'to': other_idx
                            })
                elif position == 'last':
                    for other_idx in range(num_tests):
                        if other_idx != target_idx:
                            edges.append([other_idx, target_idx])
                            edge_attrs.append(fp_feature)
                            edge_info.append({
                                'type': 'fixed_position', 'position': 'last',
                                'from': other_idx, 'to': target_idx
                            })

        # 转换为张量
        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            edge_attr = torch.stack(edge_attrs) if edge_attrs else torch.empty((0, self.edge_feature_dim))
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, self.edge_feature_dim))
        
        return edge_index, edge_attr, edge_info
    
    
    def _find_test_index(self, test_items, test_id):
        """根据ID查找测试项索引"""
        for idx, test in enumerate(test_items):
            if test['id'] == test_id:
                return idx
        return None
    
    def create_mask(self, test_items, constraints, completed_tests):
        """创建可用测试项掩码"""
        num_tests = len(test_items)
        mask = torch.ones(num_tests, dtype=torch.bool)
        
        # 🔧 修复：completed_tests现在包含的是ID，需要找到对应的索引
        for test_id in completed_tests:
            for idx, test_item in enumerate(test_items):
                if test_item.get('id') == test_id:
                    if idx < num_tests:
                        mask[idx] = False
                    break
        
        # 约束未满足的测试项不可用
        sequential_constraints = constraints.get('sequential', [])
        for src_id, dst_id in sequential_constraints:
            if src_id not in completed_tests:
                for idx, test_item in enumerate(test_items):
                    if test_item.get('id') == dst_id:
                        if idx < num_tests:
                            mask[idx] = False
                        break

        # 记录“本步必须选择”的候选（由紧邻/绑定触发）
        forced_indices = set()

        # 紧邻约束：after 必须紧跟 before 执行
        adjacent_constraints = constraints.get('adjacent', [])
        if adjacent_constraints and completed_tests:
            last_completed_id = completed_tests[-1]
            for ac in adjacent_constraints:
                before_id = ac.get('before')
                after_id = ac.get('after')
                if before_id is None or after_id is None:
                    continue
                # before 尚未完成 → after 不可选（隐含 sequential）
                if before_id not in completed_tests:
                    after_idx = self._find_test_index(test_items, after_id)
                    if after_idx is not None:
                        mask[after_idx] = False
                # 上一步刚完成 before → 本步必须选 after
                elif before_id == last_completed_id and after_id not in completed_tests:
                    after_idx = self._find_test_index(test_items, after_id)
                    if after_idx is not None and mask[after_idx]:
                        forced_indices.add(after_idx)

        # 绑定约束：A 与 B 必须相邻（无方向）
        # 当上一步是 A（或 B）且另一方尚未完成时，本步必须选择另一方
        binding_constraints = constraints.get('bindings', [])
        if binding_constraints and completed_tests:
            last_completed_id = completed_tests[-1]
            completed_set = set(completed_tests)
            for test1_id, test2_id in binding_constraints:
                # last = test1 且 test2 未完成 -> 强制 test2
                if last_completed_id == test1_id and test2_id not in completed_set:
                    test2_idx = self._find_test_index(test_items, test2_id)
                    if test2_idx is not None and mask[test2_idx]:
                        forced_indices.add(test2_idx)

                # last = test2 且 test1 未完成 -> 强制 test1
                if last_completed_id == test2_id and test1_id not in completed_set:
                    test1_idx = self._find_test_index(test_items, test1_id)
                    if test1_idx is not None and mask[test1_idx]:
                        forced_indices.add(test1_idx)

        # 固定位置约束
        fixed_position_constraints = constraints.get('fixed_position', [])
        if fixed_position_constraints:
            current_step = len(completed_tests)
            pinned_idx = None

            for fc in fixed_position_constraints:
                test_id = fc.get('test_id')
                position = fc.get('position')
                target_idx = self._find_test_index(test_items, test_id)
                if target_idx is None:
                    continue

                actual_pos = position
                if position == 'first':
                    actual_pos = 0
                elif position == 'last':
                    actual_pos = num_tests - 1

                if isinstance(actual_pos, int):
                    if current_step == actual_pos:
                        if mask[target_idx]:
                            pinned_idx = target_idx
                    else:
                        mask[target_idx] = False

            if pinned_idx is not None:
                pinned_mask = torch.zeros(num_tests, dtype=torch.bool)
                pinned_mask[pinned_idx] = True
                mask = mask & pinned_mask

        # 最终应用“本步必须选择”掩码（与 fixed_position 结果取交）
        if forced_indices:
            forced_mask = torch.zeros(num_tests, dtype=torch.bool)
            for idx in forced_indices:
                if 0 <= idx < num_tests and mask[idx]:
                    forced_mask[idx] = True
            if forced_mask.any():
                mask = mask & forced_mask
        
        return mask