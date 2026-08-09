"""
配置文件加载器 - 读取和管理仪器配置
"""
import yaml
import torch
import numpy as np
from typing import Dict, List, Any, Tuple
import os

class InstrumentConfigLoader:
    """仪器配置文件加载器"""
    
    def __init__(self, config_path: str):
        """
        初始化配置加载器
        
        Args:
            config_path: 仪器配置文件路径
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"仪器配置文件不存在: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.instrument_types = self.config['instruments']
        self.global_config = self.config.get('global', {})
        
        # 缓存编码
        self._operation_times_cache = {}
        self.param_encoders = {
            'linear': self._encode_linear,
            'log': self._encode_log,
            'onehot': self._encode_onehot
        }
        
        # 初始化编码
        self._initialize_encodings()
    
    def _initialize_encodings(self):
        """初始化编码缓存"""
        for inst_type in self.instrument_types:
            # 缓存操作时间
            self._cache_operation_times(inst_type)
    
    def _cache_operation_times(self, inst_type: str):
        """缓存操作时间"""
        if inst_type not in self._operation_times_cache:
            inst_config = self.instrument_types[inst_type]
            op_times = {}
            
            for op_name, op_config in inst_config.get('operations', {}).items():
                op_times[op_name] = op_config.get('time_cost', 0.1)
            
            self._operation_times_cache[inst_type] = op_times
    
    def get_instrument_type_features(self, inst_type: str) -> torch.Tensor:
        """获取仪器类型特征向量"""
        features = []
        
        # 仪器类型one-hot编码
        all_types = list(self.instrument_types.keys())
        type_one_hot = [0] * len(all_types)
        if inst_type in all_types:
            type_one_hot[all_types.index(inst_type)] = 1
        features.extend(type_one_hot)
        
        # 仪器参数维度特征
        inst_config = self.instrument_types.get(inst_type, {})
        num_params = len(inst_config.get('parameters', {}))
        num_operations = len(inst_config.get('operations', {}))
        
        features.extend([
            num_params / 10.0,      # 归一化
            num_operations / 15.0
        ])
        
        return torch.tensor(features, dtype=torch.float32)
    
    def get_operation_time(self, inst_type: str, operation_name: str) -> float:
        """获取操作时间"""
        return self._operation_times_cache.get(inst_type, {}).get(operation_name, 0.1)
    def encode_parameter(self, param_config: Dict, value) -> List[float]:
        """编码单个参数值（返回特征向量）"""
        param_type = param_config.get('type', 'float')
        encoding = param_config.get('encoding', 'linear')
        
        if encoding in self.param_encoders:
            return self.param_encoders[encoding](param_config, value)
        else:
            return self._encode_linear(param_config, value)
    
    def _encode_linear(self, param_config: Dict, value) -> List[float]:
        """线性编码"""
        min_val = float(param_config.get('min', 0.0))
        max_val = float(param_config.get('max', 1.0))
        value_f = float(value)
        
        if max_val > min_val:
            norm_value = (value_f - min_val) / (max_val - min_val)
        else:
            norm_value = 0.0
        
        # 🆕 返回3个特征：归一化值、原始值（缩放）、变化标志
        return [
            norm_value,                          # 归一化值
            value_f / max(abs(max_val), 1.0),  # 缩放原始值
            1.0 if norm_value > 0.5 else 0.0    # 是否在高端
        ]
    
    def _encode_log(self, param_config: Dict, value) -> List[float]:
        """对数编码（用于跨度大的参数）"""
        min_val = float(param_config.get('min', 0.001))
        max_val = float(param_config.get('max', 1.0))
        value_f = float(value)
        
        # 对数归一化
        if value_f > 0 and max_val > min_val:
            log_min = np.log10(max(min_val, 1e-10))
            log_max = np.log10(max_val)
            log_value = np.log10(value_f)
            norm_value = (log_value - log_min) / (log_max - log_min)
        else:
            norm_value = 0.0
        
        # 🆕 返回4个特征
        return [
            norm_value,                          # 对数归一化值
            np.log10(max(value_f, 1e-10)) / 10.0,  # 对数绝对值
            value_f / max(max_val, 1.0),        # 线性比例（避免除零）
            1.0 if norm_value > 0.5 else 0.0     # 是否在高端
        ]
    
    def _encode_onehot(self, param_config: Dict, value) -> List[float]:
        """one-hot编码"""
        values = param_config.get('values', [])
        if not values:
            return [0.0, 0.0, 0.0]
        
        # one-hot编码
        one_hot = [0.0] * len(values)
        if str(value) in values:
            idx = values.index(str(value))
            one_hot[idx] = 1.0
        
        # 返回前3个维度（或填充）
        if len(one_hot) >= 3:
            return one_hot[:3]
        else:
            return one_hot + [0.0] * (3 - len(one_hot))
    
    def calculate_parameter_distance(self, param_config: Dict, 
                                   current_val, target_val) -> float:
        """计算参数距离（0-1）"""
        param_type = param_config.get('type', 'float')
        encoding = param_config.get('encoding', 'linear')
        
        if encoding == 'log':
            # 对数距离
            if float(current_val) > 0 and float(target_val) > 0:
                log_curr = np.log10(float(current_val))
                log_targ = np.log10(float(target_val))
                min_val = float(param_config.get('min', 0.001))
                max_val = float(param_config.get('max', 1.0))
                log_range = np.log10(max(max_val, 1e-10)) - \
                           np.log10(max(min_val, 1e-10))
                if log_range > 0:
                    return abs(log_curr - log_targ) / log_range
        elif param_type == 'enum':
            # 枚举距离：相同为0，不同为1
            return 0.0 if str(current_val) == str(target_val) else 1.0
        
        # 默认线性距离
        min_val = float(param_config.get('min', 0.0))
        max_val = float(param_config.get('max', 1.0))
        if max_val > min_val:
            curr_norm = (float(current_val) - min_val) / (max_val - min_val)
            targ_norm = (float(target_val) - min_val) / (max_val - min_val)
            return abs(curr_norm - targ_norm)
        
        return 0.5
    
    def get_instrument_parameters(self, inst_type: str) -> List[str]:
        """获取仪器参数列表"""
        inst_config = self.instrument_types.get(inst_type, {})
        return list(inst_config.get('parameters', {}).keys())
    
    def get_instrument_operations(self, inst_type: str) -> List[str]:
        """获取仪器操作列表"""
        inst_config = self.instrument_types.get(inst_type, {})
        return list(inst_config.get('operations', {}).keys())

class TestConfigLoader:
    """测试配置加载器"""
    
    def __init__(self, instrument_loader: InstrumentConfigLoader):
        self.instrument_loader = instrument_loader
    
    def load_test_suite(self, test_config: Dict) -> Dict:
        """
        加载测试套件配置
        
        Args:
            test_config: 测试配置字典
            
        Returns:
            处理后的测试套件配置
        """
        # 验证仪器实例
        instrument_instances = test_config.get('instrument_instances', [])
        validated_instances = []
        
        for inst in instrument_instances:
            inst_type = inst.get('type')
            if inst_type not in self.instrument_loader.instrument_types:
                print(f"警告: 未知仪器类型: {inst_type}")
                continue
            
            validated_instances.append(inst)
        
        # 处理测试项
        test_items = test_config.get('test_items', [])
        
        for test_item in test_items:
            # 🆕 规范化instrument_requirements格式（支持stage描述）
            self._normalize_instrument_requirements(test_item)
            # 确保每个测试项有完整的仪器要求信息
            self._validate_test_item(test_item, validated_instances)
        
        return {
            'test_items': test_items,
            'instrument_instances': validated_instances,
            'constraints': test_config.get('constraints', {}),
            'global_params': test_config.get('global_test_params', {})
        }
    
    def _normalize_instrument_requirements(self, test_item: Dict):
        """
        规范化instrument_requirements格式
        
        支持两种格式：
        1. 标准格式（列表）：直接使用，保持不变
        2. 扩展格式（字典）：包含stage信息，需要提取required_parameters和resulting_parameters
        
        扩展格式示例：
        instrument_requirements:
          stage1:
            instrument_id: 0
            voltage: 5.0
          stage2:
            instrument_id: 1
            current_limit: 1.0
          required_parameters:
            - instrument_id: 0
              voltage: 5.0
          resulting_parameters:
            - instrument_id: 0
              voltage: 5.0
            - instrument_id: 1
              current_limit: 1.0
        
        注意：stage信息（stage1, stage2等）会被忽略，不参与编码
        """
        requirements = test_item.get('instrument_requirements')
        
        # 如果已经是列表格式（标准格式），直接返回
        if isinstance(requirements, list):
            return
        
        # 如果是字典格式（扩展格式），需要转换
        if isinstance(requirements, dict):
            # 提取required_parameters和resulting_parameters
            # stage信息（以'stage'开头的键）会被忽略（不参与编码）
            normalized_requirements = []
            
            # 用于按instrument_id索引的字典
            req_dict = {}
            
            # 处理required_parameters
            if 'required_parameters' in requirements:
                req_params = requirements['required_parameters']
                if isinstance(req_params, list):
                    # 如果required_parameters是列表
                    for req in req_params:
                        if isinstance(req, dict) and 'instrument_id' in req:
                            inst_id = req['instrument_id']
                            req_dict[inst_id] = {
                                'instrument_id': inst_id,
                                'required_parameters': {k: v for k, v in req.items() 
                                                       if k != 'instrument_id'}
                            }
                elif isinstance(req_params, dict):
                    # 如果required_parameters是字典，尝试解析
                    # 格式可能是：{instrument_id: 0, voltage: 5.0, ...}
                    if 'instrument_id' in req_params:
                        inst_id = req_params['instrument_id']
                        req_dict[inst_id] = {
                            'instrument_id': inst_id,
                            'required_parameters': {k: v for k, v in req_params.items() 
                                                   if k != 'instrument_id'}
                        }
            
            # 处理resulting_parameters
            if 'resulting_parameters' in requirements:
                res_params = requirements['resulting_parameters']
                if isinstance(res_params, list):
                    # 如果resulting_parameters是列表
                    for res in res_params:
                        if isinstance(res, dict) and 'instrument_id' in res:
                            inst_id = res['instrument_id']
                            resulting_params = {k: v for k, v in res.items() 
                                              if k != 'instrument_id'}
                            
                            # 合并到对应的requirement中
                            if inst_id in req_dict:
                                req_dict[inst_id]['resulting_parameters'] = resulting_params
                            else:
                                # 创建新的requirement（只有resulting_parameters）
                                req_dict[inst_id] = {
                                    'instrument_id': inst_id,
                                    'resulting_parameters': resulting_params
                                }
                elif isinstance(res_params, dict):
                    # 如果resulting_parameters是字典，需要按instrument_id分组
                    # 这种情况比较复杂，可能需要多个instrument_id
                    # 暂时不支持这种格式，需要用户明确指定格式
                    pass
            
            # 将字典转换为列表
            normalized_requirements = list(req_dict.values())
            
            # 更新test_item
            if normalized_requirements:
                test_item['instrument_requirements'] = normalized_requirements
            else:
                # 如果无法规范化，保持原样或设为空列表
                # 但保留stage信息（不删除，只是不参与编码）
                test_item['instrument_requirements'] = []
    
    def _validate_test_item(self, test_item: Dict, instrument_instances: List[Dict]):
        """
        验证测试项配置（支持required_parameters和resulting_parameters）
        
        验证规则：
        1. 必须有 required_parameters 或 required_operations
        2. resulting_parameters 是可选的，但如果存在，应该只包含该测试项使用的仪器参数
        3. resulting_parameters 中的参数应该在仪器配置中定义
        """
        requirements = test_item.get('instrument_requirements', [])
        
        for req in requirements:
            inst_id = req.get('instrument_id')
            if inst_id >= len(instrument_instances):
                print(f"警告: 测试项{test_item.get('id')}引用不存在的仪器{inst_id}")
                continue
            
            inst = instrument_instances[inst_id]
            inst_type = inst.get('type')
            inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
            
            # 确保有参数或操作要求
            if 'required_parameters' not in req and 'required_operations' not in req:
                print(f"警告: 测试项{test_item.get('id')}的仪器要求缺少required_parameters或required_operations")
            
            # 🆕 验证 resulting_parameters（如果存在）
            if 'resulting_parameters' in req:
                resulting_params = req['resulting_parameters']
                valid_params = inst_config.get('parameters', {}).keys()
                
                for param_name in resulting_params.keys():
                    if param_name not in valid_params:
                        print(f"警告: 测试项{test_item.get('id')}的resulting_parameters中包含未定义的参数: {param_name} (仪器类型: {inst_type})")