"""
配置驱动的测试环境
"""
import torch
import numpy as np
import os
import copy
import yaml
import hashlib
import xml.etree.ElementTree as ET
from typing import List, Dict, Tuple, Optional
from environment.config_loader import InstrumentConfigLoader, TestConfigLoader
from environment.graph_builder import ConfigDrivenGraphBuilder
from environment.jsp_solver import ConfigDrivenJSPSolver
from utils.fixture_switch_policy import (
    apply_fixture_redundancy_to_simplified_stage,
    fixture_instrument_id_from_stage,
    is_fixture_switch_operation,
)

class ConfigDrivenTestEnvironment:
    """配置驱动的测试调度环境"""
    
    def __init__(self, config, mode: str = 'train'):
        """
        初始化环境
        
        Args:
            config: 配置对象
            mode: 运行模式，'train'（训练）或'inference'（推理）
                训练模式下禁用测试用例生成功能以提升性能
                推理模式下启用测试用例生成功能
        """
        self.config = config
        self.mode = mode  # 'train' 或 'inference'
        
        # 加载仪器配置
        self.instrument_loader = InstrumentConfigLoader(config.INSTRUMENT_CONFIG_PATH)
        self.test_loader = TestConfigLoader(self.instrument_loader)
        
        # 创建组件
        self.graph_builder = ConfigDrivenGraphBuilder(config, config.INSTRUMENT_CONFIG_PATH)
        self.jsp_solver = ConfigDrivenJSPSolver(config, self.instrument_loader)
        
        # 🆕 测试用例生成器（仅在推理模式下初始化）
        self.xml_converter = None
        # 🆕 推理模式下：记录测试排序（用于生成XML）
        self.test_order = None
        # 🆕 推理模式下：记录已生成XML的测试项数量（用于追加模式）
        self.xml_generated_count = None
        if self.mode == 'inference':
            from utils.yaml_to_xml_converter import YAMLToXMLConverter
            self.xml_converter = YAMLToXMLConverter()
            self.test_order = []
            self.xml_generated_count = 0
        
        # 环境状态
        self.test_suite_config = None
        self.test_items = []
        self.instrument_instances = []
        self.source_constraints = {}  # 原始约束（始终保留，供软约束惩罚使用）
        self.constraints = {}
        self.completed_tests = []
        self.current_time = 0.0
        self.total_test_time = 0.0
        # 🆕 新增：参数历史记录（用于稳定性计算）
        self.parameter_history = {}
        # 🆕 Episode级别的累计操作数
        self.episode_total_operation_count = 0
        # 🆕 Episode级别的原始操作总数（从YAML stages计算，作为基准）
        self.episode_original_operation_count = 0
        # 🆕 Episode级别的原始XML操作总数（从XML文件直接计算，作为基准）
        self.episode_xml_operation_count = 0
        # 🆕 原始YAML文件的基准耗时（用于计算episode节省时间）
        self.original_yaml_baseline_time = 0.0
        
        # 🆕 基线序列的累计时间和累计操作数（每个步骤）
        self.baseline_sequence_cumulative_time = []  # 每个步骤的累计时间
        self.baseline_sequence_cumulative_ops = []  # 每个步骤的累计操作数
        self.baseline_sequence_total_time = 0.0  # 基线序列的总时间（用于episode结束奖励）
        
        # 🆕 相对性能比较（根据AI建议）
        self.best_time = float('inf')  # 历史最佳时间
        self.worst_time = 0.0  # 历史最差时间
        self.episode_times = []  # 记录历史时间
        
        # 🆕 奖励稳定化：奖励平滑器
        self.reward_smoother_alpha = getattr(config, 'REWARD_SMOOTHER_ALPHA', 0.9)  # 指数移动平均系数
        self.smoothed_reward = None  # 平滑后的奖励
        self.reward_history = []  # 奖励历史（用于监控）
        self.reward_window_size = getattr(config, 'REWARD_WINDOW_SIZE', 10)  # 滑动窗口大小
        
        # 🆕 训练进度跟踪（用于控制随机化启用时机）
        self.training_progress = 0.0  # 当前训练进度（0.0-1.0）
        self.training_step_count = 0  # 训练步数计数器（用于内部进度跟踪）
        
        # 🆕 训练重排：每个「计入 episode」的 reset 至多完全随机重排一次（见 should_shuffle）
        self.last_shuffle_episode = -1  # 上次执行重排时的 current_episode（-1 表示尚未重排）
        self.current_episode = 0  # 仅在 skip_shuffle_check=False 且 train 时递增
        
        # 🔧 修复：保存重排后的状态，在间隔期间保持重排结果
        self.shuffled_test_items = None  # 保存重排后的test_items
        self.shuffled_constraints = None  # 保存重排后的constraints
        self._shuffle_cache_config_key = None  # 重排缓存对应的数据源配置键（绝对路径）
        self._active_config_key = None  # 当前生效的数据源配置键（绝对路径）
        self.original_test_config = None  # 保存原始测试配置（用于重新加载）
        # 纯计算项非阻塞累计偏移（用于调度时钟剥离）
        self.non_blocking_time_offset = 0.0
        self._last_input_order_signature = None

    def _is_pure_compute_test_item(self, test_item: Dict) -> bool:
        """
        判定“纯计算项”：
        - stages 中 setup/marker 若存在 instrument_id，必须全为 null/None
        - 不要求 instrument_requirements 为空（避免老数据兼容性问题）
        """
        stages = test_item.get('stages', []) if isinstance(test_item, dict) else []
        if not stages:
            return False
        has_any_op = False
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            setup_ops = stage.get('setup_operations', []) or []
            for op in setup_ops:
                if not isinstance(op, dict):
                    continue
                has_any_op = True
                inst_id = op.get('instrument_id', None)
                if inst_id is not None:
                    return False
            marker_op = stage.get('marker_operation', None)
            if isinstance(marker_op, dict):
                has_any_op = True
                inst_id = marker_op.get('instrument_id', None)
                if inst_id is not None:
                    return False
        return has_any_op

    def _effective_schedule_time(self) -> float:
        """
        调度/JSP使用的有效时钟：剥离纯计算非阻塞时间偏移。
        """
        t = float(self.current_time) - float(self.non_blocking_time_offset)
        return max(0.0, float(t))

    @staticmethod
    def _select_active_constraints_for_mask(source_constraints: Dict, enable_constraints: bool) -> Dict:
        """
        TRAIN_CONSTRAINT_MODE 为三档主开关：none 时不注入约束；soft/hard 时与 YAML 同源的全部约束类型进入 create_mask。
        """
        if not enable_constraints:
            return {}
        src = source_constraints if isinstance(source_constraints, dict) else {}
        return copy.deepcopy(src)
    
    def reset(self, test_config: Dict = None, test_config_path: str = None, 
              training_progress: float = None, skip_shuffle_check: bool = False):
        """
        重置环境
        
        Args:
            test_config: 测试配置字典
            test_config_path: 测试配置文件路径
            training_progress: 训练进度（0.0-1.0），如果为None则使用环境内部的进度跟踪
            skip_shuffle_check: 是否跳过重排检查（True=跳过，用于MC采样等场景，避免在采样过程中触发重排）
            
        Returns:
            initial_state: 初始图状态
        """
        # 🆕 更新训练进度
        if training_progress is not None:
            self.training_progress = max(0.0, min(1.0, training_progress))  # 限制在 [0.0, 1.0] 范围内
        else:
            # 如果没有传递，使用内部计数器（基于总步数配置）
            total_steps = getattr(self.config, 'FINE_TUNE_TOTAL_STEPS', 2000)
            if total_steps > 0:
                self.training_progress = min(1.0, self.training_step_count / total_steps)
            else:
                # 如果total_steps未设置或为0，默认进度为0.0（不启用随机化）
                self.training_progress = 0.0
            self.training_step_count += 1
        
        # 计算当前输入配置键（用于多数据源切换时隔离缓存）
        current_config_key = None
        if isinstance(test_config_path, str) and test_config_path.strip():
            current_config_key = os.path.abspath(os.path.normpath(test_config_path))

        # 若检测到数据源切换，清空“上个数据源”的重排缓存，避免跨源误复用
        if (
            self.mode == 'train'
            and current_config_key is not None
            and self._active_config_key is not None
            and current_config_key != self._active_config_key
        ):
            self.shuffled_test_items = None
            self.shuffled_constraints = None
            self._shuffle_cache_config_key = None
            self.last_shuffle_episode = -1
            self.original_test_config = None

        # 🆕 训练：每个「计入 episode」的 reset 对 test_items 做一次完全随机排列（与 config 开关一致）
        enable_shuffle = getattr(self.config, 'ENABLE_TEST_ITEM_ID_SHUFFLE', False)
        from utils.infer_constraint_mask import yaml_constraints_enabled_for_env

        enable_constraints = yaml_constraints_enabled_for_env(self.config, mode=self.mode)
        
        # 仅在不跳过时递增 episode（MC/组采样等 skip_shuffle_check=True 时不递增）
        if not skip_shuffle_check and self.mode == 'train':
            self.current_episode += 1
        
        # 是否在本轮 reset 执行重排：训练 + 开关 + 非 skip + 当前 episode 尚未为本轮排过序
        should_shuffle = (
            (not skip_shuffle_check)
            and self.mode == 'train'
            and enable_shuffle
            and (self.last_shuffle_episode != self.current_episode)
        )
        
        # 用于输入顺序检验：记录“原始顺序”(配置加载后，重排前)
        original_order_ids = None

        # 🔧 修复：根据是否满足重排条件决定加载方式
        can_reuse_shuffle_cache = (
            self.shuffled_test_items is not None
            and self._shuffle_cache_config_key is not None
            and current_config_key is not None
            and self._shuffle_cache_config_key == current_config_key
        )
        if self.mode == 'train' and enable_shuffle and not should_shuffle and can_reuse_shuffle_cache:
            # 不满足重排条件：使用保存的重排状态（保持上次重排结果）
            self.test_items = copy.deepcopy(self.shuffled_test_items)
            self.constraints = copy.deepcopy(self.shuffled_constraints)
            
            # 🆕 通知奖励函数使用当前重排顺序的基准（即使没有重排，也要确保基准正确）
            if hasattr(self, 'reward_fn') and self.reward_fn is not None:
                self.reward_fn.set_shuffle_order(self.test_items)
            
            # 🆕 优化：如果传入了test_config，优先使用它，避免重新解析YAML
            if test_config is None:
                if test_config_path:
                    with open(test_config_path, 'r', encoding='utf-8') as f:
                        test_config = yaml.safe_load(f)
            
            if test_config is None:
                test_config = self.generate_default_test_config()
            
            # 加载测试套件配置（用于获取instrument_instances等）
            self.test_suite_config = self.test_loader.load_test_suite(test_config)
            self.instrument_instances = self.test_suite_config['instrument_instances']
            original_order_ids = [int(item.get('id', idx)) for idx, item in enumerate(self.test_suite_config.get('test_items', []))]
            self.source_constraints = copy.deepcopy(self.test_suite_config.get('constraints', {}))
            hard_src = self.shuffled_constraints if self.shuffled_constraints is not None else self.source_constraints
            self.constraints = self._select_active_constraints_for_mask(
                hard_src,
                enable_constraints,
            )
            
            # 使用保存的原始配置计算基准时间（基准时间始终基于原始顺序）
            if self.original_test_config is not None:
                original_suite = self.test_loader.load_test_suite(self.original_test_config)
                original_items = original_suite['test_items']
                # 临时恢复原始顺序以计算基准时间
                temp_items = self.test_items
                self.test_items = original_items
                self.original_yaml_baseline_time = self._estimate_original_yaml_baseline_time()
                self.test_items = temp_items
            else:
                # 如果没有保存的原始配置，使用当前配置计算（可能不准确，但至少不会报错）
                self.original_yaml_baseline_time = self._estimate_original_yaml_baseline_time()
        else:
            # 满足重排条件或首次加载：重新加载原始配置
            # 🆕 优化：如果传入了test_config，优先使用它，避免重新解析YAML
            if test_config is None:
                if test_config_path:
                    with open(test_config_path, 'r', encoding='utf-8') as f:
                        test_config = yaml.safe_load(f)
            
            if test_config is None:
                # 生成默认测试配置
                test_config = self.generate_default_test_config()
            
            # 🔧 修复：保存原始测试配置（用于后续计算基准时间）
            self.original_test_config = copy.deepcopy(test_config)
            
            # 加载并验证测试套件
            self.test_suite_config = self.test_loader.load_test_suite(test_config)
            self.test_items = self.test_suite_config['test_items']
            original_order_ids = [int(item.get('id', idx)) for idx, item in enumerate(self.test_items)]
            # 🔧 修复：不改变测试项ID，ID是测试项的固有属性（识别码）
            # 不进行排序，保持原始顺序和ID
            self.instrument_instances = self.test_suite_config['instrument_instances']
            # 🆕 统一约束总开关：在源头控制约束是否生效
            # 关闭后，下游图构建/掩码/校验会自动失效（constraints为空）
            self.source_constraints = copy.deepcopy(self.test_suite_config.get('constraints', {}))
            self.constraints = self._select_active_constraints_for_mask(
                self.source_constraints,
                enable_constraints,
            )
            
            # 🆕 在重排之前计算原始YAML文件的基准耗时（确保时间指标准确）
            # 注意：基准时间必须基于原始顺序计算，因为仪器参数状态会累积影响总时间
            # 🔧 修复：统一基准时间计算标准，确保训练和推理都基于原始顺序计算
            self.original_yaml_baseline_time = self._estimate_original_yaml_baseline_time()
            
            # 推理：是否与训练一致对 test_items 做完全随机排列（开关来自 config，合并 checkpoint 后与训练一致）
            if self.mode == 'inference':
                if getattr(self.config, 'ENABLE_TEST_ITEM_ID_SHUFFLE', False):
                    self._shuffle_test_items_for_inference()
            
            # 训练模式下：如果满足重排条件，进行重排并保存状态
            if should_shuffle:
                self._shuffle_test_item_ids()
                # 🔧 修复：保存重排后的状态（深拷贝，避免后续修改影响）
                self.shuffled_test_items = copy.deepcopy(self.test_items)
                self.shuffled_constraints = copy.deepcopy(self.source_constraints)
                self._shuffle_cache_config_key = current_config_key
                
                # 🆕 通知奖励函数切换基准系统
                if hasattr(self, 'reward_fn') and self.reward_fn is not None:
                    self.reward_fn.set_shuffle_order(self.test_items)
                
                # 记录本次重排对应的 episode（与 skip_shuffle_check=False 的 reset 对齐）
                self.last_shuffle_episode = self.current_episode
                
                # （重排应用信息已移除，减少输出噪声）
        
        # 🆕 确保每个测试项都有 fail_rate 属性（仅用于模拟测试结果，不用于奖励）
        # 🆕 根据测试项特征自动分配有区分度的失败概率（即使奖励已禁用，仍需要用于模拟）
        for idx, test_item in enumerate(self.test_items):
            if 'fail_rate' not in test_item:
                # 根据测试项特征计算失败概率（传入索引确保区分度）
                test_item['fail_rate'] = self._calculate_test_item_fail_rate(test_item, idx)
        
        # 🆕 打印失败概率分布信息（用于调试，仅在启用不合格率奖励时打印）
        if getattr(self.config, 'ENABLE_FAILURE_RATE_REWARDS', False):
            fail_rates = [item.get('fail_rate', 0.01) for item in self.test_items]
            if fail_rates:
                print(f"📊 测试项失败概率分布:")
                print(f"   最小值: {min(fail_rates):.2%}")
                print(f"   最大值: {max(fail_rates):.2%}")
                print(f"   平均值: {sum(fail_rates)/len(fail_rates):.2%}")
                print(f"   标准差: {np.std(fail_rates):.2%}")
        
        # 重置状态
        self.completed_tests = []
        self.current_time = 0.0
        self.non_blocking_time_offset = 0.0
        
        # 🆕 重置状态历史
        self.instrument_param_history = {}
        self.test_completion_history = {}
        self.total_test_time = 0.0
        
        # 🆕 重置相对性能比较指标（用于不同算法之间的独立评估）
        self.best_time = float('inf')  # 历史最佳时间
        self.worst_time = 0.0  # 历史最差时间
        self.episode_times = []  # 记录历史时间
        
        # 🆕 初始化参数历史
        self.parameter_history = {}
        # 🆕 重置Episode级别的累计操作数
        self.episode_total_operation_count = 0
        # 🆕 计算原始YAML stages的总操作数（所有测试项的stages中的操作总数，作为基准）
        self.episode_original_operation_count = 0
        for test_item in self.test_items:
            stages = test_item.get('stages', [])
            self.episode_original_operation_count += self._count_operations_in_stages(stages)
        
        # 🆕 计算原始XML文件的总操作数（直接从XML文件统计<操作>元素数量）
        self.episode_xml_operation_count = self._count_xml_operations(test_config)
        # 更新当前生效的数据源配置键
        if current_config_key is not None:
            self._active_config_key = current_config_key
        
        # 🆕 计算基线序列的累计时间和累计操作数（每个步骤）
        # 基线序列：按照原始YAML的顺序执行所有测试项
        self.baseline_sequence_cumulative_time = []  # 每个步骤的累计时间
        self.baseline_sequence_cumulative_ops = []  # 每个步骤的累计操作数
        self._compute_baseline_sequence()
        
        for inst in self.instrument_instances:
            inst_id = inst['id']
            if 'current_parameters' not in inst:
                # 设置默认参数
                inst['current_parameters'] = self._get_default_parameters(
                    inst['type']
                )
            
            # 初始化历史记录
            self.parameter_history[inst_id] = [
                inst['current_parameters'].copy()
            ]
        
        # 🆕 推理模式下：重置测试排序记录
        if self.mode == 'inference':
            self.test_order = []
            self.xml_generated_count = 0

        # 输入顺序检验：用于确认是否发生重排
        self._log_input_order_check(
            original_order_ids=original_order_ids,
            should_shuffle=bool(should_shuffle),
            enable_shuffle=bool(enable_shuffle),
            skip_shuffle_check=bool(skip_shuffle_check),
            config_key=current_config_key,
        )
        
        return self.get_state()

    def _make_order_signature(self, ids: List[int]) -> str:
        if not ids:
            return "empty"
        raw = ",".join(str(int(x)) for x in ids).encode("utf-8")
        return hashlib.md5(raw).hexdigest()[:12]

    def _log_input_order_check(
        self,
        original_order_ids: Optional[List[int]],
        should_shuffle: bool,
        enable_shuffle: bool,
        skip_shuffle_check: bool,
        config_key: Optional[str],
    ) -> None:
        if not bool(getattr(self.config, "INPUT_ORDER_CHECK_ENABLED", True)):
            return
        current_ids = [int(item.get("id", idx)) for idx, item in enumerate(self.test_items or [])]
        original_ids = list(original_order_ids or current_ids)
        cur_sig = self._make_order_signature(current_ids)
        ori_sig = self._make_order_signature(original_ids)
        order_changed = (current_ids != original_ids)

        verbose = bool(getattr(self.config, "INPUT_ORDER_CHECK_VERBOSE", False))
        if (not verbose) and (self._last_input_order_signature == cur_sig) and (not should_shuffle):
            return

        preview_n = int(getattr(self.config, "INPUT_ORDER_CHECK_PREVIEW_N", 12))
        preview_n = max(1, preview_n)
        cfg_name = os.path.basename(config_key) if isinstance(config_key, str) and config_key else "unknown"
        print(
            "[InputOrderCheck] "
            f"mode={self.mode} cfg={cfg_name} "
            f"shuffle_enabled={enable_shuffle} should_shuffle={should_shuffle} "
            f"skip_shuffle_check={skip_shuffle_check} changed={order_changed} "
            f"orig_sig={ori_sig} cur_sig={cur_sig} "
            f"orig_head={original_ids[:preview_n]} cur_head={current_ids[:preview_n]}"
        )
        self._last_input_order_signature = cur_sig

    def _get_default_parameters(self, inst_type: str) -> Dict:
        """获取仪器类型的默认参数"""
        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
        default_params = {}
        
        for param_name, param_config in inst_config.get('parameters', {}).items():
            default_params[param_name] = param_config.get('default', 0.0)
        
        return default_params
    
    def _compute_baseline_sequence(self):
        """
        🆕 计算基线序列的累计时间和累计操作数（每个步骤）
        
        基线序列：随机生成的序列（满足依赖关系）
        计算每个步骤的累计时间和累计操作数，用于与当前执行状态对比
        """
        self.baseline_sequence_cumulative_time = []
        self.baseline_sequence_cumulative_ops = []
        
        if len(self.test_items) == 0:
            return
        
        # 初始化仪器参数为默认值（用于基线计算）
        baseline_instrument_params = {}
        for inst in self.instrument_instances:
            inst_id = inst['id']
            baseline_instrument_params[inst_id] = self._get_default_parameters(inst['type'])
        
        # 🆕 生成随机序列（满足依赖关系）
        baseline_completed = []
        baseline_sequence_order = []  # 记录随机序列的顺序
        baseline_cumulative_time = 0.0
        baseline_cumulative_ops = 0
        
        # 生成随机排序（满足依赖关系）
        while len(baseline_completed) < len(self.test_items):
            # 获取可用动作（满足依赖关系的测试项）
            available_actions = []
            for test_item_idx in range(len(self.test_items)):
                if test_item_idx in baseline_completed:
                    continue
                
                # 检查依赖关系是否满足
                can_execute = True
                for constraint_type, constraint_list in self.constraints.items():
                    if constraint_type == 'sequential':
                        for constraint in constraint_list:
                            # 🔧 修复：兼容元组对格式 (src_id, dst_id) 和列表序列格式 [id1, id2, ...]
                            if isinstance(constraint, (list, tuple)):
                                if len(constraint) == 2:
                                    # 格式1: (src_id, dst_id) 元组对 - 重排后的格式
                                    src_id, dst_id = constraint
                                    if test_item_idx == dst_id and src_id not in baseline_completed:
                                        can_execute = False
                                        break
                                elif len(constraint) > 2:
                                    # 格式2: [id1, id2, id3, ...] 链式序列 - 原始YAML格式
                                    if test_item_idx in constraint:
                                        seq_idx = constraint.index(test_item_idx)
                                        if seq_idx > 0:
                                            for prev_idx in constraint[:seq_idx]:
                                                if prev_idx not in baseline_completed:
                                                    can_execute = False
                                                    break
                                            if not can_execute:
                                                break
                            if not can_execute:
                                break
                        if not can_execute:
                            break
                    elif constraint_type == 'adjacent':
                        for ac in constraint_list:
                            ac_before = ac.get('before')
                            ac_after = ac.get('after')
                            if test_item_idx == ac_after and ac_before not in baseline_completed:
                                can_execute = False
                                break
                        if not can_execute:
                            break
                
                if can_execute:
                    available_actions.append(test_item_idx)
            
            if len(available_actions) == 0:
                # 如果没有可用动作，强制选择未完成的测试项
                remaining = [i for i in range(len(self.test_items)) if i not in baseline_completed]
                if len(remaining) > 0:
                    available_actions = remaining
                else:
                    break
            
            # 固定位置约束过滤
            fixed_position_list = self.constraints.get('fixed_position', []) if isinstance(self.constraints, dict) else []
            if fixed_position_list:
                current_step = len(baseline_completed)
                total_steps = len(self.test_items)
                pinned_id = None
                for fc in fixed_position_list:
                    fp_test_id = fc.get('test_id')
                    fp_pos = fc.get('position')
                    actual_pos = fp_pos
                    if fp_pos == 'first':
                        actual_pos = 0
                    elif fp_pos == 'last':
                        actual_pos = total_steps - 1
                    if isinstance(actual_pos, int) and current_step == actual_pos:
                        if fp_test_id in available_actions:
                            pinned_id = fp_test_id
                            break

                if pinned_id is not None:
                    available_actions = [pinned_id]
                else:
                    fp_ids = set()
                    for fc in fixed_position_list:
                        fp_test_id = fc.get('test_id')
                        fp_pos = fc.get('position')
                        actual_pos = fp_pos
                        if fp_pos == 'first':
                            actual_pos = 0
                        elif fp_pos == 'last':
                            actual_pos = total_steps - 1
                        if isinstance(actual_pos, int) and current_step != actual_pos:
                            fp_ids.add(fp_test_id)
                    filtered = [a for a in available_actions if a not in fp_ids]
                    if filtered:
                        available_actions = filtered
            
            # 紧邻约束过滤：上一步完成的项如果是 adjacent.before，则本步强制选 adjacent.after
            adjacent_list = self.constraints.get('adjacent', []) if isinstance(self.constraints, dict) else []
            if adjacent_list and baseline_completed:
                last_done = baseline_completed[-1]
                for ac in adjacent_list:
                    ac_before = ac.get('before')
                    ac_after = ac.get('after')
                    if ac_before == last_done and ac_after in available_actions:
                        available_actions = [ac_after]
                        break
            
            # 随机选择一个可用动作
            test_item_idx = np.random.choice(available_actions)
            test_item = self.test_items[test_item_idx]
            baseline_sequence_order.append(test_item_idx)
            
            # 计算该测试项的操作数和时间
            stages = test_item.get('stages', [])
            test_item_operation_count = self._count_operations_in_stages(stages)
            test_item_time = self._estimate_test_item_baseline_time_for_sequence(
                test_item, baseline_instrument_params
            )
            
            # 更新累计值
            baseline_cumulative_time += test_item_time
            baseline_cumulative_ops += test_item_operation_count
            baseline_completed.append(test_item_idx)
            
            # 记录当前步骤的累计值
            self.baseline_sequence_cumulative_time.append(baseline_cumulative_time)
            self.baseline_sequence_cumulative_ops.append(baseline_cumulative_ops)
            
            # 更新仪器参数（模拟执行后的状态）
            for req in test_item.get('instrument_requirements', []):
                inst_id = req.get('instrument_id')
                if inst_id is not None and inst_id < len(self.instrument_instances):
                    if 'resulting_parameters' in req:
                        target_params = req['resulting_parameters']
                    elif 'required_parameters' in req:
                        target_params = req['required_parameters']
                    else:
                        continue
                    
                    if inst_id not in baseline_instrument_params:
                        baseline_instrument_params[inst_id] = {}
                    
                    for param_name, target_value in target_params.items():
                        baseline_instrument_params[inst_id][param_name] = target_value
        
        # 🆕 保存基线序列的总时间（用于episode结束时的奖励计算）
        self.baseline_sequence_total_time = baseline_cumulative_time
    
    def _estimate_test_item_baseline_time_for_sequence(self, test_item: Dict, 
                                                       baseline_instrument_params: Dict) -> float:
        """
        🆕 估算测试项在基线序列中的耗时（考虑当前仪器参数状态）
        
        Args:
            test_item: 测试项配置
            baseline_instrument_params: 基线序列的仪器参数状态
            
        Returns:
            测试项耗时（秒）
        """
        test_item_operation_time = 0.0
        stages = test_item.get('stages', [])
        
        for stage in stages:
            # 处理setup_operations
            setup_ops = stage.get('setup_operations', [])
            for op in setup_ops:
                inst_id = op.get('instrument_id')
                action = op.get('action', '')
                
                if inst_id is not None and inst_id >= 0 and inst_id < len(self.instrument_instances):
                    instrument = self.instrument_instances[inst_id]
                    inst_type = instrument['type']
                    
                    # 获取操作配置
                    inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                    all_operations = inst_config.get('operations', {})
                    op_config = None
                    for op_name, op_cfg in all_operations.items():
                        if op_cfg.get('description') == action:
                            op_config = op_cfg
                            break
                    if not op_config:
                        op_config = {}
                    base_time = op_config.get('time_cost', 0.1)
                    
                    # 计算参数变化的时间成本
                    op_time = base_time
                    op_params = op.get('parameters', {})
                    if op_params:
                        current_params = baseline_instrument_params.get(inst_id, {})
                        param_values = self._extract_parameter_values_from_operation(
                            inst_type, action, op_params
                        )
                        
                        total_distance = 0.0
                        param_count = 0
                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                param_config = inst_config['parameters'][param_name]
                                current_value = current_params.get(
                                    param_name,
                                    param_config.get('default', 0.0)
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
                        
                        # 更新参数状态
                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                if inst_id not in baseline_instrument_params:
                                    baseline_instrument_params[inst_id] = {}
                                baseline_instrument_params[inst_id][param_name] = target_value
                    
                    delay_before_s = self._extract_op_delay_seconds(op_params, '操作前延时')
                    delay_after_s = self._extract_op_delay_seconds(op_params, '操作后延时')
                    if inst_type == 'test_fixture' and action == '切换':
                        switch_after_s = self._extract_op_delay_seconds(
                            op_params, '操作后延时', apply_zero_ms_comm_floor=True
                        )
                        if switch_after_s > 0:
                            op_time = switch_after_s
                        op_time += delay_before_s
                    else:
                        op_time += (delay_before_s + delay_after_s)
                    delay_before_s = self._extract_op_delay_seconds(op_params, '操作前延时')
                    delay_after_s = self._extract_op_delay_seconds(op_params, '操作后延时')
                    if inst_type == 'test_fixture' and action == '切换':
                        switch_after_s = self._extract_op_delay_seconds(
                            op_params, '操作后延时', apply_zero_ms_comm_floor=True
                        )
                        if switch_after_s > 0:
                            op_time = switch_after_s
                        op_time += delay_before_s
                    else:
                        op_time += (delay_before_s + delay_after_s)
                    test_item_operation_time += op_time
            
            # 处理marker_operation
            marker_op = stage.get('marker_operation')
            if marker_op:
                inst_id = marker_op.get('instrument_id')
                action = marker_op.get('action', '')
                
                if inst_id is not None and inst_id >= 0 and inst_id < len(self.instrument_instances):
                    instrument = self.instrument_instances[inst_id]
                    inst_type = instrument['type']
                    
                    inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                    all_operations = inst_config.get('operations', {})
                    op_config = None
                    for op_name, op_cfg in all_operations.items():
                        if op_cfg.get('description') == action:
                            op_config = op_cfg
                            break
                    if not op_config:
                        op_config = {}
                    base_time = op_config.get('time_cost', 0.3)
                    
                    op_time = base_time
                    marker_params = marker_op.get('parameters', {})
                    if marker_params:
                        current_params = baseline_instrument_params.get(inst_id, {})
                        param_values = self._extract_parameter_values_from_operation(
                            inst_type, action, marker_params
                        )
                        
                        total_distance = 0.0
                        param_count = 0
                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                param_config = inst_config['parameters'][param_name]
                                current_value = current_params.get(
                                    param_name,
                                    param_config.get('default', 0.0)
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
                        
                        # 更新参数状态
                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                if inst_id not in baseline_instrument_params:
                                    baseline_instrument_params[inst_id] = {}
                                baseline_instrument_params[inst_id][param_name] = target_value
                    
                    delay_before_s = self._extract_op_delay_seconds(marker_params, '操作前延时')
                    delay_after_s = self._extract_op_delay_seconds(marker_params, '操作后延时')
                    if inst_type == 'test_fixture' and action == '切换':
                        switch_after_s = self._extract_op_delay_seconds(
                            marker_params, '操作后延时', apply_zero_ms_comm_floor=True
                        )
                        if switch_after_s > 0:
                            op_time = switch_after_s
                        op_time += delay_before_s
                    else:
                        op_time += (delay_before_s + delay_after_s)
                    test_item_operation_time += op_time
        
        # 加上测量时间
        measurement_time = 0.0 if stages else test_item.get('execution', {}).get('measurement_time', 1.0)
        test_item_total_time = test_item_operation_time + measurement_time
        
        return test_item_total_time

    def step(self, action: int):
        """
        执行一步动作（简化版：不计算奖励，只更新状态）
        
        Args:
            action: 选择的测试项索引
            
        Returns:
            next_state: 下一个状态
            reward: 0.0（不再使用step级别奖励，GSPO使用序列级别奖励）
            done: 是否结束
            info: 额外信息（包含参数空间变化信息，用于GSPO奖励计算）
        """
        # 验证动作
        if action < 0 or action >= len(self.test_items):
            raise ValueError(f"无效的动作: {action}")
        
        if action in self.completed_tests:
            raise ValueError(f"测试项{action}已完成")
        
        test_item = self.test_items[action]
        # 🆕 记录更新前的参数（用于计算变化）
        pre_update_params = {}
        for inst in self.instrument_instances:
            pre_update_params[inst['id']] = inst.get('current_parameters', {}).copy()
        
        # 🆕 记录执行前的参数空间向量（用于计算参数空间变化）
        before_param_space = self._build_parameter_space_vector()
        
        # 🆕 步骤1: 根据当前仪器状态精简stages（删减冗余操作）
        simplified_stages = self._simplify_stages_by_current_state(test_item)
        
        # 🆕 计算原始操作数（基准操作数）
        original_operation_count = self._count_operations_in_stages(test_item.get('stages', []))
        
        # 🆕 步骤2: 将精简后的stages传入JSP优化模块
        # 🆕 修复：确保current_time是浮点数（防止类型错误）
        current_time_float = self._effective_schedule_time()
        schedule, estimated_time = self.jsp_solver.solve(
            test_item, 
            self.instrument_instances, 
            current_time_float,
            simplified_stages=simplified_stages  # 传入精简后的stages
        )
        
        # 🆕 修复：确保estimated_time是浮点数（防止类型错误）
        if isinstance(estimated_time, str):
            try:
                estimated_time = float(estimated_time)
            except (ValueError, TypeError):
                estimated_time = 0.0
        else:
            estimated_time = float(estimated_time)
        
        # 🆕 保存调度信息（用于调试和验证）
        self.last_schedule = schedule

        # JSP预估时间分解调试：定位setup/exec对总预估时长的贡献
        if bool(getattr(self.config, 'JSP_TIME_BREAKDOWN_DEBUG_ENABLED', False)):
            setup_sum = 0.0
            exec_sum = 0.0
            max_end_time = 0.0
            for op in (schedule or []):
                op_time = op.get('time_cost', 0.0)
                try:
                    op_time = float(op_time)
                except (TypeError, ValueError):
                    op_time = 0.0
                if bool(op.get('setup_operation', False)):
                    setup_sum += op_time
                if bool(op.get('execution_operation', False)):
                    exec_sum += op_time
                end_t = op.get('end_time', 0.0)
                try:
                    end_t = float(end_t)
                except (TypeError, ValueError):
                    end_t = 0.0
                if end_t > max_end_time:
                    max_end_time = end_t
            # JSP已改为“单测试项局部时基”永久语义，锚点固定为0
            jsp_anchor_time = 0.0
            schedule_makespan = max(0.0, max_end_time - float(jsp_anchor_time))
            print(
                "[JSPTimeBreakdown] "
                f"test_id={test_item.get('id', action)} "
                f"name={test_item.get('name', 'Unknown')} "
                f"env_effective_t={float(current_time_float):.4f} "
                f"jsp_anchor_t={float(jsp_anchor_time):.4f} "
                f"ops={len(schedule or [])} "
                f"setup_sum={float(setup_sum):.4f} "
                f"exec_sum={float(exec_sum):.4f} "
                f"estimated={float(estimated_time):.4f} "
                f"makespan={float(schedule_makespan):.4f}"
            )
        
        # 🆕 计算实际操作数（当前测试项的操作数）
        actual_operation_count = len(schedule) if schedule else 0
        
        # 🆕 累加整个episode的操作数
        self.episode_total_operation_count += actual_operation_count
        
        # 🆕 计算操作数减少（基准 - 实际）
        operation_reduction = max(0, original_operation_count - actual_operation_count)
        
        # 🆕 计算被减少操作的时间节省（用于奖励）
        time_saved = self._calculate_time_saved_from_reduced_operations(
            test_item.get('stages', []), schedule
        )
        
        # 🆕 步骤3: 更新仪器参数（基于JSP调度执行后的状态）
        # 注意：JSP调度过程中已经动态更新了仪器状态，这里主要是收集变化信息
        param_changes = self._update_instrument_parameters_from_schedule(
            test_item, schedule
        )
        
        # 🆕 记录执行后的参数空间向量（用于计算参数空间变化）
        after_param_space = self._build_parameter_space_vector()
        
        # 🆕 计算参数空间曼哈顿距离（用于GSPO奖励计算）
        param_space_manhattan_distance = self._calculate_parameter_space_manhattan_distance(
            before_param_space, after_param_space
        )
        
        # 2. 模拟执行（可配置随机噪声）
        # 🆕 修复：确保estimated_time是浮点数
        estimated_time = float(estimated_time) if isinstance(estimated_time, (int, float)) else 0.0
        if bool(getattr(self.config, 'EXECUTION_TIME_NOISE_ENABLED', True)):
            low = float(getattr(self.config, 'EXECUTION_TIME_NOISE_LOW', 0.9))
            high = float(getattr(self.config, 'EXECUTION_TIME_NOISE_HIGH', 1.1))
            if high < low:
                low, high = high, low
            actual_time = estimated_time * np.random.uniform(low, high)
        else:
            actual_time = estimated_time
        actual_time = float(actual_time)  # 🆕 确保actual_time是浮点数
        
        # 3. 更新环境状态（只更新一次）
        self.completed_tests.append(action)
        # 🆕 推理模式下：记录测试排序
        if self.mode == 'inference' and self.test_order is not None:
            self.test_order.append(action)
        
        # 🆕 修复：在加法运算之前，确保所有值都是浮点数
        self.current_time = float(self.current_time) if isinstance(self.current_time, (int, float)) else 0.0
        self.total_test_time = float(self.total_test_time) if isinstance(self.total_test_time, (int, float)) else 0.0
        is_pure_compute = self._is_pure_compute_test_item(test_item)
        self.current_time += actual_time
        self.total_test_time += actual_time
        if is_pure_compute:
            # 纯计算项：计入总时间，但不推进后续调度时钟
            self.non_blocking_time_offset += float(actual_time)
        # 🆕 修复：确保current_time和total_test_time始终是浮点数（防止类型错误）
        self.current_time = float(self.current_time)
        self.total_test_time = float(self.total_test_time)
        
        # 🆕 记录状态历史（用于增强状态编码，使状态变化更容易被网络捕捉）
        # 保存仪器参数历史
        for inst in self.instrument_instances:
            inst_id = inst['id']
            if inst_id not in self.instrument_param_history:
                self.instrument_param_history[inst_id] = []
            self.instrument_param_history[inst_id].append(
                inst.get('current_parameters', {}).copy()
            )
            # 只保留最近5次历史
            if len(self.instrument_param_history[inst_id]) > 5:
                self.instrument_param_history[inst_id].pop(0)
        
        # 记录测试项完成时间
        if action not in self.test_completion_history:
            self.test_completion_history[action] = self.current_time
        
        # 5. 检查测试结果（模拟）
        test_passed = self.simulate_test_result(test_item)
        
        # 🆕 获取测试项的不合格率（fail_rate）
        fail_rate = test_item.get('fail_rate', 0.01)  # 默认1%不合格率
        
        # 3. 检查是否所有测试完成
        all_tests_completed = len(self.completed_tests) == len(self.test_items)
        
        # 🆕 简化：不再计算step级别奖励（GSPO使用序列级别奖励）
        # 所有奖励计算已移除，只保留状态更新
        
        # 13. 检查终止条件
        done = False
        # 🆕 禁用提前终止功能（如果启用了不合格率奖励，则保留提前终止）
        if getattr(self.config, 'ENABLE_FAILURE_RATE_REWARDS', False) and self.config.FAIL_TO_STOP and not test_passed:
            # 🆕 测试失败，提前结束（发现不合格项）
            done = True
            print(f"⚠️ 测试项 {action} ({test_item.get('name', 'Unknown')}) 不合格，提前结束测试")
            print(f"   不合格率: {fail_rate:.2%}")
        elif len(self.completed_tests) == len(self.test_items):
            # 所有测试完成
            done = True
        
        # 8. 获取下一个状态
        next_state = self.get_state()
        
        # 🆕 info中只包含必要信息（用于GSPO）
        info = {
            'test_id': action,
            'test_name': test_item.get('name', f'Test_{action}'),
            'estimated_time': estimated_time,
            'actual_time': actual_time,
            'execution_time': actual_time,  # 别名，用于兼容性
            'total_time': self.total_test_time,
            'schedule_length': len(schedule),  # 🆕 调度操作数量
            'actual_operation_count': actual_operation_count,  # 🆕 当前测试项的操作数
            'episode_total_operation_count': self.episode_total_operation_count,  # 🆕 整个episode的累计操作数
            'operation_reduction': operation_reduction,  # 🆕 当前测试项的操作数减少
            'time_saved': time_saved,  # 🆕 时间节省（秒）
            'completed': len(self.completed_tests),
            'total_tests': len(self.test_items),
            'param_changes': param_changes,
            'passed': test_passed,
            'param_changes_count': sum(len(changes) for changes in param_changes.values()),
            'parameter_space_manhattan_distance': param_space_manhattan_distance,  # 🆕 参数空间曼哈顿距离（用于GSPO奖励计算）
            'schedule': schedule,  # 🆕 保存调度信息
            'simplified_stages': simplified_stages,  # 🆕 保存精简后的stages
            'fail_rate': fail_rate,  # 🆕 测试项的不合格率
            'test_failed': not test_passed,  # 🆕 测试是否失败
            'early_termination': done and not all_tests_completed  # 🆕 是否提前终止
        }
        
        return next_state, 0.0, done, info  # reward始终为0.0，GSPO使用序列级别奖励
    
    def _estimate_execution_time_with_params(self, test_item: Dict) -> float:
        """考虑参数设置的执行时间估算"""
        base_time = test_item.get('execution', {}).get('measurement_time', 1.0)
        
        # 🆕 参数设置时间
        setup_time = 0.0
        for req in test_item.get('instrument_requirements', []):
            inst_id = req.get('instrument_id')
            if inst_id < len(self.instrument_instances):
                inst = self.instrument_instances[inst_id]
                inst_type = inst['type']
                
                if 'required_parameters' in req:
                    current_params = inst.get('current_parameters', {})
                    required_params = req['required_parameters']
                    
                    for param_name, target_value in required_params.items():
                        if param_name in current_params:
                            current_value = current_params[param_name]
                            if current_value != target_value:
                                # 需要设置参数，估算设置时间
                                setup_time += 0.1  # 简化：每个参数设置0.1秒
        
        return base_time + setup_time
    
    def _estimate_execution_time_with_params(self, test_item: Dict) -> float:
        """考虑参数设置的执行时间估算"""
        base_time = test_item.get('execution', {}).get('measurement_time', 1.0)
        
        # 🆕 参数设置时间
        setup_time = 0.0
        for req in test_item.get('instrument_requirements', []):
            inst_id = req.get('instrument_id')
            if inst_id < len(self.instrument_instances):
                inst = self.instrument_instances[inst_id]
                inst_type = inst['type']
                
                if 'required_parameters' in req:
                    current_params = inst.get('current_parameters', {})
                    required_params = req['required_parameters']
                    
                    for param_name, target_value in required_params.items():
                        if param_name in current_params:
                            current_value = current_params[param_name]
                            
                            # 使用配置计算设置时间
                            inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                            if param_name in inst_config.get('parameters', {}):
                                param_config = inst_config['parameters'][param_name]
                                
                                distance = self.instrument_loader.calculate_parameter_distance(
                                    param_config, current_value, target_value
                                )
                                
                                # 距离越大，设置时间越长
                                param_setup_time = 0.1 * (1.0 + distance * 2.0)
                                setup_time += param_setup_time
        
        return base_time + setup_time
    
    def _update_instrument_parameters(self, test_item: Dict) -> Dict:
        """
        更新仪器参数并返回变化信息
        
        优先使用 resulting_parameters（测后状态），如果没有则使用 required_parameters（测前需求）
        只更新该测试项使用的仪器参数
        """
        param_changes = {}
        
        for req in test_item.get('instrument_requirements', []):
            inst_id = req.get('instrument_id')
            if inst_id < len(self.instrument_instances):
                inst = self.instrument_instances[inst_id]
                
                # 🆕 优先使用 resulting_parameters（测后状态），如果没有则使用 required_parameters
                if 'resulting_parameters' in req:
                    target_params = req['resulting_parameters']
                elif 'required_parameters' in req:
                    target_params = req['required_parameters']
                else:
                    continue  # 跳过没有参数定义的仪器需求
                
                # 记录原始参数
                original_params = inst.get('current_parameters', {}).copy()
                
                # 更新参数
                if 'current_parameters' not in inst:
                    inst['current_parameters'] = {}
                
                changes = []
                for param_name, target_value in target_params.items():
                    old_value = inst['current_parameters'].get(param_name)
                    inst['current_parameters'][param_name] = target_value
                    
                    if old_value != target_value:
                        changes.append({
                            'param': param_name,
                            'from': old_value,
                            'to': target_value
                        })
                
                if changes:
                    param_changes[inst_id] = changes
                    
                    # 🆕 更新参数历史
                    if inst_id not in self.parameter_history:
                        self.parameter_history[inst_id] = []
                    
                    self.parameter_history[inst_id].append(
                        inst['current_parameters'].copy()
                    )
                    
                    # 保持历史长度
                    if len(self.parameter_history[inst_id]) > 10:
                        self.parameter_history[inst_id].pop(0)
        
        return param_changes
    
    def _calculate_stability_penalty(self, test_item: Dict, 
                                   pre_update_params: Dict,
                                   param_changes: Dict) -> float:
        """计算参数稳定性惩罚"""
        penalty = 0.0
        
        for inst_id, changes in param_changes.items():
            if inst_id < len(self.instrument_instances):
                inst = self.instrument_instances[inst_id]
                inst_type = inst['type']
                inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                
                for change in changes:
                    param_name = change['param']
                    
                    if param_name in inst_config.get('parameters', {}):
                        param_config = inst_config['parameters'][param_name]
                        
                        # 计算变化距离
                        distance = self.instrument_loader.calculate_parameter_distance(
                            param_config, change['from'], change['to']
                        )
                        
                        # 距离越大，惩罚越大
                        penalty -= distance * self.config.PARAM_CHANGE_PENALTY
                        
                        # 🆕 频繁变化额外惩罚
                        if inst_id in self.parameter_history:
                            recent_changes = 0
                            history = self.parameter_history[inst_id]
                            
                            for i in range(1, min(5, len(history))):
                                if param_name in history[i] and param_name in history[i-1]:
                                    if history[i][param_name] != history[i-1][param_name]:
                                        recent_changes += 1
                            
                            if recent_changes >= 2:
                                penalty -= self.config.FREQUENT_CHANGE_PENALTY
        
        return penalty
    
    def _calculate_parameter_change_penalty_with_distance(self, test_item: Dict, 
                                                          param_changes: Dict) -> float:
        """
        计算参数变化惩罚（基于连续编码的距离）
        
        Args:
            test_item: 测试项配置
            param_changes: 参数变化字典 {inst_id: [{'param': name, 'from': val, 'to': val}, ...]}
        
        Returns:
            参数变化惩罚值（负值）
        """
        penalty = 0.0
        
        for inst_id, changes in param_changes.items():
            if inst_id < len(self.instrument_instances):
                inst = self.instrument_instances[inst_id]
                inst_type = inst['type']
                inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                
                for change in changes:
                    param_name = change['param']
                    
                    if param_name in inst_config.get('parameters', {}):
                        param_config = inst_config['parameters'][param_name]
                        
                        # 计算变化距离（基于连续编码）
                        distance = self.instrument_loader.calculate_parameter_distance(
                            param_config, change['from'], change['to']
                        )
                        
                        # 距离越大，惩罚越大
                        penalty -= distance * self.config.PARAM_CHANGE_PENALTY
        
        return penalty
    
    def _calculate_frequent_change_penalty(self, test_item: Dict, 
                                           param_changes: Dict) -> float:
        """
        计算频繁变化额外惩罚
        
        Args:
            test_item: 测试项配置
            param_changes: 参数变化字典
        
        Returns:
            频繁变化惩罚值（负值）
        """
        penalty = 0.0
        
        for inst_id, changes in param_changes.items():
            if inst_id in self.parameter_history:
                history = self.parameter_history[inst_id]
                
                for change in changes:
                    param_name = change['param']
                    
                    # 检查最近5次历史中该参数的频繁变化
                    recent_changes = 0
                    for i in range(1, min(5, len(history))):
                        if param_name in history[i] and param_name in history[i-1]:
                            if history[i][param_name] != history[i-1][param_name]:
                                recent_changes += 1
                    
                    # 如果最近有2次或以上变化，给予额外惩罚
                    if recent_changes >= 2:
                        penalty -= self.config.FREQUENT_CHANGE_PENALTY
        
        return penalty
    
    def _calculate_parameter_stability_reward(self, test_item: Dict, 
                                             param_changes: Dict) -> float:
        """
        计算参数稳定奖励（参数保持不变时的奖励）
        
        Args:
            test_item: 测试项配置
            param_changes: 参数变化字典
        
        Returns:
            参数稳定奖励值（正值）
        """
        reward = 0.0
        requirements = test_item.get('instrument_requirements', [])
        
        for req in requirements:
            inst_id = req.get('instrument_id')
            if inst_id < len(self.instrument_instances):
                inst = self.instrument_instances[inst_id]
                
                if 'required_parameters' in req:
                    required_params = req['required_parameters']
                    current_params = inst.get('current_parameters', {})
                    
                    # 检查每个required_parameter是否保持不变
                    for param_name, target_value in required_params.items():
                        current_value = current_params.get(param_name)
                        
                        # 如果参数值保持不变（或非常接近），给予奖励
                        if current_value is not None:
                            # 检查是否在param_changes中
                            has_change = False
                            if inst_id in param_changes:
                                for change in param_changes[inst_id]:
                                    if change['param'] == param_name:
                                        has_change = True
                                        break
                            
                            # 如果没有变化，给予稳定奖励
                            if not has_change:
                                reward += self.config.PARAM_STABILITY_REWARD
        
        return reward
    
    def _calculate_parameter_distance_reward(self, param_changes: Dict) -> float:
        """
        计算参数距离奖励（鼓励参数变化距离小）
        
        Args:
            param_changes: 参数变化字典 {inst_id: [{'param': name, 'from': val, 'to': val}, ...]}
        
        Returns:
            参数距离奖励值（正值，距离越小奖励越大）
        """
        if not param_changes:
            # 如果没有参数变化，给予小奖励（鼓励保持参数稳定）
            param_coef = getattr(self.config, 'PARAM_DISTANCE_REWARD_COEF', 0.5)
            return 0.1 * param_coef
        
        total_reward = 0.0
        total_distance = 0.0
        param_count = 0
        
        for inst_id, changes in param_changes.items():
            if inst_id >= len(self.instrument_instances):
                continue
            
            instrument = self.instrument_instances[inst_id]
            inst_type = instrument['type']
            inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
            
            for change in changes:
                param_name = change.get('param')
                if param_name not in inst_config.get('parameters', {}):
                    continue
                
                param_config = inst_config['parameters'][param_name]
                from_value = change.get('from')
                to_value = change.get('to')
                
                # 计算参数距离（0-1范围）
                distance = self.instrument_loader.calculate_parameter_distance(
                    param_config, from_value, to_value
                )
                
                total_distance += distance
                param_count += 1
        
        if param_count > 0:
            # 平均距离（0-1范围）
            avg_distance = total_distance / param_count
            
            # 奖励公式：距离越小，奖励越大
            # 当距离为0时，奖励最大（1.0 * COEF）
            # 当距离为1时，奖励最小（0.0 * COEF）
            # 使用 (1.0 - avg_distance) 作为奖励因子
            reward_factor = 1.0 - avg_distance
            
            # 应用系数
            param_coef = getattr(self.config, 'PARAM_DISTANCE_REWARD_COEF', 0.5)
            total_reward = reward_factor * param_coef
        else:
            # 没有参数变化，给予小奖励
            param_coef = getattr(self.config, 'PARAM_DISTANCE_REWARD_COEF', 0.5)
            total_reward = 0.1 * param_coef
        
        return total_reward
    
    def _build_parameter_space_vector(self) -> np.ndarray:
        """
        构建参数空间向量（所有仪器的所有参数展平成一个向量）
        
        Returns:
            parameter_vector: 参数空间向量，形状为 (total_params,)
        """
        param_vector = []
        
        for inst in self.instrument_instances:
            inst_id = inst['id']
            inst_type = inst['type']
            current_params = inst.get('current_parameters', {})
            
            # 获取仪器类型配置
            inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
            param_configs = inst_config.get('parameters', {})
            
            # 按照参数配置的顺序添加参数值
            for param_name, param_config in param_configs.items():
                param_value = current_params.get(param_name)
                
                # 如果参数值为None，使用默认值
                if param_value is None:
                    param_value = param_config.get('default', 0.0)
                
                # 🆕 修复：确保param_value是浮点数（YAML配置可能是字符串）
                if isinstance(param_value, str):
                    try:
                        param_value = float(param_value)
                    except (ValueError, TypeError):
                        param_value = 0.0
                else:
                    param_value = float(param_value) if isinstance(param_value, (int, float)) else 0.0
                
                # 归一化参数值到 [0, 1] 范围（用于距离计算）
                param_min = param_config.get('min', 0.0)
                param_max = param_config.get('max', 1.0)
                
                # 🆕 修复：确保param_min和param_max是浮点数（YAML配置可能是字符串）
                if isinstance(param_min, str):
                    try:
                        param_min = float(param_min)
                    except (ValueError, TypeError):
                        param_min = 0.0
                else:
                    param_min = float(param_min) if isinstance(param_min, (int, float)) else 0.0
                
                if isinstance(param_max, str):
                    try:
                        param_max = float(param_max)
                    except (ValueError, TypeError):
                        param_max = 1.0
                else:
                    param_max = float(param_max) if isinstance(param_max, (int, float)) else 1.0
                
                if param_max > param_min:
                    normalized_value = (param_value - param_min) / (param_max - param_min)
                    # 限制在 [0, 1] 范围内
                    normalized_value = max(0.0, min(1.0, normalized_value))
                else:
                    normalized_value = 0.0
                
                param_vector.append(normalized_value)
        
        return np.array(param_vector)
    
    def _calculate_parameter_space_manhattan_distance(self, 
                                                      before_vector: np.ndarray, 
                                                      after_vector: np.ndarray) -> float:
        """
        计算参数空间向量的曼哈顿距离
        
        Args:
            before_vector: 执行前的参数空间向量
            after_vector: 执行后的参数空间向量
        
        Returns:
            manhattan_distance: 曼哈顿距离（非负值）
        """
        if before_vector.shape != after_vector.shape:
            # 如果形状不匹配，返回0（不应该发生）
            return 0.0
        
        # 计算曼哈顿距离：L1距离 = sum(|x_i - y_i|)
        manhattan_distance = np.sum(np.abs(after_vector - before_vector))
        
        return float(manhattan_distance)
    
    def _calculate_parameter_space_change_reward(self, 
                                                 before_vector: np.ndarray, 
                                                 after_vector: np.ndarray) -> float:
        """
        计算参数空间变化奖励
        
        奖励策略：
        - 参数空间变化越大，奖励越小（负相关）
        - 鼓励模型采取仪器状态变化最小的方案
        - 使用曼哈顿距离衡量变化程度
        
        Args:
            before_vector: 执行前的参数空间向量
            after_vector: 执行后的参数空间向量
        
        Returns:
            reward: 参数空间变化奖励值（变化越小，奖励越大）
        """
        if not getattr(self.config, 'ENABLE_PARAMETER_SPACE_REWARD', False):
            return 0.0
        
        # 计算曼哈顿距离
        manhattan_distance = self._calculate_parameter_space_manhattan_distance(
            before_vector, after_vector
        )
        
        # 奖励系数
        reward_coef = getattr(self.config, 'PARAMETER_SPACE_REWARD_COEF', 0.1)
        
        # 🆕 奖励策略：变化越大，奖励越小（负相关）
        # 假设最大可能距离为参数空间维度（每个参数都变化1.0）
        max_possible_distance = len(before_vector)  # 最大可能距离
        
        if max_possible_distance > 0:
            # 归一化距离到 [0, 1]
            normalized_distance = min(1.0, manhattan_distance / max_possible_distance)
            # 奖励 = (1 - 归一化距离) * 系数
            # 距离为0时，奖励最大（1.0 * coef）
            # 距离最大时，奖励为0
            reward = (1.0 - normalized_distance) * reward_coef
        else:
            # 如果没有参数，返回0
            reward = 0.0
        
        return reward
    
    def _calculate_test_item_fail_rate(self, test_item: Dict, item_index: int = None) -> float:
        """
        根据测试项特征计算失败概率（确保有区分度）
        
        考虑因素：
        1. 操作复杂度（操作数量、stages数量）
        2. 依赖关系数量
        3. 使用的仪器数量
        4. 参数变化复杂度
        5. 预估时间
        6. 测试项索引（确保区分度）
        
        Args:
            test_item: 测试项字典
            item_index: 测试项在列表中的索引（用于确保区分度）
        
        Returns:
            fail_rate: 失败概率（0.01-0.20之间，确保有区分度）
        """
        # 1. 计算操作复杂度
        stages = test_item.get('stages', [])
        num_stages = len(stages)
        num_operations = self._count_operations_in_stages(stages)
        operation_complexity = min(num_operations / 20.0, 1.0)  # 归一化到0-1
        
        # 2. 计算依赖关系复杂度
        dependencies = test_item.get('dependencies', [])
        if not dependencies:
            # 尝试从constraints中获取依赖
            item_id = test_item.get('id')
            if item_id is not None and self.constraints:
                # 查找该测试项的依赖
                for constraint in self.constraints.values():
                    if isinstance(constraint, dict):
                        required_tests = constraint.get('required_tests', [])
                        if item_id in required_tests:
                            dependencies = required_tests
                            break
        num_dependencies = len(dependencies) if isinstance(dependencies, list) else 0
        dependency_complexity = min(num_dependencies / 5.0, 1.0)  # 归一化到0-1
        
        # 3. 计算仪器使用复杂度
        instrument_requirements = test_item.get('instrument_requirements', [])
        num_instruments = len(instrument_requirements)
        instrument_complexity = min(num_instruments / 3.0, 1.0)  # 归一化到0-1
        
        # 4. 计算参数变化复杂度
        param_complexity = 0.0
        for req in instrument_requirements:
            required_params = req.get('required_parameters', {})
            resulting_params = req.get('resulting_parameters', {})
            param_complexity += len(required_params) + len(resulting_params)
        param_complexity = min(param_complexity / 10.0, 1.0)  # 归一化到0-1
        
        # 5. 计算预估时间复杂度
        estimated_time = self._estimate_test_item_baseline_time(test_item)
        time_complexity = min(estimated_time / 10.0, 1.0)  # 归一化到0-1（假设10秒为上限）
        
        # 6. 🆕 添加测试项索引作为区分因子（确保每个测试项都有不同的失败概率）
        item_id = test_item.get('id', 0)
        # 优先使用传入的item_index，否则使用item_id
        if item_index is None:
            item_index = item_id if isinstance(item_id, int) else hash(str(item_id)) % 100
        # 使用索引创建区分度（0-0.9之间的值）
        index_factor = (item_index % 10) / 10.0
        
        # 7. 综合复杂度分数（加权平均，加入索引因子增加区分度）
        complexity_score = (
            0.25 * operation_complexity +
            0.15 * dependency_complexity +
            0.15 * instrument_complexity +
            0.15 * param_complexity +
            0.15 * time_complexity +
            0.15 * index_factor  # 🆕 添加索引因子，确保区分度
        )
        
        # 8. 将复杂度分数映射到失败概率范围（从配置读取，确保有区分度）
        # 使用非线性映射，使高复杂度测试项有更高的失败概率
        min_fail_rate = getattr(self.config, 'MIN_FAIL_RATE', 0.01)  # 最低失败概率
        max_fail_rate = getattr(self.config, 'MAX_FAIL_RATE', 0.20)  # 最高失败概率
        
        # 🆕 改进：使用更激进的非线性映射，增强区分度
        # 使用平方根函数，使不同复杂度测试项的失败概率差异更明显
        normalized_score = max(0.0, min(1.0, complexity_score))  # 确保在0-1范围
        base_fail_rate = min_fail_rate + (max_fail_rate - min_fail_rate) * (normalized_score ** 0.8)  # 使用0.8次方，增强区分度
        
        # 🆕 强制区分度：使用item_index创建更大的变化（确保每个测试项都不同）
        if item_index is not None:
            # 使用索引创建0-0.15的变化（覆盖大部分失败概率范围）
            index_variation = (item_index % 20) * 0.0075  # 0-0.1425的变化
            base_fail_rate += index_variation
        
        # 🆕 进一步增加区分度：根据测试项ID和名称的哈希值添加变化
        item_hash = hash(str(item_id) + str(test_item.get('name', ''))) % 100
        hash_variation = (item_hash % 15) * 0.003  # 0-0.042的变化
        base_fail_rate += hash_variation
        
        fail_rate = base_fail_rate
        
        # 确保在合理范围内
        fail_rate = np.clip(fail_rate, min_fail_rate, max_fail_rate)
        
        return fail_rate
    
    def _shuffle_test_item_ids(self):
        """
        训练时对 test_items 做完全随机排列（只改顺序，不改测试项 id），削弱对固定 YAML 顺序的记忆。
        """
        if not self.test_items:
            return
        
        num_items = len(self.test_items)
        permutation = np.random.permutation(num_items)
        
        shuffled_items = [self.test_items[i] for i in permutation]
        self.test_items = shuffled_items
        
        # 🔧 修复：不改变测试项ID，ID是测试项的固有属性（识别码）
        # 重排只改变列表顺序，不改变ID
        # 🔧 关键修复：也不更新约束关系中的ID引用！
        # 因为约束检查是通过 test_item.get('id') 来匹配的
        # 只要测试项ID不变，约束关系就自然保持正确
    
    def _shuffle_test_items_for_inference(self):
        """
        推理模式下对 test_items 做完全随机排列（与训练 _shuffle_test_item_ids 一致：只改顺序，不改 id）。
        """
        if not self.test_items:
            return
        
        num_items = len(self.test_items)
        permutation = np.random.permutation(num_items)
        shuffled_items = [self.test_items[i] for i in permutation]
        self.test_items = shuffled_items
        
        # 🔧 关键修复（与训练模式 _shuffle_test_item_ids 保持一致）：
        # 不改变测试项ID，ID是测试项的固有属性（识别码）
        # 不更新约束关系中的ID引用！
        # 因为约束检查是通过 test_item.get('id') 来匹配的
        # 只要测试项ID不变，约束关系就自然保持正确
    
    def _calculate_failure_rate_priority_reward(self, test_item: Dict, fail_rate: float, 
                                                position: int) -> float:
        """
        计算不合格率优先级奖励
        
        鼓励将高不合格率的测试项前置，奖励公式：
        - 不合格率越高，奖励越大
        - 位置越靠前，奖励越大
        - 奖励 = fail_rate * (1 - position_ratio) * COEF
        
        Args:
            test_item: 测试项字典
            fail_rate: 不合格率（0-1）
            position: 当前测试项在序列中的位置（从0开始）
        
        Returns:
            奖励值
        """
        total_tests = len(self.test_items)
        if total_tests == 0:
            return 0.0
        
        # 计算位置比率（0表示第一个，1表示最后一个）
        position_ratio = position / max(total_tests - 1, 1)
        
        # 奖励公式：不合格率 * (1 - 位置比率) * 系数
        # 不合格率越高，奖励越大
        # 位置越靠前（position_ratio越小），奖励越大
        reward_factor = fail_rate * (1.0 - position_ratio)
        
        # 应用系数
        total_reward = reward_factor * self.config.FAILURE_RATE_PRIORITY_REWARD_COEF
        
        return total_reward
    
    def get_state(self):
        """获取当前状态（图表示）"""
        # 🆕 获取上次参数状态（用于增强状态编码，使状态变化更容易被网络捕捉）
        previous_params = {}
        for inst in self.instrument_instances:
            inst_id = inst['id']
            if inst_id in self.instrument_param_history and len(self.instrument_param_history[inst_id]) > 1:
                previous_params[inst_id] = self.instrument_param_history[inst_id][-2]
            else:
                previous_params[inst_id] = None
        
        state_config = {
            'test_items': self.test_items,
            'instrument_instances': self.instrument_instances,
            'constraints': self.constraints,
            'previous_params': previous_params,  # 🆕 传入历史参数（用于对比）
            'completion_history': self.test_completion_history,  # 🆕 传入完成历史
        }
        state_time = self._effective_schedule_time()
        data, meta_info = self.graph_builder.build_graph_from_config(
            state_config, self.completed_tests, state_time
        )
        
        # 将 completed_tests（环境索引）转为测试项 ID，供 create_mask（与 graph_builder 中 test_items 顺序一致）
        completed_test_ids = []
        for idx in self.completed_tests:
            if 0 <= idx < len(self.test_items):
                completed_test_ids.append(self.test_items[idx].get('id', idx))
            else:
                completed_test_ids.append(idx)
        
        # 掩码使用 graph_builder 返回的 test_items 顺序（与 memory 列一致）
        sorted_test_items = meta_info.get('test_items', self.test_items)
        mask = self.graph_builder.create_mask(
            sorted_test_items, self.constraints, completed_test_ids  # 🔧 使用completed_test_ids和sorted_test_items
        )
        data.mask = mask
        
        return data
    
    def simulate_test_result(self, test_item: Dict) -> bool:
        """模拟测试结果"""
        fail_rate = test_item.get('fail_rate', 0.01)
        return np.random.random() > fail_rate
    
    def calculate_parameter_change_penalty(self, test_item: Dict) -> float:
        """计算参数变化惩罚"""
        penalty = 0.0
        requirements = test_item.get('instrument_requirements', [])
        
        for req in requirements:
            inst_id = req.get('instrument_id')
            if inst_id < len(self.instrument_instances):
                inst = self.instrument_instances[inst_id]
                inst_type = inst['type']
                
                if 'required_parameters' in req:
                    required_params = req['required_parameters']
                    current_params = inst.get('current_parameters', {})
                    inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                    
                    total_param_distance = 0.0
                    for param_name, target_value in required_params.items():
                        if param_name in inst_config.get('parameters', {}):
                            param_config = inst_config['parameters'][param_name]
                            current_value = current_params.get(
                                param_name,
                                param_config.get('default', 0.0)
                            )
                            
                            distance = self.instrument_loader.calculate_parameter_distance(
                                param_config, current_value, target_value
                            )
                            total_param_distance += distance
                    
                    # 参数变化惩罚（基于距离）
                    if total_param_distance > 0:
                        penalty -= self.config.PARAM_CHANGE_PENALTY * total_param_distance
        
        return penalty
    
    def _count_operations_in_stages(self, stages: List[Dict]) -> int:
        """
        计算stages中的操作总数
        
        Args:
            stages: 阶段列表
            
        Returns:
            操作总数
        """
        count = 0
        for stage in stages:
            # 计算setup_operations
            setup_ops = stage.get('setup_operations', [])
            count += len(setup_ops)
            
            # 计算marker_operation（如果有）
            marker_op = stage.get('marker_operation')
            if marker_op is not None:
                count += 1
        
        return count
    
    def _count_xml_operations(self, test_config: Dict) -> int:
        """
        从原始XML文件统计<操作>元素的总数量
        
        Args:
            test_config: 测试配置字典（可能包含XML文件路径信息）
        
        Returns:
            XML文件中的操作总数
        """
        try:
            # 尝试从test_config中获取XML文件路径
            xml_path = None
            
            # 方法1: 从test_config中直接获取
            if 'xml_source_path' in test_config:
                xml_path = test_config['xml_source_path']
            # 方法2: 从config中推断XML路径（基于YAML文件名）
            elif hasattr(self.config, 'TEST_CONFIG_PATH'):
                yaml_path = self.config.TEST_CONFIG_PATH
                # 尝试找到对应的XML文件
                # 例如: configs/HCE4644_MB_快速测试.yaml -> Data/testcase/HCE4644_MB_常温_快速测试.xml
                yaml_basename = os.path.basename(yaml_path)
                yaml_name = os.path.splitext(yaml_basename)[0]
                
                # 尝试多个可能的XML文件路径
                possible_paths = [
                    os.path.join('Data', 'testcase', f'{yaml_name}.xml'),
                    os.path.join('Data', 'testcase', f'{yaml_name.replace("快速测试", "常温_快速测试")}.xml'),
                    os.path.join('Data', 'testcase', f'{yaml_name.replace("快速测试", "常温")}.xml'),
                    # 如果YAML文件名包含"快速测试"，尝试替换为"常温"
                    os.path.join('Data', 'testcase', f'HCE4644_MB_常温.xml'),
                    os.path.join('Data', 'testcase', f'HCE4644_MB_常温_快速测试.xml'),
                ]
                
                for path in possible_paths:
                    if os.path.exists(path):
                        xml_path = path
                        break
            
            if xml_path and os.path.exists(xml_path):
                # 解析XML文件，统计所有<操作>元素
                tree = ET.parse(xml_path)
                root = tree.getroot()
                
                # 查找测试序列
                test_sequence = root.find('测试序列')
                if test_sequence is not None:
                    # 统计所有测试项中的所有操作
                    total_operations = 0
                    for test_item in test_sequence.findall('测试项'):
                        # 检查是否启用
                        enable_elem = test_item.find('使能')
                        if enable_elem is not None and enable_elem.text == '是':
                            test_flow = test_item.find('测试流程')
                            if test_flow is not None:
                                # 统计该测试项中的所有操作
                                operations = test_flow.findall('操作')
                                total_operations += len(operations)
                    
                    return total_operations
                else:
                    # 如果没有测试序列，尝试直接查找所有操作
                    operations = root.findall('.//操作')
                    return len(operations) if operations else 0
            else:
                # 如果找不到XML文件，返回0（使用YAML stages作为基准）
                return 0
        except Exception as e:
            # 如果解析失败，返回0（使用YAML stages作为基准）
            print(f"警告: 无法从XML文件统计操作数: {e}")
            return 0
    
    def _calculate_time_saved_from_reduced_operations(self, original_stages: List[Dict], 
                                                      schedule: List[Dict]) -> float:
        """
        计算被减少操作的时间节省
        
        Args:
            original_stages: 原始stages列表（包含所有操作）
            schedule: 实际执行的调度列表
            
        Returns:
            被减少操作的总时间成本（秒）
        """
        if not original_stages:
            return 0.0
        
        # 1. 从原始stages中提取所有操作及其时间成本
        original_operations = {}  # {operation_id: time_cost}
        operation_id_counter = 0
        
        for stage in original_stages:
            # 处理setup_operations
            setup_ops = stage.get('setup_operations', [])
            for op in setup_ops:
                inst_id = op.get('instrument_id')
                action = op.get('action', '')
                
                if inst_id is not None and inst_id >= 0 and inst_id < len(self.instrument_instances):
                    instrument = self.instrument_instances[inst_id]
                    inst_type = instrument['type']
                    
                    # 🆕 恢复：基于参数距离计算操作时间
                    inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                    op_config = inst_config.get('operations', {}).get(action, {})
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
                    op_params = op.get('parameters', {})
                    if op_params:
                        # 获取当前仪器参数
                        current_params = self.instrument_instances[inst_id].get('current_parameters', {})
                        
                        # 提取参数值（转换为英文参数名）
                        param_values = self._extract_parameter_values_from_operation(
                            inst_type, action, op_params
                        )
                        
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
                    
                    # 创建操作ID（用于匹配）
                    op_id = f"{inst_id}_{action}_{operation_id_counter}"
                    original_operations[op_id] = {
                        'time_cost': op_time,
                        'instrument_id': inst_id,
                        'action': action,
                        'operation_index': operation_id_counter
                    }
                    operation_id_counter += 1
            
            # 处理marker_operation
            marker_op = stage.get('marker_operation')
            if marker_op:
                inst_id = marker_op.get('instrument_id')
                action = marker_op.get('action', '')
                
                if inst_id is not None and inst_id >= 0 and inst_id < len(self.instrument_instances):
                    instrument = self.instrument_instances[inst_id]
                    inst_type = instrument['type']
                    
                    # 🆕 恢复：基于参数距离计算操作时间（marker操作）
                    inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                    op_config = inst_config.get('operations', {}).get(action, {})
                    base_time = op_config.get('time_cost', 0.3)  # marker操作默认0.3秒
                    # 🆕 修复：确保base_time是浮点数（YAML配置可能是字符串）
                    if isinstance(base_time, str):
                        try:
                            base_time = float(base_time)
                        except (ValueError, TypeError):
                            base_time = 0.3
                    else:
                        base_time = float(base_time)
                    
                    # 计算参数变化的时间成本
                    op_time = base_time  # 默认使用基础时间
                    marker_params = marker_op.get('parameters', {})
                    if marker_params:
                        # 获取当前仪器参数
                        current_params = self.instrument_instances[inst_id].get('current_parameters', {})
                        
                        # 提取参数值（转换为英文参数名）
                        param_values = self._extract_parameter_values_from_operation(
                            inst_type, action, marker_params
                        )
                        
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
                    
                    op_id = f"{inst_id}_{action}_marker_{operation_id_counter}"
                    original_operations[op_id] = {
                        'time_cost': op_time,
                        'instrument_id': inst_id,
                        'action': action,
                        'operation_index': operation_id_counter,
                        'is_marker': True
                    }
                    operation_id_counter += 1
        
        # 2. 从schedule中提取实际执行的操作
        executed_operations = set()  # 存储已执行的操作标识
        
        for scheduled_op in schedule:
            inst_id = scheduled_op.get('instrument_id')
            action = scheduled_op.get('action', '')
            op_name = scheduled_op.get('operation_name', '')
            
            # 创建操作标识（用于匹配）
            # 优先使用action（中文），如果没有则使用operation_name（英文）
            op_identifier = action if action else op_name
            
            if inst_id is not None and inst_id >= 0:
                # 尝试匹配原始操作
                for op_id, op_info in original_operations.items():
                    if (op_info['instrument_id'] == inst_id and 
                        (op_info['action'] == op_identifier or 
                         op_info['action'] == action or
                         op_info['action'] == op_name)):
                        executed_operations.add(op_id)
                        break
        
        # 3. 计算被减少操作的总时间成本
        total_time_saved = 0.0
        for op_id, op_info in original_operations.items():
            if op_id not in executed_operations:
                # 该操作被减少了，累加其时间成本
                time_cost = op_info['time_cost']
                # 🆕 修复：确保time_cost是浮点数
                if isinstance(time_cost, str):
                    try:
                        time_cost = float(time_cost)
                    except (ValueError, TypeError):
                        time_cost = 0.0
                else:
                    time_cost = float(time_cost)
                total_time_saved += time_cost
        
        return float(total_time_saved)  # 🆕 确保返回值是浮点数
    
    def _simplify_stages_by_current_state(self, test_item: Dict) -> List[Dict]:
        """
        根据当前仪器状态精简stages，删减冗余操作
        
        Args:
            test_item: 测试项配置
            
        Returns:
            精简后的stages列表
        """
        stages = test_item.get('stages', [])
        if not stages:
            return []
        
        simplified_stages = []
        # 用“全局当前状态 + 阶段内已应用操作”做滚动判定，去除同测试项内重复设置
        # {instrument_id: {param_name: value}}
        simulated_params_by_inst = {}
        for inst in self.instrument_instances:
            inst_id = inst.get('id')
            if inst_id is not None:
                simulated_params_by_inst[int(inst_id)] = copy.deepcopy(
                    inst.get('current_parameters', {})
                )
        fixture_inst_id = next(
            (
                int(inst.get('id'))
                for inst in self.instrument_instances
                if inst.get('type') == 'test_fixture' and inst.get('id') is not None
            ),
            None,
        )
        
        # 处理每个stage
        for stage in stages:
            simplified_stage = {
                'stage_id': stage.get('stage_id'),
                'setup_operations': [],
                'marker_operation': stage.get('marker_operation'),
            }
            
            # 精简setup_operations（非夹具）
            setup_ops = stage.get('setup_operations', [])
            for op in setup_ops:
                if isinstance(op, dict) and is_fixture_switch_operation(
                    action=op.get('action'),
                    instrument=op.get('instrument'),
                ):
                    continue

                inst_id = op.get('instrument_id')
                
                # 如果instrument_id为None，保留该操作（可能是特殊操作）
                if inst_id is None:
                    simplified_stage['setup_operations'].append(op)
                    continue
                
                # 检查该操作是否冗余
                if inst_id >= len(self.instrument_instances):
                    # 无效的instrument_id，跳过
                    continue
                
                instrument = self.instrument_instances[inst_id]
                inst_type = instrument['type']
                current_params = simulated_params_by_inst.setdefault(
                    int(inst_id),
                    copy.deepcopy(instrument.get('current_parameters', {}))
                )
                
                # 获取该操作设置的参数
                action = op.get('action', '')
                op_params = op.get('parameters', {})
                
                # 从操作中提取参数值
                param_values = self._extract_parameter_values_from_operation(
                    inst_type, action, op_params
                )
                
                # 检查是否需要该操作
                # 核心原则：只要该操作不会改变“全局仪器状态”，就视为冗余并去重。
                # 这里基于滚动状态判定：同测试项内前序操作造成的状态变化也会被考虑。
                is_redundant = False
                if param_values:
                    all_params_already_match = True
                    for param_name, target_value in param_values.items():
                        current_value = current_params.get(
                            param_name,
                            self._get_default_parameter_value(inst_type, param_name)
                        )
                        if not self._values_match(current_value, target_value):
                            all_params_already_match = False
                            break
                    if all_params_already_match:
                        is_redundant = True
                
                # 如果操作不冗余，添加到精简后的stages，并更新滚动状态
                if not is_redundant:
                    simplified_stage['setup_operations'].append(op)
                    if param_values:
                        current_params.update(param_values)

            stage_fixture_id = fixture_instrument_id_from_stage(stage) or fixture_inst_id
            fixture_current = {}
            if stage_fixture_id is not None:
                fixture_current = simulated_params_by_inst.setdefault(
                    int(stage_fixture_id),
                    {},
                )
            updated_fixture = apply_fixture_redundancy_to_simplified_stage(
                stage,
                simplified_stage,
                fixture_current,
                all_stages=stages,
            )
            if stage_fixture_id is not None and updated_fixture is not None:
                simulated_params_by_inst[int(stage_fixture_id)] = updated_fixture
            
            simplified_stages.append(simplified_stage)
        
        return simplified_stages
    
    def _extract_parameter_values_from_operation(self, inst_type: str, action: str, 
                                                  parameters: Dict) -> Dict:
        """
        从操作中提取参数值
        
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
            
            # 映射到英文参数名
            # 对电源保护动作做专门分流：XML常见参数键仍是“电流/电压”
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
                    # 测试夹具的测量模式是字符串
                    param_values[param_name] = str(value_str)
                else:
                    param_values[param_name] = float(value_str)
            except (ValueError, TypeError):
                continue
        
        return param_values

    def _extract_op_delay_seconds(self, op_params: Dict, key: str,
                                  apply_zero_ms_comm_floor: bool = False) -> float:
        """从操作参数提取延时（ms->s）。"""
        if not isinstance(op_params, dict):
            return 0.0
        raw = op_params.get(key)
        if raw is None:
            return 0.0
        try:
            ms = float(str(raw).strip())
        except (TypeError, ValueError):
            return 0.0
        if ms < 0:
            ms = 0.0
        if apply_zero_ms_comm_floor and ms == 0.0:
            ms = 5.0
        return ms / 1000.0
    
    def _get_default_parameter_value(self, inst_type: str, param_name: str):
        """获取参数的默认值"""
        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
        param_config = inst_config.get('parameters', {}).get(param_name, {})
        return param_config.get('default', 0.0)
    
    def _values_match(self, val1, val2, tolerance: float = 1e-6) -> bool:
        """检查两个值是否匹配（考虑数值误差）"""
        if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
            return abs(float(val1) - float(val2)) < tolerance
        return str(val1) == str(val2)
    
    def _update_instrument_parameters_from_schedule(self, test_item: Dict, 
                                                    schedule: List[Dict]) -> Dict:
        """
        根据JSP调度结果更新仪器参数
        
        注意：JSP调度过程中已经动态更新了仪器状态，这里主要是：
        1. 收集参数变化信息
        2. 根据resulting_parameters确保最终状态正确
        3. 更新参数历史
        
        Args:
            test_item: 测试项配置
            schedule: JSP调度结果（已经执行了状态更新）
            
        Returns:
            参数变化信息
        """
        param_changes = {}
        
        # 记录调度前的参数状态（用于计算变化）
        pre_schedule_params = {}
        for inst in self.instrument_instances:
            pre_schedule_params[inst['id']] = inst.get('current_parameters', {}).copy()
        
        # 收集调度过程中的参数变化（JSP已经更新了状态）
        for req in test_item.get('instrument_requirements', []):
            inst_id = req.get('instrument_id')
            if inst_id < 0 or inst_id >= len(self.instrument_instances):
                continue
            
            instrument = self.instrument_instances[inst_id]
            current_params = instrument.get('current_parameters', {})
            pre_params = pre_schedule_params.get(inst_id, {})
            
            changes = []
            for param_name, current_value in current_params.items():
                old_value = pre_params.get(param_name)
                if old_value != current_value:
                    changes.append({
                        'param': param_name,
                        'from': old_value,
                        'to': current_value
                    })
            
            if changes:
                param_changes[inst_id] = changes
        
        # 最后，根据test_item的resulting_parameters更新最终状态
        for req in test_item.get('instrument_requirements', []):
            inst_id = req.get('instrument_id')
            if inst_id < 0 or inst_id >= len(self.instrument_instances):
                continue
            
            if 'resulting_parameters' in req:
                instrument = self.instrument_instances[inst_id]
                if 'current_parameters' not in instrument:
                    instrument['current_parameters'] = {}
                
                for param_name, target_value in req['resulting_parameters'].items():
                    old_value = instrument['current_parameters'].get(param_name)
                    instrument['current_parameters'][param_name] = target_value
                    
                    if old_value != target_value:
                        if inst_id not in param_changes:
                            param_changes[inst_id] = []
                        # 检查是否已经记录过这个变化
                        already_recorded = any(
                            c['param'] == param_name and c['to'] == target_value
                            for c in param_changes.get(inst_id, [])
                        )
                        if not already_recorded:
                            param_changes[inst_id].append({
                                'param': param_name,
                                'from': old_value,
                                'to': target_value
                            })
        
        # 🆕 更新参数历史
        for inst_id, changes in param_changes.items():
            if inst_id < len(self.instrument_instances):
                inst = self.instrument_instances[inst_id]
                if inst_id not in self.parameter_history:
                    self.parameter_history[inst_id] = []
                
                self.parameter_history[inst_id].append(
                    inst.get('current_parameters', {}).copy()
                )
                
                # 保持历史长度
                if len(self.parameter_history[inst_id]) > 10:
                    self.parameter_history[inst_id].pop(0)
        
        return param_changes
    
    def generate_test_case_xml(self, test_order: Optional[List[int]] = None, 
                               output_path: str = None,
                               append_mode: bool = False) -> Optional[str]:
        """
        生成测试用例XML文件（仅在推理模式下可用）
        
        支持两种模式：
        1. 逐项累积模式（test_order=None）：使用环境内部记录的test_order（从step()中累积）
        2. 统一接收模式（test_order不为None）：使用传入的完整测试项序列（支持可变序列长度）
        
        Args:
            test_order: 测试项ID列表（排序后的）
                       - 如果为None，使用环境内部记录的self.test_order（逐项累积方式）
                       - 如果不为None，使用传入的序列（统一接收方式，支持可变序列长度）
            output_path: 输出XML文件路径，如果为None则自动生成
            append_mode: 是否追加模式（用于增量生成，将新测试项追加到现有XML文件）
                        - True: 追加模式，如果文件存在则追加新的测试项
                        - False: 覆盖模式，如果文件存在则覆盖
        
        Returns:
            生成的XML文件路径，如果模式为训练模式则返回None
        """
        # 训练模式下禁用此功能
        if self.mode == 'train':
            return None
        
        # 确定使用的测试排序
        if test_order is None:
            # 模式1：使用环境内部记录的test_order（逐项累积方式）
            if not self.test_order or len(self.test_order) == 0:
                print("警告: 没有测试排序记录，无法生成XML")
                return None
            test_order_to_use = self.test_order.copy()
        else:
            # 模式2：使用传入的序列（统一接收方式，支持可变序列长度）
            if len(test_order) == 0:
                print("警告: 传入的测试排序为空，无法生成XML")
                return None
            test_order_to_use = test_order
        
        # 检查是否有测试配置
        if self.test_suite_config is None:
            print("警告: 没有测试配置，无法生成XML")
            return None
        
        # 导入必要的模块
        import os
        import yaml
        import tempfile
        from datetime import datetime
        
        # 生成输出路径
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"test_case_{timestamp}.xml"
        
        # 使用YAML到XML转换器生成XML
        try:
            # 需要将test_suite_config保存为临时YAML文件
            with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
                yaml.dump(self.test_suite_config, f, allow_unicode=True, default_flow_style=False)
                temp_yaml_path = f.name
            
            # 转换（支持追加模式）
            if append_mode and os.path.exists(output_path):
                # 追加模式：只追加新的测试项（从上次生成的位置开始）
                if self.xml_generated_count is not None and self.xml_generated_count < len(test_order_to_use):
                    new_items = test_order_to_use[self.xml_generated_count:]
                    if new_items:
                        self.xml_converter.append_test_items_to_xml(
                            temp_yaml_path,
                            new_items,
                            output_path
                        )
                        self.xml_generated_count = len(test_order_to_use)
                else:
                    # 如果计数无效，追加所有测试项
                    self.xml_converter.append_test_items_to_xml(
                        temp_yaml_path,
                        test_order_to_use,
                        output_path
                    )
                    self.xml_generated_count = len(test_order_to_use)
            else:
                # 覆盖模式：生成完整XML
                self.xml_converter.convert_test_order_to_xml(
                    temp_yaml_path,
                    test_order_to_use,
                    output_path
                )
                # 更新计数
                if self.xml_generated_count is not None:
                    self.xml_generated_count = len(test_order_to_use)
            
            # 清理临时文件
            import os
            os.unlink(temp_yaml_path)
            
            print(f"测试用例XML已生成: {output_path} (测试项数: {len(test_order_to_use)})")
            return output_path
            
        except Exception as e:
            print(f"生成XML时出错: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def generate_single_test_item_xml(self, test_item_id: int, 
                                     output_path: str = None,
                                     append_mode: bool = False) -> Optional[str]:
        """
        生成单个测试项的XML（逐项接收方式）
        
        用于逐项接收测试项的场景，每次接收一个测试项ID，生成或追加到XML文件
        
        Args:
            test_item_id: 测试项ID
            output_path: 输出XML文件路径，如果为None则自动生成
            append_mode: 是否追加模式（True: 追加到现有文件，False: 创建新文件）
        
        Returns:
            生成的XML文件路径，如果模式为训练模式则返回None
        """
        # 训练模式下禁用此功能
        if self.mode == 'train':
            return None
        
        # 验证测试项ID
        if test_item_id < 0 or test_item_id >= len(self.test_items):
            print(f"警告: 无效的测试项ID {test_item_id}")
            return None
        
        # 检查是否有测试配置
        if self.test_suite_config is None:
            print("警告: 没有测试配置，无法生成XML")
            return None
        
        # 导入必要的模块
        import os
        import yaml
        import tempfile
        from datetime import datetime
        
        # 生成输出路径
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"test_case_{timestamp}.xml"
        
        # 使用YAML到XML转换器生成单个测试项的XML
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False, encoding='utf-8') as f:
                yaml.dump(self.test_suite_config, f, allow_unicode=True, default_flow_style=False)
                temp_yaml_path = f.name
            
            # 转换单个测试项（支持追加模式）
            if append_mode and os.path.exists(output_path):
                # 追加模式：追加单个测试项到现有XML
                self.xml_converter.append_single_test_item_to_xml(
                    temp_yaml_path,
                    test_item_id,
                    output_path
                )
            else:
                # 覆盖模式：生成包含单个测试项的XML
                self.xml_converter.convert_test_order_to_xml(
                    temp_yaml_path,
                    [test_item_id],
                    output_path
                )
            
            # 清理临时文件
            os.unlink(temp_yaml_path)
            
            print(f"测试项 {test_item_id} 的XML已生成: {output_path}")
            return output_path
            
        except Exception as e:
            print(f"生成XML时出错: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _estimate_test_item_baseline_time(self, test_item: Dict) -> float:
        """
        估算单个测试项的基准耗时（用于归一化）
        
        Args:
            test_item: 测试项配置
            
        Returns:
            该测试项的基准耗时（秒）
        """
        # 初始化仪器参数为默认值（用于基准计算）
        baseline_instrument_params = {}
        for inst in self.instrument_instances:
            inst_id = inst['id']
            baseline_instrument_params[inst_id] = self._get_default_parameters(inst['type'])
        
        # 计算该测试项的操作时间（基于stages）
        test_item_operation_time = 0.0
        stages = test_item.get('stages', [])
        
        for stage in stages:
            # 处理setup_operations
            setup_ops = stage.get('setup_operations', [])
            for op in setup_ops:
                inst_id = op.get('instrument_id')
                action = op.get('action', '')
                
                if inst_id is not None and inst_id >= 0 and inst_id < len(self.instrument_instances):
                    instrument = self.instrument_instances[inst_id]
                    inst_type = instrument['type']
                    
                    # 获取操作配置（通过description查找）
                    inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                    all_operations = inst_config.get('operations', {})
                    op_config = None
                    for op_name, op_cfg in all_operations.items():
                        if op_cfg.get('description') == action:
                            op_config = op_cfg
                            break
                    if not op_config:
                        op_config = {}
                    base_time = op_config.get('time_cost', 0.1)
                    
                    # 计算参数变化的时间成本
                    op_time = base_time
                    op_params = op.get('parameters', {})
                    if op_params:
                        current_params = baseline_instrument_params.get(inst_id, {})
                        param_values = self._extract_parameter_values_from_operation(
                            inst_type, action, op_params
                        )
                        
                        total_distance = 0.0
                        param_count = 0
                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                param_config = inst_config['parameters'][param_name]
                                current_value = current_params.get(
                                    param_name,
                                    param_config.get('default', 0.0)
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
                        
                        # 更新基准参数
                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                baseline_instrument_params[inst_id][param_name] = target_value
                    
                    test_item_operation_time += op_time
            
            # 处理marker_operation
            marker_op = stage.get('marker_operation')
            if marker_op:
                inst_id = marker_op.get('instrument_id')
                action = marker_op.get('action', '')
                
                if inst_id is not None and inst_id >= 0 and inst_id < len(self.instrument_instances):
                    instrument = self.instrument_instances[inst_id]
                    inst_type = instrument['type']
                    
                    inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                    all_operations = inst_config.get('operations', {})
                    op_config = None
                    for op_name, op_cfg in all_operations.items():
                        if op_cfg.get('description') == action:
                            op_config = op_cfg
                            break
                    if not op_config:
                        op_config = {}
                    base_time = op_config.get('time_cost', 0.3)
                    
                    op_time = base_time
                    marker_params = marker_op.get('parameters', {})
                    if marker_params:
                        current_params = baseline_instrument_params.get(inst_id, {})
                        param_values = self._extract_parameter_values_from_operation(
                            inst_type, action, marker_params
                        )
                        
                        total_distance = 0.0
                        param_count = 0
                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                param_config = inst_config['parameters'][param_name]
                                current_value = current_params.get(
                                    param_name,
                                    param_config.get('default', 0.0)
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
                        
                        # 更新基准参数
                        for param_name, target_value in param_values.items():
                            if param_name in inst_config.get('parameters', {}):
                                baseline_instrument_params[inst_id][param_name] = target_value
                    
                    test_item_operation_time += op_time
        
        # 加上测量时间
        measurement_time = 0.0 if stages else test_item.get('execution', {}).get('measurement_time', 1.0)
        test_item_total_time = test_item_operation_time + measurement_time
        
        return test_item_total_time
    
    def _estimate_original_yaml_baseline_time(self) -> float:
        """
        估算原始YAML文件的基准耗时
        
        该方法遍历所有测试项的stages，计算每个操作的时间成本（基于操作配置和参数变化），
        并累加所有测试项的测量时间，得到原始YAML文件的基准总耗时。
        
        Returns:
            原始YAML文件的基准耗时（秒）
        """
        total_baseline_time = 0.0
        
        # 初始化仪器参数为默认值（用于基准计算）
        baseline_instrument_params = {}
        for inst in self.instrument_instances:
            inst_id = inst['id']
            baseline_instrument_params[inst_id] = self._get_default_parameters(inst['type'])
        
        # 遍历所有测试项
        for test_item in self.test_items:
            # 1. 计算该测试项的操作时间（基于stages）
            test_item_operation_time = 0.0
            stages = test_item.get('stages', [])
            
            for stage in stages:
                # 处理setup_operations
                setup_ops = stage.get('setup_operations', [])
                for op in setup_ops:
                    inst_id = op.get('instrument_id')
                    action = op.get('action', '')
                    
                    if inst_id is not None and inst_id >= 0 and inst_id < len(self.instrument_instances):
                        instrument = self.instrument_instances[inst_id]
                        inst_type = instrument['type']
                        
                        # 获取操作配置（通过description查找）
                        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                        all_operations = inst_config.get('operations', {})
                        op_config = None
                        for op_name, op_cfg in all_operations.items():
                            if op_cfg.get('description') == action:
                                op_config = op_cfg
                                break
                        if not op_config:
                            op_config = {}
                        base_time = op_config.get('time_cost', 0.1)
                        
                        # 计算参数变化的时间成本
                        op_time = base_time  # 默认使用基础时间
                        op_params = op.get('parameters', {})
                        if op_params:
                            # 获取基准参数（使用默认值）
                            current_params = baseline_instrument_params.get(inst_id, {})
                            
                            # 提取参数值（转换为英文参数名）
                            param_values = self._extract_parameter_values_from_operation(
                                inst_type, action, op_params
                            )
                            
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
                            
                            # 更新基准参数（模拟操作执行后的状态）
                            for param_name, target_value in param_values.items():
                                if param_name in inst_config.get('parameters', {}):
                                    baseline_instrument_params[inst_id][param_name] = target_value
                        
                        delay_before_s = self._extract_op_delay_seconds(op_params, '操作前延时')
                        delay_after_s = self._extract_op_delay_seconds(op_params, '操作后延时')
                        if inst_type == 'test_fixture' and action == '切换':
                            switch_after_s = self._extract_op_delay_seconds(
                                op_params, '操作后延时', apply_zero_ms_comm_floor=True
                            )
                            if switch_after_s > 0:
                                op_time = switch_after_s
                            op_time += delay_before_s
                        else:
                            op_time += (delay_before_s + delay_after_s)
                        test_item_operation_time += op_time
                
                # 处理marker_operation
                marker_op = stage.get('marker_operation')
                if marker_op:
                    inst_id = marker_op.get('instrument_id')
                    action = marker_op.get('action', '')
                    
                    if inst_id is not None and inst_id >= 0 and inst_id < len(self.instrument_instances):
                        instrument = self.instrument_instances[inst_id]
                        inst_type = instrument['type']
                        
                        # 获取操作配置（通过description查找）
                        inst_config = self.instrument_loader.instrument_types.get(inst_type, {})
                        all_operations = inst_config.get('operations', {})
                        op_config = None
                        for op_name, op_cfg in all_operations.items():
                            if op_cfg.get('description') == action:
                                op_config = op_cfg
                                break
                        if not op_config:
                            op_config = {}
                        base_time = op_config.get('time_cost', 0.3)  # marker操作默认0.3秒
                        
                        # 计算参数变化的时间成本
                        op_time = base_time  # 默认使用基础时间
                        marker_params = marker_op.get('parameters', {})
                        if marker_params:
                            # 获取基准参数
                            current_params = baseline_instrument_params.get(inst_id, {})
                            
                            # 提取参数值
                            param_values = self._extract_parameter_values_from_operation(
                                inst_type, action, marker_params
                            )
                            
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
                            
                            # 更新基准参数
                            for param_name, target_value in param_values.items():
                                if param_name in inst_config.get('parameters', {}):
                                    baseline_instrument_params[inst_id][param_name] = target_value
                        
                        delay_before_s = self._extract_op_delay_seconds(marker_params, '操作前延时')
                        delay_after_s = self._extract_op_delay_seconds(marker_params, '操作后延时')
                        if inst_type == 'test_fixture' and action == '切换':
                            switch_after_s = self._extract_op_delay_seconds(
                                marker_params, '操作后延时', apply_zero_ms_comm_floor=True
                            )
                            if switch_after_s > 0:
                                op_time = switch_after_s
                            op_time += delay_before_s
                        else:
                            op_time += (delay_before_s + delay_after_s)
                        test_item_operation_time += op_time
            
            # 2. 加上测量时间
            measurement_time = 0.0 if stages else test_item.get('execution', {}).get('measurement_time', 1.0)
            test_item_total_time = test_item_operation_time + measurement_time
            
            # 3. 累加到总基准时间
            total_baseline_time += test_item_total_time
        
        return total_baseline_time
    
    def generate_default_test_config(self) -> Dict:
        """生成默认测试配置（仅使用参数编码）"""
        # 创建简单的测试配置用于开发测试
        return {
            'instrument_instances': [
                {'id': 0, 'type': 'dc_power_supply', 'name': 'PSU1'},
                {'id': 1, 'type': 'oscilloscope', 'name': 'SCOPE1'},
            ],
            'test_items': [
                {
                    'id': 0,
                    'name': 'VDD_5V_TEST',
                    'type': 'power',
                    'fail_rate': 0.02,
                    'priority': 1,
                    'execution': {'measurement_time': 0.5},
                    'instrument_requirements': [
                        {
                            'instrument_id': 0,
                            'required_parameters': {
                                'voltage': 5.0,
                                'current_limit': 1.0
                            }
                        }
                    ]
                },
                {
                    'id': 1,
                    'name': 'SIGNAL_TEST',
                    'type': 'timing',
                    'fail_rate': 0.05,
                    'priority': 2,
                    'execution': {'measurement_time': 1.0},
                    'instrument_requirements': [
                        {
                            'instrument_id': 1,
                            'required_parameters': {
                                'vertical_scale': 1.0,
                                'horizontal_scale': 0.001
                            }
                        }
                    ]
                }
            ],
            'constraints': {
                'sequential': [[0, 1]]  # 测试项0必须在测试项1之前
            }
        }
    
    def _compute_relative_performance_reward(self, total_time: float, info: Dict) -> Tuple[float, Dict]:
        """
        计算相对性能比较奖励（根据AI建议，只包含相对性能比较）
        
        Args:
            total_time: 当前episode的总时间
            info: episode信息
            
        Returns:
            (relative_reward, reward_decomposition): 相对奖励和奖励分解
        """
        rewards = []
        reward_decomposition = {
            'best_improvement': 0.0,
            'avg_improvement': 0.0,
            'rank_reward': 0.0
        }
        
        # 1. 与历史最佳比较（修复：使用平滑函数，避免奖励跳变）
        if self.best_time < float('inf'):
            if total_time < self.best_time:
                # 打破纪录！使用平滑函数计算奖励，避免突然跳变
                improvement = (self.best_time - total_time) / (self.best_time + 1e-8)
                # 🆕 使用sigmoid函数平滑奖励，避免突然跳变
                max_reward = 5.0
                # sigmoid函数：1 / (1 + exp(-k * x))，k控制平滑度
                sigmoid_factor = 1.0 / (1.0 + np.exp(-improvement * 20))  # k=20，使奖励变化更平滑
                best_reward = max_reward * sigmoid_factor
                rewards.append(best_reward)
                reward_decomposition['best_improvement'] = best_reward
                self.best_time = total_time
            else:
                # 🆕 修复：即使没有打破纪录，如果接近最佳，也给予小奖励（防止奖励持续下降）
                gap_ratio = (total_time - self.best_time) / (self.best_time + 1e-8)
                if gap_ratio < 0.15:  # 在最佳时间的15%以内
                    # 🆕 使用平滑函数计算接近奖励
                    best_reward = 1.0 * (1.0 - gap_ratio / 0.15)  # 0-1.0的奖励
                    rewards.append(best_reward)
                    reward_decomposition['best_improvement'] = best_reward
                else:
                    reward_decomposition['best_improvement'] = 0.0
        else:
            # 第一次运行，记录为最佳
            self.best_time = total_time
            # 🆕 优化：如果设置了采样索引，显示"采样N"，否则显示"初始化"
            sample_index = getattr(self, 'sample_index', None)
            if sample_index is not None:
                print(f"📊 采样{sample_index}：执行时间 = {total_time:.2f}s")
            else:
                print(f"📊 初始化：执行时间 = {total_time:.2f}s")
            reward_decomposition['best_improvement'] = 0.0
        
        # 更新最差时间
        if total_time > self.worst_time:
            self.worst_time = total_time
        
        # 2. 与历史平均比较（修复：使用更大的窗口和更平滑的函数）
        if len(self.episode_times) > 0:
            # 🆕 使用更大的窗口（20个episode），减少波动
            window_size = min(20, len(self.episode_times))
            avg_time = np.mean(self.episode_times[-window_size:])
            if avg_time > 0:
                improvement_ratio = (avg_time - total_time) / (avg_time + 1e-8)
                # 🆕 使用更平滑的奖励函数（tanh），避免奖励突然下降
                avg_reward = 2.0 * np.tanh(improvement_ratio * 2.0)  # 使用tanh平滑，范围[-2.0, 2.0]
                rewards.append(avg_reward)
                reward_decomposition['avg_improvement'] = avg_reward
            else:
                reward_decomposition['avg_improvement'] = 0.0
        else:
            reward_decomposition['avg_improvement'] = 0.0
        
        # 3. 排名奖励（percentile）
        if len(self.episode_times) >= 5:
            sorted_times = sorted(self.episode_times)
            # 计算当前时间的排名
            rank = sum(1 for t in sorted_times if t < total_time) / len(sorted_times)  # 0-1，越小越好
            rank_reward = (1.0 - rank) * 2.0  # 前10%得1.8奖励，后10%得0.2
            rewards.append(rank_reward)
            reward_decomposition['rank_reward'] = rank_reward
        
        # 记录当前时间（在计算排名之后，避免包含当前时间）
        self.episode_times.append(total_time)
        # 限制历史长度（最多保留1000个）
        if len(self.episode_times) > 1000:
            self.episode_times.pop(0)
        
        # 组合奖励
        total_relative_reward = sum(rewards)
        
        # 🆕 调试输出（每10个episode打印一次）
        if len(self.episode_times) % 10 == 0 and len(self.episode_times) > 0:
            print(f"📈 相对性能奖励分解 (episode #{len(self.episode_times)}):")
            print(f"   总时间: {total_time:.2f}s | 最佳: {self.best_time:.2f}s | 平均: {np.mean(self.episode_times[-10:]):.2f}s")
            print(f"   奖励: 最佳改进={reward_decomposition['best_improvement']:.3f}, "
                  f"平均改进={reward_decomposition['avg_improvement']:.3f}, "
                  f"排名={reward_decomposition['rank_reward']:.3f}")
            print(f"   总相对奖励: {total_relative_reward:.3f}")
        
        return total_relative_reward, reward_decomposition