"""
参考网络 - 用于GSPO的KL散度约束
"""

import torch
import torch.nn as nn
from typing import List, Optional
import copy
import os
import numpy as np


class ReferenceNetwork:
    """
    参考模型（策略网络的冻结副本）
    用于GSPO的KL散度约束，防止策略偏离太远
    """
    
    def __init__(self, policy_net, config, pretrained_model_path: Optional[str] = None):
        """
        初始化参考网络

        Args:
            policy_net: 当前策略网络（无外部参考时作为副本来源）
            config: 配置对象
            pretrained_model_path: 跨任务/增量训练时的旧策略 checkpoint（AIj建议：KL 约束对象）
        """
        self.reference_net = copy.deepcopy(policy_net)
        self.cross_task_frozen = False

        if pretrained_model_path and os.path.exists(pretrained_model_path):
            print(f"📂 增量/跨任务参考模型: {pretrained_model_path}")
            from utils.model_utils import load_pretrained_model

            if load_pretrained_model(self.reference_net, pretrained_model_path, config):
                self.cross_task_frozen = bool(
                    getattr(config, "GSPO_REF_FREEZE_CROSS_TASK", True)
                )
                if self.cross_task_frozen:
                    print(
                        "   🔒 参考网络已冻结（跨芯片旧策略，不随当前策略 performance 更新）"
                    )
            else:
                print("   ⚠️ 参考 checkpoint 加载失败，回退为复制当前策略网络")
        elif pretrained_model_path:
            print(
                f"   ⚠️ 参考模型路径不存在: {pretrained_model_path}，"
                "参考网络改为复制当前策略网络参数。"
            )
        
        # 冻结参考网络参数
        for param in self.reference_net.parameters():
            param.requires_grad = False
        
        self.device = config.DEVICE
        self.update_frequency = getattr(config, 'GSPO_REF_UPDATE_FREQ', 100)
        self.step_count = 0
        self.use_dynamic_graph = getattr(config, 'USE_DYNAMIC_GRAPH', True)
        
        # 🆕 性能跟踪（只使用测试时间作为基准）
        self.initial_performance = None  # 初始性能（平均执行时间）
        self.performance_evaluated = False  # 是否已评估初始性能
        
        # 🆕 性能比较参数
        self.performance_window_size = getattr(config, 'GSPO_REF_PERF_WINDOW', 20)  # 性能评估窗口大小
        self.performance_improvement_threshold = getattr(config, 'GSPO_REF_IMPROVEMENT_THRESHOLD', 0.05)  # 改进阈值（5%）
        self.stable_improvement_steps = getattr(config, 'GSPO_REF_STABLE_STEPS', 3)  # 需要连续几次评估都更好
        self._verify_initial_param_alignment(policy_net)
        
        print(f"✅ ReferenceNetwork初始化完成（基于性能的更新策略）")
        print(f"   - 性能改进阈值: {self.performance_improvement_threshold*100:.1f}%")
        print(f"   - 稳定性要求: 连续{self.stable_improvement_steps}次评估都更好")

    def _verify_initial_param_alignment(self, policy_net) -> None:
        """校验参考网络与策略网络初始化参数是否一致。"""
        max_abs_diff = 0.0
        compared = 0
        with torch.no_grad():
            for p_ref, p_pol in zip(self.reference_net.parameters(), policy_net.parameters()):
                if p_ref.shape != p_pol.shape:
                    continue
                diff = (p_ref.detach() - p_pol.detach()).abs().max().item()
                if diff > max_abs_diff:
                    max_abs_diff = float(diff)
                compared += 1
        if compared == 0:
            print("⚠️ ReferenceNetwork参数一致性校验：未比较到可配对参数。")
            return
        if getattr(self, "cross_task_frozen", False):
            print(
                f"✅ ReferenceNetwork 跨任务参考已加载"
                f"（冻结={'是' if self.cross_task_frozen else '否'}）"
            )
            return
        if max_abs_diff > 1e-9:
            print(f"⚠️ ReferenceNetwork参数一致性校验未通过：max_abs_diff={max_abs_diff:.6e}")
        else:
            print(f"✅ ReferenceNetwork参数一致性校验通过：max_abs_diff={max_abs_diff:.2e}")
    
    def get_sequence_log_probs(self, sequences: List[List[int]], state, env=None, **kwargs) -> torch.Tensor:
        """
        计算参考模型对序列的对数概率
        
        🔧 统一：由配置文件参数控制动态图更新，与策略网络行为一致
        - 参考网络参数是冻结的（requires_grad=False），不会更新
        - 但允许计算KL散度的梯度（因为KL散度要加到奖励中参与反向传播）
        - 动态图更新由配置文件的USE_DYNAMIC_GRAPH参数统一控制
        
        Args:
            sequences: 序列列表
            state: 当前状态（Data对象）- 应该已经是通过env.reset()获取的干净状态
            env: 环境对象（用于动态图更新，如果启用动态图）
            
        Returns:
            log_probs: 每个序列的对数概率张量 [group_size]
        """
        self.reference_net.eval()
        log_probs_list = []
        
        from torch_geometric.data import Batch
        
        # 🔧 优化：直接使用传入的state，无需深度拷贝
        # 因为传入的state已经是通过env.reset()获取的干净状态
        if isinstance(state, Batch):
            # 如果state是Batch，提取第一个Data对象
            base_state = state[0] if hasattr(state, '__getitem__') else state
        else:
            base_state = state
        
        # 🔧 统一：根据配置使用动态图更新（与策略网络一致）
        # 如果启用动态图，需要为每个序列创建新的state_batch（从env.reset()获取）
        # 如果禁用动态图，所有序列共享同一个state_batch
        
        # 🔧 参照AIj建议.md：不使用torch.no_grad()，允许KL散度有梯度
        # 但参考网络参数本身是冻结的，所以不会更新参考网络
        for seq in sequences:
            # 🔧 统一：如果启用动态图，为每个序列重置环境并获取新状态
            if self.use_dynamic_graph and env is not None:
                # 重置环境，获取干净状态（组内采样/回放须保持同一 shuffle 顺序）
                test_config_path = getattr(env.config, 'TEST_CONFIG_PATH', None)
                fresh_state = env.reset(
                    test_config_path=test_config_path,
                    skip_shuffle_check=True,
                )
                if fresh_state is not None:
                    state_batch = Batch.from_data_list([fresh_state]).to(self.device)
                else:
                    # 如果reset失败，使用传入的state
                    state_batch = Batch.from_data_list([base_state]).to(self.device)
            else:
                # 禁用动态图时，所有序列共享同一个state_batch
                state_batch = Batch.from_data_list([base_state]).to(self.device)
            
            # 转换为tensor
            if isinstance(seq, list):
                seq_tensor = torch.tensor([seq], dtype=torch.long, device=self.device)
            else:
                seq_tensor = seq.unsqueeze(0) if seq.dim() == 1 else seq
            
            # 🔧 统一：根据配置使用动态图更新（与策略网络一致）
            log_probs = self.reference_net.compute_sequence_log_prob(
                state_batch,
                seq_tensor,
                normalize=False,
                env=env if self.use_dynamic_graph else None,  # 🔧 统一：根据配置传入环境对象
                update_state_dynamically=self.use_dynamic_graph,  # 🔧 统一：根据配置启用/禁用动态状态更新
                **kwargs,
            )
            # 对序列长度维度求和，得到每个序列的联合对数概率
            seq_log_prob = torch.sum(log_probs, dim=1)  # [batch_size]
            log_probs_list.append(seq_log_prob[0])  # 取第一个batch
        
        return torch.stack(log_probs_list)  # [group_size]
    
    def evaluate_initial_performance(self, env, num_samples=20):
        """
        评估参考网络的初始性能（作为基准）
        
        Args:
            env: 环境实例
            num_samples: 评估样本数
            
        Returns:
            avg_time: 平均执行时间（秒）
        """
        from environment.sequence_evaluator import SequenceEvaluator
        from torch_geometric.data import Batch
        
        self.reference_net.eval()
        sequence_evaluator = SequenceEvaluator(env)
        times = []
        
        use_dynamic_graph = getattr(env.config, 'USE_DYNAMIC_GRAPH', True)
        
        print(f"📊 正在评估参考网络初始性能（{num_samples}个样本）...")

        old_exec_noise = bool(getattr(env.config, "EXECUTION_TIME_NOISE_ENABLED", False))
        old_param_noise = bool(getattr(env.config, "PARAM_CHANGE_TIME_NOISE_ENABLED", False))
        env.config.EXECUTION_TIME_NOISE_ENABLED = False
        env.config.PARAM_CHANGE_TIME_NOISE_ENABLED = False

        try:
            with torch.no_grad():
                for i in range(num_samples):
                    try:
                        # 仅诊断：不推进训练 episode / 不重排 test_items，避免影响 step0 rollout
                        state = env.reset(
                            test_config_path=env.config.TEST_CONFIG_PATH,
                            training_progress=0.0,
                            skip_shuffle_check=True,
                        )
                        state_batch = Batch.from_data_list([state]).to(env.config.DEVICE)

                        sequence, _, _ = self.reference_net.generate_sequence(
                            state_batch,
                            temperature=0.7,
                            greedy=False,
                            target_length=len(env.test_items),
                            env=env if use_dynamic_graph else None,
                            update_state_dynamically=use_dynamic_graph
                        )

                        # 转换为列表
                        if isinstance(sequence, torch.Tensor):
                            seq_list = sequence.cpu().tolist()
                            if isinstance(seq_list, list) and len(seq_list) > 0 and isinstance(seq_list[0], list):
                                seq_list = seq_list[0]
                        else:
                            seq_list = sequence

                        # 评估序列
                        total_time, _, _ = sequence_evaluator.evaluate_sequence(seq_list)
                        if total_time > 0 and np.isfinite(total_time):
                            times.append(total_time)

                    except Exception as e:
                        print(f"⚠️ 评估参考网络性能时出错（样本 {i+1}/{num_samples}）: {e}")
                        continue
        finally:
            env.config.EXECUTION_TIME_NOISE_ENABLED = old_exec_noise
            env.config.PARAM_CHANGE_TIME_NOISE_ENABLED = old_param_noise

        if len(times) > 0:
            # 🔧 修复：使用中位数而不是平均值，对异常值更鲁棒
            self.initial_performance = np.median(times)
            self.performance_evaluated = True
            print(f"✅ 参考网络初始性能评估完成:")
            print(f"   中位数执行时间: {self.initial_performance:.4f}s")
            print(f"   平均执行时间: {np.mean(times):.4f}s")
            print(f"   最小时间: {np.min(times):.4f}s")
            print(f"   最大时间: {np.max(times):.4f}s")
            print(f"   标准差: {np.std(times):.4f}s")
            return self.initial_performance
        else:
            print(f"⚠️ 无法评估参考网络初始性能（所有样本都失败）")
            return None
    
    def should_update_reference(self, policy_performance_history: List[float]) -> bool:
        """
        判断是否应该更新参考网络（基于测试时间性能）。

        跨任务冻结参考（增量训练 KL）时不更新——参考须保持为旧芯片策略（AIj建议）。
        """
        if getattr(self, "cross_task_frozen", False):
            return False

        if not self.performance_evaluated or self.initial_performance is None:
            # 如果还没有评估初始性能，不更新
            return False
        
        if len(policy_performance_history) < self.stable_improvement_steps:
            # 历史数据不足，不更新
            return False
        
        # 检查最近N次评估是否都优于参考网络
        recent_performances = policy_performance_history[-self.stable_improvement_steps:]
        # 🔧 修复：使用中位数而不是平均值，对异常值更鲁棒
        median_policy_time = np.median(recent_performances)
        
        # 判断标准：中位数执行时间至少改进 threshold%（时间更短）
        improvement_ratio = (self.initial_performance - median_policy_time) / self.initial_performance
        
        # 时间改进检查：策略网络需要比参考网络快至少 threshold%
        time_improved = improvement_ratio >= self.performance_improvement_threshold
        
        # 稳定性检查：所有最近N次评估的时间都要不差于参考网络（允许小幅波动）
        # 使用一个更宽松的阈值，允许小幅波动（比如1%）
        stability_threshold = 0.01
        all_better_or_equal = all(
            t <= self.initial_performance * (1 + stability_threshold) 
            for t in recent_performances
        )
        
        should_update = time_improved and all_better_or_equal
        
        if should_update:
            print(f"✅ 策略网络性能已稳定超越参考网络，准备更新:")
            print(f"   参考网络中位数时间: {self.initial_performance:.4f}s")
            print(f"   策略网络中位数时间: {median_policy_time:.4f}s (改进 {improvement_ratio*100:.2f}%)")
            print(f"   最近{self.stable_improvement_steps}次评估: {[f'{t:.4f}' for t in recent_performances]}")
        
        return should_update
    
    def snapshot_from_policy(self, policy_net, *, freeze_cross_task: bool = True) -> None:
        """将当前策略权重复制到参考网络（多源顺序增量：上一源训练结束时快照）。"""
        self.reference_net.load_state_dict(policy_net.state_dict())
        self.cross_task_frozen = bool(freeze_cross_task)
        self.performance_evaluated = False
        self.initial_performance = None
        for param in self.reference_net.parameters():
            param.requires_grad = False
        self.reference_net.eval()

    def update_reference(self, policy_net):
        """将当前策略复制到参考网络（单芯片内置 KL 路径）；跨任务冻结时不执行。"""
        if getattr(self, "cross_task_frozen", False):
            return
        self.step_count += 1
        self.reference_net.load_state_dict(policy_net.state_dict())
        
        # 更新性能基准为当前策略网络的性能
        # 这样下次比较时，基准会更新
        print(f"📊 参考网络已更新（步数: {self.step_count}）")
        print(f"   性能基准已更新为当前策略网络性能")

