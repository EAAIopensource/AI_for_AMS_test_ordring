"""
策略网络 - 简化的自回归序列生成器包装器

专注于提供统一的强化学习接口，将核心生成逻辑委托给AutoregressiveTransformer。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any, Union
from torch_geometric.data import Data, Batch# type: ignore


class AutoregressivePolicyNetwork(nn.Module):
    """
    自回归策略网络 - 简化版本
    
    核心职责：
    1. 为强化学习提供统一接口
    2. 处理批次和设备管理
    3. 验证生成序列的有效性
    4. 委托核心生成逻辑给AutoregressiveTransformer
    """
    
    def __init__(self, config: Any):
        """
        初始化策略网络
        
        Args:
            config: 配置对象，包含模型参数
        """
        super().__init__()
        self.config = config
        
        # 核心生成器（开源方法版：仅 Pointer Network）
        decoder_type = str(getattr(config, "DECODER_TYPE", "pointer")).lower().strip()
        if decoder_type != "pointer":
            raise ValueError(
                f"本开源包仅支持 DECODER_TYPE='pointer'（收到 {decoder_type!r}）"
            )
        from models.pointer_network_generator import PointerNetworkGenerator

        self.generator = PointerNetworkGenerator(config)
        
        # 配置参数
        self.enable_index_validation = getattr(config, 'POLICY_ENABLE_INDEX_VALIDATION', True)
        self.index_validation_threshold = getattr(config, 'POLICY_INDEX_VALIDATION_THRESHOLD', 0.1)
        value_hidden_dim = int(getattr(config, 'PPO_VALUE_HEAD_HIDDEN_DIM', getattr(config, 'GNN_OUTPUT_DIM', 256)))
        value_dropout = float(getattr(config, 'PPO_VALUE_HEAD_DROPOUT', 0.1))
        graph_dim = int(getattr(config, 'GNN_OUTPUT_DIM', 256))
        self.value_head = nn.Sequential(
            nn.Linear(graph_dim, value_hidden_dim),
            nn.ReLU(),
            nn.Dropout(value_dropout),
            nn.Linear(value_hidden_dim, 1),
        )
        
        # 设备管理
        self._device = None
        
    @property
    def device(self) -> torch.device:
        """获取模型设备"""
        if self._device is None:
            self._device = next(self.parameters()).device
        return self._device
    
    def forward(self, data: Data, target_length: Optional[int] = None) -> Tuple[torch.Tensor, ...]:
        """
        前向传播 - 生成完整序列logits（用于预训练）
        
        Args:
            data: 图数据
            target_length: 目标序列长度
            
        Returns:
            sequence_logits: 序列logits [batch, seq_len, num_tests]
            total_time_pred: 预测总时间 [batch, 1]
            node_embeddings: 节点嵌入
            graph_embedding: 图嵌入
        """
        data = self._ensure_data_on_device(data)
        return self.generator(data, target_length=target_length)
    
    def generate_sequence(
        self,
        data: Data,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        greedy: bool = False,
        target_length: Optional[int] = None,
        validate: bool = True,
        env=None,
        update_state_dynamically: bool = True,
        apply_data_constraint_mask: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        生成完整序列（支持动态状态更新）
        
        Args:
            data: 图数据
            temperature: 温度参数，控制随机性
            top_k: Top-k采样参数
            greedy: 是否使用贪心策略
            target_length: 目标序列长度
            validate: 是否验证生成的序列
            env: 环境对象（用于动态更新状态）
            update_state_dynamically: 是否动态更新状态
            
        Returns:
            sequences: 生成的序列 [batch_size, seq_len]
            log_probs: 序列的对数概率 [batch_size, seq_len]
            sequence_probs: 序列概率 [batch_size, seq_len, num_tests]
        """
        data = self._ensure_data_on_device(data)
        
        # 🎯 委托给核心生成器
        # 🔧 修复：添加require_grad参数，用于训练时记录有梯度的log_probs
        require_grad = getattr(self, '_require_grad', False)
        sequences, log_probs, sequence_probs = self.generator.generate_sequence(
            data=data,
            temperature=temperature,
            top_k=top_k,
            greedy=greedy,
            target_length=target_length,
            env=env,
            update_state_dynamically=update_state_dynamically,
            require_grad=require_grad,
            apply_data_constraint_mask=apply_data_constraint_mask,
        )
        
        # 验证生成的序列（可选）
        if validate and self.enable_index_validation:
            self._validate_sequence(data, sequences)
        
        # 确保输出格式一致
        if sequences.dim() == 1:
            sequences = sequences.unsqueeze(0)
        if log_probs.dim() == 1:
            log_probs = log_probs.unsqueeze(0)
        if sequence_probs.dim() == 2:
            sequence_probs = sequence_probs.unsqueeze(0)
        
        return sequences, log_probs, sequence_probs
    
    def compute_sequence_log_prob(
        self,
        data: Data,
        sequences: torch.Tensor,
        normalize: bool = True,
        env=None,
        update_state_dynamically: bool = True,
        temperature: float = 1.0,
        apply_data_constraint_mask: Optional[bool] = None,
        return_step_entropies: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        计算给定序列的对数概率（用于PPO，支持动态状态更新）
        
        Args:
            return_step_entropies: 为 True 时返回 (log_probs, step_entropies)，
                step_entropies 为逐步 H(π(·|s_t))，与 log_prob 共用动态图回放。
            
        Returns:
            log_probs: [batch_size, seq_len] 或 (log_probs, step_entropies)
        """
        data = self._ensure_data_on_device(data)
        sequences = sequences.to(self.device)
        
        # 🎯 委托给核心生成器
        out = self.generator.compute_sequence_log_prob(
            data, sequences, env=env, update_state_dynamically=update_state_dynamically, temperature=temperature,
            apply_data_constraint_mask=apply_data_constraint_mask,
            return_step_entropies=return_step_entropies,
        )
        
        if return_step_entropies:
            log_probs, step_entropies = out
        else:
            log_probs = out
        
        # 验证概率分布（可选）
        if normalize and self.enable_index_validation:
            self._validate_probability_distribution(log_probs)
        
        if return_step_entropies:
            return log_probs, step_entropies
        return log_probs
    
    def forward_value(self, data: Data) -> torch.Tensor:
        """
        估计状态价值 V(s)，复用策略网络共享编码器输出。
        
        Args:
            data: 图数据（单图或批图）
        
        Returns:
            state_values: [batch_size]
        """
        data = self._ensure_data_on_device(data)
        if hasattr(self.generator, 'encode_graph'):
            _, graph_embedding, _ = self.generator.encode_graph(data)
        else:
            _, graph_embedding = self.generator.gnn_encoder(data)
        if graph_embedding.dim() == 1:
            graph_embedding = graph_embedding.unsqueeze(0)
        state_values = self.value_head(graph_embedding).squeeze(-1)
        return state_values

    def compute_sequence_state_values(
        self,
        data: Data,
        sequences: torch.Tensor,
        env=None,
        update_state_dynamically: bool = True,
    ) -> torch.Tensor:
        """
        逐步状态价值 V(s_t)（在选取动作 a_t 之前）。返回 [batch_size, seq_len]。
        """
        data = self._ensure_data_on_device(data)
        sequences = sequences.to(self.device)
        batch_size, seq_len = sequences.shape
        if update_state_dynamically and env is not None and batch_size > 1:
            raise ValueError("动态状态更新目前只支持 batch_size=1")

        values = torch.zeros(batch_size, seq_len, device=self.device)
        for step in range(seq_len):
            if update_state_dynamically and env is not None:
                current_state = env.get_state().to(self.device)
                state_batch = Batch.from_data_list([current_state]).to(self.device)
            else:
                state_batch = data if isinstance(data, Batch) else Batch.from_data_list([data]).to(self.device)
            values[:, step] = self.forward_value(state_batch).reshape(-1)[:batch_size]
            if update_state_dynamically and env is not None:
                action_item = int(sequences[0, step].item())
                try:
                    env.step(action_item)
                except Exception:
                    if hasattr(env, "completed_tests") and action_item not in env.completed_tests:
                        env.completed_tests.append(action_item)
        return values

    def compute_sequence_step_entropies(
        self,
        data: Data,
        sequences: torch.Tensor,
        env=None,
        update_state_dynamically: bool = True,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        逐步策略熵 H(π(·|s_t))。返回 [batch_size, seq_len]。
        """
        data = self._ensure_data_on_device(data)
        sequences = sequences.to(self.device)
        batch_size, seq_len = sequences.shape
        if update_state_dynamically and env is not None and batch_size > 1:
            raise ValueError("动态状态更新目前只支持 batch_size=1")

        entropies = torch.zeros(batch_size, seq_len, device=self.device)
        selected_actions = torch.zeros(batch_size, 0, dtype=torch.long, device=self.device)
        safe_temp = max(float(abs(temperature)), 1e-8)

        for step in range(seq_len):
            if update_state_dynamically and env is not None:
                current_state = env.get_state().to(self.device)
                current_data = Batch.from_data_list([current_state]).to(self.device)
            else:
                current_data = data

            step_logits = self.generator.generate_step(
                current_data,
                selected_actions,
                apply_masking=True,
                env=env,
            )
            step_probs = F.softmax(step_logits / safe_temp, dim=-1)
            entropies[:, step] = -torch.sum(
                step_probs * torch.log(step_probs + 1e-8), dim=-1
            )

            current_action = sequences[:, step]
            selected_actions = torch.cat(
                [selected_actions, current_action.unsqueeze(1)], dim=1
            )
            if update_state_dynamically and env is not None:
                action_item = int(current_action[0].item())
                try:
                    env.step(action_item)
                except Exception:
                    if hasattr(env, "completed_tests") and action_item not in env.completed_tests:
                        env.completed_tests.append(action_item)
        return entropies
    
    def evaluate_sequence(
        self,
        data: Data,
        sequences: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        评估序列（获取特征表示）
        
        Args:
            data: 图数据
            sequences: 序列 [batch_size, seq_len]
            
        Returns:
            features_dict: 包含序列特征的字典
        """
        data = self._ensure_data_on_device(data)
        sequences = sequences.to(self.device)
        
        # 获取序列嵌入
        sequence_embeddings = self.get_sequence_embeddings(data, sequences)
        
        # 获取图嵌入
        _, graph_embedding = self.generator.gnn_encoder(data)
        
        # 聚合特征
        sequence_features = sequence_embeddings.mean(dim=1)
        
        return {
            'embeddings': sequence_embeddings,
            'features': sequence_features,
            'graph_embedding': graph_embedding,
            'sequence_length': torch.tensor(sequences.shape[1]).repeat(sequences.shape[0])
        }
    
    def get_sequence_embeddings(
        self,
        data: Data,
        sequence_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        获取序列中每个位置的嵌入表示
        
        Args:
            data: 图数据
            sequence_indices: 序列索引 [batch_size, seq_len] 或 [seq_len]
            
        Returns:
            sequence_embeddings: 序列嵌入 [batch_size, seq_len, embedding_dim]
        """
        data = self._ensure_data_on_device(data)
        sequence_indices = sequence_indices.to(self.device)
        
        # 使用GNN编码器获取节点嵌入
        node_embeddings, _ = self.generator.gnn_encoder(data)
        
        # 处理批次维度
        if sequence_indices.dim() == 1:
            sequence_indices = sequence_indices.unsqueeze(0)
        
        batch_size, seq_len = sequence_indices.shape
        
        # 获取测试项节点
        if hasattr(data, 'node_type'):
            # 处理批次图
            if hasattr(data, 'batch') and data.batch is not None:
                batch_size_graph = data.batch.max().item() + 1
                if batch_size_graph != batch_size:
                    raise ValueError(f"批次大小不匹配: 序列批次={batch_size}, 图批次={batch_size_graph}")
                
                sequence_embeddings_list = []
                for b in range(batch_size):
                    # 获取当前批次的测试项节点
                    batch_mask = (data.batch == b) & (data.node_type == 0)
                    test_embeddings = node_embeddings[batch_mask]
                    
                    # 提取序列对应的嵌入
                    seq_emb = test_embeddings[sequence_indices[b]]
                    sequence_embeddings_list.append(seq_emb)
                
                sequence_embeddings = torch.stack(sequence_embeddings_list, dim=0)
            else:
                # 单个图
                test_mask = (data.node_type == 0)
                test_embeddings = node_embeddings[test_mask]
                sequence_embeddings = test_embeddings[sequence_indices]
        else:
            # 没有节点类型，直接使用所有节点
            if hasattr(data, 'batch') and data.batch is not None:
                raise NotImplementedError("批次处理需要node_type信息")
            else:
                sequence_embeddings = node_embeddings[sequence_indices]
        
        return sequence_embeddings
    
    def compute_entropy(
        self,
        data: Data,
        sequences: Optional[torch.Tensor] = None,
        num_samples: int = 10
    ) -> torch.Tensor:
        """
        计算策略的熵（用于正则化）
        
        Args:
            data: 图数据
            sequences: 可选，如果提供则计算特定序列的条件熵
            num_samples: 采样数量（如果未提供序列）
            
        Returns:
            entropy: 熵值 [batch_size]
        """
        data = self._ensure_data_on_device(data)
        
        if sequences is not None:
            # 非动态图回退：generate_step 路径（GRPO 动态图请用 compute_sequence_log_prob(..., return_step_entropies=True)）
            sequences = sequences.to(self.device)
            batch_size, seq_len = sequences.shape
            
            entropy = torch.zeros(batch_size, device=self.device)
            selected_actions = torch.zeros(batch_size, 0, dtype=torch.long, device=self.device)
            
            for step in range(seq_len):
                step_logits = self.generator.generate_step(data, selected_actions, apply_masking=True)
                step_probs = F.softmax(step_logits, dim=-1)
                
                # 计算当前步骤的熵
                step_entropy = -torch.sum(step_probs * torch.log(step_probs + 1e-8), dim=-1)
                entropy += step_entropy
                
                # 更新已选动作
                current_action = sequences[:, step]
                selected_actions = torch.cat([selected_actions, current_action.unsqueeze(1)], dim=1)
            
            return entropy / seq_len  # 平均每步熵
        else:
            # 通过采样估计熵
            batch_size = 1 if not hasattr(data, 'batch') else data.batch.max().item() + 1
            entropy_estimates = []
            
            for _ in range(num_samples):
                _, log_probs, _ = self.generate_sequence(data, validate=False)
                entropy_estimates.append(-log_probs.mean(dim=-1))
            
            return torch.stack(entropy_estimates).mean(dim=0)
    
    def _ensure_data_on_device(self, data: Data) -> Data:
        """
        确保数据在模型设备上
        
        Args:
            data: 输入数据
            
        Returns:
            在正确设备上的数据
        """
        if hasattr(data, 'to'):
            data_device = data.x.device if hasattr(data, 'x') else next(data.parameters()).device
            if data_device != self.device:
                data = data.to(self.device)
        return data
    
    def _validate_sequence(
        self,
        data: Data,
        sequences: torch.Tensor
    ) -> None:
        """
        验证序列的有效性
        
        Args:
            data: 图数据
            sequences: 生成的序列
        """
        if sequences.dim() == 1:
            sequences = sequences.unsqueeze(0)
        
        batch_size, seq_len = sequences.shape
        
        for b in range(batch_size):
            seq = sequences[b].cpu().tolist()
            unique_items = set(seq)
            
            # 检查重复项
            if len(unique_items) < len(seq):
                duplicates = [item for item in unique_items if seq.count(item) > 1]
                print(f"⚠️ 批次 {b}: 发现重复项 {duplicates}")
                print(f"   序列: {seq}")
            
            # 检查索引范围
            max_idx = self._determine_max_index(data, batch_idx=b if batch_size > 1 else None) - 1
            for idx in seq:
                if idx < 0 or idx > max_idx:
                    print(f"⚠️ 批次 {b}: 索引 {idx} 超出范围 [0, {max_idx}]")
    
    @staticmethod
    def validate_constraints(sequence: list, constraints: dict, verbose: bool = True) -> dict:
        """
        验证序列是否满足所有约束条件
        
        Args:
            sequence: 测试项ID序列（列表）
            constraints: 约束字典，包含 sequential / adjacent / fixed_position / bindings
            verbose: 是否打印违规信息
            
        Returns:
            dict: {
                'valid': bool,          # 是否全部满足
                'violations': list,     # 违规详情列表
                'summary': str          # 摘要信息
            }
        """
        violations = []
        if not constraints:
            return {'valid': True, 'violations': [], 'summary': '无约束'}
        
        pos_map = {}
        for i, tid in enumerate(sequence):
            pos_map[tid] = i
        
        # 1. sequential: A 必须在 B 之前
        for src_id, dst_id in constraints.get('sequential', []):
            src_pos = pos_map.get(src_id)
            dst_pos = pos_map.get(dst_id)
            if src_pos is not None and dst_pos is not None and src_pos >= dst_pos:
                violations.append({
                    'type': 'sequential',
                    'detail': f'测试项 {src_id}(位置{src_pos}) 应在 {dst_id}(位置{dst_pos}) 之前'
                })
        
        # 2. adjacent: after 必须紧接在 before 之后
        for ac in constraints.get('adjacent', []):
            before_id = ac.get('before')
            after_id = ac.get('after')
            if before_id is None or after_id is None:
                continue
            before_pos = pos_map.get(before_id)
            after_pos = pos_map.get(after_id)
            if before_pos is not None and after_pos is not None:
                if after_pos != before_pos + 1:
                    violations.append({
                        'type': 'adjacent',
                        'detail': f'测试项 {after_id}(位置{after_pos}) 应紧接在 {before_id}(位置{before_pos}) 之后（期望位置{before_pos + 1}）'
                    })
        
        # 3. fixed_position: 指定位置
        num_tests = len(sequence)
        for fc in constraints.get('fixed_position', []):
            test_id = fc.get('test_id')
            position = fc.get('position')
            actual_pos = pos_map.get(test_id)
            if actual_pos is None:
                continue
            if position == 'first':
                expected_pos = 0
            elif position == 'last':
                expected_pos = num_tests - 1
            elif isinstance(position, int):
                expected_pos = position
            else:
                continue
            if actual_pos != expected_pos:
                violations.append({
                    'type': 'fixed_position',
                    'detail': f'测试项 {test_id} 应在位置 {expected_pos}（"{position}"），实际位置 {actual_pos}'
                })
        
        # 4. bindings: A 和 B 必须相邻（A紧跟B或B紧跟A）
        for test1_id, test2_id in constraints.get('bindings', []):
            pos1 = pos_map.get(test1_id)
            pos2 = pos_map.get(test2_id)
            if pos1 is not None and pos2 is not None:
                if abs(pos1 - pos2) != 1:
                    violations.append({
                        'type': 'binding',
                        'detail': f'测试项 {test1_id}(位置{pos1}) 与 {test2_id}(位置{pos2}) 应相邻'
                    })
        
        is_valid = len(violations) == 0
        summary = f'约束检查通过（{num_tests}项）' if is_valid else f'发现 {len(violations)} 项约束违规'
        
        if verbose and not is_valid:
            print(f"⚠️ {summary}:")
            for v in violations:
                print(f"   [{v['type']}] {v['detail']}")
        
        return {'valid': is_valid, 'violations': violations, 'summary': summary}

    @staticmethod
    def count_constraint_rules(constraints: dict) -> int:
        """与 validate_constraints 相同的规则条目计数（用于日志 violtol=tol/total 的分母）。"""
        if not constraints:
            return 0
        n = 0
        n += len(constraints.get('sequential', []) or [])
        n += len(constraints.get('adjacent', []) or [])
        n += len(constraints.get('fixed_position', []) or [])
        n += len(constraints.get('bindings', []) or [])
        return int(n)

    def _determine_max_index(
        self,
        data: Data,
        batch_idx: Optional[int] = None
    ) -> int:
        """
        确定最大索引
        
        Args:
            data: 图数据
            batch_idx: 批次索引（如果为批次数据）
            
        Returns:
            最大测试项数量
        """
        if hasattr(data, 'node_type'):
            if isinstance(data, Batch):
                if batch_idx is not None:
                    mask = (data.batch == batch_idx) & (data.node_type == 0)
                    return mask.sum().item()
                else:
                    max_test_count = 0
                    for b in range(data.batch.max().item() + 1):
                        mask = (data.batch == b) & (data.node_type == 0)
                        test_count = mask.sum().item()
                        max_test_count = max(max_test_count, test_count)
                    return max_test_count
            else:
                return (data.node_type == 0).sum().item()
        else:
            if batch_idx is not None and hasattr(data, 'batch'):
                mask = data.batch == batch_idx
                return mask.sum().item()
            else:
                return data.num_nodes if hasattr(data, 'num_nodes') else data.x.shape[0]
    
    def _validate_probability_distribution(
        self,
        log_probs: torch.Tensor
    ) -> None:
        """
        验证概率分布的合理性
        
        Args:
            log_probs: 对数概率
        """
        # 检查NaN或无穷值
        if torch.isnan(log_probs).any():
            print("⚠️ 警告: 发现NaN值在对数概率中")
        
        if torch.isinf(log_probs).any():
            print("⚠️ 警告: 发现无穷值在对数概率中")
        
        # 检查概率是否过小（数值稳定性）
        probs = torch.exp(log_probs)
        if (probs < 1e-10).any():
            print(f"⚠️ 警告: 发现极小的概率值 (最小: {probs.min().item():.2e})")
    
    def get_trainable_parameters(self) -> int:
        """
        获取可训练参数数量
        
        Returns:
            参数总数
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def save(self, path: str) -> None:
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, path)
    
    @classmethod
    def load(cls, path: str, config: Optional[Any] = None) -> 'AutoregressivePolicyNetwork':
        """
        加载模型
        
        Args:
            path: 模型路径
            config: 配置对象（如果未提供则从保存的文件加载）
            
        Returns:
            加载的模型实例
        """
        checkpoint = torch.load(path, map_location='cpu')
        
        if config is None:
            config = checkpoint['config']
        
        model = cls(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return model