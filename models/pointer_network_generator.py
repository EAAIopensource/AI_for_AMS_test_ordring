"""
Pointer Network 序列生成器 - 替换 Transformer 解码器

核心改进：
- 使用 LSTM + Pointer Attention 替代 Transformer Decoder + MLP 输出投影
- 指针注意力基于内容匹配（而非位置绑定），天然适应输入顺序变化
- 解码器输入为上一步选中节点的 GNN 嵌入（而非离散 ID 嵌入），携带语义信息
- 输出维度自动适配节点数量，无需固定 num_tests 的 MLP
- 🔧 使用增量 LSTM 解码，避免每步从头重新运行 LSTM

参考文献：
- Vinyals et al., "Pointer Networks", NeurIPS 2015
- Bello et al., "Neural Combinatorial Optimization with RL", ICLR 2017 Workshop
- Kool et al., "Attention, Learn to Solve Routing Problems!", ICLR 2019
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data  # type: ignore
from models.encoder_factory import build_policy_graph_encoder
from models.attention_decoder import PositionalEncoding
from utils.infer_constraint_mask import effective_policy_hard_data_mask


class PointerNetworkGenerator(nn.Module):
    """
    GNN编码器 + Pointer Network解码器
    
    与 AutoregressiveTransformer 保持完全相同的外部接口：
    - encode_graph(data) → memory, graph_embedding, batch_size
    - generate_step(data, selected_actions, apply_masking, env) → step_logits
    - generate_step_with_memory(memory, graph_embedding, selected_actions, ...) → step_logits
    - generate_sequence(data, ...) → sequences, log_probs, sequence_probs
    - compute_sequence_log_prob(data, sequences, env, ...) → log_probs
    - forward(data, target_length) → sequence_logits, total_time_pred, node_embeddings, graph_embedding
    
    🆕 增量解码接口（推荐用于训练和推理）：
    - init_decoder_state(batch_size, device) → (h, c)
    - decoder_step(h, c, memory, selected_mask, actual_num_tests, selected_actions=..., env=...) → step_logits
    - update_decoder_state(h, c, memory, action_memory_positions) → (h_new, c_new)
    """
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.max_seq_len = getattr(config, 'MAX_SEQUENCE_LENGTH', 300)
        # 与 Transformer 一致：优先 MAX_TEST_ITEMS（含词表下限）
        self.num_tests = int(
            getattr(
                config,
                'MAX_TEST_ITEMS',
                getattr(config, 'AUTO_DETECTED_MAX_TEST_ITEMS', self.max_seq_len),
            )
        )
        
        # ========== 图编码器（GNN 或 MLP baseline，与 AutoregressiveTransformer 一致）==========
        self.gnn_encoder = build_policy_graph_encoder(config)
        d_model = config.GNN_OUTPUT_DIM
        
        # ========== Pointer Network 解码器 ==========
        # Query 生成器（对照实验：LSTM vs Transformer）
        self.pointer_query_generator = str(
            getattr(config, 'POINTER_QUERY_GENERATOR', 'lstm')
        ).lower()
        if self.pointer_query_generator not in ('lstm', 'transformer'):
            self.pointer_query_generator = 'lstm'

        # LSTM 解码器（默认）
        self.decoder_lstm = nn.LSTMCell(d_model, d_model)
        if self.pointer_query_generator == 'transformer':
            n_heads = int(getattr(config, 'POINTER_TRANSFORMER_NHEADS', 8))
            ff_dim = int(getattr(config, 'POINTER_TRANSFORMER_FF_DIM', d_model * 4))
            dropout = float(getattr(config, 'POINTER_TRANSFORMER_DROPOUT', 0.1))
            n_layers = int(getattr(config, 'POINTER_TRANSFORMER_LAYERS', 2))
            max_len = int(getattr(config, 'MAX_SEQUENCE_LENGTH', 210)) + 10
            self.history_pos_encoder = PositionalEncoding(d_model, max_len=max_len)
            hist_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=ff_dim,
                dropout=dropout,
                batch_first=True,
            )
            self.history_transformer = nn.TransformerEncoder(hist_layer, num_layers=n_layers)
        
        # 指针注意力机制（替换 output_proj MLP）
        # scores[i] = v^T · tanh(W_enc · memory[i] + W_dec · h)
        self.W_enc = nn.Linear(d_model, d_model, bias=False)
        self.W_dec = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, 1, bias=False)
        
        # 可学习的解码器初始状态
        self.init_h = nn.Parameter(torch.zeros(d_model))
        self.init_c = nn.Parameter(torch.zeros(d_model))
        
        # 可学习的起始嵌入（第一步 LSTM 的输入，替换 action_embedding 中的 start_token）
        self.start_embedding = nn.Parameter(torch.randn(d_model) * 0.02)
        
        # Glimpse 增强（可选，推荐开启）
        # 在计算指针分数前，先用解码器状态对 encoder 做多头 attention
        self.use_glimpse = getattr(config, 'POINTER_USE_GLIMPSE', True)
        if self.use_glimpse:
            n_heads = getattr(config, 'POINTER_GLIMPSE_HEADS', 8)
            self.glimpse_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=0.0,
                batch_first=True
            )
        
        # Logit裁剪范围
        self.logit_clip = getattr(config, 'POINTER_LOGIT_CLIP', 10.0)

        # 时间预测头（与 AutoregressiveTransformer 相同）
        self.time_predictor = nn.Sequential(
            nn.Linear(d_model * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        # 兼容性属性
        self.start_token_id = self.num_tests
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # LSTM 权重初始化
        for name, param in self.decoder_lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                # 设置遗忘门偏置为1（改善长序列训练）
                n = param.size(0)
                param.data[n // 4:n // 2].fill_(1.0)
        
        # 可学习参数初始化
        nn.init.zeros_(self.init_h)
        nn.init.zeros_(self.init_c)
        nn.init.normal_(self.start_embedding, std=0.02)

    def _effective_hard_data_constraint(self, apply_data_constraint_mask):
        """是否对 logits 施加 data.mask 硬抑制（见 utils.infer_constraint_mask.effective_policy_hard_data_mask）。"""
        return effective_policy_hard_data_mask(self.config, apply_data_constraint_mask)
    
    # =====================================================================
    #  核心机制：指针注意力（优化头 v）
    # =====================================================================

    def _pointer_combined_features(self, h, memory):
        """指针打分用的 tanh(W_enc m + W_dec h)。"""
        h_work = h
        if self.use_glimpse:
            q = h_work.unsqueeze(1)
            glimpse_out, _ = self.glimpse_attn(q, memory, memory)
            h_work = h_work + glimpse_out.squeeze(1)

        enc_features = self.W_enc(memory)
        dec_features = self.W_dec(h_work).unsqueeze(1)
        return torch.tanh(enc_features + dec_features)

    def _compute_pointer_logits(self, h, memory):
        """指针注意力分数：v^T tanh(W_enc m + W_dec h)，可选 logit clip。"""
        combined = self._pointer_combined_features(h, memory)
        logits = self.v(combined).squeeze(-1)
        if self.logit_clip > 0:
            logits = self.logit_clip * torch.tanh(logits)
        return logits

    # =====================================================================
    #  🆕 增量解码接口（解决 LSTM 每步重初始化问题）
    # =====================================================================
    
    def init_decoder_state(self, batch_size, device):
        """
        初始化 LSTM 解码器状态
        
        包括：初始化 h/c + 处理 start_embedding（等效于第一个 LSTM 步骤）
        
        Args:
            batch_size: 批次大小
            device: 设备
            
        Returns:
            h: 隐藏状态 [batch, d_model]
            c: 细胞状态 [batch, d_model]
        """
        h = self.init_h.unsqueeze(0).expand(batch_size, -1).contiguous().to(device)
        c = self.init_c.unsqueeze(0).expand(batch_size, -1).contiguous().to(device)

        if self.pointer_query_generator == 'lstm':
            # 处理起始嵌入
            lstm_input = self.start_embedding.unsqueeze(0).expand(batch_size, -1).to(device)
            h, c = self.decoder_lstm(lstm_input, (h, c))
            return h, c

        # Transformer 对照：首步 query 直接使用 start_embedding；h/c 保持占位
        return h, c

    def _map_selected_actions_to_memory_positions(self, selected_actions, env, n_nodes, device):
        """将 selected_actions 视为 memory 列下标（与 logits / update_decoder_state、test_items 顺序一致）。"""
        del env  # 保留参数以兼容旧调用签名；映射不依赖 env
        if selected_actions is None or selected_actions.shape[1] == 0:
            return None

        mapped = selected_actions.clone().to(device)
        valid = (mapped >= 0) & (mapped < n_nodes)
        mapped = torch.where(valid, mapped, torch.zeros_like(mapped))
        return mapped, valid

    def _build_transformer_query(self, memory, selected_actions=None, env=None):
        """按历史已选节点嵌入序列生成 query（Transformer 对照分支）。"""
        batch_size, _, d_model = memory.shape
        device = memory.device
        if selected_actions is None or selected_actions.shape[1] == 0:
            return self.start_embedding.unsqueeze(0).expand(batch_size, -1).to(device)

        mapped = self._map_selected_actions_to_memory_positions(
            selected_actions, env, memory.shape[1], device
        )
        if mapped is None:
            return self.start_embedding.unsqueeze(0).expand(batch_size, -1).to(device)
        memory_positions, valid = mapped

        batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand_as(memory_positions)
        history_embeds = memory[batch_idx, memory_positions]  # [B, L, D]
        history_embeds = history_embeds * valid.unsqueeze(-1).float()
        if not valid.any():
            return self.start_embedding.unsqueeze(0).expand(batch_size, -1).to(device)

        history_with_pos = self.history_pos_encoder(history_embeds)
        pad_mask = ~valid
        encoded = self.history_transformer(
            history_with_pos,
            src_key_padding_mask=pad_mask,
        )

        lengths = valid.long().sum(dim=1).clamp(min=1)
        last_idx = (lengths - 1).unsqueeze(1).unsqueeze(2).expand(-1, 1, d_model)
        query = encoded.gather(1, last_idx).squeeze(1)
        return query
    
    def decoder_step(self, h, c, memory, selected_mask=None, actual_num_tests=None,
                     selected_actions=None, env=None):
        """
        使用现有 LSTM 状态进行单步解码（不重新运行 LSTM）
        
        这是增量解码的核心方法，替代 generate_step_with_memory 中的 LSTM 重放逻辑。
        
        Args:
            h: 当前隐藏状态 [batch, d_model]
            c: 当前细胞状态 [batch, d_model]（保留用于未来扩展，当前未使用）
            memory: 编码器输出 [batch, n_nodes, d_model]
            selected_mask: 已选择位置的布尔掩码 [batch, num_tests]（True = 已选择/不可用）
            actual_num_tests: 实际测试项数量
            selected_actions: 已选动作历史（Transformer query 分支用）
            env: 环境（Transformer query 分支用）
            
        Returns:
            step_logits: [batch, num_tests]
        """
        batch_size = memory.shape[0]
        n_nodes = memory.shape[1]
        device = memory.device
        
        # NaN/Inf 检查
        h_safe = h
        if self.pointer_query_generator == 'transformer':
            h_safe = self._build_transformer_query(memory, selected_actions=selected_actions, env=env)
        elif torch.isnan(h).any() or torch.isinf(h).any():
            h_safe = torch.nan_to_num(h, nan=0.0, posinf=1.0, neginf=-1.0)

        step_logits = self._compute_pointer_logits(h_safe, memory)
        
        # NaN/Inf 检查
        if torch.isnan(step_logits).any() or torch.isinf(step_logits).any():
            step_logits = torch.nan_to_num(step_logits, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 动态扩容输出维度：避免因配置上限过小导致截断/越界
        if n_nodes > self.num_tests:
            self.num_tests = n_nodes

        # 填充到 num_tests 维度（兼容性）
        if n_nodes < self.num_tests:
            padding = torch.full((batch_size, self.num_tests - n_nodes), -1e8, device=device)
            step_logits = torch.cat([step_logits, padding], dim=1)
        
        # 掩码超出实际测试项数量的 logits（使用非就地操作，避免破坏计算图）
        if actual_num_tests is not None and actual_num_tests < self.num_tests:
            pad_mask = torch.zeros(batch_size, self.num_tests, dtype=torch.bool, device=device)
            pad_mask[:, actual_num_tests:] = True
            step_logits = step_logits.masked_fill(pad_mask, -1e8)
        
        # 掩码已选择的位置
        # 🔧 关键修复：clone() selected_mask 防止后续就地修改导致 autograd 版本冲突
        if selected_mask is not None:
            step_logits = step_logits.masked_fill(selected_mask.clone(), -1e8)
        
        # 最终 NaN/Inf 检查（使用非就地操作）
        nan_inf_mask = torch.isnan(step_logits) | torch.isinf(step_logits)
        if nan_inf_mask.any():
            step_logits = step_logits.masked_fill(nan_inf_mask, -1e8)
        
        return step_logits

    def update_decoder_state(self, h, c, memory, action_memory_positions):
        """
        使用选定动作的嵌入更新 LSTM 状态
        
        Args:
            h: 当前隐藏状态 [batch, d_model]
            c: 当前细胞状态 [batch, d_model]
            memory: 编码器输出 [batch, n_nodes, d_model]
            action_memory_positions: 选定动作的 memory 位置 [batch]（长整型张量）
            
        Returns:
            h_new: 更新后的隐藏状态 [batch, d_model]
            c_new: 更新后的细胞状态 [batch, d_model]
        """
        if self.pointer_query_generator == 'transformer':
            # Transformer 分支不维护递归隐状态；保持占位状态即可
            return h, c

        batch_size = memory.shape[0]
        n_nodes = memory.shape[1]
        device = memory.device

        # 安全范围检查
        safe_positions = torch.clamp(action_memory_positions, 0, max(n_nodes - 1, 0))

        # 获取选定节点的嵌入
        selected_emb = memory[torch.arange(batch_size, device=device), safe_positions]

        # 更新 LSTM
        h_new, c_new = self.decoder_lstm(selected_emb, (h, c))

        return h_new, c_new
    
    # =====================================================================
    #  图编码（与 AutoregressiveTransformer 完全相同）
    # =====================================================================
    
    def encode_graph(self, data):
        """编码图数据，获取memory"""
        # GNN编码获取测试项特征
        node_embeddings, graph_embedding = self.gnn_encoder(data)
        
        # 检查GNN编码器输出
        if torch.isnan(node_embeddings).any() or torch.isinf(node_embeddings).any():
            node_embeddings = torch.nan_to_num(node_embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
        if torch.isnan(graph_embedding).any() or torch.isinf(graph_embedding).any():
            graph_embedding = torch.nan_to_num(graph_embedding, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 提取测试项嵌入
        test_mask = data.node_type == 0
        test_embeddings = node_embeddings[test_mask]
        
        # 批次处理
        if hasattr(data, 'batch') and data.batch is not None:
            batch_size = data.batch.max().item() + 1
            batch_indices = data.batch[test_mask]
            test_embeddings = self._batchify(test_embeddings, batch_indices)
        else:
            batch_size = 1
            test_embeddings = test_embeddings.unsqueeze(0)
        
        # 直接使用test_embeddings作为memory（不添加位置编码）
        memory = test_embeddings
        
        # 检查memory
        if torch.isnan(memory).any() or torch.isinf(memory).any():
            memory = torch.nan_to_num(memory, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return memory, graph_embedding, batch_size
    
    # =====================================================================
    #  单步生成（向后兼容：LSTM 从头重放，供 MC 评估器等外部调用）
    # =====================================================================
    
    def generate_step(
        self,
        data,
        selected_actions=None,
        apply_masking=True,
        env=None,
        apply_data_constraint_mask=None,
    ):
        """
        自回归生成单步 - Pointer Network 版本（向后兼容）
        
        ⚠️ 注意：此方法每次调用都会重新运行 LSTM（从头开始），
        对于序列生成请使用增量接口（init_decoder_state + decoder_step + update_decoder_state）
        """
        try:
            memory, graph_embedding, batch_size = self.encode_graph(data)
            device = memory.device
        except (IndexError, KeyError) as e:
            print(f"[PointerNet.generate_step] encode_graph failed: {e}")
            raise
        
        return self.generate_step_with_memory(
            memory,
            graph_embedding,
            selected_actions,
            apply_masking,
            env,
            data=data,
            apply_data_constraint_mask=apply_data_constraint_mask,
        )
    
    def generate_step_with_memory(
        self,
        memory,
        graph_embedding,
        selected_actions=None,
        apply_masking=True,
        env=None,
        data=None,
        apply_data_constraint_mask=None,
    ):
        """
        使用预编码的memory生成单步 - 向后兼容版本（LSTM 从头重放）
        
        ⚠️ 注意：此方法每次调用都会重新运行 LSTM，仅用于向后兼容。
        对于序列生成请使用增量接口。
        """
        batch_size = memory.shape[0]
        n_nodes = memory.shape[1]
        device = memory.device
        if n_nodes > self.num_tests:
            self.num_tests = n_nodes
        # ---- 1. 生成 query ----
        if self.pointer_query_generator == 'transformer':
            h = self._build_transformer_query(memory, selected_actions=selected_actions, env=env)
            c = self.init_c.unsqueeze(0).expand(batch_size, -1).contiguous()
        else:
            # 运行 LSTM 到当前步骤
            h = self.init_h.unsqueeze(0).expand(batch_size, -1).contiguous()
            c = self.init_c.unsqueeze(0).expand(batch_size, -1).contiguous()

            # 起始嵌入
            lstm_input = self.start_embedding.unsqueeze(0).expand(batch_size, -1)
            h, c = self.decoder_lstm(lstm_input, (h, c))

            # 逐步处理已选动作
            if selected_actions is not None and selected_actions.shape[1] > 0:
                mapped = self._map_selected_actions_to_memory_positions(
                    selected_actions, env, n_nodes, device
                )
                if mapped is not None:
                    memory_positions_all, valid_all = mapped
                    for t in range(memory_positions_all.shape[1]):
                        memory_positions_safe = memory_positions_all[:, t]
                        valid = valid_all[:, t]
                        selected_emb = memory[
                            torch.arange(batch_size, device=device),
                            memory_positions_safe
                        ]
                        selected_emb = selected_emb * valid.float().unsqueeze(1)
                        h, c = self.decoder_lstm(selected_emb, (h, c))
        
        # NaN/Inf 检查
        if torch.isnan(h).any() or torch.isinf(h).any():
            h = torch.nan_to_num(h, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # ---- 2. 计算指针注意力分数 ----
        step_logits = self._compute_pointer_logits(h, memory)
        
        if torch.isnan(step_logits).any() or torch.isinf(step_logits).any():
            step_logits = torch.nan_to_num(step_logits, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # ---- 3. 填充到 num_tests 维度 ----
        if n_nodes < self.num_tests:
            padding = torch.full((batch_size, self.num_tests - n_nodes), -1e8, device=device)
            step_logits = torch.cat([step_logits, padding], dim=1)
        elif n_nodes > self.num_tests:
            step_logits = step_logits[:, :self.num_tests]
        
        # ---- 4. 应用掩码 ----
        if apply_masking:
            step_logits = step_logits.clone()
            
            actual_num_tests = n_nodes
            if env is not None and hasattr(env, 'test_items'):
                actual_num_tests = len(env.test_items)
            
            logit_width = step_logits.shape[1]
            effective_num_tests = min(actual_num_tests, logit_width)
            if effective_num_tests < logit_width:
                step_logits[:, effective_num_tests:] = -1e8
            
            if selected_actions is not None and selected_actions.shape[1] > 0:
                selected_mask = torch.zeros(
                    batch_size, logit_width, dtype=torch.bool, device=device
                )
                
                for b in range(batch_size):
                    actions_b = selected_actions[b]
                    valid_actions = actions_b[
                        (actions_b >= 0) & (actions_b < effective_num_tests)
                    ]
                    unique_actions = torch.unique(valid_actions)
                    
                    for action in unique_actions:
                        memory_idx = int(action.item())
                        if 0 <= memory_idx < effective_num_tests:
                            selected_mask[b, memory_idx] = True
                
                step_logits[selected_mask] = -1e8
            
            # 🎯 应用约束感知掩码（data.mask）
            # 仅在约束总开关开启时生效；关闭时应只保留“已选/越界”掩码。
            if self._effective_hard_data_constraint(apply_data_constraint_mask) and data is not None and hasattr(data, 'mask') and data.mask is not None:
                constraint_mask = data.mask
                if isinstance(constraint_mask, torch.Tensor) and constraint_mask.numel() > 0:
                    constraint_mask_device = constraint_mask.to(device)
                    # 支持两种mask布局：
                    # 1) [num_tests]：单图/共享掩码
                    # 2) [batch_size * num_tests]：Batch拼接后的逐图掩码
                    mask_total_len = constraint_mask_device.shape[0]
                    expected_batched_len = batch_size * effective_num_tests
                    if mask_total_len >= expected_batched_len and batch_size > 1:
                        for b in range(batch_size):
                            start = b * effective_num_tests
                            end = start + effective_num_tests
                            sample_mask = constraint_mask_device[start:end]
                            if sample_mask.numel() < effective_num_tests:
                                continue
                            invalid_positions = ~sample_mask.bool()
                            if invalid_positions.any():
                                step_logits[b, :effective_num_tests][invalid_positions] = -1e8
                    else:
                        mask_len = min(mask_total_len, effective_num_tests)
                        shared_mask = constraint_mask_device[:mask_len]
                        invalid_positions = ~shared_mask.bool()
                        if invalid_positions.any():
                            for b in range(batch_size):
                                step_logits[b, :mask_len][invalid_positions] = -1e8
        
        # 最终 NaN/Inf 检查
        if torch.isnan(step_logits).any() or torch.isinf(step_logits).any():
            step_logits[torch.isnan(step_logits) | torch.isinf(step_logits)] = -1e8
        
        return step_logits
    
    # =====================================================================
    #  序列生成（🔧 使用增量 LSTM 解码）
    # =====================================================================
    
    def generate_sequence(self, data, temperature=1.0, top_k=None, greedy=False, 
                         target_length=None, env=None, update_state_dynamically=True,
                         require_grad=False, apply_data_constraint_mask=None):
        """
        自回归生成完整序列（支持动态状态更新）
        """
        if require_grad:
            return self._generate_sequence_internal(
                data, temperature, top_k, greedy, target_length,
                env, update_state_dynamically, apply_data_constraint_mask=apply_data_constraint_mask,
            )
        else:
            with torch.no_grad():
                return self._generate_sequence_internal(
                    data, temperature, top_k, greedy, target_length,
                    env, update_state_dynamically, apply_data_constraint_mask=apply_data_constraint_mask,
                )
    
    def _generate_sequence_internal(self, data, temperature, top_k, greedy, target_length,
                                   env, update_state_dynamically, apply_data_constraint_mask=None):
        """
        内部生成逻辑 - 🔧 使用增量 LSTM 解码
        
        关键改进：LSTM 状态增量更新，避免每步从头重新运行 LSTM
        """
        # 获取批次信息
        if isinstance(data, Batch):
            batch_size = data.batch.max().item() + 1
        else:
            batch_size = 1
        
        if update_state_dynamically and env is not None and batch_size > 1:
            raise ValueError("动态状态更新目前只支持batch_size=1")
        
        # 确定目标长度
        if target_length is None:
            target_length = self._determine_target_length(data)
        target_length = min(target_length, self.max_seq_len)
        
        device = data.x.device if hasattr(data, 'x') else next(self.parameters()).device
        
        # 初始化
        sequences = torch.zeros(batch_size, target_length, dtype=torch.long, device=device)
        log_probs = torch.zeros(batch_size, target_length, device=device)
        sequence_probs_list = []
        
        # 当前数据
        current_data = data
        if isinstance(current_data, Batch) and batch_size == 1:
            batch_mask = data.batch == 0
            mask = None
            if hasattr(data, 'mask') and data.mask is not None:
                mask = data.mask
            current_data = Data(
                x=data.x[batch_mask],
                edge_index=data.edge_index,
                edge_attr=data.edge_attr if hasattr(data, 'edge_attr') and data.edge_attr is not None else None,
                node_type=data.node_type[batch_mask] if hasattr(data, 'node_type') else None,
                mask=mask
            )
        
        # ========= 🔧 增量解码：初始化 LSTM 状态 =========
        h_dec, c_dec = self.init_decoder_state(batch_size, device)
        
        # 编码初始图
        if isinstance(current_data, Batch):
            memory, graph_embedding, _ = self.encode_graph(current_data)
        else:
            batch_current = Batch.from_data_list([current_data]).to(device)
            memory, graph_embedding, _ = self.encode_graph(batch_current)
        if memory.shape[1] > self.num_tests:
            self.num_tests = memory.shape[1]
        
        # 已选择位置的掩码（memory 位置 = ID）
        selected_mask = torch.zeros(batch_size, self.num_tests, dtype=torch.bool, device=device)
        
        for step in range(target_length):
            # ---- 动态更新 ----
            if update_state_dynamically and env is not None:
                current_data = env.get_state()
                current_data = current_data.to(device)
                
                # 重新编码图
                if isinstance(current_data, Batch):
                    memory, graph_embedding, _ = self.encode_graph(current_data)
                else:
                    batch_current = Batch.from_data_list([current_data]).to(device)
                    memory, graph_embedding, _ = self.encode_graph(batch_current)
                if memory.shape[1] > self.num_tests:
                    old_width = selected_mask.shape[1]
                    self.num_tests = memory.shape[1]
                    if self.num_tests > old_width:
                        pad = torch.zeros(batch_size, self.num_tests - old_width, dtype=torch.bool, device=device)
                        selected_mask = torch.cat([selected_mask, pad], dim=1)
                
                # 合并环境的 completed_tests 到掩码
                if hasattr(env, 'completed_tests') and len(env.completed_tests) > 0:
                    for ct in env.completed_tests:
                        mem_pos = ct
                        if 0 <= mem_pos < self.num_tests:
                            selected_mask[:, mem_pos] = True
            
            # 确定实际测试项数量
            actual_num_tests = memory.shape[1]
            if env is not None and hasattr(env, 'test_items'):
                actual_num_tests = len(env.test_items)
            
            # ---- 🔧 增量解码：使用当前 LSTM 状态计算 logits ----
            selected_actions_hist = sequences[:, :step] if step > 0 else torch.zeros(
                batch_size, 0, dtype=torch.long, device=device
            )
            step_logits = self.decoder_step(
                h_dec, c_dec, memory, selected_mask, actual_num_tests,
                selected_actions=selected_actions_hist, env=env
            )
            step_logits_base = step_logits.clone()

            from utils.infer_step_constraint_retry import (
                action_allowed_by_data_mask,
                apply_data_constraint_mask_to_logits,
                infer_soft_first_hard_retry_enabled,
                resolve_step_mask_attempts,
                sample_action_from_step_logits,
            )

            violation_retry = infer_soft_first_hard_retry_enabled(
                self.config, apply_data_constraint_mask=apply_data_constraint_mask
            )
            mask_attempts = resolve_step_mask_attempts(
                self.config, apply_data_constraint_mask=apply_data_constraint_mask
            )
            disable_relax = bool(
                getattr(self.config, "INFER_DISABLE_CONSTRAINT_LOGIT_RELAX", False)
            )

            action = None
            log_prob = None
            step_probs = None
            should_break = False

            for attempt_idx, use_hard_mask in enumerate(mask_attempts):
                if attempt_idx > 0 and sequence_probs_list:
                    sequence_probs_list.pop()

                logits_work = step_logits_base.clone()
                if use_hard_mask:
                    apply_data_constraint_mask_to_logits(
                        logits_work,
                        current_data,
                        batch_size=batch_size,
                        actual_num_tests=actual_num_tests,
                        device=device,
                    )

                action, log_prob, step_probs, should_break, _ = sample_action_from_step_logits(
                    logits_work,
                    temperature=temperature,
                    top_k=top_k,
                    greedy=greedy,
                    batch_size=batch_size,
                    actual_num_tests=actual_num_tests,
                    device=device,
                    disable_relax=disable_relax,
                    violation_retry_mode=violation_retry,
                )
                sequence_probs_list.append(step_probs.clone())

                if should_break:
                    break
                if attempt_idx >= len(mask_attempts) - 1:
                    break
                if action_allowed_by_data_mask(
                    current_data, action, batch_idx=0, actual_num_tests=actual_num_tests
                ):
                    break

            if should_break:
                sequences = sequences[:, :step]
                log_probs = log_probs[:, :step]
                sequence_probs_list = sequence_probs_list[:step]
                break

            sequences[:, step] = action
            log_probs[:, step] = log_prob
            
            # 更新 selected_mask（action 是 memory 位置）
            for b in range(batch_size):
                pos = action[b].item()
                if 0 <= pos < self.num_tests:
                    selected_mask[b, pos] = True
            
            # ========= 🔧 增量解码：更新 LSTM 状态 =========
            h_dec, c_dec = self.update_decoder_state(h_dec, c_dec, memory, action)
            
            # 转换为环境索引并执行
            if update_state_dynamically and env is not None:
                action_id = action[0].item() if action.dim() > 0 else action.item()
                action_env_idx = action_id
                
                try:
                    next_state, reward, done, info = env.step(action_env_idx)
                    current_data = next_state.to(device)
                except Exception as e:
                    if step == 0:
                        print(f"[PointerNet] step env_idx={action_env_idx}(ID={action_id}) failed: {e}")
                    if hasattr(env, 'completed_tests'):
                        if action_env_idx not in env.completed_tests:
                            env.completed_tests.append(action_env_idx)
                    if hasattr(env, 'completed_tests') and len(env.completed_tests) >= len(env.test_items):
                        break
        
        # 构建完整概率张量
        sequence_probs = torch.stack(sequence_probs_list, dim=1) if sequence_probs_list else \
            torch.zeros(batch_size, 0, self.num_tests, device=device)
        
        # 检查重复项
        seq_list = sequences[0].cpu().tolist() if isinstance(sequences, torch.Tensor) else []
        if len(seq_list) > 0:
            unique_count = len(set(seq_list))
            if unique_count < len(seq_list):
                duplicates = list(set(x for x in seq_list if seq_list.count(x) > 1))
                print(f"[PointerNet] duplicates in sequence! len={len(seq_list)}, unique={unique_count}, "
                      f"dup={duplicates[:10]}")
        
        return sequences, log_probs, sequence_probs
    
    # =====================================================================
    #  计算序列对数概率（🔧 使用增量 LSTM 解码 + 修复 ID/索引混淆）
    # =====================================================================
    
    def compute_sequence_log_prob(
        self,
        data,
        sequences,
        env=None,
        update_state_dynamically=True,
        temperature=1.0,
        apply_data_constraint_mask=None,
        return_step_entropies=False,
    ):
        """
        计算给定序列的对数概率（支持动态状态更新）
        
        🔧 修复：sequences 中存储的是 memory 位置（ID），正确处理 ID/索引转换
        🔧 改进：使用增量 LSTM 解码，避免每步从头重新运行
        
        Args:
            return_step_entropies: 为 True 时额外返回逐步策略熵 H(π(·|s_t))，
                与 log_prob 共用同一回放路径（动态图 + 增量解码），供 GRPO 熵正则。
        
        Returns:
            log_probs: [batch_size, seq_len]
            或 (log_probs, step_entropies) 当 return_step_entropies=True
        """
        self._computing_log_prob = True
        
        batch_size, seq_len = sequences.shape
        device = sequences.device
        
        if update_state_dynamically and env is not None and batch_size > 1:
            raise ValueError("动态状态更新目前只支持batch_size=1")
        
        step_entropies = (
            torch.zeros(batch_size, seq_len, device=device) if return_step_entropies else None
        )
        step_log_prob_parts = []
        
        current_data = data
        if isinstance(current_data, Batch) and batch_size == 1:
            batch_mask = data.batch == 0
            mask = None
            if hasattr(data, 'mask') and data.mask is not None:
                mask = data.mask
            current_data = Data(
                x=data.x[batch_mask],
                edge_index=data.edge_index,
                edge_attr=data.edge_attr if hasattr(data, 'edge_attr') and data.edge_attr is not None else None,
                node_type=data.node_type[batch_mask] if hasattr(data, 'node_type') else None,
                mask=mask
            )
        
        # ========= 🔧 增量解码：初始化 LSTM 状态 =========
        h_dec, c_dec = self.init_decoder_state(batch_size, device)
        
        # 编码初始图
        if isinstance(current_data, Batch):
            memory, graph_embedding, _ = self.encode_graph(current_data)
        else:
            batch_current = Batch.from_data_list([current_data]).to(device)
            memory, graph_embedding, _ = self.encode_graph(batch_current)
        
        # 已选择位置的掩码
        selected_mask = torch.zeros(batch_size, self.num_tests, dtype=torch.bool, device=device)
        
        for step in range(seq_len):
            if update_state_dynamically and env is not None:
                current_data = env.get_state()
                current_data = current_data.to(device)
                
                if isinstance(current_data, Batch):
                    memory, graph_embedding, _ = self.encode_graph(current_data)
                else:
                    batch_current = Batch.from_data_list([current_data]).to(device)
                    memory, graph_embedding, _ = self.encode_graph(batch_current)
                # 与 generate_sequence 对齐：动态图下 memory 宽度可能变化，需同步扩展掩码
                if memory.shape[1] > self.num_tests:
                    old_width = selected_mask.shape[1]
                    self.num_tests = memory.shape[1]
                    if self.num_tests > old_width:
                        pad = torch.zeros(batch_size, self.num_tests - old_width, dtype=torch.bool, device=device)
                        selected_mask = torch.cat([selected_mask, pad], dim=1)
                # 与 generate_sequence 对齐：将环境已完成动作并入 selected_mask，
                # 避免重放时重复动作仍被视为可选，导致 old_cached_vs_recomputed 偏差。
                if hasattr(env, 'completed_tests') and len(env.completed_tests) > 0:
                    for ct in env.completed_tests:
                        mem_pos = ct
                        if 0 <= mem_pos < self.num_tests:
                            selected_mask[:, mem_pos] = True
            
            actual_num_tests = memory.shape[1]
            if env is not None and hasattr(env, 'test_items'):
                actual_num_tests = len(env.test_items)
            
            # 🔧 增量解码：使用当前 LSTM 状态计算 logits
            selected_actions_hist = sequences[:, :step] if step > 0 else torch.zeros(
                batch_size, 0, dtype=torch.long, device=device
            )
            step_logits = self.decoder_step(
                h_dec, c_dec, memory, selected_mask, actual_num_tests,
                selected_actions=selected_actions_hist, env=env
            )
            # 与 generate_sequence 对齐：保留“仅放松约束掩码”的备用logits
            step_logits_relaxed = step_logits.clone()
            
            # 🎯 应用约束感知掩码（current_data.mask）
            # 与 generate_sequence 对齐：仅在约束总开关开启时生效。
            if self._effective_hard_data_constraint(apply_data_constraint_mask) and hasattr(current_data, 'mask') and current_data.mask is not None:
                constraint_mask = current_data.mask
                if isinstance(constraint_mask, torch.Tensor) and constraint_mask.numel() > 0:
                    constraint_mask_device = constraint_mask.to(device)
                    mask_len = min(constraint_mask_device.shape[0], actual_num_tests)
                    for b in range(batch_size):
                        for idx in range(mask_len):
                            if not constraint_mask_device[idx]:
                                step_logits[b, idx] = -1e8
            
            safe_temp = max(float(abs(temperature)), 1e-8)
            step_probs = F.softmax(step_logits / safe_temp, dim=-1)
            if return_step_entropies:
                step_entropies[:, step] = -torch.sum(
                    step_probs * torch.log(step_probs + 1e-8), dim=-1
                )
            
            # 🔧 修复：sequences 中存储的是 memory 位置（ID），直接用于 gather
            current_action_mem_pos = sequences[:, step]  # memory 位置
            # 与 generate_sequence 对齐：若该动作在“严格约束掩码”下无效，但在
            # “放松约束掩码（仍保留去重/越界）”下有效，则按放松口径计算概率。
            step_logits_for_prob = step_logits
            for b in range(batch_size):
                a = int(current_action_mem_pos[b].item())
                strict_invalid = not (0 <= a < step_logits.shape[1]) or bool(step_logits[b, a] <= -1e7)
                relaxed_valid = (0 <= a < step_logits_relaxed.shape[1]) and bool(step_logits_relaxed[b, a] > -1e7)
                if strict_invalid and relaxed_valid:
                    step_logits_for_prob = step_logits_relaxed
                    break

            step_probs_for_prob = F.softmax(step_logits_for_prob / safe_temp, dim=-1)
            action_prob = step_probs_for_prob.gather(1, current_action_mem_pos.unsqueeze(1)).squeeze(1)
            step_lp = torch.log(action_prob + 1e-8)
            step_log_prob_parts.append(step_lp.unsqueeze(1))

            # 更新掩码
            for b in range(batch_size):
                pos = current_action_mem_pos[b].item()
                if 0 <= pos < self.num_tests:
                    selected_mask[b, pos] = True

            # ========= 🔧 增量解码：更新 LSTM 状态 =========
            h_dec, c_dec = self.update_decoder_state(h_dec, c_dec, memory, current_action_mem_pos)

            # 动态更新环境
            if update_state_dynamically and env is not None:
                action_env_idx = current_action_mem_pos[0].item()
                try:
                    next_state, reward, done, info = env.step(action_env_idx)
                    current_data = next_state.to(device)
                except Exception as e:
                    if step == 0:
                        print(f"[PointerNet] compute_log_prob step env_idx={action_env_idx} failed: {e}")
                    if hasattr(env, 'completed_tests'):
                        if action_env_idx not in env.completed_tests:
                            env.completed_tests.append(action_env_idx)
                    if hasattr(env, 'completed_tests') and len(env.completed_tests) >= len(env.test_items):
                        break

        if hasattr(self, '_computing_log_prob'):
            delattr(self, '_computing_log_prob')

        if len(step_log_prob_parts) > 0:
            log_probs = torch.cat(step_log_prob_parts, dim=1)
        else:
            log_probs = torch.zeros(batch_size, 0, device=device)

        if return_step_entropies:
            return log_probs, step_entropies
        return log_probs

    # =====================================================================
    #  前向传播（🔧 使用增量 LSTM 解码）
    # =====================================================================

    def forward(self, data, target_length=None):
        """
        前向传播 - 生成完整序列的logits（用于监督学习预训练）
        
        🔧 改进：使用增量 LSTM 解码
        """
        memory, graph_embedding, batch_size = self.encode_graph(data)
        device = memory.device
        
        if target_length is None:
            target_length = self.max_seq_len
        else:
            target_length = min(target_length, self.max_seq_len)
        
        # ========= 🔧 增量解码 =========
        h_dec, c_dec = self.init_decoder_state(batch_size, device)
        
        actual_num_tests = memory.shape[1]
        selected_mask = torch.zeros(batch_size, self.num_tests, dtype=torch.bool, device=device)
        
        step_logits_list = []
        prev_actions = torch.zeros(batch_size, 0, dtype=torch.long, device=device)

        for step in range(target_length):
            # 使用增量解码计算 logits（不掩码，供训练 loss 使用）
            step_logits = self.decoder_step(
                h_dec, c_dec, memory, None, actual_num_tests,
                selected_actions=prev_actions
            )
            step_logits_list.append(step_logits)
            
            # 用掩码后的 logits 采样（用于决定 LSTM 输入）
            step_logits_masked = step_logits.clone()
            step_logits_masked[selected_mask] = float('-inf')
            if actual_num_tests < self.num_tests:
                step_logits_masked[:, actual_num_tests:] = float('-inf')
            
            step_probs = F.softmax(step_logits_masked, dim=-1)
            
            # 处理全 -inf 的情况
            if torch.isnan(step_probs).any() or (step_probs.sum(dim=-1) == 0).any():
                for b in range(batch_size):
                    if torch.isnan(step_probs[b]).any() or step_probs[b].sum() == 0:
                        unmasked = ~selected_mask[b, :actual_num_tests]
                        if unmasked.any():
                            step_probs[b, :] = 0.0
                            step_probs[b, :actual_num_tests][unmasked] = 1.0 / unmasked.sum().float()
                        else:
                            step_probs[b, :] = 1.0 / self.num_tests
            
            action = torch.multinomial(step_probs, 1).squeeze(1)
            
            prev_actions = torch.cat([prev_actions, action.unsqueeze(1)], dim=1)
            
            # 更新掩码
            for b in range(batch_size):
                pos = action[b].item()
                if 0 <= pos < self.num_tests:
                    selected_mask[b, pos] = True
            
            # 🔧 增量更新 LSTM 状态
            h_dec, c_dec = self.update_decoder_state(h_dec, c_dec, memory, action)
        
        sequence_logits = torch.stack(step_logits_list, dim=1)
        
        # 预测总时间
        seq_summary = memory.mean(dim=1)
        combined = torch.cat([seq_summary, graph_embedding], dim=-1)
        total_time_pred = self.time_predictor(combined)
        total_time_pred = F.softplus(total_time_pred)
        
        node_embeddings, _ = self.gnn_encoder(data)
        
        return sequence_logits, total_time_pred, node_embeddings, graph_embedding
    
    # =====================================================================
    #  工具方法
    # =====================================================================
    
    def _determine_target_length(self, data):
        """确定序列长度"""
        if hasattr(data, 'node_type'):
            if isinstance(data, Batch):
                batch_size = data.batch.max().item() + 1
                max_test_count = 0
                for b in range(batch_size):
                    mask = (data.batch == b) & (data.node_type == 0)
                    test_count = mask.sum().item()
                    max_test_count = max(max_test_count, test_count)
                return max_test_count
            else:
                return (data.node_type == 0).sum().item()
        else:
            return data.num_nodes if hasattr(data, 'num_nodes') else data.x.shape[0]
    
    def _batchify(self, embeddings, batch_indices):
        """将节点嵌入按批次组织"""
        batch_size = batch_indices.max().item() + 1
        batched = []
        for i in range(batch_size):
            mask = (batch_indices == i)
            batched.append(embeddings[mask].unsqueeze(0))
        return torch.cat(batched, dim=0)
