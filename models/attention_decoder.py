import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """位置编码（Transformer风格，根据AI建议）"""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]
    
    def forward(self, x):
        # x: [batch_size, seq_len, d_model]
        seq_len = x.size(1)
        max_pe_len = self.pe.size(1)  # 获取位置编码器的最大长度
        
        # 如果序列长度超过max_len，截断输入（更安全的方式）
        if seq_len > max_pe_len:
            # 截断输入到最大支持的长度
            x = x[:, :max_pe_len, :]
            seq_len = max_pe_len
            # 可选：打印警告（只在第一次发生时）
            if not hasattr(self, '_truncation_warning_printed'):
                print(f"⚠️ 警告：序列长度 ({seq_len}) 超过位置编码最大长度 ({max_pe_len})，已截断")
                self._truncation_warning_printed = True
        
        # 安全地使用切片
        return x + self.pe[:, :seq_len, :]

class LocalAttention(nn.Module):
    """局部注意力（关注窗口内的选项，根据AI建议）"""
    def __init__(self, window_size=5, hidden_dim=128):
        super().__init__()
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        
        self.local_W_q = nn.Linear(hidden_dim, hidden_dim)
        self.local_W_k = nn.Linear(hidden_dim, hidden_dim)
    
    def forward(self, query, keys, position):
        """计算局部注意力"""
        batch_size, seq_len, _ = keys.shape
        
        # 确定局部窗口
        start = max(0, position - self.window_size)
        end = min(seq_len, position + self.window_size + 1)
        
        # 提取局部键
        local_keys = keys[:, start:end, :]
        
        # 计算局部注意力分数
        local_Q = self.local_W_q(query)
        local_K = self.local_W_k(local_keys)
        
        scores = torch.matmul(local_Q, local_K.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
        attention_weights = F.softmax(scores, dim=-1)
        
        return attention_weights, start, end

class AttentionDecoder(nn.Module):
    """注意力解码器 - 基于当前状态选择下一个测试项（增强版：针对长序列）"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_dim = config.ATTENTION_HIDDEN_DIM
        
        # 🆕 添加位置编码（长序列需要位置信息，根据AI建议）
        if getattr(config, 'ENABLE_POSITIONAL_ENCODING', False):
            self.position_encoding = PositionalEncoding(self.hidden_dim, max_len=100)
        else:
            self.position_encoding = None
        
        # 🆕 添加局部注意力（关注最近的k个选项，根据AI建议）
        if getattr(config, 'ENABLE_LOCAL_ATTENTION', False):
            self.local_attention = LocalAttention(window_size=5, hidden_dim=self.hidden_dim)
        else:
            self.local_attention = None
        
        # 🆕 添加历史记忆（记住之前的选择，根据AI建议）
        self.memory_cell = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        
        # 查询、键、值投影
        self.W_q = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.W_k = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.W_v = nn.Linear(self.hidden_dim, self.hidden_dim)
        
        # 多头注意力
        self.num_heads = config.ATTENTION_HEADS
        self.head_dim = self.hidden_dim // self.num_heads
        
        # 输出投影
        self.fc_out = nn.Linear(self.hidden_dim, self.hidden_dim)
        
        # 解码器状态（LSTM）
        self.lstm = nn.LSTM(self.hidden_dim, self.hidden_dim, batch_first=True)
        
    def forward(self, decoder_state, node_embeddings, mask=None, history=None):
        """
        增强的前向传播（针对长序列，根据AI建议）
        
        Args:
            decoder_state: 解码器状态 [batch_size, hidden_dim] 或 (h, c)
            node_embeddings: 可用测试项的嵌入 [batch_size, num_nodes, hidden_dim]
            mask: 掩码 [batch_size, num_nodes], True表示不可用
            history: 历史信息（可选，用于记忆）
            
        Returns:
            action_probs: 动作概率 [batch_size, num_nodes]
            next_state: 下一个解码器状态
        """
        batch_size, num_nodes, _ = node_embeddings.shape
        
        # 🆕 添加位置编码（根据AI建议）
        if self.position_encoding is not None:
            node_embeddings = self.position_encoding(node_embeddings)
        
        # 处理解码器状态
        if isinstance(decoder_state, tuple):
            # LSTM状态
            h, c = decoder_state
            query = h.squeeze(0)  # [batch_size, hidden_dim]
        else:
            # 简单查询向量
            query = decoder_state
        
        # 🆕 如果有历史信息，更新记忆（根据AI建议）
        if history is not None and self.memory_cell is not None:
            query = self.memory_cell(history, query)
        
        # 投影到查询、键、值空间
        Q = self.W_q(query).unsqueeze(1)  # [batch_size, 1, hidden_dim]
        K = self.W_k(node_embeddings)     # [batch_size, num_nodes, hidden_dim]
        V = self.W_v(node_embeddings)     # [batch_size, num_nodes, hidden_dim]
        
        # 🆕 长序列优化：分块注意力（根据AI建议）
        if num_nodes > 20:
            # 对于长序列，使用分块注意力
            chunk_size = 10
            chunk_contexts = []
            chunk_weights = []
            
            for i in range(0, num_nodes, chunk_size):
                chunk_K = K[:, i:i+chunk_size, :]
                chunk_V = V[:, i:i+chunk_size, :]
                chunk_mask = mask[:, i:i+chunk_size] if mask is not None else None
                
                chunk_context, chunk_weight = self._compute_chunk_attention(
                    Q, chunk_K, chunk_V, chunk_mask
                )
                chunk_contexts.append(chunk_context)
                chunk_weights.append(chunk_weight)
            
            # 合并分块结果（context用于后续处理）
            context = torch.cat(chunk_contexts, dim=2)  # [batch_size, num_heads, total_chunks, head_dim]
            # 但我们需要的是 [batch_size, num_heads, 1, head_dim]，所以取平均
            context = context.mean(dim=2, keepdim=True)  # [batch_size, num_heads, 1, head_dim]
            
            # 计算动作概率（从分块注意力权重）
            attention_outputs = [(ctx, w) for ctx, w in zip(chunk_contexts, chunk_weights)]
            action_probs = self._compute_action_probs_from_chunks(attention_outputs, num_nodes, mask)
        else:
            # 短序列，使用标准注意力
            context, action_probs = self._compute_standard_attention_with_probs(Q, K, V, mask)
        
        # 合并多头
        context = context.transpose(1, 2).contiguous().view(
            batch_size, 1, -1
        ).squeeze(1)  # [batch_size, hidden_dim]
        
        context = self.fc_out(context)
        
        # 更新解码器状态
        if isinstance(decoder_state, tuple):
            # LSTM更新
            context_unsqueezed = context.unsqueeze(1)  # [batch_size, 1, hidden_dim]
            _, (h_next, c_next) = self.lstm(context_unsqueezed, decoder_state)
            next_state = (h_next, c_next)
        else:
            # 简单更新
            next_state = context
        
        # 🆕 修复：添加数值稳定性检查（根据建议）
        if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
            print("⚠️  Warning: NaN/Inf detected in AttentionDecoder output!")
            action_probs = torch.nan_to_num(action_probs, nan=1.0/action_probs.shape[-1], posinf=1.0, neginf=0.0)
            # 重新归一化
            action_probs = action_probs / action_probs.sum(dim=-1, keepdim=True)
        
        return action_probs, next_state
    
    def _compute_standard_attention_with_probs(self, Q, K, V, mask=None):
        """计算标准注意力并返回概率（根据AI建议）"""
        # 先重塑为多头格式
        Q = self._reshape_to_heads(Q)     # [batch_size, num_heads, 1, head_dim]
        K = self._reshape_to_heads(K)     # [batch_size, num_heads, num_nodes, head_dim]
        V = self._reshape_to_heads(V)     # [batch_size, num_heads, num_nodes, head_dim]
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # scores: [batch_size, num_heads, 1, num_nodes]
        
        # 掩码处理
        if mask is not None:
            if mask.dtype != torch.bool:
                mask = mask < 0.5
            mask = mask.unsqueeze(1).unsqueeze(2)  # [batch_size, 1, 1, num_nodes]
            scores = scores.masked_fill(mask, float('-inf'))
        
        # 计算注意力权重（带数值稳定性）
        max_scores = scores.max(dim=-1, keepdim=True)[0]
        exp_scores = torch.exp(scores - max_scores)
        
        if mask is not None:
            exp_scores = exp_scores.masked_fill(mask, 0.0)
        
        attention_weights = exp_scores / (exp_scores.sum(dim=-1, keepdim=True) + 1e-12)
        
        # 加权求和
        context = torch.matmul(attention_weights, V)
        # context: [batch_size, num_heads, 1, head_dim]
        
        # 计算动作概率（通过对头求平均）
        action_probs = attention_weights.mean(dim=1).squeeze(1)
        # action_probs: [batch_size, num_nodes]
        
        return context, action_probs
    
    def _compute_chunk_attention(self, Q, chunk_K, chunk_V, chunk_mask=None):
        """计算分块注意力（根据AI建议）"""
        # 重塑为多头格式
        Q_heads = self._reshape_to_heads(Q)
        chunk_K_heads = self._reshape_to_heads(chunk_K)
        chunk_V_heads = self._reshape_to_heads(chunk_V)
        
        # 计算注意力
        scores = torch.matmul(Q_heads, chunk_K_heads.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if chunk_mask is not None:
            if chunk_mask.dtype != torch.bool:
                chunk_mask = chunk_mask < 0.5
            chunk_mask = chunk_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(chunk_mask, float('-inf'))
        
        max_scores = scores.max(dim=-1, keepdim=True)[0]
        exp_scores = torch.exp(scores - max_scores)
        
        if chunk_mask is not None:
            exp_scores = exp_scores.masked_fill(chunk_mask, 0.0)
        
        attention_weights = exp_scores / (exp_scores.sum(dim=-1, keepdim=True) + 1e-12)
        context = torch.matmul(attention_weights, chunk_V_heads)
        
        return context, attention_weights
    
    def _compute_action_probs_from_chunks(self, chunk_outputs, num_nodes, mask=None):
        """从分块注意力计算动作概率（根据AI建议）"""
        # 合并所有分块的注意力权重
        all_weights = []
        for context, weights in chunk_outputs:
            # weights: [batch_size, num_heads, 1, chunk_size]
            all_weights.append(weights.mean(dim=1).squeeze(1))  # [batch_size, chunk_size]
        
        # 拼接所有权重
        action_probs = torch.cat(all_weights, dim=1)  # [batch_size, num_nodes]
        
        # 如果节点数不匹配，进行填充或裁剪
        if action_probs.shape[1] < num_nodes:
            padding = torch.zeros(action_probs.shape[0], num_nodes - action_probs.shape[1], 
                                 device=action_probs.device)
            action_probs = torch.cat([action_probs, padding], dim=1)
        elif action_probs.shape[1] > num_nodes:
            action_probs = action_probs[:, :num_nodes]
        
        # 归一化
        action_probs = action_probs / (action_probs.sum(dim=-1, keepdim=True) + 1e-12)
        
        return action_probs
    
    def _reshape_to_heads(self, x):
        """将输入重塑为多头格式"""
        batch_size, seq_len, _ = x.shape
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # [batch_size, num_heads, seq_len, head_dim]
    
    def init_state(self, batch_size=1, device='cpu'):
        """初始化解码器状态"""
        h = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        return (h, c)