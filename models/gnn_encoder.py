"""
支持边特征的GNN编码器
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool


class GNNEncoder(nn.Module):
    """增强版GNN编码器 - 支持边特征"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 🔧 新增：警告计数器，限制警告打印频率
        self._edge_std_warning_count = 0
        self._edge_std_warning_limit = 10  # 最多打印10次警告
        
        # 节点特征投影（统一输入维度）
        self.node_encoder = nn.Sequential(
            nn.Linear(config.GNN_INPUT_DIM, config.GNN_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(config.GNN_DROPOUT),
            nn.LayerNorm(config.GNN_HIDDEN_DIM, eps=1e-5)  # 🔧 增加eps以避免数值问题
        )
        
        # 边特征投影
        self.edge_encoder = nn.Sequential(
            nn.Linear(config.EDGE_FEATURE_DIM, config.GNN_HIDDEN_DIM // 2),  # 边特征（默认11维：类型one-hot+数值）
            nn.ReLU(),
            nn.Dropout(config.GNN_DROPOUT)
        )

        # 约束上下文增强（Step A）：显式聚合约束边到节点表示
        self.constraint_context_enabled = bool(getattr(config, 'CONSTRAINT_CONTEXT_ENABLED', True))
        self.constraint_context_dropout = float(getattr(config, 'CONSTRAINT_CONTEXT_DROPOUT', config.GNN_DROPOUT))
        self.constraint_context_use_edge_dir = bool(getattr(config, 'CONSTRAINT_CONTEXT_USE_EDGE_DIR', True))
        if self.constraint_context_enabled:
            self.constraint_edge_proj = nn.Sequential(
                nn.Linear(config.EDGE_FEATURE_DIM, config.GNN_HIDDEN_DIM),
                nn.ReLU(),
                nn.Dropout(self.constraint_context_dropout)
            )
            self.constraint_fuse = nn.Sequential(
                nn.Linear(config.GNN_HIDDEN_DIM * 3, config.GNN_HIDDEN_DIM),
                nn.LayerNorm(config.GNN_HIDDEN_DIM, eps=1e-5),
                nn.ReLU(),
                nn.Dropout(self.constraint_context_dropout),
                nn.Linear(config.GNN_HIDDEN_DIM, config.GNN_HIDDEN_DIM)
            )
            gate_init = float(getattr(config, 'CONSTRAINT_CONTEXT_GATE_INIT', 0.1))
            self.constraint_gate = nn.Parameter(torch.tensor(gate_init, dtype=torch.float32))
        
        # GNN层（支持边特征）
        self.convs = nn.ModuleList()
        for i in range(config.GNN_NUM_LAYERS):
            in_dim = config.GNN_HIDDEN_DIM if i > 0 else config.GNN_HIDDEN_DIM
            out_dim = config.GNN_HIDDEN_DIM
            
            # 使用支持边特征的GATv2
            conv = GATv2Conv(
                in_dim, 
                out_dim // 4,  # 每个头维度
                heads=4,       # 4个头
                edge_dim=config.GNN_HIDDEN_DIM // 2,  # 边特征维度
                concat=True,   # 拼接多头输出
                dropout=config.GNN_DROPOUT,
                add_self_loops=False
            )
            self.convs.append(conv)
        
        # 批归一化层
        self.bns = nn.ModuleList()
        for _ in range(config.GNN_NUM_LAYERS):
            self.bns.append(nn.BatchNorm1d(config.GNN_HIDDEN_DIM))
        
        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(config.GNN_HIDDEN_DIM, config.GNN_HIDDEN_DIM // 2),
            nn.ReLU(),
            nn.Dropout(config.GNN_DROPOUT),
            nn.Linear(config.GNN_HIDDEN_DIM // 2, config.GNN_OUTPUT_DIM),
            nn.LayerNorm(config.GNN_OUTPUT_DIM, eps=1e-5)  # 🔧 增加eps以避免数值问题
        )
        
        # 图级读出函数
        self.graph_pool = nn.Sequential(
            nn.Linear(config.GNN_OUTPUT_DIM, config.GNN_OUTPUT_DIM // 2),
            nn.ReLU(),
            nn.Linear(config.GNN_OUTPUT_DIM // 2, config.GNN_OUTPUT_DIM)
        )

    def _apply_constraint_context(self, x: torch.Tensor, data) -> torch.Tensor:
        """
        Step A: 从约束边（sequential/binding/adjacent/fixed_position）显式聚合上下文到节点。
        约束类型位于 edge_attr 前5维 one-hot: uses/sequential/binding/adjacent/fixed_position。
        """
        if not self.constraint_context_enabled:
            return x
        if not hasattr(data, 'edge_attr') or data.edge_attr is None:
            return x
        if not hasattr(data, 'edge_index') or data.edge_index is None:
            return x
        if data.edge_attr.numel() == 0 or data.edge_index.numel() == 0:
            return x
        if data.edge_attr.shape[1] < 5:
            return x

        edge_attr_raw = data.edge_attr
        edge_index = data.edge_index

        # 仅保留约束边（排除 uses）
        edge_type_onehot = edge_attr_raw[:, :5]
        constraint_mask = edge_type_onehot[:, 1:5].sum(dim=1) > 0
        if not constraint_mask.any():
            return x

        c_edge_attr = edge_attr_raw[constraint_mask]            # [E_c, D]
        c_edge_index = edge_index[:, constraint_mask]           # [2, E_c]
        c_edge_emb = self.constraint_edge_proj(c_edge_attr)     # [E_c, H]

        num_nodes = x.shape[0]
        hidden_dim = x.shape[1]
        device = x.device

        c_in = torch.zeros(num_nodes, hidden_dim, device=device)
        c_out = torch.zeros(num_nodes, hidden_dim, device=device)

        src = c_edge_index[0]
        dst = c_edge_index[1]

        # 入/出边方向性聚合
        c_out.index_add_(0, src, c_edge_emb)
        c_in.index_add_(0, dst, c_edge_emb)

        # 简单度归一，避免高约束度节点数值过大
        ones = torch.ones(c_edge_emb.shape[0], device=device)
        deg_out = torch.zeros(num_nodes, device=device)
        deg_in = torch.zeros(num_nodes, device=device)
        deg_out.index_add_(0, src, ones)
        deg_in.index_add_(0, dst, ones)
        c_out = c_out / deg_out.clamp_min(1.0).unsqueeze(1)
        c_in = c_in / deg_in.clamp_min(1.0).unsqueeze(1)

        if not self.constraint_context_use_edge_dir:
            c_avg = 0.5 * (c_in + c_out)
            c_in, c_out = c_avg, c_avg

        fused_input = torch.cat([x, c_in, c_out], dim=1)
        delta = self.constraint_fuse(fused_input)
        gate = torch.clamp(self.constraint_gate, 0.0, 1.0)
        x_enhanced = x + gate * delta
        return x_enhanced
    
    def forward(self, data):
        """
        前向传播
        
        Args:
            data: 包含以下字段的Data对象
                - x: 节点特征 [num_nodes, feature_dim]
                - edge_index: 边索引 [2, num_edges]
                - edge_attr: 边特征 [num_edges, edge_feat_dim]
                - node_type: 节点类型 [num_nodes]
                - batch: 批处理索引 [num_nodes]（可选）
                
        Returns:
            node_embeddings: 节点嵌入 [num_nodes, hidden_dim]
            graph_embedding: 图级嵌入 [batch_size, hidden_dim] 或 [1, hidden_dim]
        """
        # 🔧 修复：详细检查输入数据
        if torch.isnan(data.x).any() or torch.isinf(data.x).any():
            nan_count = torch.isnan(data.x).sum().item()
            inf_count = torch.isinf(data.x).sum().item()
            print(f"⚠️  Warning: NaN/Inf detected in input data.x! (NaN={nan_count}, Inf={inf_count})")
            data.x = torch.nan_to_num(data.x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 🔧 新增：检查输入数据的统计信息
        x_mean = data.x.mean().item()
        x_std = data.x.std().item()
        x_min = data.x.min().item()
        x_max = data.x.max().item()
        x_shape = data.x.shape
        
        # 🔧 新增：检查输入数据是否全为0或方差为0（这会导致LayerNorm产生NaN）
        if x_std < 1e-8:
            print(f"⚠️  Warning: Input data.x has very small std ({x_std:.2e}), which may cause LayerNorm NaN!")
            print(f"   Data stats: mean={x_mean:.4f}, std={x_std:.4f}, min={x_min:.4f}, max={x_max:.4f}, shape={x_shape}")
            # 添加小的随机噪声以避免方差为0
            noise = torch.randn_like(data.x) * 1e-6
            data.x = data.x + noise
            x_std = data.x.std().item()  # 重新计算std
        
        # 🔧 新增：检查输入数据范围是否异常
        if torch.abs(data.x).max().item() > 1e6:
            print(f"⚠️  Warning: Input data.x has very large values (max={torch.abs(data.x).max().item():.2e})!")
        
        # 1. 节点编码（逐步检查，定位NaN来源）
        # 🔧 修复：手动执行node_encoder的每一步，以便定位NaN来源
        x_linear = F.linear(data.x, self.node_encoder[0].weight, self.node_encoder[0].bias)
        if torch.isnan(x_linear).any() or torch.isinf(x_linear).any():
            nan_count = torch.isnan(x_linear).sum().item()
            inf_count = torch.isinf(x_linear).sum().item()
            print(f"⚠️  Warning: NaN/Inf detected after Linear layer! (NaN={nan_count}, Inf={inf_count})")
            print(f"   Linear weight stats: mean={self.node_encoder[0].weight.mean().item():.4f}, std={self.node_encoder[0].weight.std().item():.4f}")
            print(f"   Linear bias stats: mean={self.node_encoder[0].bias.mean().item():.4f}, std={self.node_encoder[0].bias.std().item():.4f}")
            x_linear = torch.nan_to_num(x_linear, nan=0.0, posinf=1.0, neginf=-1.0)
        
        x_relu = F.relu(x_linear)
        if torch.isnan(x_relu).any() or torch.isinf(x_relu).any():
            nan_count = torch.isnan(x_relu).sum().item()
            inf_count = torch.isinf(x_relu).sum().item()
            print(f"⚠️  Warning: NaN/Inf detected after ReLU! (NaN={nan_count}, Inf={inf_count})")
            x_relu = torch.nan_to_num(x_relu, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 检查ReLU后是否全为0（这会导致LayerNorm产生NaN）
        if x_relu.sum().item() < 1e-8:
            print(f"⚠️  Warning: All values are zero after ReLU! This will cause LayerNorm NaN!")
            print(f"   ReLU output stats: mean={x_relu.mean().item():.4f}, std={x_relu.std().item():.4f}, min={x_relu.min().item():.4f}, max={x_relu.max().item():.4f}")
            # 添加小的随机噪声
            noise = torch.randn_like(x_relu) * 1e-6
            x_relu = x_relu + noise
        
        x_dropout = F.dropout(x_relu, p=self.config.GNN_DROPOUT, training=self.training)
        if torch.isnan(x_dropout).any() or torch.isinf(x_dropout).any():
            nan_count = torch.isnan(x_dropout).sum().item()
            inf_count = torch.isinf(x_dropout).sum().item()
            print(f"⚠️  Warning: NaN/Inf detected after Dropout! (NaN={nan_count}, Inf={inf_count})")
            x_dropout = torch.nan_to_num(x_dropout, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 检查Dropout后是否方差为0（这会导致LayerNorm产生NaN）
        x_dropout_std = x_dropout.std().item()
        if x_dropout_std < 1e-8:
            print(f"⚠️  Warning: Very small std after Dropout ({x_dropout_std:.2e}), which will cause LayerNorm NaN!")
            print(f"   Dropout output stats: mean={x_dropout.mean().item():.4f}, std={x_dropout_std:.4f}")
            # 添加小的随机噪声
            noise = torch.randn_like(x_dropout) * 1e-6
            x_dropout = x_dropout + noise
            x_dropout_std = x_dropout.std().item()
        
        # LayerNorm
        x = self.node_encoder[3](x_dropout)  # LayerNorm是第4层（索引3）
        
        # 🔧 修复：检查节点编码输出（添加详细统计）
        if torch.isnan(x).any() or torch.isinf(x).any():
            nan_count = torch.isnan(x).sum().item()
            inf_count = torch.isinf(x).sum().item()
            print(f"⚠️  Warning: NaN/Inf detected after LayerNorm! (NaN={nan_count}, Inf={inf_count})")
            print(f"   Input stats: mean={x_mean:.4f}, std={x_std:.4f}, min={x_min:.4f}, max={x_max:.4f}")
            print(f"   Dropout output stats: mean={x_dropout.mean().item():.4f}, std={x_dropout_std:.4f}")
            valid_x = x[~torch.isnan(x) & ~torch.isinf(x)]
            if len(valid_x) > 0:
                print(f"   LayerNorm output stats: mean={valid_x.mean().item():.4f}, std={valid_x.std().item():.4f}")
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

        # 1.5 约束上下文增强（Step A）
        x = self._apply_constraint_context(x, data)
        if torch.isnan(x).any() or torch.isinf(x).any():
            print("⚠️  Warning: NaN/Inf detected after constraint context enhancement!")
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 2. 边编码（如果存在）
        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            # 🔧 新增：检查边特征统计信息
            edge_mean = data.edge_attr.mean().item()
            
            # 🔧 修复：避免自由度警告，检查元素数量
            edge_numel = data.edge_attr.numel()
            if edge_numel <= 1:
                # 如果元素数量 <= 1，无法计算标准差，使用默认值
                edge_std = 0.0
            else:
                # 使用 unbiased=False 避免自由度警告（当元素数量很少时）
                edge_std = data.edge_attr.std(unbiased=False).item()
            
            if torch.isnan(data.edge_attr).any() or torch.isinf(data.edge_attr).any():
                nan_count = torch.isnan(data.edge_attr).sum().item()
                inf_count = torch.isinf(data.edge_attr).sum().item()
                print(f"⚠️  Warning: NaN/Inf detected in input edge_attr! (NaN={nan_count}, Inf={inf_count})")
                data.edge_attr = torch.nan_to_num(data.edge_attr, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # 🔧 新增：检查边特征方差
            if edge_std < 1e-8:
                # 🔧 修复：只在边数量 > 1 且标准差为 0 时才警告
                # 如果只有一条边，标准差为 0 是正常的（只有一个值）
                # 如果有多条边但标准差为 0，说明所有边特征相同，这可能表示图结构单一（如只有顺序约束）
                if edge_numel > 1:
                    # 🔧 限制警告打印频率，避免大量重复警告
                    if self._edge_std_warning_count < self._edge_std_warning_limit:
                        print(f"⚠️  Warning: Input edge_attr has very small std ({edge_std:.2e}), which may cause issues!")
                        print(f"   Edge count: {edge_numel}, Mean: {edge_mean:.4f}")
                        print(f"   Note: This may occur when all edges have the same type (e.g., only sequential constraints)")
                        self._edge_std_warning_count += 1
                        if self._edge_std_warning_count == self._edge_std_warning_limit:
                            print(f"   (后续相同警告将被抑制)")
                
                # 即使标准差为 0，也添加少量噪声以确保数值稳定性
                noise = torch.randn_like(data.edge_attr) * 1e-6
                data.edge_attr = data.edge_attr + noise
                # 🔧 修复：重新计算std时也要检查元素数量
                if edge_numel <= 1:
                    edge_std = 0.0
                else:
                    edge_std = data.edge_attr.std(unbiased=False).item()
            
            # 🔧 修复：手动执行edge_encoder的每一步，以便定位NaN来源
            edge_linear = F.linear(data.edge_attr, self.edge_encoder[0].weight, self.edge_encoder[0].bias)
            if torch.isnan(edge_linear).any() or torch.isinf(edge_linear).any():
                nan_count = torch.isnan(edge_linear).sum().item()
                inf_count = torch.isinf(edge_linear).sum().item()
                print(f"⚠️  Warning: NaN/Inf detected after edge Linear layer! (NaN={nan_count}, Inf={inf_count})")
                print(f"   Edge Linear weight stats: mean={self.edge_encoder[0].weight.mean().item():.4f}, std={self.edge_encoder[0].weight.std().item():.4f}")
                print(f"   Edge Linear bias stats: mean={self.edge_encoder[0].bias.mean().item():.4f}, std={self.edge_encoder[0].bias.std().item():.4f}")
                edge_linear = torch.nan_to_num(edge_linear, nan=0.0, posinf=1.0, neginf=-1.0)
            
            edge_relu = F.relu(edge_linear)
            if torch.isnan(edge_relu).any() or torch.isinf(edge_relu).any():
                nan_count = torch.isnan(edge_relu).sum().item()
                inf_count = torch.isinf(edge_relu).sum().item()
                print(f"⚠️  Warning: NaN/Inf detected after edge ReLU! (NaN={nan_count}, Inf={inf_count})")
                edge_relu = torch.nan_to_num(edge_relu, nan=0.0, posinf=1.0, neginf=-1.0)
            
            edge_attr = F.dropout(edge_relu, p=self.config.GNN_DROPOUT, training=self.training)
            
            if torch.isnan(edge_attr).any() or torch.isinf(edge_attr).any():
                nan_count = torch.isnan(edge_attr).sum().item()
                inf_count = torch.isinf(edge_attr).sum().item()
                print(f"⚠️  Warning: NaN/Inf detected after edge Dropout! (NaN={nan_count}, Inf={inf_count})")
                print(f"   Input stats: mean={edge_mean:.4f}, std={edge_std:.4f}")
                valid_edge = edge_attr[~torch.isnan(edge_attr) & ~torch.isinf(edge_attr)]
                if len(valid_edge) > 0:
                    print(f"   Output stats: mean={valid_edge.mean().item():.4f}, std={valid_edge.std().item():.4f}")
                edge_attr = torch.nan_to_num(edge_attr, nan=0.0, posinf=1.0, neginf=-1.0)
        else:
            edge_attr = None
        
        # 3. GNN消息传递（🔧 方案1：Pre-activation残差连接，改善梯度流）
        edge_index = data.edge_index
        
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            # 保存输入（用于残差连接）
            residual = x
            
            # Pre-activation：先归一化和激活，再卷积（改善梯度流）
            x = bn(x)
            
            # 🔧 修复：检查BatchNorm输出
            if torch.isnan(x).any() or torch.isinf(x).any():
                print(f"⚠️  Warning: NaN/Inf detected after BatchNorm layer {i}!")
                x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
            
            x = F.relu(x)
            x = F.dropout(x, p=self.config.GNN_DROPOUT, training=self.training)
            
            # GNN层
            x = conv(x, edge_index, edge_attr=edge_attr)
            
            # 🔧 修复：检查GATv2Conv输出
            if torch.isnan(x).any() or torch.isinf(x).any():
                print(f"⚠️  Warning: NaN/Inf detected after GATv2Conv layer {i}!")
                x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # 残差连接
            # 🔧 修复：确保残差连接维度匹配
            if x.shape != residual.shape:
                print(f"⚠️  Warning: Shape mismatch in residual connection at layer {i}: x={x.shape}, residual={residual.shape}")
                # 如果维度不匹配，跳过残差连接
            else:
                x = x + residual
            
            # 🔧 修复：检查残差连接后
            if torch.isnan(x).any() or torch.isinf(x).any():
                print(f"⚠️  Warning: NaN/Inf detected after residual connection at layer {i}!")
                x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 🔧 移除跨层残差连接（4层网络不需要，避免初始特征权重过大）
        
        # 4. 最终投影
        node_embeddings = self.output_proj(x)
        
        # 🔧 修复：检查最终投影输出
        if torch.isnan(node_embeddings).any() or torch.isinf(node_embeddings).any():
            print("⚠️  Warning: NaN/Inf detected after output_proj!")
            node_embeddings = torch.nan_to_num(node_embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 🆕 方案三：在GNN输出时添加全局信息到每个节点embedding，稀释位置影响
        # 计算全局上下文（所有节点的平均值），然后添加到每个节点
        # 🔧 临时注释：用于排查全局上下文是否导致置换等变性失败
        # if hasattr(data, 'batch') and data.batch is not None:
        #     # 批处理模式：为每个图分别计算全局上下文
        #     batch = data.batch
        #     batch_size = batch.max().item() + 1
        #     enhanced_embeddings = node_embeddings.clone()
        #     
        #     for b in range(batch_size):
        #         batch_mask = (batch == b)
        #         batch_node_emb = node_embeddings[batch_mask]
        #         
        #         if batch_node_emb.shape[0] > 0:
        #             # 计算该批次的全局上下文
        #             global_context = batch_node_emb.mean(dim=0, keepdim=True)  # [1, hidden_dim]
        #             # 将全局上下文广播到该批次的所有节点
        #             enhanced_embeddings[batch_mask] = batch_node_emb + global_context.expand(batch_node_emb.shape[0], -1)
        #     
        #     node_embeddings = enhanced_embeddings
        # else:
        #     # 单图模式：计算全局上下文并添加到所有节点
        #     if node_embeddings.shape[0] > 0:
        #         global_context = node_embeddings.mean(dim=0, keepdim=True)  # [1, hidden_dim]
        #         # 将全局上下文广播到所有节点
        #         node_embeddings = node_embeddings + global_context.expand(node_embeddings.shape[0], -1)
        
        # GNN 输出节点顺序与 graph_builder 一致（按环境 test_items 顺序），不再按测试项 ID 重排 memory。
        
        # 5. 图级嵌入（使用增强后的node_embeddings计算）
        if hasattr(data, 'batch'):
            # 批处理模式
            batch = data.batch
            # 🔧 修复：检查节点数
            if node_embeddings.shape[0] == 0:
                print("⚠️  Warning: No nodes for graph embedding!")
                graph_embedding = torch.zeros(1, node_embeddings.shape[1], device=node_embeddings.device)
            else:
                graph_embedding = global_mean_pool(node_embeddings, batch)
        else:
            # 单图模式
            # 🔧 修复：检查节点数
            if node_embeddings.shape[0] == 0:
                print("⚠️  Warning: No nodes for graph embedding!")
                graph_embedding = torch.zeros(1, node_embeddings.shape[1], device=node_embeddings.device)
            else:
                graph_embedding = node_embeddings.mean(dim=0, keepdim=True)
        
        # 图级投影
        graph_embedding = self.graph_pool(graph_embedding)
        
        # 🔧 修复：检查图级投影输出
        if torch.isnan(graph_embedding).any() or torch.isinf(graph_embedding).any():
            print("⚠️  Warning: NaN/Inf detected after graph_pool!")
            graph_embedding = torch.nan_to_num(graph_embedding, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # 🆕 修复：最终检查（保留原有逻辑）
        if torch.isnan(node_embeddings).any() or torch.isinf(node_embeddings).any():
            print("⚠️  Warning: NaN/Inf detected in GNNEncoder node_embeddings!")
            node_embeddings = torch.nan_to_num(node_embeddings, nan=0.0, posinf=1.0, neginf=-1.0)
        
        if torch.isnan(graph_embedding).any() or torch.isinf(graph_embedding).any():
            print("⚠️  Warning: NaN/Inf detected in GNNEncoder graph_embedding!")
            graph_embedding = torch.nan_to_num(graph_embedding, nan=0.0, posinf=1.0, neginf=-1.0)
        
        return node_embeddings, graph_embedding
    
    def get_test_embeddings(self, data, node_embeddings):
        """提取测试项节点的嵌入"""
        if hasattr(data, 'node_type'):
            test_mask = data.node_type == 0  # 0表示测试项节点
            test_embeddings = node_embeddings[test_mask]
        else:
            # 如果没有节点类型信息，假设前N个节点是测试项
            num_tests = data.num_tests if hasattr(data, 'num_tests') else data.num_nodes
            test_embeddings = node_embeddings[:num_tests]
        
        return test_embeddings