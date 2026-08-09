"""策略网络图编码器工厂（方法开源版：仅 GNN）。"""
from typing import Any

import torch.nn as nn


def build_policy_graph_encoder(config: Any) -> nn.Module:
    enc = str(getattr(config, "POLICY_ENCODER_TYPE", "gnn")).lower().strip()
    if enc in ("mlp", "mlp_node", "node_mlp"):
        raise ValueError(
            "本开源包未包含 MLP 编码器消融实现；请使用 POLICY_ENCODER_TYPE='gnn'"
        )
    if enc not in ("gnn", "gat", "graph"):
        print(f"⚠️ 未知 POLICY_ENCODER_TYPE={enc!r}，回退为 gnn")
    from models.gnn_encoder import GNNEncoder

    return GNNEncoder(config)
