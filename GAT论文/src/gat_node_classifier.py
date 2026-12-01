"""两层 GAT 节点分类模型（论文 3.3 节 transductive 设置的结构）。

    输入 --dropout--> GAT层1 (K 个头, 拼接) --ELU--> --dropout--> GAT层2 (K_out 个头, 平均) --> logits

论文 Cora 配置: 第一层 K=8、每头 F'=8（拼接后 64 维）、ELU；第二层 1 个头、输出 C=7 维；
两层输入与注意力系数都用 p=0.6 的 dropout。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from gat_attention_layer import GATAttentionLayer


@dataclass
class GATModelConfig:
    in_features: int
    num_classes: int
    hidden_per_head: int = 8        # 每个头的隐藏维度 F'
    num_heads: int = 8              # 第一层头数 K
    num_output_heads: int = 1       # 输出层头数（>1 时取平均）
    concat_hidden_heads: bool = True  # 第一层多头: True=拼接(式4), False=平均(式5)
    feat_dropout: float = 0.6
    attn_dropout: float = 0.6
    negative_slope: float = 0.2
    attention_mode: str = "gat"     # "gat" | "uniform"(去注意力) | "gatv2"

    def to_dict(self) -> dict:
        return asdict(self)


class GATNodeClassifier(nn.Module):
    def __init__(self, config: GATModelConfig) -> None:
        super().__init__()
        self.config = config
        common = dict(
            feat_dropout=config.feat_dropout,
            attn_dropout=config.attn_dropout,
            negative_slope=config.negative_slope,
            attention_mode=config.attention_mode,
        )
        self.hidden_layer = GATAttentionLayer(
            config.in_features, config.hidden_per_head,
            num_heads=config.num_heads, concat_heads=config.concat_hidden_heads, **common,
        )
        self.output_layer = GATAttentionLayer(
            self.hidden_layer.output_dim, config.num_classes,
            num_heads=config.num_output_heads, concat_heads=False, **common,
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False):
        if return_attention:
            h, alpha_hidden = self.hidden_layer(x, edge_index, return_attention=True)
            logits, alpha_output = self.output_layer(F.elu(h), edge_index, return_attention=True)
            return logits, (alpha_hidden, alpha_output)
        h = F.elu(self.hidden_layer(x, edge_index))
        return self.output_layer(h, edge_index)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
