"""GAT 图注意力层的从零实现（仅依赖 PyTorch，不依赖 DGL / PyG）。

对应论文: Veličković et al., "Graph Attention Networks", ICLR 2018。

公式 -> 代码 对应关系（i 为目标节点，j ∈ N(i) 为其邻居）：

    (式1)  e_ij = LeakyReLU( a^T [ W h_i || W h_j ] )
           把 a 拆成前后两半 a = [a_target || a_neighbor]，则
           e_ij = LeakyReLU( a_target^T W h_i + a_neighbor^T W h_j )
           -> forward() 中的 `score_target[dst] + score_neighbor[src]`

    (式2)  α_ij = softmax_j(e_ij) = exp(e_ij) / Σ_{k∈N(i)} exp(e_ik)
           -> neighborhood_softmax()：只在同一个目标节点 i 的入边集合内归一化

    (式3)  h_i' = σ( Σ_{j∈N(i)} α_ij W h_j )
           -> `index_add_(0, dst, alpha * z[src])`

    (式4)  多头拼接（隐藏层）: h_i' = ||_{k=1..K} σ( Σ_j α_ij^k W^k h_j )
    (式5)  多头平均（输出层）: h_i' = σ( 1/K Σ_k Σ_j α_ij^k W^k h_j )
           -> `concat_heads=True/False`

边的约定: edge_index 形状 [2, E]，edge_index[0] 是邻居(源) j，edge_index[1] 是目标 i，
即消息沿 j -> i 流动。自环 (i, i) 需由调用方显式加入（见 cora_planetoid_loader.add_self_loops）。
非线性 σ 不在本层内，由模型在层外施加（隐藏层 ELU，输出层 softmax 并入交叉熵）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTENTION_MODES = ("gat", "uniform", "gatv2")


def neighborhood_softmax(scores: torch.Tensor, target_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """邻域 softmax（式2）：对每个目标节点 i 的所有入边分数做 softmax。

    scores:        [E, H]  每条边、每个头的未归一化注意力分数 e_ij
    target_index:  [E]     每条边的目标节点 i
    返回:           [E, H]  α_ij，对同一个 i 的所有边求和为 1

    数值稳定性: 先减去各邻域内的最大值再取 exp（log-sum-exp 技巧），
    因此即使 e_ij 达到 1e4 量级也不会溢出为 inf/NaN。
    没有任何入边的孤立节点不出现在 target_index 中，自然不会产生 0/0。
    """
    num_heads = scores.size(1)
    index = target_index.unsqueeze(-1).expand(-1, num_heads)
    neighborhood_max = scores.new_full((num_nodes, num_heads), float("-inf"))
    neighborhood_max = neighborhood_max.scatter_reduce(0, index, scores.detach(), reduce="amax", include_self=True)
    exp_scores = (scores - neighborhood_max[target_index]).exp()
    denominator = scores.new_zeros((num_nodes, num_heads)).index_add_(0, target_index, exp_scores)
    return exp_scores / denominator[target_index]


class GATAttentionLayer(nn.Module):
    """单个多头图注意力层。

    attention_mode:
        "gat"     论文原始注意力（式1），一层线性打分后接 LeakyReLU。
        "uniform" 去注意力消融：e_ij ≡ 0，于是 α_ij = 1/|N(i)|，退化为邻域均值聚合。
        "gatv2"   Brody et al. 2022 的动态注意力 e_ij = a^T LeakyReLU(W h_i + W h_j)（共享 W），
                  仅用于讨论原始 GAT "静态注意力" 的局限。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 1,
        concat_heads: bool = True,
        feat_dropout: float = 0.6,
        attn_dropout: float = 0.6,
        negative_slope: float = 0.2,
        attention_mode: str = "gat",
    ) -> None:
        super().__init__()
        if attention_mode not in ATTENTION_MODES:
            raise ValueError(f"attention_mode 必须是 {ATTENTION_MODES} 之一，收到 {attention_mode!r}")
        if num_heads < 1:
            raise ValueError("num_heads 必须 >= 1")
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat_heads = concat_heads
        self.negative_slope = negative_slope
        self.attention_mode = attention_mode

        # W: 所有头的线性变换合并在一个矩阵里，形状 [H*F', F]，前向时再拆成 [N, H, F']
        self.linear = nn.Linear(in_features, num_heads * out_features, bias=False)
        if attention_mode == "gat":
            # a = [a_target || a_neighbor]，每个头各一份，形状 [H, F']
            self.attn_target = nn.Parameter(torch.empty(num_heads, out_features))
            self.attn_neighbor = nn.Parameter(torch.empty(num_heads, out_features))
        elif attention_mode == "gatv2":
            self.attn_vector = nn.Parameter(torch.empty(num_heads, out_features))
        self.bias = nn.Parameter(torch.zeros(num_heads * out_features if concat_heads else out_features))
        self.feat_drop = nn.Dropout(feat_dropout)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Glorot(Xavier) 均匀初始化，与论文一致。"""
        nn.init.xavier_uniform_(self.linear.weight)
        for name in ("attn_target", "attn_neighbor", "attn_vector"):
            if hasattr(self, name):
                nn.init.xavier_uniform_(getattr(self, name))
        nn.init.zeros_(self.bias)

    @property
    def output_dim(self) -> int:
        return self.num_heads * self.out_features if self.concat_heads else self.out_features

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False):
        """x: [N, F]；edge_index: [2, E]（行0=邻居 j，行1=目标 i）。

        返回 [N, H*F']（拼接）或 [N, F']（平均）；return_attention=True 时额外返回
        未经 dropout 的 α，形状 [E, H]。
        """
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]
        heads, out_dim = self.num_heads, self.out_features

        x = self.feat_drop(x)                                   # 输入特征 dropout
        z = self.linear(x).view(num_nodes, heads, out_dim)      # z_i = W h_i, [N, H, F']

        # ---- 式1：未归一化注意力分数 e_ij，[E, H] ----
        if self.attention_mode == "gat":
            score_target = (z * self.attn_target).sum(dim=-1)       # a_target^T W h_i,   [N, H]
            score_neighbor = (z * self.attn_neighbor).sum(dim=-1)   # a_neighbor^T W h_j, [N, H]
            scores = F.leaky_relu(score_target[dst] + score_neighbor[src], self.negative_slope)
        elif self.attention_mode == "gatv2":
            scores = (F.leaky_relu(z[dst] + z[src], self.negative_slope) * self.attn_vector).sum(dim=-1)
        else:  # "uniform"
            scores = z.new_zeros((src.numel(), heads))

        # ---- 式2：邻域 softmax ----
        alpha = neighborhood_softmax(scores, dst, num_nodes)        # [E, H]

        # ---- 式3：加权求和聚合（先对 α 做 dropout = 随机采样邻居） ----
        messages = self.attn_drop(alpha).unsqueeze(-1) * z[src]     # [E, H, F']
        out = z.new_zeros((num_nodes, heads, out_dim)).index_add_(0, dst, messages)

        # ---- 式4 / 式5：多头拼接或平均 ----
        out = out.reshape(num_nodes, heads * out_dim) if self.concat_heads else out.mean(dim=1)
        out = out + self.bias
        return (out, alpha) if return_attention else out

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, heads={self.num_heads}, "
                f"concat={self.concat_heads}, attention={self.attention_mode}")
