"""GAT 层的正确性与边界测试。运行: python -m pytest tests -v

分三类:
  A. 与公式/参考实现逐数值对比（朴素循环实现、PyG 的 GATConv）
  B. 数学性质（归一化、置换等变、邻域掩码、去注意力=均值聚合、静态注意力）
  C. 边界情况（孤立节点、单邻居、空边集、重复边、极端分数、单头、train/eval）
"""
import math

import pytest
import torch
import torch.nn.functional as F

from gat_attention_layer import GATAttentionLayer, neighborhood_softmax
from gat_node_classifier import GATModelConfig, GATNodeClassifier


def random_graph(num_nodes=12, num_edges=40, seed=0, self_loops=True):
    g = torch.Generator().manual_seed(seed)
    pairs = {(int(a), int(b)) for a, b in torch.randint(0, num_nodes, (num_edges, 2), generator=g).tolist() if a != b}
    if self_loops:
        pairs |= {(i, i) for i in range(num_nodes)}
    return torch.tensor(sorted(pairs), dtype=torch.long).t().contiguous()


def make_layer(in_f=5, out_f=3, heads=4, concat=True, mode="gat", seed=0):
    torch.manual_seed(seed)
    layer = GATAttentionLayer(in_f, out_f, num_heads=heads, concat_heads=concat,
                              feat_dropout=0.0, attn_dropout=0.0, attention_mode=mode)
    with torch.no_grad():
        layer.bias.normal_()   # 让 bias 非零，避免测试对 bias 不敏感
    return layer


def naive_reference_forward(layer: GATAttentionLayer, x, edge_index):
    """完全照论文式(1)-(5)逐节点、逐头用 Python 循环写的参考实现（不做任何向量化）。"""
    N, H, Fo = x.size(0), layer.num_heads, layer.out_features
    W = layer.linear.weight.view(H, Fo, -1)                       # W^k: [F', F]
    neighbors = {i: [] for i in range(N)}
    for j, i in edge_index.t().tolist():
        neighbors[i].append(j)
    out = torch.zeros(N, H, Fo)
    for i in range(N):
        for k in range(H):
            if not neighbors[i]:
                continue
            a = torch.cat([layer.attn_target[k], layer.attn_neighbor[k]])            # a^k ∈ R^{2F'}
            e = torch.stack([F.leaky_relu(a @ torch.cat([W[k] @ x[i], W[k] @ x[j]]), 0.2)
                             for j in neighbors[i]])                                  # 式1
            alpha = torch.softmax(e, dim=0)                                           # 式2
            out[i, k] = sum(alpha[n] * (W[k] @ x[j]) for n, j in enumerate(neighbors[i]))  # 式3
    out = out.reshape(N, H * Fo) if layer.concat_heads else out.mean(dim=1)           # 式4 / 式5
    return out + layer.bias


# ---------------------------------------------------------------- A. 与参考实现对比

@pytest.mark.parametrize("concat", [True, False])
@pytest.mark.parametrize("heads", [1, 3])
def test_matches_naive_loop_implementation_of_paper_equations(concat, heads):
    layer = make_layer(heads=heads, concat=concat)
    x, edge_index = torch.randn(12, 5), random_graph()
    torch.testing.assert_close(layer(x, edge_index), naive_reference_forward(layer, x, edge_index),
                               atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("concat", [True, False])
def test_matches_pyg_gatconv_with_same_weights(concat):
    gatconv = pytest.importorskip("torch_geometric.nn").GATConv
    layer = make_layer(heads=4, concat=concat)
    ref = gatconv(5, 3, heads=4, concat=concat, add_self_loops=False, negative_slope=0.2, dropout=0.0)
    with torch.no_grad():
        lin = ref.lin if getattr(ref, "lin", None) is not None else ref.lin_src
        lin.weight.copy_(layer.linear.weight)
        if getattr(ref, "lin", None) is None and ref.lin_dst is not ref.lin_src:
            ref.lin_dst.weight.copy_(layer.linear.weight)
        ref.att_dst.copy_(layer.attn_target.unsqueeze(0))     # PyG 的 dst = 本实现的目标节点 i
        ref.att_src.copy_(layer.attn_neighbor.unsqueeze(0))   # PyG 的 src = 本实现的邻居 j
        ref.bias.copy_(layer.bias)
    x, edge_index = torch.randn(12, 5), random_graph()
    torch.testing.assert_close(layer(x, edge_index), ref(x, edge_index), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------- B. 数学性质

@pytest.mark.parametrize("mode", ["gat", "uniform", "gatv2"])
def test_attention_sums_to_one_over_each_neighborhood(mode):
    layer = make_layer(mode=mode)
    x, edge_index = torch.randn(12, 5), random_graph()
    _, alpha = layer(x, edge_index, return_attention=True)
    assert alpha.shape == (edge_index.size(1), 4)
    assert (alpha >= 0).all()
    sums = torch.zeros(12, 4).index_add_(0, edge_index[1], alpha)
    torch.testing.assert_close(sums, torch.ones(12, 4), atol=1e-6, rtol=0)


def test_permutation_equivariance():
    layer = make_layer()
    x, edge_index = torch.randn(12, 5), random_graph()
    perm = torch.randperm(12, generator=torch.Generator().manual_seed(1))
    inverse = torch.empty_like(perm)
    inverse[perm] = torch.arange(12)
    # 新图的节点 p 对应旧图的节点 perm[p]
    out_permuted = layer(x[perm], inverse[edge_index])
    torch.testing.assert_close(out_permuted, layer(x, edge_index)[perm], atol=1e-5, rtol=1e-5)


def test_edge_order_does_not_matter():
    layer = make_layer()
    x, edge_index = torch.randn(12, 5), random_graph()
    shuffle = torch.randperm(edge_index.size(1), generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(layer(x, edge_index[:, shuffle]), layer(x, edge_index), atol=1e-5, rtol=1e-5)


def test_masked_attention_only_neighbors_influence_output():
    """修改非邻居节点的特征，不应改变目标节点的输出（注意力被图结构掩码）。"""
    layer = make_layer()
    # 链 0-1-2-3 加自环：节点 0 的邻域是 {0, 1}
    edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 0, 1, 2, 3], [1, 0, 2, 1, 3, 2, 0, 1, 2, 3]])
    x = torch.randn(4, 5)
    x_changed = x.clone()
    x_changed[3] += 10.0
    out, out_changed = layer(x, edge_index), layer(x_changed, edge_index)
    torch.testing.assert_close(out[0], out_changed[0])          # 3 不是 0 的邻居
    torch.testing.assert_close(out[1], out_changed[1])          # 3 也不是 1 的邻居
    assert not torch.allclose(out[2], out_changed[2])           # 3 是 2 的邻居


def test_uniform_attention_equals_mean_aggregation():
    layer = make_layer(mode="uniform", heads=2)
    x, edge_index = torch.randn(12, 5), random_graph()
    z = layer.linear(x)
    degree = torch.zeros(12).index_add_(0, edge_index[1], torch.ones(edge_index.size(1)))
    expected = torch.zeros(12, z.size(1)).index_add_(0, edge_index[1], z[edge_index[0]]) / degree.unsqueeze(-1)
    torch.testing.assert_close(layer(x, edge_index), expected + layer.bias, atol=1e-5, rtol=1e-5)


def test_single_head_concat_equals_mean():
    concat_layer, mean_layer = make_layer(heads=1, concat=True, seed=3), make_layer(heads=1, concat=False, seed=3)
    x, edge_index = torch.randn(12, 5), random_graph()
    torch.testing.assert_close(concat_layer(x, edge_index), mean_layer(x, edge_index))


def test_multi_head_concat_equals_concatenation_of_single_heads():
    """K 头拼接 == 把每个头单独拿出来算再拼接（各头参数互相独立）。"""
    layer = make_layer(heads=3, concat=True)
    x, edge_index = torch.randn(12, 5), random_graph()
    pieces = []
    for k in range(3):
        single = make_layer(heads=1, concat=True)
        with torch.no_grad():
            single.linear.weight.copy_(layer.linear.weight.view(3, 3, 5)[k])
            single.attn_target.copy_(layer.attn_target[k:k + 1])
            single.attn_neighbor.copy_(layer.attn_neighbor[k:k + 1])
            single.bias.copy_(layer.bias.view(3, 3)[k])
        pieces.append(single(x, edge_index))
    torch.testing.assert_close(layer(x, edge_index), torch.cat(pieces, dim=1), atol=1e-6, rtol=1e-5)


def test_original_gat_attention_is_static_but_gatv2_is_not_forced_to_be():
    """原始 GAT 的局限（Brody et al. 2022）: e_ij = LeakyReLU(s_i + t_j) 对 j 单调，
    所以在同一个头里，所有目标节点对同一组邻居的注意力排序完全相同。"""
    num_nodes = 8
    full = torch.tensor([(j, i) for i in range(num_nodes) for j in range(num_nodes)]).t()  # 完全图含自环
    x = torch.randn(num_nodes, 5)

    _, alpha = make_layer(heads=4, mode="gat")(x, full, return_attention=True)
    top_neighbor = alpha.view(num_nodes, num_nodes, 4).argmax(dim=1)     # [目标 i, 头]
    assert (top_neighbor == top_neighbor[0]).all()

    found_dynamic = False
    for seed in range(20):   # GATv2 允许不同目标节点偏好不同邻居
        _, alpha = make_layer(heads=4, mode="gatv2", seed=seed)(x, full, return_attention=True)
        top_neighbor = alpha.view(num_nodes, num_nodes, 4).argmax(dim=1)
        found_dynamic |= bool((top_neighbor != top_neighbor[0]).any())
    assert found_dynamic


# ---------------------------------------------------------------- C. 边界情况

def test_isolated_node_without_self_loop_outputs_bias_and_no_nan():
    layer = make_layer(heads=2, concat=True)
    edge_index = torch.tensor([[0, 1], [1, 0]])       # 节点 2 没有任何入边
    out = layer(torch.randn(3, 5), edge_index)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[2], layer.bias)


def test_node_with_only_self_loop_attends_to_itself_with_weight_one():
    layer = make_layer(heads=2)
    x = torch.randn(3, 5)
    edge_index = torch.tensor([[0, 1, 2], [0, 1, 2]])
    out, alpha = layer(x, edge_index, return_attention=True)
    torch.testing.assert_close(alpha, torch.ones(3, 2))
    torch.testing.assert_close(out, layer.linear(x) + layer.bias)   # h_i' = W h_i


def test_empty_edge_set():
    layer = make_layer(heads=2)
    out, alpha = layer(torch.randn(3, 5), torch.empty(2, 0, dtype=torch.long), return_attention=True)
    assert alpha.shape == (0, 2)
    torch.testing.assert_close(out, layer.bias.expand(3, -1))


def test_duplicate_edges_act_as_a_multigraph():
    """重复边不会报错；按多重图语义，该邻居在 softmax 中被计两次。数据加载时已去重以避免此情况。"""
    layer = make_layer(heads=1)
    x = torch.randn(3, 5)
    _, alpha = layer(x, torch.tensor([[1, 1, 2], [0, 0, 0]]), return_attention=True)
    torch.testing.assert_close(alpha.sum(), torch.tensor(1.0))
    torch.testing.assert_close(alpha[0], alpha[1])


def test_neighborhood_softmax_is_stable_for_extreme_scores():
    scores = torch.tensor([[1e4], [1e4 - 1.0], [-1e4], [0.0]])
    target = torch.tensor([0, 0, 0, 1])
    alpha = neighborhood_softmax(scores, target, num_nodes=3)
    assert torch.isfinite(alpha).all()
    expected = 1.0 / (1.0 + math.exp(-1.0))
    torch.testing.assert_close(alpha[:, 0], torch.tensor([expected, 1 - expected, 0.0, 1.0]), atol=1e-6, rtol=0)


def test_neighborhood_softmax_matches_dense_softmax():
    scores, target = torch.randn(7, 2), torch.tensor([0, 0, 0, 1, 1, 2, 2])
    alpha = neighborhood_softmax(scores, target, num_nodes=4)
    for node in range(3):
        torch.testing.assert_close(alpha[target == node], torch.softmax(scores[target == node], dim=0))


def test_output_shapes():
    x, edge_index = torch.randn(12, 5), random_graph()
    assert make_layer(heads=4, concat=True)(x, edge_index).shape == (12, 12)
    assert make_layer(heads=4, concat=False)(x, edge_index).shape == (12, 3)


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        GATAttentionLayer(5, 3, attention_mode="unknown")
    with pytest.raises(ValueError):
        GATAttentionLayer(5, 3, num_heads=0)


def test_dropout_only_active_in_training_mode():
    torch.manual_seed(0)
    layer = GATAttentionLayer(5, 3, num_heads=2, feat_dropout=0.6, attn_dropout=0.6)
    x, edge_index = torch.randn(12, 5), random_graph()
    layer.eval()
    torch.testing.assert_close(layer(x, edge_index), layer(x, edge_index))
    layer.train()
    assert not torch.allclose(layer(x, edge_index), layer(x, edge_index))


def test_gradients_reach_all_parameters_and_are_finite():
    layer = make_layer()
    x, edge_index = torch.randn(12, 5), random_graph()
    layer(x, edge_index).pow(2).sum().backward()
    for name, parameter in layer.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_gradient_of_attention_matches_finite_differences():
    torch.manual_seed(0)
    layer = GATAttentionLayer(4, 2, num_heads=2, feat_dropout=0.0, attn_dropout=0.0).double()
    x = torch.randn(6, 4, dtype=torch.double, requires_grad=True)
    edge_index = random_graph(num_nodes=6, num_edges=14)
    assert torch.autograd.gradcheck(lambda inp: layer(inp, edge_index), (x,), eps=1e-6, atol=1e-4)


def test_two_layer_classifier_shapes_and_parameter_count():
    config = GATModelConfig(in_features=1433, num_classes=7)
    model = GATNodeClassifier(config).eval()
    x, edge_index = torch.rand(12, 1433), random_graph()
    logits, (alpha_hidden, alpha_output) = model(x, edge_index, return_attention=True)
    assert logits.shape == (12, 7)
    assert alpha_hidden.shape == (edge_index.size(1), 8) and alpha_output.shape == (edge_index.size(1), 1)
    # 第一层: W 1433*64 + a 2*64 + bias 64；第二层: W 64*7 + a 2*7 + bias 7
    assert model.num_parameters() == 1433 * 64 + 2 * 64 + 64 + 64 * 7 + 2 * 7 + 7 == 92373
