"""Cora 数据与划分的完整性检查（需要 data/cora 下已有数据，或可联网下载）。"""
import pytest
import torch

from cora_planetoid_loader import add_self_loops, load_cora


@pytest.fixture(scope="module")
def cora():
    try:
        return load_cora()
    except Exception as error:  # 无网络且无本地数据时跳过
        pytest.skip(f"无法加载 Cora: {error}")


def test_published_statistics(cora):
    assert cora.num_nodes == 2708
    assert cora.features.shape == (2708, 1433)
    assert cora.num_classes == 7
    assert cora.edge_index.size(1) == 10556          # 5278 条无向边，双向存储


def test_standard_planetoid_split_sizes_and_no_overlap(cora):
    assert (int(cora.train_mask.sum()), int(cora.val_mask.sum()), int(cora.test_mask.sum())) == (140, 500, 1000)
    assert not (cora.train_mask & cora.val_mask).any()
    assert not (cora.train_mask & cora.test_mask).any()
    assert not (cora.val_mask & cora.test_mask).any()
    assert torch.bincount(cora.labels[cora.train_mask]).tolist() == [20] * 7   # 每类 20 个训练标签


def test_graph_is_symmetric_deduplicated_and_has_no_self_loops(cora):
    src, dst = cora.edge_index
    assert (src != dst).all()
    forward = set(zip(src.tolist(), dst.tolist()))
    assert len(forward) == cora.edge_index.size(1)
    assert forward == {(b, a) for a, b in forward}


def test_features_are_row_normalized(cora):
    row_sum = cora.features.sum(dim=1)
    assert ((row_sum - 1).abs() < 1e-4).all()
    assert (cora.features >= 0).all()


def test_add_self_loops_gives_every_node_itself_as_neighbor(cora):
    edge_index = add_self_loops(cora.edge_index, cora.num_nodes)
    assert edge_index.size(1) == 10556 + 2708
    in_degree = torch.zeros(cora.num_nodes).index_add_(0, edge_index[1], torch.ones(edge_index.size(1)))
    assert (in_degree >= 1).all()
