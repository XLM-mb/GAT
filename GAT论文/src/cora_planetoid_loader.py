"""Cora 数据集（Planetoid 标准划分）的下载与解析，仅依赖 numpy / scipy / torch。

数据来源: https://github.com/kimiyoung/planetoid （Yang et al., ICML 2016 公开发布，MIT License）
          原始 Cora 引文数据来自 McCallum et al. 2000 / Sen et al. 2008。
划分:     与 GCN、GAT 论文一致的固定划分
          训练 140（每类 20 个，索引 0..139）/ 验证 500（索引 140..639）/ 测试 1000（ind.cora.test.index）。
          其余 1068 个节点的标签在训练中不使用。

预处理:   1) 引文边视为无向边并去重、去掉原始自环；2) 特征按行归一化（每行和为 1），与 GAT 官方实现一致。
"""
from __future__ import annotations

import pickle
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

PLANETOID_URL = "https://github.com/kimiyoung/planetoid/raw/master/data"
PLANETOID_SUFFIXES = ("x", "tx", "allx", "y", "ty", "ally", "graph", "test.index")
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cora"


@dataclass
class CoraGraph:
    features: torch.Tensor      # [N, 1433] float32，行归一化
    labels: torch.Tensor        # [N] int64，7 类
    edge_index: torch.Tensor    # [2, E] int64，行0=邻居 j，行1=目标 i；对称、去重、不含自环
    train_mask: torch.Tensor    # [N] bool
    val_mask: torch.Tensor
    test_mask: torch.Tensor

    @property
    def num_nodes(self) -> int:
        return self.features.size(0)

    @property
    def num_classes(self) -> int:
        return int(self.labels.max()) + 1


def download_cora(data_dir: Path = DEFAULT_DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for suffix in PLANETOID_SUFFIXES:
        target = data_dir / f"ind.cora.{suffix}"
        if not target.exists():
            print(f"下载 {target.name} ...", file=sys.stderr)
            urllib.request.urlretrieve(f"{PLANETOID_URL}/ind.cora.{suffix}", target)


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def add_self_loops(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """给每个节点加一条自环 (i, i)，使 i ∈ N(i)，与论文 "first-order neighbors including i" 一致。"""
    loops = torch.arange(num_nodes, dtype=edge_index.dtype)
    return torch.cat([edge_index, torch.stack([loops, loops])], dim=1)


def load_cora(data_dir: Path = DEFAULT_DATA_DIR, download: bool = True) -> CoraGraph:
    data_dir = Path(data_dir)
    if download:
        download_cora(data_dir)
    x, tx, allx, y, ty, ally, graph = (_load_pickle(data_dir / f"ind.cora.{s}") for s in PLANETOID_SUFFIXES[:-1])
    test_index = np.loadtxt(data_dir / "ind.cora.test.index", dtype=np.int64)
    test_index_sorted = np.sort(test_index)

    # allx/ally 是除测试节点外的全部节点；tx/ty 是测试节点，但顺序被打乱，需要按 test.index 放回原位
    features = sp.vstack([allx, tx]).tolil()
    features[test_index, :] = features[test_index_sorted, :]
    labels_onehot = np.vstack([ally, ty])
    labels_onehot[test_index, :] = labels_onehot[test_index_sorted, :]

    features = np.asarray(features.todense(), dtype=np.float32)
    row_sum = features.sum(axis=1, keepdims=True)
    features = features / np.where(row_sum == 0, 1.0, row_sum)   # 行归一化；全零行保持为零
    labels = labels_onehot.argmax(axis=1)
    num_nodes = features.shape[0]

    # 邻接表 -> 对称、去重、无自环的边列表
    pairs = {(int(u), int(v)) for u, neighbors in graph.items() for v in neighbors if u != v}
    pairs |= {(v, u) for u, v in pairs}
    edge_index = torch.tensor(sorted(pairs), dtype=torch.long).t().contiguous()

    def mask(indices) -> torch.Tensor:
        m = torch.zeros(num_nodes, dtype=torch.bool)
        m[torch.as_tensor(np.asarray(indices), dtype=torch.long)] = True
        return m

    return CoraGraph(
        features=torch.from_numpy(features),
        labels=torch.from_numpy(labels).long(),
        edge_index=edge_index,
        train_mask=mask(range(y.shape[0])),                     # 0..139
        val_mask=mask(range(y.shape[0], y.shape[0] + 500)),     # 140..639
        test_mask=mask(test_index),                             # 1708..2707
    )


if __name__ == "__main__":
    g = load_cora()
    print(f"节点 {g.num_nodes}，有向边 {g.edge_index.size(1)}（无向 {g.edge_index.size(1) // 2}），"
          f"特征维度 {g.features.size(1)}，类别 {g.num_classes}")
    print(f"训练/验证/测试 = {int(g.train_mask.sum())}/{int(g.val_mask.sum())}/{int(g.test_mask.sum())}")
