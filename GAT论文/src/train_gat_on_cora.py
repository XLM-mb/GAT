"""在 Cora 上训练并评估一个 GAT（单次运行）。基线复现与所有消融都调用这里的 train_single_run。

训练设置（与 GAT 论文 / 官方实现一致）:
    Adam, lr=0.005, L2=5e-4（不作用于 bias）, 全图 full-batch, 交叉熵只在 140 个训练节点上计算；
    早停: 验证集 loss 与 accuracy 都连续 patience=100 个 epoch 没有改善则停止；
    模型选择: 取 "验证 acc 不低于历史最高 且 验证 loss 不高于历史最低" 的最后一个 epoch 的参数；
    测试集只在训练结束后用选出的参数评估一次，不参与任何选择。
"""
from __future__ import annotations

import argparse
import copy
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from cora_planetoid_loader import CoraGraph, add_self_loops, load_cora
from gat_node_classifier import GATModelConfig, GATNodeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class TrainConfig:
    lr: float = 0.005
    weight_decay: float = 5e-4
    max_epochs: int = 1000
    patience: int = 100
    use_self_loops: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float((logits.argmax(dim=-1) == labels).float().mean())


def train_single_run(
    model_config: GATModelConfig,
    train_config: TrainConfig,
    graph: CoraGraph,
    seed: int,
    log: Optional[Callable[[str], None]] = None,
    log_every: int = 0,
) -> dict:
    set_seed(seed)
    edge_index = add_self_loops(graph.edge_index, graph.num_nodes) if train_config.use_self_loops else graph.edge_index
    model = GATNodeClassifier(model_config)
    decay = [p for n, p in model.named_parameters() if not n.endswith("bias")]
    no_decay = [p for n, p in model.named_parameters() if n.endswith("bias")]
    optimizer = torch.optim.Adam(
        [{"params": decay, "weight_decay": train_config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=train_config.lr,
    )

    best_val_acc, best_val_loss = 0.0, float("inf")
    best_state, best_epoch, selected_val_acc, selected_val_loss = None, -1, 0.0, float("inf")
    stale_epochs = 0
    start = time.perf_counter()
    epoch = 0
    for epoch in range(1, train_config.max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(graph.features, edge_index)
        train_loss = F.cross_entropy(logits[graph.train_mask], graph.labels[graph.train_mask])
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(graph.features, edge_index)
            val_loss = float(F.cross_entropy(logits[graph.val_mask], graph.labels[graph.val_mask]))
            val_acc = accuracy(logits[graph.val_mask], graph.labels[graph.val_mask])

        if log and log_every and (epoch == 1 or epoch % log_every == 0):
            log(f"  epoch {epoch:4d} | train_loss {float(train_loss):.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

        # 官方实现的早停/选模逻辑
        if val_acc >= best_val_acc or val_loss <= best_val_loss:
            if val_acc >= best_val_acc and val_loss <= best_val_loss:
                best_state = copy.deepcopy(model.state_dict())
                best_epoch, selected_val_acc, selected_val_loss = epoch, val_acc, val_loss
            best_val_acc = max(best_val_acc, val_acc)
            best_val_loss = min(best_val_loss, val_loss)
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= train_config.patience:
                break
    seconds = time.perf_counter() - start

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(graph.features, edge_index)
        test_acc = accuracy(logits[graph.test_mask], graph.labels[graph.test_mask])
        train_acc = accuracy(logits[graph.train_mask], graph.labels[graph.train_mask])

    return {
        "seed": seed,
        "test_acc": test_acc,
        "val_acc": selected_val_acc,
        "val_loss": selected_val_loss,
        "train_acc": train_acc,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "seconds": round(seconds, 2),
        "num_parameters": model.num_parameters(),
        "state_dict": best_state,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="在 Cora 上训练 GAT（单次运行）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=8, help="每个头的隐藏维度")
    parser.add_argument("--output-heads", type=int, default=1)
    parser.add_argument("--attention", choices=["gat", "uniform", "gatv2"], default="gat")
    parser.add_argument("--hidden-aggregation", choices=["concat", "mean"], default="concat")
    parser.add_argument("--feat-dropout", type=float, default=0.6)
    parser.add_argument("--attn-dropout", type=float, default=0.6)
    parser.add_argument("--no-self-loops", action="store_true")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--log-file", type=str, default=None)
    args = parser.parse_args()

    graph = load_cora()
    model_config = GATModelConfig(
        in_features=graph.features.size(1), num_classes=graph.num_classes,
        hidden_per_head=args.hidden, num_heads=args.heads, num_output_heads=args.output_heads,
        concat_hidden_heads=args.hidden_aggregation == "concat",
        feat_dropout=args.feat_dropout, attn_dropout=args.attn_dropout, attention_mode=args.attention,
    )
    train_config = TrainConfig(lr=args.lr, weight_decay=args.weight_decay, max_epochs=args.max_epochs,
                               patience=args.patience, use_self_loops=not args.no_self_loops)

    log_path = Path(args.log_file) if args.log_file else PROJECT_ROOT / "logs" / f"single_run_seed{args.seed}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        def log(message: str) -> None:
            print(message)
            f.write(message + "\n")

        log(f"model_config = {model_config.to_dict()}")
        log(f"train_config = {asdict(train_config)}")
        result = train_single_run(model_config, train_config, graph, args.seed, log=log, log_every=10)
        result.pop("state_dict")
        log(f"result = {result}")


if __name__ == "__main__":
    main()
