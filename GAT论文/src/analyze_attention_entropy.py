"""分析训练后 GAT 学到的注意力分布离 "均匀分布" 有多远，用来解释去注意力消融的结果。

对每个节点 i（含自环的度为 d_i），计算注意力熵 H_i = -Σ_j α_ij ln α_ij。
均匀注意力的熵是 ln d_i（熵的上界）；H_i / ln d_i 越接近 1，说明学到的注意力越接近均值聚合。
同时给出随机初始化（未训练）模型的数值作为对照。
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch

from cora_planetoid_loader import add_self_loops, load_cora
from gat_node_classifier import GATModelConfig, GATNodeClassifier
from train_gat_on_cora import PROJECT_ROOT, TrainConfig, set_seed, train_single_run


def attention_statistics(alpha: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> dict:
    """alpha: [E, H]。只统计度 >= 2 的节点（度为 1 时熵恒为 0）。"""
    src, dst = edge_index
    heads = alpha.size(1)
    degree = torch.zeros(num_nodes).index_add_(0, dst, torch.ones(dst.numel()))
    entropy = torch.zeros(num_nodes, heads).index_add_(0, dst, -alpha * alpha.clamp_min(1e-12).log())
    max_alpha = torch.zeros(num_nodes, heads).scatter_reduce(
        0, dst.unsqueeze(-1).expand(-1, heads), alpha, reduce="amax", include_self=True)
    self_alpha = alpha[src == dst]                          # 自环上的注意力，[N, H]（按节点顺序追加）
    keep = degree >= 2
    uniform_entropy = degree[keep].log().unsqueeze(-1)
    return {
        "nodes_with_degree_ge_2": int(keep.sum()),
        "mean_entropy": float(entropy[keep].mean()),
        "mean_uniform_entropy": float(uniform_entropy.mean()),
        "mean_entropy_ratio": float((entropy[keep] / uniform_entropy).mean()),
        "min_entropy_ratio_over_nodes": float((entropy[keep] / uniform_entropy).mean(dim=1).min()),
        "mean_max_alpha": float(max_alpha[keep].mean()),
        "mean_uniform_alpha": float((1.0 / degree[keep]).mean()),
        "mean_self_loop_alpha": float(self_alpha[keep].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    graph = load_cora()
    edge_index = add_self_loops(graph.edge_index, graph.num_nodes)
    config = GATModelConfig(in_features=graph.features.size(1), num_classes=graph.num_classes)
    records = []
    log_path = PROJECT_ROOT / "logs" / "attention_entropy.log"
    log_path.parent.mkdir(exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log_file:
        def log(message: str) -> None:
            print(message, flush=True)
            log_file.write(message + "\n")

        for seed in range(args.seeds):
            set_seed(seed)
            model = GATNodeClassifier(config).eval()
            with torch.no_grad():
                _, (hidden_untrained, output_untrained) = model(graph.features, edge_index, return_attention=True)
            result = train_single_run(config, TrainConfig(), graph, seed)
            model.load_state_dict(result["state_dict"])
            with torch.no_grad():
                _, (hidden_trained, output_trained) = model(graph.features, edge_index, return_attention=True)
            record = {
                "seed": seed, "test_acc": result["test_acc"],
                "untrained_hidden_layer": attention_statistics(hidden_untrained, edge_index, graph.num_nodes),
                "untrained_output_layer": attention_statistics(output_untrained, edge_index, graph.num_nodes),
                "trained_hidden_layer": attention_statistics(hidden_trained, edge_index, graph.num_nodes),
                "trained_output_layer": attention_statistics(output_trained, edge_index, graph.num_nodes),
            }
            records.append(record)
            for key in ("untrained_hidden_layer", "trained_hidden_layer", "trained_output_layer"):
                s = record[key]
                log(f"seed={seed} test_acc={result['test_acc']:.4f} {key:24s} "
                    f"H/ln(d)={s['mean_entropy_ratio']:.4f} max_alpha={s['mean_max_alpha']:.4f} "
                    f"(uniform {s['mean_uniform_alpha']:.4f}) self_alpha={s['mean_self_loop_alpha']:.4f}")

        for key in ("untrained_hidden_layer", "trained_hidden_layer", "trained_output_layer"):
            ratios = [r[key]["mean_entropy_ratio"] for r in records]
            log(f"# {key}: 平均 H/ln(d) = {statistics.mean(ratios):.4f} （{len(ratios)} 个种子）")

    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    with open(PROJECT_ROOT / "results" / "attention_entropy.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
