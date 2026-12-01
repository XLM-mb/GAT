"""基线复现 + 消融实验的批量运行脚本（每个配置多个随机种子，多进程并行）。

"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import torch

from cora_planetoid_loader import load_cora
from gat_node_classifier import GATModelConfig
from train_gat_on_cora import PROJECT_ROOT, TrainConfig, train_single_run

# 配置名 -> (说明, 相对基线的模型改动, 相对基线的训练改动)
EXPERIMENTS: dict[str, tuple[str, dict, dict]] = {
    "baseline_gat_8heads":        ("基线：论文配置 8 头×8 维拼接，输出 1 头", {}, {}),
    "no_attention_uniform":       ("去注意力：α_ij=1/|N(i)|（均值聚合），其余不变", {"attention_mode": "uniform"}, {}),
    "heads_1":                    ("头数 K=1（1×8=8 维隐藏）", {"num_heads": 1}, {}),
    "heads_2":                    ("头数 K=2（2×8=16 维隐藏）", {"num_heads": 2}, {}),
    "heads_4":                    ("头数 K=4（4×8=32 维隐藏）", {"num_heads": 4}, {}),
    "heads_16":                   ("头数 K=16（16×8=128 维隐藏）", {"num_heads": 16}, {}),
    "heads_1_width_64":           ("单头但总宽度同基线（1×64）：区分“多头”与“更宽”", {"num_heads": 1, "hidden_per_head": 64}, {}),
    "hidden_heads_mean":          ("隐藏层 8 头改为平均而非拼接（8 维隐藏）", {"concat_hidden_heads": False}, {}),
    "no_attention_dropout":       ("去掉注意力系数上的 dropout（特征 dropout 保留）", {"attn_dropout": 0.0}, {}),
    "no_self_loops":              ("去掉自环：N(i) 不含 i 自身", {}, {"use_self_loops": False}),
    "gatv2_dynamic_attention":    ("扩展：GATv2 动态注意力（共享 W）", {"attention_mode": "gatv2"}, {}),
}

_graph = None


def _init_worker(threads: int) -> None:
    global _graph
    torch.set_num_threads(threads)
    _graph = load_cora(download=False)


def _run_one(name: str, seed: int) -> dict:
    _, model_overrides, train_overrides = EXPERIMENTS[name]
    model_config = GATModelConfig(in_features=_graph.features.size(1), num_classes=_graph.num_classes, **model_overrides)
    train_config = TrainConfig(**train_overrides)
    result = train_single_run(model_config, train_config, _graph, seed)
    result.pop("state_dict")
    return {"experiment": name, **result,
            "model_config": model_config.to_dict(), "train_config": asdict(train_config)}


def summarize(records: list[dict]) -> str:
    lines = [
        "| 配置 | 说明 | 运行数 | 测试准确率 % (均值 ± 标准差) | 最小 / 最大 | 验证准确率 % | 参数量 | 平均停止 epoch |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, (description, _, _) in EXPERIMENTS.items():
        runs = [r for r in records if r["experiment"] == name]
        if not runs:
            continue
        test = [100 * r["test_acc"] for r in runs]
        val = [100 * r["val_acc"] for r in runs]
        std = statistics.stdev(test) if len(test) > 1 else 0.0
        lines.append(
            f"| `{name}` | {description} | {len(runs)} | {statistics.mean(test):.2f} ± {std:.2f} | "
            f"{min(test):.1f} / {max(test):.1f} | {statistics.mean(val):.2f} | {runs[0]['num_parameters']} | "
            f"{statistics.mean(r['epochs_run'] for r in runs):.0f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10, help="每个配置使用种子 0..seeds-1")
    parser.add_argument("--only", nargs="*", default=None, help="只运行指定配置名")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    args = parser.parse_args()

    names = args.only or list(EXPERIMENTS)
    load_cora()  # 确保数据已下载，子进程不再联网
    (PROJECT_ROOT / "logs").mkdir(exist_ok=True)
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    log_path = PROJECT_ROOT / "logs" / "ablation_study.log"
    records: list[dict] = []
    start = time.time()

    with open(log_path, "w", encoding="utf-8") as log_file:
        def log(message: str) -> None:
            print(message, flush=True)
            log_file.write(message + "\n")
            log_file.flush()

        log(f"# 开始 {time.strftime('%Y-%m-%d %H:%M:%S')} | torch {torch.__version__} | "
            f"workers={args.workers} threads_per_worker={args.threads_per_worker} | seeds=0..{args.seeds - 1}")
        with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(args.threads_per_worker,)) as pool:
            futures = [pool.submit(_run_one, name, seed) for name in names for seed in range(args.seeds)]
            for future in as_completed(futures):
                r = future.result()
                records.append(r)
                log(f"{r['experiment']:28s} seed={r['seed']} test_acc={r['test_acc']:.4f} val_acc={r['val_acc']:.4f} "
                    f"val_loss={r['val_loss']:.4f} best_epoch={r['best_epoch']} epochs_run={r['epochs_run']} "
                    f"seconds={r['seconds']}")
        log(f"# 结束 {time.strftime('%Y-%m-%d %H:%M:%S')} | 共 {len(records)} 次运行 | 用时 {time.time() - start:.0f}s")

    records.sort(key=lambda r: (names.index(r["experiment"]), r["seed"]))
    with open(PROJECT_ROOT / "results" / "ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=1)
    summary = summarize(records)
    (PROJECT_ROOT / "results" / "ablation_summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
