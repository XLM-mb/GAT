# 研究实践：GAT 论文汇报与消融

从零实现（纯 PyTorch）的 Graph Attention Network，在 Cora 上做了最小复现和 11 组消融，并附论文汇报与公式—源码对应说明。

主要结果（10 个种子，测试准确率）：基线 82.99 ± 0.57 %（论文 83.0 ± 0.7 %）；去注意力 82.80 ± 1.15 %；1 头 82.30 ± 1.04 %。详见实验报告。

## 目录

| 路径 | 内容 |
|---|---|
| [实验报告.md](02_实验报告_基线复现与消融.md) | 实验设置、基线、消融结果与分析、局限 |
| `src/gat_attention_layer.py` | GAT 层：注意力打分、邻域 softmax、多头拼接/平均；含去注意力与 GATv2 变体 |
| `src/gat_node_classifier.py` | 两层 GAT 节点分类模型与配置 |
| `src/cora_planetoid_loader.py` | Cora（Planetoid 划分）下载、解析、预处理 |
| `src/train_gat_on_cora.py` | 单次训练/评估（早停、选模、日志） |
| `src/run_ablation_study.py` | 基线 + 消融的多种子批量运行与汇总 |
| `src/analyze_attention_entropy.py` | 训练后注意力分布与均匀分布的距离（熵）分析 |
| `src/collect_environment_info.py` | 记录环境与数据文件哈希 |
| `tests/test_gat_layer_correctness_and_boundaries.py` | 层的正确性与边界测试（28 项） |
| `tests/test_cora_dataset_split_integrity.py` | 数据与划分完整性测试（5 项） |
| `data/cora/` | Cora 原始文件（Planetoid 发布，MIT License） |
| `logs/` | 原始运行日志：单次基线、消融 110 次运行、注意力熵、pytest 输出 |
| `results/` | 消融逐次记录(JSON)、汇总表、注意力熵、环境信息 |

## 复现

```
pip install -r requirements.txt
python -m pytest tests -v
python src/train_gat_on_cora.py --seed 0
python src/run_ablation_study.py
python src/analyze_attention_entropy.py --seeds 3
```

环境：Windows 11，CPU（无 GPU），Python 3.13.0，PyTorch 2.10.0+cpu，NumPy 2.1.3，SciPy 1.15.3。随机种子 0–9。
