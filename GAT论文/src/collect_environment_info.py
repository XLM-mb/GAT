"""记录运行环境（硬件、操作系统、Python 与依赖版本、数据文件 SHA256），写入 results/environment_info.txt。"""
from __future__ import annotations

import hashlib
import importlib
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    lines = [
        f"操作系统: {platform.platform()}",
        f"处理器: {platform.processor()}（逻辑核 {os.cpu_count()}）",
        f"Python: {sys.version.split()[0]} ({sys.executable})",
    ]
    for module in ("torch", "numpy", "scipy", "pytest", "torch_geometric"):
        try:
            lines.append(f"{module}: {importlib.import_module(module).__version__}")
        except Exception as error:
            lines.append(f"{module}: 未安装 ({type(error).__name__})")
    import torch
    lines.append(f"CUDA 可用: {torch.cuda.is_available()}（本项目所有实验均在 CPU 上以 float32 运行）")
    lines.append(f"torch 默认线程数: {torch.get_num_threads()}")
    lines.append("数据文件 SHA256:")
    for path in sorted((PROJECT_ROOT / "data" / "cora").glob("ind.cora.*")):
        lines.append(f"  {path.name}: {hashlib.sha256(path.read_bytes()).hexdigest()}")
    text = "\n".join(lines) + "\n"
    (PROJECT_ROOT / "results").mkdir(exist_ok=True)
    (PROJECT_ROOT / "results" / "environment_info.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
