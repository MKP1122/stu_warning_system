# -*- coding: utf-8 -*-
"""
语料 / 权重缓存读写（enc/io.py）

从 `enc/dual_encoder.py` 拆出，只管「进出的东西」，不含任何模型或训练逻辑：

- `load_training_data()`：训练与 CLI 报告共用的 (corpus, qa)，顺序与拆分前一致
  （先 `load_corpus()` 再 `load_qa()`），保证行为不变；
- `save_npz()` / `load_npz()`：`results/rag/encoder.npz` 的存取，`np.savez` 的
  **字段名（W / dim / buckets）与路径规则原样保留**，写入前照旧自动建目录，
  存回来的权重与拆分前逐位一致；
- `read_json()` / `write_json()`：`encoder.json` 等元信息的读写，`write_json`
  固定 `ensure_ascii=False, indent=1, sort_keys=True`，与拆分前写出的文件同格式。

依赖方向是单向的：`enc.model` / `enc.train` / `enc.dual_encoder` 都可以 import
本模块，本模块不 import 它们，避免循环导入。
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.corpus import load_corpus          # noqa: E402
from data.qa_rag import load_qa              # noqa: E402

__all__ = ["load_training_data", "save_npz", "load_npz", "read_json", "write_json",
           "load_corpus", "load_qa"]


def load_training_data():
    """返回 (corpus, qa)。两者都由 `data/` 侧缓存，重复调用拿到同一份内容。"""
    return load_corpus(), load_qa()


# ---------------------------------------------------------------- 权重缓存
def save_npz(path, **arrays):
    """按给定的字段名写 `.npz`，写完返回 path（与拆分前 `DualEncoder.save` 一致）。"""
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    np.savez(path, **arrays)
    return path


def load_npz(path):
    """读 `.npz`，返回 `np.load` 的 NpzFile（调用方按字段名取值）。"""
    return np.load(path)


# ---------------------------------------------------------------- 元信息
def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    """写 JSON 元信息，编码/缩进/排序与拆分前 `main()` 里的写法完全一致。"""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)
    return path
