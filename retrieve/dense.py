# -*- coding: utf-8 -*-
"""
稠密通道（retrieve/dense.py）

把 `enc/dual_encoder.py` 的编码器包成与 BM25 同接口的检索通道，供第 4 步
混合召回直接并集。接口保持最小：

    search(query, k=20) -> [(doc_id, score)]     # 与 BM25 同样排序口径
    score(query)        -> {doc_id: score}       # 全库打分，重排取原始余弦

约束
----
1. **权重缺失不冒充已训练**：找不到 `encoder.npz` 时退回未训练底座，并在
   `note` 里明确写 `untrained`，调用方与 CSV 都能看到，绝不静默当作第 3 步产物。
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.params import RECALL_TOP_K                            # noqa: E402
from enc.dual_encoder import OUT_NPZ, DualEncoder  # noqa: E402


class DenseChannel(object):
    """向量通道：文档矩阵建一次，逐题只编码问题。

    variant（第 3 步消融用）
      trained    加载 results/rag/encoder.npz 的训练权重（默认）
      untrained  不加载权重，用随机初始化底座 —— 这才是「去掉对比式编码器」
    """

    def __init__(self, docs, weights_path=OUT_NPZ, variant="trained"):
        self.docs = list(docs)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.note = "trained"
        if variant == "untrained":
            weights_path = None
            self.note = "untrained:forced"
        encoder = None
        if weights_path and os.path.exists(weights_path):
            try:
                encoder = DualEncoder.load(weights_path)
            except Exception as exc:                 # 权重损坏也退回底座并留痕
                self.note = "untrained:%s" % exc.__class__.__name__
        if encoder is None:
            if self.note == "trained":
                self.note = "untrained:missing_weights"
            encoder = DualEncoder()
        self.encoder = encoder
        self.encoder.index(self.docs)
        self._scores = None

    def search(self, query, k=RECALL_TOP_K):
        return self.encoder.search(query, k=k)

    def score(self, query):
        """全库余弦分数字典；供重排拿原始相似度，而不是只有名次。"""
        scores = self.encoder.doc_matrix @ self.encoder.encode_questions([query])[0]
        return {doc_id: float(scores[i]) for i, doc_id in enumerate(self.doc_ids)}

    @property
    def source(self):
        return "dense:%s" % self.note
