# -*- coding: utf-8 -*-
"""
稠密通道（retrieve/dense.py）

把 `enc/dual_encoder.py` 的编码器包成与 BM25 同接口的检索通道，供第 4 步
混合召回直接并集。接口保持最小：

    search(query, k=20) -> [(doc_id, score)]     # 与 BM25 同样排序口径
    score(query)        -> {doc_id: score}       # 全库打分，重排取原始余弦

两个约束
--------
1. **权重缺失不冒充已训练**：找不到 `encoder.npz` 时退回未训练底座，并在
   `note` 里明确写 `untrained`，调用方与 CSV 都能看到，绝不静默当作第 3 步产物；
2. **单语通道可切换**：`use_terms=False` 时用空术语包重建特征器（C3 消融），
   权重仍是同一份，只去掉「数据结构 / Data Structures / DS」的桥接。
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from enc.dual_encoder import OUT_NPZ, DualEncoder, Featurizer  # noqa: E402


class DenseChannel(object):
    """向量通道：文档矩阵建一次，逐题只编码问题。"""

    def __init__(self, docs, weights_path=OUT_NPZ, use_terms=True):
        self.docs = list(docs)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.note = "trained"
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
        if not use_terms:
            encoder.featurizer = Featurizer(buckets=encoder.featurizer.buckets,
                                            terms_path=None)
            self.note += "+no_terms"
        self.encoder = encoder
        self.encoder.index(self.docs)
        self._scores = None

    def search(self, query, k=20):
        return self.encoder.search(query, k=k)

    def score(self, query):
        """全库余弦分数字典；供重排拿原始相似度，而不是只有名次。"""
        scores = self.encoder.doc_matrix @ self.encoder.encode_questions([query])[0]
        return {doc_id: float(scores[i]) for i, doc_id in enumerate(self.doc_ids)}

    @property
    def source(self):
        return "dense:%s" % self.note


def build_channel(docs, weights_path=OUT_NPZ, use_terms=True):
    return DenseChannel(docs, weights_path=weights_path, use_terms=use_terms)
