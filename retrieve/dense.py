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
2. **单语通道可切换**：`use_terms=False` 时同时关掉两条跨语言通路——术语包
   （特征层桥接）与文档侧非中文别名（`aliases` 里的 `Operating Systems` / `OS`）。
   只关其中一条不叫「去双语对齐」：留着英文别名，英文提问照样靠词面命中，
   实测 C3 会与 C 组同分。
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from enc.dual_encoder import OUT_NPZ, CJK_RE, DualEncoder, Featurizer  # noqa: E402


def _mono_doc(doc):
    """去掉纯拉丁别名，只留中文写法（C3 用；不原地改共享的 doc 对象）。"""
    aliases = [str(a) for a in (doc.get("aliases") or [])]
    keep = [a for a in aliases if CJK_RE.search(a)]
    if len(keep) == len(aliases):
        return doc
    clone = dict(doc)
    clone["aliases"] = keep
    return clone


class DenseChannel(object):
    """向量通道：文档矩阵建一次，逐题只编码问题。

    variant（第 3 步消融用）
      trained    加载 results/rag/encoder.npz 的训练权重（默认）
      mono       权重不变，但关掉两条跨语言通路（术语包 + 拉丁别名）
      untrained  不加载权重，用随机初始化底座 —— 这才是「去掉对比式编码器」
                 本身；只关术语包时训练出来的投影仍在，E 类照样能命中
    """

    def __init__(self, docs, weights_path=OUT_NPZ, use_terms=True, variant="trained"):
        self.docs = list(docs)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.note = "trained"
        if variant == "untrained":
            weights_path = None
            self.note = "untrained:forced"
        elif variant == "mono":
            use_terms = False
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
        index_docs = self.docs
        if not use_terms:
            encoder.featurizer = Featurizer(buckets=encoder.featurizer.buckets,
                                            terms_path=None)
            index_docs = [_mono_doc(d) for d in self.docs]
            self.note += "+no_terms+mono_alias"
        self.encoder = encoder
        self.encoder.index(index_docs)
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
