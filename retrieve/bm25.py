# -*- coding: utf-8 -*-
"""
B 组基线：BM25 单语检索（retrieve/bm25.py）

口径
----
- 中文按 1~3 gram 切分，英文按词切分（去掉复数 s），不做同义扩展、不用别名表，
  保证这是「直接套标准 RAG」的单语基线，而不是偷偷加了双语对齐。
- 索引对象是整份知识库（含噪声卡），噪声被召回才有噪声率可测。
- 打分：标准 BM25，k1=1.5、b=0.75；同分按 doc_id 排序，保证重跑逐位一致。

对外接口
--------
    build_index(docs) -> BM25Index
    search(query, docs_or_index, k=20) -> [(doc_id, score)]
    mine_hard_negs(query, docs_or_index, gold_ids, k=5) -> [(doc_id, score)]
"""

import math
import re
import unicodedata
from collections import Counter

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
WORD_RE = re.compile(r"[a-z][a-z0-9_.+-]*")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def normalize(text):
    return unicodedata.normalize("NFKC", str(text or "")).lower()


def tokenize(text):
    """中文 1~3 gram + 英文词；只保留字母数字，标点自然成为切分点。"""
    text = normalize(text)
    tokens = []

    for run in CJK_RE.findall(text):
        for n in (1, 2, 3):
            tokens.extend(run[i:i + n] for i in range(len(run) - n + 1))

    for word in WORD_RE.findall(text):
        tokens.append(word)
        if len(word) > 4 and word.endswith("s"):
            tokens.append(word[:-1])
    return tokens


def doc_text(doc):
    """标题 + 正文；不用 aliases，避免把双语别名算进单语基线。"""
    return "%s。%s" % (doc.get("title", ""), doc.get("text", ""))


class BM25Index(object):
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = list(docs)
        self.k1 = float(k1)
        self.b = float(b)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.tfs = []
        self.dls = []
        df = Counter()

        for doc in self.docs:
            tf = Counter(tokenize(doc_text(doc)))
            self.tfs.append(tf)
            self.dls.append(sum(tf.values()))
            df.update(tf.keys())

        self.N = len(self.docs)
        self.avgdl = (sum(self.dls) / float(self.N)) if self.N else 1.0
        self.idf = {
            term: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5))
            for term, n in df.items()
        }

    def search(self, query, k=20):
        qtf = Counter(tokenize(query))
        scores = []
        for idx, tf in enumerate(self.tfs):
            dl = self.dls[idx] or 1
            score = 0.0
            for term, qn in qtf.items():
                n = tf.get(term)
                if not n:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = n + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                score += idf * n * (self.k1 + 1.0) / denom * qn
            if score > 0:
                scores.append((score, self.doc_ids[idx]))

        scores.sort(key=lambda x: (-x[0], x[1]))
        return [(doc_id, round(score, 6)) for score, doc_id in scores[:k]]

    def mine_hard_negs(self, query, gold_ids, k=5):
        gold = set(gold_ids or [])
        return [(doc_id, score) for doc_id, score in self.search(query, k=k + len(gold))
                if doc_id not in gold][:k]


def build_index(docs):
    return BM25Index(docs)


def _as_index(docs_or_index):
    if isinstance(docs_or_index, BM25Index):
        return docs_or_index
    return BM25Index(docs_or_index)


def search(query, docs_or_index, k=20):
    return _as_index(docs_or_index).search(query, k=k)


def mine_hard_negs(query, docs_or_index, gold_ids, k=5):
    return _as_index(docs_or_index).mine_hard_negs(query, gold_ids, k=k)
