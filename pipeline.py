# -*- coding: utf-8 -*-
"""
流水线（pipeline.py）：按 mode 分派「召回 → 重排 → 生成」，供 experiments.py 调用。

已落地的 mode
-------------
A   原生生成：不检索，直接把问题交给生成器（对照组）
B   BM25 单语 RAG：top-20 召回，取 top-k 送生成器

C / C1~C6 按方案第 3~5 步逐步落地，此处直接抛 NotImplementedError，
不做静默降级（否则消融组会悄悄跑成 B 组，数字全错）。

生成侧两种来源，由 Context(live=) 决定：
  mock（默认）  离线、可复现，幻觉来自注入参数，只能证明机制有效
  live          走 llm/client.py 请求真实模型，失败显式抛错，不退回 mock

行数据字段与 eval/metrics.py 的指标函数一一对应，新增字段需同步两处。
"""

import os
import re

from data.corpus import load_corpus
from retrieve import bm25
from llm.client import build_client
from llm.generator import LLMGenerator, MockGenerator

HERE = os.path.dirname(os.path.abspath(__file__))

#: 学号：P- 加 10 位十六进制
SID_RE = re.compile(r"P-[0-9a-f]{10}")

#: mode → (组名, 落地步骤)
MODE_INFO = {
    "A": ("原生生成（无检索）", 2),
    "B": ("BM25 单语 RAG", 2),
    "C": ("全框架", 4),
    "C1": ("去对比重排", 4),
    "C2": ("去事实一致性校验", 5),
    "C3": ("去双语对齐", 3),
    "C4": ("去 D-S 可信度门", 5),
    "C5": ("去过期条例降权", 5),
    "C6": ("BFS 全展开替 A* 定向扩", 5),
}

#: 尚未落地的 mode → 需要哪一步
PENDING = {
    "C": "第 3、4 步（双语对比编码器 + 混合召回与重排）",
    "C1": "第 4 步（对比式重排）",
    "C2": "第 5 步（事实一致性校验）",
    "C3": "第 3 步（双语对比编码器）",
    "C4": "第 5 步（D-S 可信度门）",
    "C5": "第 5 步（版本降权特征）",
    "C6": "第 5 步（A* 定向扩展）",
}


class Context(object):
    """语料、索引、生成器只建一次，同一次实验内所有题共用。"""

    def __init__(self, seed=7, inject_rate=0.15, live=False):
        corpus = load_corpus()
        self.docs = corpus["docs"]
        self.doc_by_id = {d["doc_id"]: d for d in self.docs}
        self.index = bm25.build_index(self.docs)
        self.live = bool(live)
        self.client = None
        if self.live:
            # 配置不全时直接报错：live 组不允许悄悄跑成 mock。
            client, reason = build_client()
            if client is None:
                raise RuntimeError("--live 需要真实模型配置：%s" % reason)
            self.client = client
            self.generator = LLMGenerator(client=client)
        else:
            self.generator = MockGenerator(seed=seed, inject_rate=inject_rate)

    @property
    def source(self):
        return "live" if self.live else "mock"

    def usage_line(self):
        return self.client.usage_line() if self.client else "mock：0 token"


def promote_entity_key(question, hits, ctx):
    """
    实体键精确匹配：问题里出现学号时，把该生画像卡提到第一位。

    为什么需要单列一条规则：学号是确定性主键，BM25 却排不动它。画像卡正文长、
    噪声卡极短，`b=0.75` 的长度归一化正好把稀有学号 token 的 idf 优势抵消掉，
    实测「学生 P-xxxx 的绩点是多少」里五张噪声卡齐刷刷排在画像卡前面。
    这条规则只认学号这种精确键，不做任何语义扩展，仍是「标准 RAG + 元数据过滤」，
    不算引入双语/对比能力（那是第 3、4 步的事）。

    hits: [(doc_id, score)]，返回重排后的新列表。
    """
    match = SID_RE.search(question or "")
    if not match:
        return hits
    target = "profile_%s" % match.group(0)
    if target not in ctx.doc_by_id:
        return hits
    return [(target, hits[0][1] if hits else 0.0)] + [
        (doc_id, score) for doc_id, score in hits if doc_id != target]


def retrieve(question, mode, ctx, k=3):
    """
    返回 (retrieved_ids, refs, ranked)。

    retrieved_ids 固定取前 5，供 Recall@5 / nDCG@5 口径使用；
    refs 为送入生成器的前 k 条；ranked 是带特征的完整排序，第 5 步校验分支用。
    """
    if mode == "A":
        return [], [], []

    hits = promote_entity_key(question, ctx.index.search(question, k=20), ctx)
    ids = [doc_id for doc_id, _ in hits[:5]]
    refs = [ctx.doc_by_id[i] for i, _ in hits[:k] if i in ctx.doc_by_id]
    return ids, refs, []


def answer(question, mode, ctx, k=3):
    """跑一段流水线，返回逐题行数据所需的全部字段。"""
    if mode not in MODE_INFO:
        raise ValueError("未知 mode：%s（可选 %s）" % (mode, "/".join(sorted(MODE_INFO))))
    if mode in PENDING:
        raise NotImplementedError(
            "mode %s（%s）尚未落地，见%s" % (mode, MODE_INFO[mode][0], PENDING[mode]))

    retrieved_ids, refs, _ranked = retrieve(question, mode, ctx, k)
    text, cited = ctx.generator.generate(question, refs)
    return {
        "answer": text,
        "cited": cited,
        "refs": refs,
        "retrieved": retrieved_ids,
    }
