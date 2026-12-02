# -*- coding: utf-8 -*-
"""
实体键精确匹配（retrieve/entity_key.py）

学号是确定性主键，但词法打分排不动它：画像卡正文长、噪声卡极短，BM25 的
`b=0.75` 长度归一化正好把稀有学号 token 的 idf 优势抵消掉，实测「学生 P-xxxx
的绩点是多少」里五张噪声卡齐刷刷排在画像卡前面。

这条规则只认学号这种精确键，不做语义扩展，属于「标准 RAG + 元数据过滤」；
BM25 通道（第 2 步）、稠密通道（第 3 步）和混合召回（第 4 步）共用同一份实现，
避免三处各写一份正则、口径漂移。
"""

import re

#: 学号：P- 加 10 位十六进制
SID_RE = re.compile(r"P-[0-9a-f]{10}")


def sid_of(question):
    """取问题里的学号，没有则返回 None。"""
    match = SID_RE.search(question or "")
    return match.group(0) if match else None


def promote_entity_key(question, hits, doc_by_id):
    """
    问题里出现学号时，把该生画像卡提到第一位；其余保持原顺序。

    hits: [(doc_id, score)]，返回重排后的新列表（不修改入参）。
    """
    sid = sid_of(question)
    if not sid:
        return hits
    target = "profile_%s" % sid
    if target not in doc_by_id:
        return hits
    head = hits[0][1] if hits else 0.0
    return [(target, head)] + [(doc_id, score) for doc_id, score in hits
                               if doc_id != target]
