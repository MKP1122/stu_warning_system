# -*- coding: utf-8 -*-
"""
==========================================================================
搜索入口 ①：BFS（广度优先，无意图全展开）
==========================================================================
第 4 步的图扩展有两种走法：意图定向扩展（intent_expand）按意图做定向扩展，BFS 只按跳数与预算
全展开，用作「意图引导」的对照（C5 消融组）。
"""


from config.params import BUDGET, HOPS


def collect(graph, question, hops=HOPS, budget=BUDGET, intent=None, use_intent=False):
    """
    第 4 步的 BFS 收集模式：从锚点出发，把 2~3 跳内的片段收进候选。

    返回 [(doc_id, score)]；默认 `use_intent=False`（全展开），C5 消融就是要
    这个「无意图」的对照。需要意图先验时改用 `intent_expand.collect_intent`。
    """
    return graph.collect(question, hops=hops, budget=budget,
                         intent=intent, use_intent=use_intent)
