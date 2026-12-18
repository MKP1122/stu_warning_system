# -*- coding: utf-8 -*-
"""
==========================================================================
搜索入口 ②：意图定向扩展（不含路径代价；原名 astar.py，2026-12-17 改为现名）
==========================================================================
第 4 步只调 `collect_intent()`——收集模式，**没有 f = g + h，也不是单目标
路径搜索**，与 `bfs.collect` 共用 `DocGraph.collect`。它做两件事：

  1. BFS 扩展时按 `intent` 的「类型命中 / 关系命中 / 等级命中」加分；
  2. 问题能推出等级时，把该等级的现行条款直接送进候选
     （`inject_level_clauses()`，补 F 类召不回条款的缺口）。

第 2 件才是真正起作用的：实测关掉它，100 道 F 题里候选含齐推出等级条款的
从 100 道掉到 5 道；C5 组（两者都关）F 类 nDCG −13.7pp、引用正确率 −33.5pp。

接口与 `bfs.collect` 一致，便于消融切换（C5 走 bfs 全展开）。
"""


from config.params import BUDGET, HOPS


def collect_intent(graph, question, hops=HOPS, budget=BUDGET, intent=None):
    """
    第 4 步的意图定向扩展：意图偏置 + 等级条款注入。

    返回 [(doc_id, score)]，与 `bfs.collect` 同签名，便于消融切换。
    """
    return graph.collect(question, hops=hops, budget=budget,
                         intent=intent, use_intent=True, inject_levels=True)
