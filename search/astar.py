# -*- coding: utf-8 -*-
"""
==========================================================================
R2-4 搜索内核 ②：A*（启发式最佳优先）
==========================================================================
评价函数
    f(n) = g(n) + h(n)
    g(n) = 已走跳数 = len(state.path)      —— 每跳代价恒为 1
    h(n) = 启发函数，由 R3 的 heuristic.py 提供

h 的三种用法
    • h=None            → f = g，退化为 Dijkstra/一致代价搜索（盲搜对照）
    • h=heuristic 手工权重 → 「固定 h 的 A*」
    • h=heuristic GA 权重   → 「GA-h 的 A*」（R3 的对比对象）

正确性说明
    当 h 满足可采纳性（h ≤ 真实剩余代价）时，A* 首次弹出目标即为最优解；
    R3 的 h 在 w1=1、其余权重为 0 时正好是「到目标的精确最少跳数」，
    可采纳且一致。放开 GA 调参后 h 可能超过真实代价，此时 A* 变成
    weighted A*：解仍合法（终点必为 goal），但可能不是最少跳数路径——
    这正是 R6 里用 BFS 最优解做「冗余路径占比」基准的原因。

堆的次序
    (f, -g, 计数器, state)：f 相同时优先扩展更深（g 更大）的状态，
    可以更快逼近目标、减少同层来回；计数器保证 State 不参与比较。
"""

import heapq
import itertools

from .state import initial_state


def search(start, goal, graph, h=None, hops=6, relations=None,
           max_expansions=None, value_net=None, **kwargs):
    """
    A* 主入口（与 BFS/MCTS 统一签名）。

    返回 (found, path, stats)；h 为 None 时即盲搜基线（Dijkstra）。
    """
    goals = set(goal)
    root = initial_state(start, hops)
    h_calls = [0]

    def h_of(state):
        if h is None:
            return 0.0
        h_calls[0] += 1
        return float(h(state))

    stats = {
        "algorithm": "A*" if h is not None else "A*(h=0)",
        "mode": "free" if relations is None else "typed",
        "expanded": 0,
        "generated": 1,
        "max_frontier": 1,
        "depth": 0,
        "hops": hops,
        "h_calls": 0,
    }

    if root.solved(goals, relations):
        return True, [], stats

    counter = itertools.count()
    v_root = value_net(root, graph) if value_net is not None else 0.0
    frontier = [(h_of(root), -v_root, -root.depth, next(counter), root)]
    # 去重键用 State.key() = (实体, 已访问集合)：简单路径约束下同一实体
    # 不同来路的可行动作不同，不能只按实体合并。
    seen = {root.key()}

    while frontier:
        _f, _negv, _g, _order, state = heapq.heappop(frontier)
        stats["expanded"] += 1
        if max_expansions is not None and stats["expanded"] > max_expansions:
            break

        if state.solved(goals, relations):
            stats["depth"] = state.depth
            stats["h_calls"] = h_calls[0]
            return True, list(state.path), stats

        for _relation, nxt in state.expand(graph, relations):
            stats["generated"] += 1
            key = nxt.key()
            if key in seen:
                continue
            seen.add(key)
            # value_net（R5 路径价值评估器）仅作 f 相等时的 tie-break，
            # 不改变可采纳性，也不影响「可采纳 h 的 A* 与 BFS 同长」断言。
            v = value_net(nxt, graph) if value_net is not None else 0.0
            heapq.heappush(frontier,
                           (nxt.depth + h_of(nxt), -v, -nxt.depth,
                            next(counter), nxt))
            stats["max_frontier"] = max(stats["max_frontier"], len(frontier))

    stats["h_calls"] = h_calls[0]
    return False, [], stats
