# -*- coding: utf-8 -*-
"""
==========================================================================
R2-3 搜索内核 ①：BFS（广度优先，盲搜基线）
==========================================================================
作用：作为「不用启发式」的参照系。BFS 按跳数分层扩展，第一次把目标
节点放进队列时得到的路径就是**最少跳数路径**，因此它给出的是本状态
空间下的最优解，用来检验 A* 的解是否绕路。

实现细节
--------
• 队列里存 State；目标在「生成后继时」判定，比出队时判定少一层扩展。
• 支配剪枝：同一实体只保留「剩余跳数最多」的那次到达（BFS 分层，
  先到者剩余跳数必然最多），等价于图搜索而非树搜索，避免同一实体被
  不同路径反复展开。
• 计数口径：expanded = 出队展开的状态数；generated = 生成的后继数；
  max_frontier = 队列峰值。三个指标与 A*/MCTS 同名，方便对比表对齐。
• relations 参数：None = free 模式（任意出边）；给出关系序列 = typed 模式。
"""

from collections import deque

from .state import initial_state


def search(start, goal, graph, h=None, hops=6, relations=None,
           max_expansions=None, trace=None, **kwargs):
    """
    BFS 主入口（与 A*/MCTS 统一签名）。

    参数
      start / goal : 起止实体，goal 可以是 list/tuple/set（任一命中即成功）
      graph        : KnowledgeGraph
      h            : 占位参数，BFS 不使用（保证三套内核签名一致）
      hops         : 跳数预算
      relations    : 关系序列约束（typed 模式），None 表示自由搜索
      max_expansions: 扩展节点上限（None 表示不限），用于截断爆炸分支
      trace        : R7 搜索树可视化记录器（鸭子类型），None 时零开销、行为不变
    返回
      (found, path, stats)，path 为 [(头, 关系, 尾), ...]
    """
    goals = set(goal)
    root = initial_state(start, hops)
    stats = {
        "algorithm": "BFS",
        "mode": "free" if relations is None else "typed",
        "expanded": 0,
        "generated": 1,
        "max_frontier": 1,
        "depth": 0,
        "hops": hops,
    }
    if trace is not None:
        trace.root(root, {"algorithm": "BFS", "mode": stats["mode"]})

    if root.solved(goals, relations):      # 起点即目标：空路径即解
        if trace is not None:
            trace.finish(True, [], stats)
        return True, [], stats

    frontier = deque([root])
    # 去重键用 State.key() = (实体, 已访问集合)，而不是「实体」或「实体+深度」：
    # 简单路径约束下，可行动作取决于来路，合并不同来路会误剪合法解（Q10 就是）。
    visited = {root.key()}

    while frontier:
        state = frontier.popleft()
        stats["expanded"] += 1
        if trace is not None:
            trace.expand(state, {"order": stats["expanded"], "g": state.depth,
                                 "goal": state.solved(goals, relations)})
        if max_expansions is not None and stats["expanded"] > max_expansions:
            break

        for relation, nxt in state.expand(graph, relations):
            stats["generated"] += 1
            is_goal = nxt.solved(goals, relations)
            key = nxt.key()
            pruned = (not is_goal) and key in visited
            if trace is not None:
                trace.generate(state, nxt, relation,
                               {"g": nxt.depth, "pruned": pruned,
                                "goal": is_goal})
            if is_goal:
                stats["depth"] = nxt.depth
                if trace is not None:
                    trace.finish(True, list(nxt.path), stats)
                return True, list(nxt.path), stats

            if key in visited:          # 同一 (实体, 已访问集合) 只扩展一次
                continue
            visited.add(key)
            frontier.append(nxt)

        stats["max_frontier"] = max(stats["max_frontier"], len(frontier))

    if trace is not None:
        trace.finish(False, [], stats)
    return False, [], stats


def collect(graph, question, hops=3, budget=40, intent=None, use_intent=True):
    """
    第 4 步的 BFS 收集模式：从锚点出发，把 2~3 跳内的片段收进候选。

    与上面的路径搜索不同，这里不要求到达单个目标，返回的是
    [(doc_id, score)]。`use_intent=False` 时退化为全展开（C6 消融）。
    """
    return graph.collect(question, hops=hops, budget=budget,
                         intent=intent, use_intent=use_intent)
