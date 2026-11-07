# -*- coding: utf-8 -*-
"""
==========================================================================
R2-5 搜索内核 ③：MCTS（蒙特卡洛树搜索）
==========================================================================
与 BFS/A* 的区别：不维护「已扩展集合」，而是把算力花在**更可能通向目标
的分支**上——用随机模拟的胜率反过来指导选择，适合分支因子大、单条路径
代价不一的场景。本项目图小，MCTS 主要用来做「不同搜索范式」的对照。

一棵树上的四个阶段（每轮一次）
  1. 选择 Selection  从根出发，反复选 UCB 最大的子节点，直到遇到未完全展开节点
  2. 扩展 Expansion  从该节点的未试动作里取一个（随机），生成子节点
  3. 模拟 Simulation 从子节点随机游走至目标或跳数耗尽（rollout）
  4. 回传 Backprop   把胜负结果沿路径回传，更新 N / W

UCB 公式
    UCB(child) = W/N + c * sqrt(ln(N_parent) / N)
    c 为探索常数（默认 √2）：第一项利用，第二项探索。

奖励定义
    到达目标 = 1，否则 = 0。跳数预算内没到目标的分支不会立刻被彻底放弃
    （只是胜率低），但仍会因 UCB 的探索项被偶尔重试——这就是 MCTS
    相对 A* 的「非确定性」：同样输入下，结果依赖随机种子。

统计口径与对比
    simulations  实际用掉的模拟次数（找到解即停 ⇒ 等价于「搜索步数」）
    expansions   树里新建的节点数（等价于「扩展节点数」）
    与 BFS/A* 的 expanded 对照，能直观看出「盲目枚举」与「采样聚焦」的差别。

relations 参数与 BFS/A* 一致：None = free，序列 = typed（动作按关系过滤）。
"""

import math
import random

from .state import initial_state


class _Node:
    """MCTS 树节点。"""

    __slots__ = ("state", "parent", "action", "children", "untried", "n", "w")

    def __init__(self, state, parent=None, action=None, untried=None):
        self.state = state
        self.parent = parent
        self.action = action          # 从父节点到本节点的 (关系, 尾实体)
        self.children = []
        self.untried = untried or []  # 尚未尝试的动作（后继状态）
        self.n = 0                    # 访问次数
        self.w = 0.0                  # 累计奖励

    def ucb(self, c):
        if self.n == 0:
            return float("inf")       # 未访问过的子节点优先（保证每个孩子至少试一次）
        exploit = self.w / self.n
        explore = c * math.sqrt(math.log(max(self.parent.n, 1)) / self.n)
        return exploit + explore

    def best_child(self, c):
        return max(self.children, key=lambda ch: (ch.ucb(c), -len(ch.children)))


def search(start, goal, graph, h=None, hops=6, relations=None, budget=200,
           seed=0, c=math.sqrt(2), stop_on_success=True, policy=None, **kwargs):
    """
    MCTS 主入口（与 BFS/A* 统一签名）。

    参数
      budget          模拟次数上限
      seed            随机种子（保证实验可复现）
      c               探索常数
      stop_on_success 第一次模拟到目标就返回（True ⇒ simulations 就是「找到解的步数」）
      h               占位参数，MCTS 不使用启发式（纯随机模拟 + 统计回报）
      relations       None = free；关系序列 = typed

    返回 (found, path, stats)
    """
    goals = set(goal)
    rng = random.Random(seed)
    root_state = initial_state(start, hops)

    stats = {
        "algorithm": "MCTS",
        "mode": "free" if relations is None else "typed",
        "simulations": 0,
        "expanded": 0,        # 新建树节点数
        "rollout_steps": 0,
        "depth": 0,
        "hops": hops,
        "seed": seed,
        "budget": budget,
    }

    if root_state.solved(goals, relations):
        return True, [], stats

    root_pairs = root_state.expand(graph, relations)
    if policy is not None:
        root_pairs = [a for a in root_pairs if policy.allow(root_state, a, graph)]
    root = _Node(root_state, untried=[nx for _r, nx in root_pairs])
    stats["expanded"] = 1

    best = None   # (深度, path)

    for _sim in range(budget):
        stats["simulations"] += 1
        node = root

        # 1) 选择：一路选 UCB 最大的孩子，直到遇到还有未试动作的节点
        while not node.untried and node.children:
            node = node.best_child(c)

        # 2) 扩展：随机取一个未试动作
        if node.untried:
            idx = rng.randrange(len(node.untried))
            child_state = node.untried.pop(idx)
            child_pairs = child_state.expand(graph, relations)
            if policy is not None:
                child_pairs = [a for a in child_pairs
                               if policy.allow(child_state, a, graph)]
            child = _Node(child_state, parent=node,
                          action=child_state.path[-1],
                          untried=[nx for _r, nx in child_pairs])
            node.children.append(child)
            stats["expanded"] += 1
            node = child

        # 3) 模拟：从当前节点随机游走
        rollout = node.state
        while not rollout.solved(goals, relations) and rollout.hops_left > 0:
            options = rollout.expand(graph, relations)
            if policy is not None:
                options = [a for a in options if policy.allow(rollout, a, graph)]
            if not options:
                break
            rollout = rng.choice(options)[1]
            stats["rollout_steps"] += 1

        won = rollout.solved(goals, relations)
        if won:
            path = list(rollout.path)
            if best is None or len(path) < best[0]:
                best = (len(path), path)
            if stop_on_success:
                stats["depth"] = len(path)
                return True, path, stats

        # 4) 回传
        reward = 1.0 if won else 0.0
        cur = node
        while cur is not None:
            cur.n += 1
            cur.w += reward
            cur = cur.parent

    if best is not None:
        stats["depth"] = best[0]
        return True, best[1], stats
    return False, [], stats
