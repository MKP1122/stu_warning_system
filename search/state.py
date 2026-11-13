# -*- coding: utf-8 -*-
"""
==========================================================================
R2-2 状态空间建模
==========================================================================
把「多跳问答」形式化为一个**受限深度**的状态空间搜索问题：

  状态   State(entity, path, hops_left)
           entity    当前所在实体
           path      已经走过的三元组序列（不可变元组，天然可哈希、可回溯）
           hops_left 剩余可用跳数

  初始   State(start, (), 题目给定的跳数预算)
  动作   succ(state) = [(rel, State(next, path+[(e, rel, next)], hops_left-1))
                        for (rel, next) in graph.successors(state.entity)
                        if next 不在 state 的路径实体集合中]
  转移   由动作直接给出（确定性，无转移概率）
  终止   entity ∈ goal            → 成功（返回 path）
         或 hops_left == 0 且未达目标 → 该分支失败

两种动作空间：free / typed
----------------------------
• free（方案原设计）：沿任意出边转移，只要在跳数预算内到达目标就算成功。
  实测问题：学生节点直接连着他修过的所有课，「QA 锚点学生→高等数学」1 跳就到，
  10 条 QA 里 8 条被 1~2 跳捷径命中，准确率恒为 100%、扩展节点只有 1~2 个，
  指标没有区分度，GA 也无从优化。

• typed（本实现新增，可选）：把题目本身隐含的**关系序列**（如
  「选修 → 先修」）作为动作约束，实体仍然未知。它回答的是「沿这条推理
  链能不能走到目标」，而不是「目标是不是起点邻居」。
  例：Q1 只允许 选修 → 先修 两步，必须走 QA 起点学生 →(选修) 线性代数
  →(先修) 高等数学，短路被排除。

  关系序列来自题目（标准路径的关系串），不是答案实体，因此不构成
  「把答案喂给搜索」；状态空间仍然是实体级的组合搜索。
  State.expand(graph, allowed_relation=...) 实现该约束，
  BFS/A*/MCTS 通过 relations=None/序列 切换两种模式。

为什么路径里要禁止重复实体
--------------------------
「再走回已经过的节点」只消耗跳数、不增加信息，在多跳问答里就是绕路；
把它剪掉等价于要求解路径是简单路径（simple path），
既缩小了分支因子，也避免 A* 在环上反复扩展。

要点：hops_left 由深度决定（len(path)），但显式存下来有两个好处——
① 打印/调试时状态自解释；② 搜索层可以把 hops_left 为 0 的分支直接掐断。
注意：本状态空间的**身份**是 (实体, 已访问集合)，见 State.key()。
"""

from dataclasses import dataclass

FREE = None   # 不约束关系序列


@dataclass(frozen=True)
class State:
    """一个搜索状态。frozen=True ⇒ 可哈希，可直接放进 visited / dict。"""

    entity: str
    path: tuple = ()          # ((头, 关系, 尾), ...)，从起点到当前实体
    hops_left: int = 0

    # ---------------- 只读属性 ----------------
    @property
    def depth(self):
        """已走跳数，等于 len(path)。"""
        return len(self.path)

    @property
    def last_relation(self):
        """到达当前实体所用的关系；起点没有关系，返回 None。"""
        return self.path[-1][1] if self.path else None

    # ---------------- 目标判定 ----------------
    def solved(self, goals, relations=FREE):
        """
        是否已解。

        free 模式：到达任一目标即成功。
        typed 模式：既要到达目标，且**深度恰好等于关系序列长度**
                    （走完题目要求的推理链才算解，多一步少一步都不算）。
        """
        if self.entity not in goals:
            return False
        if relations is None:
            return True
        return self.depth == len(relations)

    def next_relation(self, relations):
        """typed 模式下当前应走的关系；free 模式返回 None。"""
        if relations is None:
            return None
        if self.depth >= len(relations):
            return ""          # 空串 ≠ 任何关系 ⇒ 不再有合法动作
        return relations[self.depth]

    # ---------------- 展开 ----------------
    def expand(self, graph, relations=FREE):
        """
        生成全部合法动作对应的后继状态。

        返回 [(relation, next_state), ...]；顺序沿用 KG_TRIPLES 的边序，
        保证同一输入下 BFS/A*/MCTS 的可复现性。
        """
        if self.hops_left <= 0:
            return []

        current = self.next_relation(relations)
        # 已访问实体集合：简单路径约束，防止「A→B→A」这种空转
        visited = {triple[0] for triple in self.path}
        visited.add(self.entity)

        out = []
        for relation, nxt in graph.successors(self.entity):
            if current is not None and relation != current:
                continue
            if nxt in visited:
                continue
            out.append((relation, State(
                entity=nxt,
                path=self.path + ((self.entity, relation, nxt),),
                hops_left=self.hops_left - 1,
            )))
        return out

    def path_triples(self):
        """把路径转成普通 list，方便 JSON 序列化/前端渲染。"""
        return [list(t) for t in self.path]

    def key(self):
        """
        状态身份：(当前实体, 已访问实体集合)。

        为什么不是 (实体, 深度)：
        本状态空间有「简单路径」约束，可走的动作取决于**已经过哪些节点**
        （例：Q10 走 QA 起点学生→算法分析→王老师 时，王老师→算法分析 被剪；
        走 QA 起点学生→人工智能→王老师 时这条路才合法）。所以同一实体、同一
        深度、不同来路是两个不同状态，按 (实体, 深度) 合并会把合法解剪掉。
        用「集合」而不是「整条路径」做身份，是因为未来可行动作只由
        「当前实体 + 已访问集合」决定，路径顺序不影响后继，合并顺序不同的
        同集合状态是安全的。
        """
        return (self.entity, frozenset(t[0] for t in self.path) | {self.entity})


def initial_state(start, hops):
    """构造初始状态。hops 为题目给定的跳数预算。"""
    return State(entity=start, path=(), hops_left=hops)
