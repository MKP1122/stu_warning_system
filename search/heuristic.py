# -*- coding: utf-8 -*-
"""
==========================================================================
R3-1 启发函数 h(n)：距离估计 + 关系匹配度
==========================================================================
手工启发函数取四个可解释特征的加权和：

  h(n) = w1 · dist(n)         到目标的最少跳数（反向 BFS 精确值）
       + w2 · type_penalty    当前实体类型与目标类型不一致 → 1，否则 0
       + w3 · hub             出度 / 最大出度，越大越像「中转枢纽」
       + w4 · rel_penalty     上一步关系「通常指向目标类型」的程度越弱 → 越大

为什么是这四个特征
------------------
• dist：唯一带「剩余代价」语义的项，w1=1 且其余为 0 时 h 可采纳，
  A* 退化为「最优 A*」，可作为 correctness 校验的锚点。
• type_penalty / hub / rel_penalty：刻画「这个节点像不像答案」的先验，
  不保证可采纳，但能显著减少同层无关实体的扩展——代价是可能绕路，
  所以 R6 要用 BFS 的最优解来量「冗余路径」。
• 四维特征都落在 [0, 1]（dist 除外），GA 的染色体长度=4，搜索空间可控。

关系匹配度的定义（数据驱动，不写死）
    rel_penalty(n) = 1 - P(目标类型 | 上一步关系)
    其中 P(尾实体类型 | 关系) 由图谱三元组统计得到（graph.rel_type_distribution）。
    例如「先修」的尾实体全是课程 ⇒ 若目标是课程，rel_penalty = 0；
    若目标是教师，rel_penalty = 1。起点没有「上一步关系」，取中性值 0.5。

固定 h 的默认权重（手工基线，R3 对比中的「固定 h」）
    DEFAULT_WEIGHTS = (1.0, 0.6, 0.4, 0.3)
GA 优化的是同一组权重（见 optimize/ga.py），所以「固定 h vs GA-h」是
同一函数族内的参数对比，不含模型结构差异，结论更干净。
"""

FEATURE_NAMES = ("dist", "type_penalty", "hub", "rel_penalty")

# 手工基线权重（w1, w2, w3, w4）
DEFAULT_WEIGHTS = (1.0, 0.6, 0.4, 0.3)

# 每个权重的搜索区间，GA 的初始化/变异都限制在这里面
WEIGHT_BOUNDS = (
    (0.0, 3.0),   # w1: dist，1.0 附近最稳；>1 会偏向贪婪
    (0.0, 4.0),   # w2: type_penalty
    (0.0, 4.0),   # w3: hub
    (0.0, 4.0),   # w4: rel_penalty
)


def goal_types_of(graph, goals):
    """目标实体对应的类型集合（goal 可能跨类型，如同时含知识点与课程）。"""
    types = {graph.type_of(g) for g in goals}
    types.discard("未知")
    return types


def make_h(graph, goals, weights=DEFAULT_WEIGHTS):
    """
    构造 h(state) 闭包。

    预计算都在闭包外完成（dist 表、关系值域分布、最大出度），
    因此 h 在 A* 里是 O(1) 查表，不会成为新的性能瓶颈。
    """
    goals = set(goals)
    weights = tuple(float(w) for w in weights)
    if len(weights) != len(FEATURE_NAMES):
        raise ValueError("权重个数应为 %d，收到 %s" % (len(FEATURE_NAMES), weights))

    dist = graph.distances_to(goals)
    goal_types = goal_types_of(graph, goals) or {"未知"}
    max_degree = max(graph.max_degree, 1)
    dist_cap = len(graph.entities) + 1
    rel_dist = {r: graph.rel_type_distribution(r) for r in graph.relations}

    w1, w2, w3, w4 = weights

    def features(state):
        """返回四个原始特征，便于调试/解释。"""
        d = dist.get(state.entity)
        if d is None:
            d = dist_cap
        type_penalty = 0.0 if graph.type_of(state.entity) in goal_types else 1.0
        hub = graph.degree(state.entity) / max_degree

        rel = state.last_relation
        if rel is None:
            rel_penalty = 0.5
        else:
            probs = rel_dist.get(rel, {})
            match = sum(probs.get(t, 0.0) for t in goal_types) / max(len(goal_types), 1)
            rel_penalty = 1.0 - match
        return d, type_penalty, hub, rel_penalty

    def h(state):
        if state.entity in goals:     # 目标节点 h=0，保证「w1=1 其余为 0」时可采纳
            return 0.0
        d, type_penalty, hub, rel_penalty = features(state)
        return w1 * d + w2 * type_penalty + w3 * hub + w4 * rel_penalty

    h.weights = weights
    h.features = features
    h.goals = goals
    return h
