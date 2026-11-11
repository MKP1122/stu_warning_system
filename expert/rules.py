# -*- coding: utf-8 -*-
"""
==========================================================================
R5-2 专家规则（融合点 4：预警规则转搜索剪枝 / 降权）
==========================================================================
复用原三法（归结 / D-S / 贝叶斯）的预警结论，将其转成搜索时的约束，
落地「规则专家 + 学习评估器 + 启发搜索」混合架构。

预警结论（与 resolution_engine / uncertainty_reasoning / bayesian_network
五级口径一致，这里用 STUDENTS 数据自包含推导，避免重型 import）：
    红   RED    : 李四(2023002)、王五(2023003)
    橙   ORANGE : 5 名示例学生中暂无（反事实样例见 data/warnings.py）
    黄   YELLOW : 赵六(2023004)
    正常 NORMAL : 张三(2023001)、钱七(2023005)

两类约束（供 search 层调用）：
  • 硬约束 allow(state, action, graph) -> bool
      成绩 / 占位 等属性节点是死端，不应再扩展；可扩展为更严格的语义
      合法性检查（如「学生不能先修于人」）。返回 False 即剪枝该动作。
  • 软优先级 priority(state, action, graph) -> float（0~1，越大越优先）
      枢纽降权：出度越大的实体越像中转站，越不像答案，优先级越低；
      用专家「经验先验」引导 MCTS 的 rollout 加权选择、或 A* 的次级排序。

search 层只注入 ExpertPolicy 实例（鸭子类型），本模块不依赖 search 包。
"""

from data.students import STUDENTS
from data.warnings import (LEVEL_CN as RISK_CN,
                           LEVEL_SEVERITY as RISK_ORDER,
                           orange_risk)


def _risk_level_of(sid):
    """用与三法一致的规则推导学生风险等级（5 级）。"""
    s = STUDENTS.get(sid)
    if s is None:
        return "NORMAL"
    if s["failed_courses"] >= 2 or s["gpa"] <= 1.0:
        return "RED"
    if orange_risk(s):
        return "ORANGE"
    if s["failed_courses"] >= 1 or s["absence_rate"] > 0.20:
        return "YELLOW"
    return "NORMAL"


# 静态风险表（构造时一次性算好，便于审计/对照）
STUDENT_RISK = {sid: _risk_level_of(sid) for sid in STUDENTS}

# 不应再扩展出去的尾实体类型（属性死端）
DEADEND_TYPES = ("成绩", "占位")


class ExpertPolicy:
    """专家规则策略：硬剪枝 + 软优先级。"""

    def __init__(self, graph=None, max_degree=1, risk_table=None):
        self.graph = graph
        self.max_degree = max(max_degree, 1)
        self.risk_table = risk_table or STUDENT_RISK

    def allow(self, state, action, graph=None):
        """硬约束：剪掉属性死端等无效动作。action = (relation, next_state)。"""
        graph = graph or self.graph
        _rel, nxt = action
        if graph is not None and graph.type_of(nxt.entity) in DEADEND_TYPES:
            return False
        return True

    def priority(self, state, action, graph=None):
        """
        软优先级（0~1，越大越值得优先探索）。
        枢纽降权：尾实体出度占比越高，优先级越低；其余经专家先验取中性值。
        """
        graph = graph or self.graph
        _rel, nxt = action
        if graph is None:
            return 0.5
        hub = graph.degree(nxt.entity) / self.max_degree
        # 出度越大越不像答案：priority 随 hub 下降
        return 1.0 - 0.6 * hub

    def risk_of(self, sid):
        return self.risk_table.get(sid, "NORMAL")


def build_policy(graph):
    """由图谱构造一个绑定了图统计的 ExpertPolicy（max_degree 取全局最大出度）。"""
    return ExpertPolicy(graph=graph, max_degree=getattr(graph, "max_degree", 1))


def demo():
    from search.graph import build_knowledge_graph
    graph = build_knowledge_graph()
    print("学生风险表（与三法一致）：")
    for sid, lvl in STUDENT_RISK.items():
        print("  %s %s -> %s" % (sid, STUDENTS[sid]["name"], RISK_CN[lvl]))
    policy = build_policy(graph)
    # 演示硬约束：构造一个到「成绩」节点的动作
    from search.state import initial_state
    st = initial_state("2023005", 4)
    fake_action = ("成绩", type("S", (), {"entity": "高等数学:95"})())
    print("到「成绩」死端动作是否被允许：", policy.allow(st, fake_action, graph))
    print("枢纽降权示例（钱七节点出度大）：%.2f"
          % policy.priority(st, ("选修", type("S", (), {"entity": "钱七"})()), graph))


if __name__ == "__main__":
    demo()
