# -*- coding: utf-8 -*-
"""
==========================================================================
R5-2 轻量专家规则：对高风险推理分支做硬约束
==========================================================================
作业要求 4 的「规则专家系统」一侧：把领域里确定无疑的结构性先验写成
规则，在搜索展开时挡住高风险分支，与学习评估器、启发式搜索共同组成
「规则专家 + 学习评估器 + 启发搜索」混合架构。

规则来源只用图谱 / 学生档案可判定事实（用 STUDENTS 数据自包含推导，
不依赖任何推理引擎）：成绩 / 占位等属性节点是死端，不应再扩展；
学生档案的风险档位只作为先验权重，不参与答案判定。

两类约束（供 search 层调用）：
  • 硬约束 allow(state, action, graph) -> bool
      成绩 / 占位 等属性节点是死端，不应再扩展；可扩展为更严格的语义
      合法性检查（如「学生不能先修于人」）。返回 False 即剪枝该动作。
  • 软优先级 priority(state, action, graph) -> float（0~1，越大越优先）
      枢纽降权：出度越大的实体越像中转站，越不像答案，优先级越低；
      用专家「经验先验」引导 MCTS 的 rollout 加权选择、或 A* 的次级排序。

search 层只注入 ExpertPolicy 实例（鸭子类型），本模块不依赖 search 包。
"""

import os
import re
import sys

# 允许 `python expert/rules.py` 单独跑 demo（与作为包被 import 时行为一致）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.students import KG_QA_STAR, KG_QA_STAR_NAME, STUDENTS
from data.warnings import (LEVEL_CN as RISK_CN,
                           LEVEL_SEVERITY as RISK_ORDER,
                           orange_risk)


def _risk_level_of(sid):
    """由学生档案的规则条件推导风险档位，仅作专家先验收权重。"""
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


# ==========================================================================
# 第 4 步：意图识别（qtype / 关系序列 / 跳数 / 期望片段类型 / 可推等级）
# ==========================================================================
_SID_RE = re.compile(r"P-[0-9a-f]{10}")


def predict_levels(question, doc_by_id=None):
    """
    只从问题本身推等级，不读 gold。

    - F 类「档案调整为…」与 D 类「X 为 a 与 b」：解析题面前提后用规则引擎判级；
    - A/C 类带学号：取该生画像卡字段判级。
    这是 A* 意图先验的输入，也是重排「等级命中」特征的来源。
    """
    from llm.generator import _parse_stated_profile, _vary_pair
    from resolution_engine import classify_profile

    levels = []
    profile = _parse_stated_profile(question)
    if profile is not None:
        if profile.get("gpa") is not None:
            levels.append(classify_profile(profile))
        vary = _vary_pair(question)
        if vary:
            field, _word, _fmt, first, second = vary
            for value in (first, second):
                levels.append(classify_profile(dict(profile, **{field: value})))

    sid = _SID_RE.search(question)
    if sid and doc_by_id:
        doc = doc_by_id.get("profile_%s" % sid.group(0))
        if doc:
            levels.append(classify_profile(doc.get("fields") or {}))

    out = []
    for level in levels:
        if level and level not in out:
            out.append(level)
    return out


def classify_intent(question, doc_by_id=None):
    """
    轻量意图识别：题型、期望关系、跳数预算、期望片段类型。

    只做正则级判断，不调模型；返回值直接喂给 `DocGraph.collect()` 做定向扩展。
    """
    q = question or ""
    levels = predict_levels(q, doc_by_id)

    if re.search(r"分别判|从哪一级|改成", q):
        qtype, types, relations, hops = "D", {"rule"}, {"判级", "判定"}, 2
    elif "档案调整为" in q or "等级应为" in q:
        qtype, types, relations, hops = "F", {"profile", "rule"}, {"判级", "依据", "判定"}, 2
    elif re.search(r"为什么|为何|怎么判", q):
        qtype, types, relations, hops = "C", {"profile", "case", "rule"}, {"判级", "依据", "判定"}, 3
    elif "规定的内容" in q or "条款" in q:
        qtype, types, relations, hops = "B", {"rule"}, {"属于类别"}, 1
    elif _SID_RE.search(q):
        qtype, types, relations, hops = "A", {"profile"}, {"选修"}, 1
    elif re.search(r"先修|prerequisite|学分|credit|开课专业|offered by|"
                   r"属于哪门课程|belong to|开设哪些课程|授课|teach", q, re.I):
        qtype, types, relations, hops = "E", {"program"}, {"先修", "授课教师", "所属专业",
                                                        "包含知识点", "开设"}, 2
    else:
        qtype, types, relations, hops = "C", {"profile", "case", "rule"}, {"判级", "依据"}, 2
    return {"qtype": qtype, "types": types, "relations": relations,
            "hops": hops, "levels": levels}


def demo():
    from search.graph import build_knowledge_graph
    graph = build_knowledge_graph()
    print("专家先验（风险档位，4424 名真实学生中抽样 10 条）：")
    for sid, lvl in list(STUDENT_RISK.items())[:10]:
        print("  %s %s -> %s" % (sid, STUDENTS[sid]["name"], RISK_CN[lvl]))
    policy = build_policy(graph)
    # 演示硬约束：构造一个到「成绩」节点的动作（起点用图谱里的示例学生）
    from search.state import initial_state
    st = initial_state(KG_QA_STAR, 4)
    fake_action = ("成绩", type("S", (), {"entity": "高等数学:95"})())
    print("到「成绩」死端动作是否被允许：", policy.allow(st, fake_action, graph))
    print("枢纽降权示例（QA 锚点学生出度大）：%.2f"
          % policy.priority(st, ("选修", type("S", (), {"entity": KG_QA_STAR_NAME})()), graph))


if __name__ == "__main__":
    demo()
