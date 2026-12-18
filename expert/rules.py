# -*- coding: utf-8 -*-
"""
==========================================================================
第 4 步：轻量专家规则（意图识别）
==========================================================================
用正则与领域先验把问题归到题型（A~F），并给出后续图扩展要用的先验：
期望片段类型、关系序列、跳数预算、可推等级。不调模型、不查数据。

规则来源是领域里确定无疑的结构性事实（问的是画像、案例、条款还是
课程结构），因此可以硬编码；改口径只需改这里的正则与映射。
"""

import re


# ==========================================================================
# 第 4 步：意图识别（qtype / 关系序列 / 跳数 / 期望片段类型 / 可推等级）
# ==========================================================================
_SID_RE = re.compile(r"P-[0-9a-f]{10}")


def predict_levels(question, doc_by_id=None):
    """
    只从问题本身推等级，不读 gold。

    - F 类「档案调整为…」与 D 类「X 为 a 与 b」：解析题面前提后用规则引擎判级；
    - A/C 类带学号：取该生画像卡字段判级。
    这是意图定向扩展的先验输入，也是重排「等级命中」特征的来源。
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
