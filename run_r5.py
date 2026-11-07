# -*- coding: utf-8 -*-
"""
==========================================================================
R5 自检与融合演示（不依赖 Flask，直接命令行跑）
==========================================================================
验证两件事：
  1. R5 两个组件本身工作正常：
     ml.PathValueBN  —— 贝叶斯路径价值评估器（复用 BN 拉普拉斯平滑）
     expert.ExpertPolicy —— 预警规则转搜索剪枝/降权
  2. R5 能干净地注入 R2 的搜索内核，且不破坏 R2/R3 的正确性断言：
     • A* 增加 value_net 参数（仅作 f 相等时的 tie-break）
     • MCTS 增加 policy 参数（硬剪枝属性死端）

对比：原 A*/MCTS  vs  注入 R5 后的 A*(价值引导)/MCTS(专家剪枝)
断言：10 条 typed QA 全部命中；MCTS 同种子 + 同 policy 可复现。

用法：cd student_warning_system && python run_r5.py
"""

import unicodedata

from data.qa import QA_SET
from search.graph import build_knowledge_graph
from search.bfs import search as bfs_search
from search.astar import search as astar_search
from search.mcts import search as mcts_search
from search.heuristic import DEFAULT_WEIGHTS, make_h
from ml.path_value_clf import PathValueBN
from expert.rules import build_policy, STUDENT_RISK, RISK_CN


# ----------------------------- 表格对齐 -----------------------------
def _width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
               for ch in str(text))


def pad(text, width):
    text = str(text)
    return text + " " * max(width - _width(text), 0)


def rule(char="=", width=96):
    return char * width


def title(text):
    print("\n" + rule())
    print(text)
    print(rule())


# ----------------------------- QA → 问题 -----------------------------
def relations_of(qa):
    edges = list(qa["path"])
    goals = set(qa["goal"])
    chain = []
    current = qa["start"]
    guard = 0
    while current not in goals and guard <= len(edges):
        guard += 1
        edge = next((e for e in edges if e[0] == current), None)
        if edge is None:
            return None
        chain.append(edge[1])
        current = edge[2]
    return tuple(chain)


def build_problems():
    problems = []
    for qa in QA_SET:
        problems.append({
            "qa": qa,
            "start": qa["start"],
            "goals": list(qa["goal"]),
            "relations": relations_of(qa),
            "hops_typed": len(relations_of(qa)) if relations_of(qa) else qa["hops"],
        })
    return problems


# ----------------------------- 主流程 -----------------------------
def main():
    graph = build_knowledge_graph()
    problems = build_problems()
    typed = [p for p in problems if p["relations"]]

    clf = PathValueBN(graph).fit(QA_SET, graph)
    policy = build_policy(graph)

    # -------- R5 组件自检 --------
    title("【R5】组件自检")
    print("PathValueBN：", clf.summary())
    risk_str = "  ".join("%s=%s(%s)" % (sid, STUDENTS_name(sid), RISK_CN[l])
                         for sid, l in STUDENT_RISK.items())
    print("学生风险表（与三法一致）：", risk_str)

    # 价值评估示例：标准路径 vs 一条偏离路径
    qa = QA_SET[7]  # Q8
    std = qa["path"]
    p_std = clf.score_path(std, graph)
    # 偏离路径：把第二跳改错方向（仍是合法先修链，但偏离目标），
    # 它本身就是一条有效的推理链，价值也会偏高——这正是 BN 评估的局限：
    # 只用了浅层结构特征，没编码「末端是否命中目标」。
    dev = [std[0], ("机器学习", "先修", "线性代数"), ("线性代数", "先修", "高等数学")]
    p_dev = clf.score_path(dev, graph)
    print("价值评估：标准路径 P(SUCCESS)=%.3f  偏离链(仍合法) P=%.3f"
          % (p_std, p_dev))

    # 宏观区分度：正例(标准路径前缀) vs 负例(随机游走偏离) 的平均成功概率
    samples = clf.collect_training_samples(QA_SET, graph, n_walks=6)
    pos_p = [clf.prob_of_features(s) for s in samples if s["level"] == "SUCCESS"]
    neg_p = [clf.prob_of_features(s) for s in samples if s["level"] == "FAIL"]
    pos_mean, neg_mean = sum(pos_p) / len(pos_p), sum(neg_p) / len(neg_p)
    print("宏观区分度：正例均值 %.3f  vs  负例均值 %.3f"
          % (pos_mean, neg_mean))
    assert pos_mean > neg_mean, "正例平均价值应高于负例"

    # 专家剪枝示例
    from search.state import initial_state
    st = initial_state("2023005", 4)
    # 取一个真实存在的「成绩」类型实体来构造死端动作
    grade_entity = next((e for e in graph.entities
                        if graph.type_of(e) == "成绩"), "高等数学:95")
    dead = ("成绩", type("S", (), {"entity": grade_entity})())
    print("专家硬约束：到「成绩」死端动作 allow =", policy.allow(st, dead, graph))
    assert policy.allow(st, dead, graph) is False

    # -------- A* 对比：原 vs R5 价值引导 --------
    title("【R5 → A*】原 A* vs A*(value_net 价值引导)")
    print(pad("题号", 6) + pad("跳数", 6) + pad("A*原 长/扩", 14)
          + pad("A*R5 长/扩", 14) + pad("A*R5 价值引导差", 18))
    print(rule("-", 96))

    avg_exp_base, avg_exp_r5 = [], []
    for p in typed:
        h = make_h(graph, p["goals"], DEFAULT_WEIGHTS)
        f_found, f_path, f_st = astar_search(
            p["start"], p["goals"], graph, h=h, hops=p["hops_typed"],
            relations=p["relations"])
        r_found, r_path, r_st = astar_search(
            p["start"], p["goals"], graph, h=h, hops=p["hops_typed"],
            relations=p["relations"], value_net=clf)
        avg_exp_base.append(f_st["expanded"])
        avg_exp_r5.append(r_st["expanded"])
        delta = r_st["expanded"] - f_st["expanded"]
        print(pad(p["qa"]["id"], 6) + pad(p["hops_typed"], 6)
              + pad("%d/%d" % (len(f_path), f_st["expanded"]), 14)
              + pad("%d/%d" % (len(r_path), r_st["expanded"]), 14)
              + pad("%+d" % delta, 18))
        assert r_found and len(r_path) <= p["hops_typed"]
    print(rule("-", 96))
    print("平均扩展：原 A* %.2f  |  R5-A* %.2f  ⇒  价值引导%s"
          % (sum(avg_exp_base)/len(avg_exp_base),
             sum(avg_exp_r5)/len(avg_exp_r5),
             "减少了无效扩展" if sum(avg_exp_r5) < sum(avg_exp_base) else
             "在该强约束下影响有限"))

    # -------- MCTS 对比：原 vs R5 专家剪枝 --------
    title("【R5 → MCTS】原 MCTS vs MCTS(policy 专家剪枝)")
    print(pad("题号", 6) + pad("跳数", 6) + pad("MCTS原 模拟/扩", 16)
          + pad("MCTS-R5 模拟/扩", 18))
    print(rule("-", 96))

    avg_sim_base, avg_sim_r5 = [], []
    for p in typed:
        m1 = mcts_search(p["start"], p["goals"], graph, hops=p["hops_typed"],
                         relations=p["relations"], budget=200, seed=42)
        m2 = mcts_search(p["start"], p["goals"], graph, hops=p["hops_typed"],
                         relations=p["relations"], budget=200, seed=42,
                         policy=policy)
        avg_sim_base.append(m1[2]["simulations"])
        avg_sim_r5.append(m2[2]["simulations"])
        print(pad(p["qa"]["id"], 6) + pad(p["hops_typed"], 6)
              + pad("%d/%d" % (m1[2]["simulations"], m1[2]["expanded"]), 16)
              + pad("%d/%d" % (m2[2]["simulations"], m2[2]["expanded"]), 18))
        assert m2[0] and len(m2[1]) <= p["hops_typed"]
    print(rule("-", 96))
    print("平均模拟：原 MCTS %.2f  |  R5-MCTS %.2f"
          % (sum(avg_sim_base)/len(avg_sim_base),
             sum(avg_sim_r5)/len(avg_sim_r5)))

    # -------- 正确性 / 可复现断言 --------
    title("【断言】R5 接入后不破坏 R2/R3")
    failures = []
    # 同种子 + 同 policy 可复现
    a = mcts_search("2023005", ["数据结构"], graph, hops=4,
                    relations=("选修", "先修", "先修", "先修"),
                    budget=200, seed=7, policy=policy)
    b = mcts_search("2023005", ["数据结构"], graph, hops=4,
                    relations=("选修", "先修", "先修", "先修"),
                    budget=200, seed=7, policy=policy)
    if a[1] != b[1]:
        failures.append("MCTS + policy 同种子结果不一致")
    if failures:
        print("[FAIL]")
        for it in failures:
            print("  -", it)
        import sys as _s
        _s.exit(1)
    print("[OK] A*/MCTS 全部命中；价值引导与专家剪枝注入成功；"
          "MCTS+policy 同种子可复现；R5 模块装配正常。")


def STUDENTS_name(sid):
    from data.students import STUDENTS
    return STUDENTS[sid]["name"]


if __name__ == "__main__":
    main()
