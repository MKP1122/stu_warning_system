# -*- coding: utf-8 -*-
"""
==========================================================================
R7 阶段自检：搜索树可视化案例 + 失败案例分析
==========================================================================
一条命令产出 R7 的两类输出物，**不生成报告文件、不写日志、不触网**：

  1. 5 级预警贯通检查（加橙级后的回归，反事实样例三法都判 ORANGE）
  2. 搜索树可视化案例 → viz/cases/*.svg
       case1  BFS 盲搜 vs A* 固定 h（Q8，展示启发式剪枝）
       case2  A*(h=0) vs A*(固定 h)（Q1，逐节点 f=g+h 与扩展顺序）
       case3  MCTS 树（Q8，budget=14，N / W / UCB 与 rollout）
       case4  失败案例路径对照（干净链 / 编造边 / 自环链的可信度）
  3. 失败案例分析（R6.7 的 F1~F4 + 偏差 + 口径风险，控制台打印）

用法：python run_r7.py
"""

import contextlib
import io
import os
import sys
import xml.etree.ElementTree as ET

from eval import failure_cases as FC
from eval import metrics as M
from search.astar import search as astar_search
from search.bfs import search as bfs_search
from search.graph import build_knowledge_graph
from search.heuristic import DEFAULT_WEIGHTS, make_h
from search.mcts import search as mcts_search
from viz.search_tree_viz import (TreeRecorder, render_path_compare_svg,
                                 render_side_by_side, render_svg, write_svg)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "viz", "cases")


# --------------------------------------------------------------------------
# 1. 5 级预警贯通检查（加橙级）
# --------------------------------------------------------------------------
def check_five_levels():
    """原 5 人结论不变 + 反事实样例三法都能判出橙级。"""
    from data.bayesian import BAYESIAN_TRAINING_RECORDS
    from data.students import STUDENTS
    from data.warnings import LEVEL_ORDER, ORANGE_EXAMPLE
    from bayesian_network import discretize, infer, learn_parameters
    from resolution_engine import classify_profile, run_resolution_inference
    from uncertainty_reasoning import (absence_mass, combine_all, credit_mass,
                                       decide_level, failed_mass, gpa_mass,
                                       pignistic, trend_mass)

    def ds_level(s):
        c = combine_all([
            gpa_mass(s["gpa"])[0], absence_mass(s["absence_rate"])[0],
            failed_mass(s["failed_courses"], s["failed_credits"])[0],
            trend_mass(s["trend"], s["failed_courses"])[0],
            credit_mass(s["failed_courses"], s["failed_credits"])[0],
        ])
        return decide_level(pignistic(c))

    prior, likelihood, n = learn_parameters(BAYESIAN_TRAINING_RECORDS)

    def bn_level(s):
        return infer(prior, likelihood, discretize(s))[3]

    with contextlib.redirect_stdout(io.StringIO()):
        res = run_resolution_inference()

    expect_res = {"2023001": "NORMAL", "2023002": "RED", "2023003": "RED",
                  "2023004": "YELLOW", "2023005": "NORMAL"}
    expect_ds = dict(expect_res, **{"2023002": "YELLOW", "2023004": "BLUE"})
    rows = []
    for sid, s in STUDENTS.items():
        r, d, b = res[sid]["level"], ds_level(s), bn_level(s)
        rows.append((s["name"], r, d, b))
        assert r == expect_res[sid] and b == expect_res[sid], \
            "%s 归结/BN 结论被改坏：%s / %s" % (sid, r, b)
        assert d == expect_ds[sid], "%s D-S 结论被改坏：%s" % (sid, d)

    o = ORANGE_EXAMPLE
    orange = (classify_profile(o), ds_level(o), bn_level(o))
    assert orange == ("ORANGE", "ORANGE", "ORANGE"), \
        "橙级反事实样例未能三法贯通：%s" % (orange,)

    print("=" * 78)
    print("① 5 级预警贯通检查（加橙级回归）")
    print("=" * 78)
    print("  等级顺序：%s ｜ BN 训练样本 %d 条" % (" > ".join(LEVEL_ORDER), n))
    print("  %-6s %-8s %-8s %-8s" % ("姓名", "归结", "D-S", "BN"))
    for name, r, d, b in rows:
        print("  %-6s %-8s %-8s %-8s" % (name, r, d, b))
    print("  原 5 人三法结论与历史一致（3/5 全一致，李四/赵六为既有分歧）")
    print("  反事实橙级样例（挂 1 门 6 学分课、GPA 2.6、缺勤 8%、趋势平稳）：")
    print("    归结=%s ｜ D-S=%s ｜ BN=%s  ← 三法都能判出橙级" % orange)
    print()


# --------------------------------------------------------------------------
# 2. 搜索树可视化案例
# --------------------------------------------------------------------------
def _typed(p):
    return tuple(p["relations"]), p["hops_typed"]


def _save(name, svg):
    ET.fromstring(svg)                       # SVG 必须是合法 XML
    path = os.path.join(OUT_DIR, name)
    write_svg(path, svg)
    return path


def build_visual_cases(graph, problems):
    os.makedirs(OUT_DIR, exist_ok=True)
    made = []

    # --- case1：Q8 盲搜 vs 启发式（剪枝效果最明显的一题） ---
    p8 = problems[7]
    rel8, hops8 = _typed(p8)
    t_bfs = TreeRecorder("case1-A  BFS 盲搜（Q8 · typed 4 跳）", "BFS",
                         "按层扩展，无启发值；被 visited 剪掉的后继画成灰色虚线框")
    r_bfs = bfs_search(p8["start"], p8["goals"], graph, hops=hops8,
                       relations=rel8, trace=t_bfs)
    t_astar = TreeRecorder("case1-B  A* 固定 h（Q8 · typed 4 跳）", "A*",
                           "节点内 f=g+h；h 来自反向 BFS 距离 + 类型/枢纽/关系惩罚")
    h8 = make_h(graph, p8["goals"], DEFAULT_WEIGHTS)
    r_astar = astar_search(p8["start"], p8["goals"], graph, h=h8,
                           hops=hops8, relations=rel8, trace=t_astar)
    path = _save("case1_bfs_vs_astar_q8.svg",
                 render_side_by_side([t_bfs, t_astar]))
    made.append((path, "BFS 扩展 %d → A* 扩展 %d（少 %d 个）｜两树节点 %d / %d"
                 % (r_bfs[2]["expanded"], r_astar[2]["expanded"],
                    r_bfs[2]["expanded"] - r_astar[2]["expanded"],
                    len(t_bfs.nodes), len(t_astar.nodes))))

    # --- case2：Q1 逐节点 f=g+h 与扩展顺序（小树，适合细看） ---
    p1 = problems[0]
    rel1, hops1 = _typed(p1)
    t_blind = TreeRecorder("case2-A  A*(h=0) 盲搜（Q1）", "A*(h=0)",
                           "h=0 ⇒ f=g，等价于一致代价搜索；#n = 出堆顺序")
    r_blind = astar_search(p1["start"], p1["goals"], graph, h=None,
                           hops=hops1, relations=rel1, trace=t_blind)
    t_h = TreeRecorder("case2-B  A*(固定 h)（Q1）", "A*",
                       "f=g+h 把前沿朝目标推进；h 让同层候选重新排序")
    h1 = make_h(graph, p1["goals"], DEFAULT_WEIGHTS)
    r_h = astar_search(p1["start"], p1["goals"], graph, h=h1,
                       hops=hops1, relations=rel1, trace=t_h)
    path = _save("case2_astar_fgh_q1.svg",
                 render_side_by_side([t_blind, t_h]))
    made.append((path, "盲搜扩展 %d → 固定 h 扩展 %d｜两树节点 %d / %d"
                 % (r_blind[2]["expanded"], r_h[2]["expanded"],
                    len(t_blind.nodes), len(t_h.nodes))))

    # --- case3：MCTS 树（N / W / UCB） ---
    t_mcts = TreeRecorder("case3  MCTS 搜索树（Q8 · seed=42 · 14 次模拟）",
                          "MCTS",
                          "stop_on_success=False 以展示完整树；N=访问次数 W=累计奖励")
    r_mcts = mcts_search(p8["start"], p8["goals"], graph, hops=hops8,
                         relations=rel8, budget=14, seed=42,
                         stop_on_success=False, trace=t_mcts)
    path = _save("case3_mcts_tree_q8.svg", render_svg(t_mcts))
    made.append((path, "模拟 %d 次｜树节点 %d｜rollout %d 步｜命中=%s"
                 % (r_mcts[2]["simulations"], r_mcts[2]["expanded"],
                    r_mcts[2]["rollout_steps"], r_mcts[0])))

    assert r_bfs[0] and r_astar[0] and r_blind[0] and r_h[0] and r_mcts[0], \
        "可视化案例里出现未命中的搜索"
    return made


def build_failure_visual(cases):
    data = FC.visual_cases(cases)
    svg = render_path_compare_svg(data)
    path = _save("case4_failure_paths.svg", svg)
    return path, "干净链 %.3f ｜ 编造边 %.3f ｜ 自环链 %.3f（均为 D-S 综合可信度）" % (
        data[0]["credibility"], data[1]["credibility"], data[2]["credibility"])


# --------------------------------------------------------------------------
# 3. 主流程
# --------------------------------------------------------------------------
def main():
    graph = build_knowledge_graph()
    problems = M.load_problems()

    check_five_levels()

    print("=" * 78)
    print("② 搜索树可视化案例（真实内核 trace → SVG）")
    print("=" * 78)
    made = build_visual_cases(graph, problems)
    cases = FC.collect_cases(graph)
    fpath, fdesc = build_failure_visual(cases)
    made.append((fpath, fdesc))
    for path, desc in made:
        print("  %s" % os.path.relpath(path, ROOT))
        print("      %s" % desc)
    print()

    # 断言：案例字段齐全 + 四类失效都有可判定证据
    need = ("case_id", "qa_id", "algorithm", "kind", "title", "symptom",
            "evidence", "root_cause", "action", "reproducible", "seed", "command")
    for c in cases:
        for k in need:
            assert c.get(k) is not None, "%s 缺字段 %s" % (c["case_id"], k)
    for kind in ("F1", "F2", "F3", "F4"):
        assert any(c["kind"] == kind for c in cases), "缺少 %s 类案例" % kind
    assert len(cases) >= 8 and len(made) == 4

    print(FC.render_text(cases))
    print()
    print("=" * 78)
    print("[OK] R7 完成：5 级回归通过；4 个 SVG 案例已生成且 XML 合法；"
          "%d 条失败/偏差案例全部带现算证据" % len(cases))
    print("     输出目录：%s（无报告文件、无日志、0 token）" % OUT_DIR)
    print("=" * 78)


if __name__ == "__main__":
    main()
