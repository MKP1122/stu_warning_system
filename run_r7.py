# -*- coding: utf-8 -*-
"""
==========================================================================
R7 阶段自检：搜索树可视化样例 + 失败案例分析
==========================================================================
一条命令产出作业要求 6 的两类输出物，**不写日志、不触网、不生成报告文件**：

  1. 搜索树可视化样例 → viz/cases/*.svg
       case1  BFS 盲搜 vs A* 固定 h（Q8，展示启发式剪枝）
       case2  A*(h=0) vs A*(固定 h)（Q1，逐节点 f=g+h 与扩展顺序）
       case3  MCTS 树（Q8，budget=14，N / W / UCB 与 rollout）
       case4  失败案例路径对照（干净链 / 编造边 / 自环链的可信度）
  2. 失败案例分析（F1~F4 + 偏差 + 口径风险，控制台打印）

用法：python run_r7.py
"""

import os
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
# 1. 搜索树可视化案例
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
# 2. 主流程
# --------------------------------------------------------------------------
def main():
    graph = build_knowledge_graph()
    problems = M.load_problems()

    print("=" * 78)
    print("① 搜索树可视化案例（真实内核 trace → SVG）")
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
    print("[OK] R7 完成：4 个搜索树 SVG 样例已生成且 XML 合法；"
          "%d 条失败/偏差案例全部带现算证据" % len(cases))
    print("     输出目录：%s（无日志、无报告文件、0 token）" % OUT_DIR)
    print("=" * 78)


if __name__ == "__main__":
    main()
