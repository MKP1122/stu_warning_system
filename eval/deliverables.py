# -*- coding: utf-8 -*-
"""
==========================================================================
交付物汇总层：/kg 演示页所用的同一份实验数据
==========================================================================
职责边界
--------
• 只消费实验模块与既有函数，**不修改、不重写任何推理或实验口径**：
  实验数字直接来自 `experiments.collect_silent()`（它内部调用 experiments.main()），
  失败案例来自 `eval/failure_cases.collect_cases()`。
• 只负责一件输出：/kg 演示页所需的结构化数据 dict。
• 不生成实验报告文件（实验报告由 generate_deliverables.py 产出）。

复用口径
--------
experiments.py 的 main(quick, live) 与 collect_silent() 是本模块唯一的数字来源，
保证 /kg 页面与 `python experiments.py` 控制台逐位一致，不重写任何实验口径。
"""

import os
from collections import Counter
from functools import lru_cache

from experiments import collect_silent
from eval import failure_cases as FC
from eval import metrics as M
from eval import report as R

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES_DIR = os.path.join(ROOT, "viz", "cases")

# 4 个搜索树 / 失败路径可视化案例（由 generate_deliverables.py 生成）
SVG_CASES = [
    ("case1_bfs_vs_astar_q8.svg", "BFS 盲搜 vs A* 固定 h（Q8，4 跳）",
     "灰虚线框为被剪掉的后继，红边为解路径；上下对照看启发式少扩展了哪些分支"),
    ("case2_astar_fgh_q1.svg", "A*(h=0) vs A*(固定 h)（Q1）",
     "逐节点标注 f=g+h 与 #n 出堆顺序，展示 h 如何改变前沿排序"),
    ("case3_mcts_tree_q8.svg", "MCTS 搜索树（Q8，14 次模拟）",
     "节点标 N / W / UCB，红边为命中链在树内的前缀"),
    ("case4_failure_paths.svg", "干净链 / 编造边 / 自环链可信度对照",
     "失败案例 F2「假稳」的可视化：编造边链可信度最高却不可达"),
]

# 任务要求 → 实现落点（/kg 首页任务对照表）
REQUIREMENT_ROWS = [
    ("1", "领域图谱 + 2~4 跳问答", "data/kg.py、data/qa.py", "data/kg.py（构图）", "已完成"),
    ("2", "状态空间建模 + BFS / A* / MCTS", "search/state.py、graph.py、bfs.py、astar.py、mcts.py", "search/*（内核）", "已完成"),
    ("3", "启发函数 h(n) + 遗传算法优化", "search/heuristic.py、optimize/ga.py", "optimize/ga.py（GA）", "已完成"),
    ("4", "LLM 动作合法性 / 路径 reward / 自然语言解释（只给节点评估值）", "llm/assist.py（D-S 融合 + 符号硬校验）", "llm/assist.py", "已完成"),
    ("5", "ML 路径价值分类器 + 专家规则混合架构", "ml/path_value_clf.py、expert/rules.py", "ml/path_value_clf.py、expert/rules.py", "已完成"),
    ("6", "对比实验与四指标分析", "eval/metrics.py、eval/report.py", "experiments.py", "已完成"),
    ("7", "搜索树可视化 + 失败案例分析", "viz/search_tree_viz.py、eval/failure_cases.py", "generate_deliverables.py", "已完成"),
    ("8", "代码 / Web 演示页 / 可视化 / 失败案例交付", "eval/deliverables.py、app.py 的 /kg", "app.py（/kg 演示）", "已完成"),
]


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _clean(text):
    """去掉分析文字里的 Markdown 加粗符号，方便页面直接展示纯文本。"""
    return str(text).replace("**", "")


def _num(x, nd=2):
    return "—" if x is None else ("%.*f" % (nd, x))


def _pct(x):
    return "—" if x is None else "%.0f%%" % (x * 100.0)


def _pct1(x):
    return "—" if x is None else "%.1f%%" % (x * 100.0)


def _one_line(text, limit=None):
    """案例卡片里的长文本压成一行，避免撑破表格布局。"""
    s = " ".join(_clean(text).split())
    return s[:limit] if limit else s


# --------------------------------------------------------------------------
# 结构化数据（app.py 的 /kg 页面共用，进程内缓存一次）
# --------------------------------------------------------------------------
@lru_cache(maxsize=2)
def build_dashboard(quick=False):
    """
    跑一遍全量实验并汇总交付物数据。默认离线 mock、0 token、结果可复现。
    返回 dict；同一个进程内多次调用命中缓存（/kg 页面首次访问后不再重算）。
    """
    result = collect_silent(quick=quick, live=False)
    data, rpt = result["data"], result["report"]
    graph = M.get_graph()
    problems = M.load_problems()

    main_sum = {k: M.summarize(v) for k, v in data["main"].items()}
    blind = main_sum["astar_blind"]["avg_expanded"]

    # ---- 四指标主对比表 ----
    main_rows = []
    for key, s in main_sum.items():
        sims = s.get("simulations")
        rel = (s["avg_expanded"] / blind) if blind else None
        main_rows.append([
            R.LABELS.get(key, key),
            _num(s["avg_expanded"]),
            "—" if sims else _pct(rel),
            _num(s["avg_steps"], 1),
            _pct(s["success_rate"]),
            _pct(s["exact_rate"]),
            _num(s["avg_overlap"], 2),
            _num(s["avg_work"], 1),
            ("模拟 %s [%s~%s]" % (_num(sims["mean"]), sims["min"], sims["max"]))
            if sims else "",
        ])

    # ---- 启发式消融 ----
    ablation_rows = []
    for name, rows in data["ablation"].items():
        s = M.summarize(rows)
        ablation_rows.append([name, _num(s["avg_expanded"]),
                              _pct(s["success_rate"]), _pct(s["exact_rate"])])

    # ---- GA 对照 ----
    ga = data["ga"]
    ft, gt = ga["fixed_train"], ga["train"]
    fv, gv = ga["fixed_val"], ga["val"]
    judged = rpt["parts"]["part2"]["证据"]["judgement"]
    ga_rows = [
        ["训练 Q1~Q7", _num(ft["avg_expanded"]), _num(gt["avg_expanded"])],
        ["留出 Q8~Q10", _num(fv["avg_expanded"]), _num(gv["avg_expanded"])],
        ["全部 10 题", _num(data["all"]["fixed"]["avg_expanded"]),
         _num(data["all"]["ga"]["avg_expanded"])],
    ]

    # ---- LLM 抗幻觉 / 路径区分度 ----
    fusion_rows = [[f["fusion"], _num(f["clean"], 3), _num(f["hallucinated"], 3),
                    _num(f["drop"], 3), _num(f["ignorance"], 3)]
                   for f in data["llm"]["fusion"]]
    llm_rows = [[r["path"], _num(r["credibility"], 3),
                 _num(r["ignorance"], 3), _num(r["conflict"], 3)]
                for r in data["llm"]["mock"]]

    # ---- 失败案例 ----
    cases = FC.collect_cases(graph)
    case_cards = []
    for c in cases:
        ev = c["evidence"]
        ev_txt = "；".join("%s=%s" % (k, _one_line(v, 60)) for k, v in ev.items())
        case_cards.append({
            "case_id": c["case_id"], "kind": c["kind"], "qa_id": c["qa_id"],
            "algorithm": c["algorithm"], "title": _clean(c["title"]),
            "symptom": _clean(c["symptom"]), "evidence": ev_txt,
            "root_cause": _clean(c["root_cause"]), "action": _clean(c["action"]),
            "reproducible": c["reproducible"], "seed": c["seed"],
            "command": c["command"],
        })

    # ---- 三段式分析（清洗加粗符号）----
    parts = []
    part_titles = ["① 启发式搜索为什么比盲目搜索高效",
                   "② GA 优化 h(n) 的收益与过拟合风险",
                   "③ LLM 引导搜索的优势与幻觉导致的搜索失效"]
    for i, key in enumerate(("part1", "part2", "part3")):
        p = rpt["parts"][key]
        tables = [{"title": t["title"], "columns": t["columns"],
                   "rows": t["rows"]} for t in p["证据"].get("tables", [])]
        parts.append({
            "title": part_titles[i],
            "phenomenon": [_clean(x) for x in p["现象"]],
            "mechanism": [_clean(x) for x in p["机制"]],
            "tables": tables,
            "boundary": [_clean(x) for x in p["边界"]],
            "conclusion": _clean(p["结论"]),
        })

    hops = Counter(p["hops_typed"] for p in problems)
    meta = data["meta"]
    meta_view = {
        "triples": meta["triples"], "entities": meta["entities"],
        "relations": meta["relations"], "n_problems": meta["n_problems"],
        "n_multi": meta["n_multi"], "seeds": meta["seeds"],
        "llm": "离线 MockProvider（0 token）" if meta["llm"] == "mock" else meta["llm"],
        "hops": "、".join("%d 跳 %d 条" % (k, v) for k, v in sorted(hops.items())),
        "ga_generations": meta["ga_generations"],
    }

    return {
        "meta": meta_view,
        "main_columns": ["配置", "平均扩展", "相对盲搜", "平均步数", "L1 命中",
                         "L2 一致", "L3 重合", "搬运当量", "备注"],
        "main_rows": main_rows,
        "ablation_columns": ["权重配置", "平均扩展", "L1 命中", "L2 一致"],
        "ablation_rows": ablation_rows,
        "ga": {
            "columns": ["集合", "固定手工 h", "GA 优化 h"], "rows": ga_rows,
            "fixed_weights": "(1.00, 0.60, 0.40, 0.30)",
            "best_weights": "(" + ", ".join("%.2f" % w for w in ga["best_weights"]) + ")",
            "best_fitness": _num(ga["best_fitness"], 4),
            "evaluations": ga["evaluations"],
            "random_trials": ga["random_trials"],
            "random_best": _num(ga["random_best"], 4),
            "passed": judged["passed"],
            "rule": judged["rule"],
        },
        "fusion_columns": ["融合方式", "干净", "幻觉", "跌幅", "幻觉下未知"],
        "fusion_rows": fusion_rows,
        "llm_columns": ["路径", "可信度", "未知", "冲突"],
        "llm_rows": llm_rows,
        "cases": case_cards,
        "parts": parts,
        "svg_cases": [{"file": f, "title": t, "desc": desc,
                       "exists": os.path.isfile(os.path.join(CASES_DIR, f))}
                      for f, t, desc in SVG_CASES],
        "requirements": REQUIREMENT_ROWS,
    }
