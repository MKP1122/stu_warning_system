# -*- coding: utf-8 -*-
"""
==========================================================================
R2 + R3 自检脚本（不依赖 Flask，直接命令行跑）
==========================================================================
跑完这些事：
  1. 用 data/kg.py 构图，打印规模统计，校验 10 条 QA 的路径/目标都在图里；
  2. 对照实验：free 模式（方案原设计，任意出边）暴露「1 跳捷径」问题；
  3. 主实验：typed 模式（题目关系序列约束）下跑
     BFS / A*(固定 h) / A*(GA-h) / MCTS，出逐题对比表；
  4. 跑遗传算法，打印最优权重、收敛曲线、训练集 vs 留出集；
  5. 硬断言：全部命中、可采纳 h 的 A* 与 BFS 同长、MCTS 同种子可复现。

用法：cd student_warning_system && python run_r2_r3.py [--quick]
"""

import sys
import unicodedata

from data.qa import QA_SET
from data.kg import KG_TRIPLES
from search.graph import build_knowledge_graph
from search.bfs import search as bfs_search
from search.astar import search as astar_search
from search.mcts import search as mcts_search
from search.heuristic import DEFAULT_WEIGHTS, make_h
from optimize.ga import optimize, evaluate_weights

FIXED_WEIGHTS = DEFAULT_WEIGHTS


# ----------------------------- 输出对齐 -----------------------------
def _width(text):
    """按东亚宽字符算显示宽度，保证中英混排的表格对齐。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
               for ch in str(text))


def pad(text, width):
    text = str(text)
    return text + " " * max(width - _width(text), 0)


def rule(char="=", width=100):
    return char * width


def title(text):
    print("\n" + rule())
    print(text)
    print(rule())


# ----------------------------- QA → 搜索问题 -----------------------------
def relations_of(qa):
    """
    从标准路径里抽出「题目的关系序列」（typed 模式的动作约束）。

    只取关系、不取中间实体：实体仍由搜索自己找。
    沿标准路径从头走到第一个目标实体，途经的关系就是这条推理链。
    """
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
    """把 QA_SET 转成搜索问题：typed 模式的 hops = 关系序列长度。"""
    problems = []
    for qa in QA_SET:
        relations = relations_of(qa)
        problems.append({
            "qa": qa,
            "start": qa["start"],
            "goals": list(qa["goal"]),
            "relations": relations,
            "hops_free": qa["hops"],
            "hops_typed": len(relations) if relations else qa["hops"],
        })
    return problems


# ----------------------------- 数据校验 -----------------------------
def check_qa_against_graph(graph):
    """QA 的 ground-truth 路径与目标必须都在图里，否则搜索层无从谈起。"""
    triple_set = {(h, r, t) for h, r, t in KG_TRIPLES}
    bad = []
    for qa in QA_SET:
        for h, r, t in qa["path"]:
            if (h, r, t) not in triple_set:
                bad.append("%s 缺边 %s-%s->%s" % (qa["id"], h, r, t))
        for g in qa["goal"]:
            if g not in graph.entities:
                bad.append("%s 目标 %s 不在图中" % (qa["id"], g))
    if bad:
        print("[FAIL] 数据校验失败：")
        for item in bad:
            print("   -", item)
        sys.exit(1)
    print("[OK] 数据校验通过：%d 条 QA 的标准路径与目标实体全部在图谱中"
          % len(QA_SET))


def check_ground_truth_path(problems):
    """
    标准路径本身必须能被 typed 搜索复现：关系序列逐位对上，
    且每一跳的三元组都真的存在于 QA 的 path 里。
    """
    bad = []
    for p in problems:
        qa = p["qa"]
        rel_seq = [t[1] for t in qa["path"]]
        if p["relations"] is None:
            bad.append("%s 标准路径不是一条从起点到目标的链" % qa["id"])
            continue
        # typed 序列应是标准路径关系串的前缀（分叉题只走其中一支）
        if tuple(rel_seq[:len(p["relations"])]) != p["relations"]:
            bad.append("%s 关系序列与标准路径不一致" % qa["id"])
    if bad:
        print("[FAIL] 标准路径校验失败：")
        for item in bad:
            print("   -", item)
        sys.exit(1)


# ----------------------------- 单题求解 -----------------------------
def run_one(problem, graph, algorithm, weights=None, seed=42, budget=200):
    qa = problem["qa"]
    if algorithm == "bfs":
        found, path, stats = bfs_search(
            problem["start"], problem["goals"], graph,
            hops=problem["hops_typed"], relations=problem["relations"])
    elif algorithm == "astar":
        h = make_h(graph, problem["goals"], weights or FIXED_WEIGHTS)
        found, path, stats = astar_search(
            problem["start"], problem["goals"], graph, h=h,
            hops=problem["hops_typed"], relations=problem["relations"])
    elif algorithm == "mcts":
        found, path, stats = mcts_search(
            problem["start"], problem["goals"], graph,
            hops=problem["hops_typed"], relations=problem["relations"],
            budget=budget, seed=seed)
    else:
        raise ValueError(algorithm)
    return {"found": found, "path": path, "stats": stats, "qa": qa}


def run_free(problem, graph):
    """free 模式：任意出边，跳数预算用 QA 原始 hops。"""
    qa = problem["qa"]
    return bfs_search(problem["start"], problem["goals"], graph,
                      hops=problem["hops_free"], relations=None)


# ----------------------------- 主流程 -----------------------------
def main():
    quick = "--quick" in sys.argv

    graph = build_knowledge_graph()
    s = graph.summary()

    title("【R2】知识图谱与状态空间")
    print("三元组 %d 条（去重后 %d 条边） | 实体 %d 个 | 关系 %d 种"
          % (s["triples"], s["edges"], s["entities"], s["relations"]))
    print("关系：" + "、".join(s["relation_names"]))
    print("平均出度 %.2f | 最大出度 %d | 跳数预算：2~4 跳"
          % (s["avg_out_degree"], s["max_out_degree"]))
    check_qa_against_graph(graph)

    problems = build_problems()
    check_ground_truth_path(problems)

    # ---------- 对照：free 模式的捷径问题 ----------
    title("【对照】free 模式（方案原设计：任意出边）：捷径让指标失去区分度")
    free_hits, free_exp, free_len = 0, [], []
    free_lines = []
    for p in problems:
        found, path, stats = run_free(p, graph)
        free_hits += int(found)
        free_exp.append(stats["expanded"])
        free_len.append(len(path))
        free_lines.append("%s %d跳(%d次扩展)" % (p["qa"]["id"], len(path),
                                                stats["expanded"]))
    print("命中 %d/%d | 平均步数 %.2f 跳 | 平均扩展 %.2f 个"
          % (free_hits, len(problems), sum(free_len) / len(free_len),
             sum(free_exp) / len(free_exp)))
    print("逐题：" + "  ".join(free_lines))
    print("→ 学生节点直接连着他修过的全部课程，目标课常常 1 跳可达；")
    print("  准确率恒为 100%、扩展节点只有个位数，GA 也没有可优化的空间。")

    # ---------- GA ----------
    title("【R3】遗传算法优化启发式权重（typed 模式）")
    typed_problems = [p for p in problems if p["relations"]]
    train = typed_problems[:7]          # Q1~Q7
    val = typed_problems[7:]            # Q8~Q10
    gens = 8 if quick else 20

    qa_train = [dict(p["qa"], relations=p["relations"],
                     hops=len(p["relations"])) for p in train]
    qa_val = [dict(p["qa"], relations=p["relations"],
                   hops=len(p["relations"])) for p in val]

    ga = optimize(qa_train, graph, qa_val=qa_val, pop_size=24,
                  generations=gens, seed=42)
    w = ga["best_weights"]
    print("训练集 %d 条（Q1~Q7），留出集 %d 条（Q8~Q10），代数 %d"
          % (len(train), len(val), gens))
    print("固定 h 权重（手工）：" + "  ".join(
        "%s=%.2f" % (n, v) for n, v in zip(ga["feature_names"], FIXED_WEIGHTS)))
    print("GA-h   权重（最优）：" + "  ".join(
        "%s=%.2f" % (n, v) for n, v in zip(ga["feature_names"], w)))
    print("适应度 %.4f（%d 次不重复评估）" % (ga["best_fitness"], ga["evaluations"]))
    print("\n收敛曲线（每代最优）：")
    step = max(len(ga["history"]) // 6, 1)
    for entry in ga["history"][::step]:
        print("  第 %2d 代  best=%.4f  mean=%.4f  w=(%.2f, %.2f, %.2f, %.2f)"
              % (entry["generation"], entry["best_fitness"],
                 entry["mean_fitness"], *entry["best_weights"]))

    # 对照：同区间随机搜索，检验 GA 是否已到该图的上限
    import random as _random
    from search.heuristic import WEIGHT_BOUNDS as _BOUNDS
    rng = _random.Random(0)
    rand_best = None
    rand_n = 2000
    for _ in range(rand_n):
        cand = tuple(rng.uniform(lo, hi) for lo, hi in _BOUNDS)
        f = evaluate_weights(cand, qa_train, graph)["fitness"]
        if rand_best is None or f > rand_best:
            rand_best = f
    print("\n随机搜索 %d 组的最优适应度 %.4f；GA 用 %d 次评估达到 %.4f"
          % (rand_n, rand_best, ga["evaluations"], ga["best_fitness"]))

    # ---------- 逐题对比 ----------
    title("【R2+R3】typed 模式逐题对比：BFS / A*(固定 h) / A*(GA-h) / MCTS")
    header = (pad("题号", 6) + pad("跳数", 6) + pad("BFS 长/扩", 14) +
              pad("A*固定 长/扩", 16) + pad("A*GA 长/扩", 16) +
              pad("MCTS 长/模拟", 16))
    print(header)
    print(rule("-", 100))

    rows = []
    for p in typed_problems:
        row = {"problem": p}
        for algo in ("bfs", "astar", "mcts"):
            row[algo] = run_one(p, graph, algo)
        row["ga"] = run_one(p, graph, "astar", weights=w)
        rows.append(row)

        print(pad(p["qa"]["id"], 6) + pad(p["hops_typed"], 6) +
              pad("%d/%d" % (len(row["bfs"]["path"]),
                             row["bfs"]["stats"]["expanded"]), 14) +
              pad("%d/%d" % (len(row["astar"]["path"]),
                             row["astar"]["stats"]["expanded"]), 16) +
              pad("%d/%d" % (len(row["ga"]["path"]),
                             row["ga"]["stats"]["expanded"]), 16) +
              pad("%d/%d" % (len(row["mcts"]["path"]),
                             row["mcts"]["stats"]["simulations"]), 16))

    n = len(rows)
    avg = lambda xs: sum(xs) / len(xs)
    blind_exp = []
    for p in typed_problems:
        _f, _path, st = astar_search(p["start"], p["goals"], graph, h=None,
                                     hops=p["hops_typed"],
                                     relations=p["relations"])
        blind_exp.append(st["expanded"])
    print(rule("-", 100))
    print("平均扩展节点：BFS %.2f | A*固定h %.2f | A*GA-h %.2f | MCTS 模拟 %.2f"
          % (avg([r["bfs"]["stats"]["expanded"] for r in rows]),
             avg([r["astar"]["stats"]["expanded"] for r in rows]),
             avg([r["ga"]["stats"]["expanded"] for r in rows]),
             avg([r["mcts"]["stats"]["simulations"] for r in rows])))
    print("盲搜基线（A* h=0）平均扩展 %.2f ⇒ 固定 h 为其 %.0f%%，GA-h 为其 %.0f%%"
          % (avg(blind_exp),
             avg([r["astar"]["stats"]["expanded"] for r in rows]) / avg(blind_exp) * 100,
             avg([r["ga"]["stats"]["expanded"] for r in rows]) / avg(blind_exp) * 100))
    print("注：Q7 的标准路径是分叉树（计算机→算法分析→时间复杂度/动态规划，共 3 条边），")
    print("    线性路径查询只能取其中一支，故按 2 跳计。")

    # typed 模式跳数固定，用「解与标准路径的边重合度」衡量冗余/偏差
    def exact(r, algo):
        return [tuple(t) for t in r[algo]["path"]] == [tuple(t) for t in r["problem"]["qa"]["path"][:r["problem"]["hops_typed"]]]

    def overlap(r, algo):
        got = {tuple(t) for t in r[algo]["path"]}
        gt = {tuple(t) for t in r["problem"]["qa"]["path"]}
        return len(got & gt) / max(len(gt), 1)

    print("解 = 标准路径：BFS %d/%d | A*固定h %d/%d | A*GA-h %d/%d | MCTS %d/%d"
          % (sum(exact(r, "bfs") for r in rows), n,
             sum(exact(r, "astar") for r in rows), n,
             sum(exact(r, "ga") for r in rows), n,
             sum(exact(r, "mcts") for r in rows), n))
    print("标准路径边重合度：BFS %.2f | A*固定h %.2f | A*GA-h %.2f | MCTS %.2f"
          % (avg([overlap(r, "bfs") for r in rows]),
             avg([overlap(r, "astar") for r in rows]),
             avg([overlap(r, "ga") for r in rows]),
             avg([overlap(r, "mcts") for r in rows])))

    # ---------- 训练 / 留出 ----------
    title("【R3】固定 h vs GA-h：训练集 / 留出集")
    print(pad("集合", 14) + pad("h", 10) + pad("成功率", 10) +
          pad("平均扩展", 12) + pad("平均跳数", 12))
    print(rule("-", 60))
    for name, qa_list in (("训练 Q1~Q7", qa_train), ("留出 Q8~Q10", qa_val)):
        for label, weights in (("固定 h", FIXED_WEIGHTS), ("GA-h", w)):
            m = evaluate_weights(weights, qa_list, graph, with_rows=True)
            print(pad(name, 14) + pad(label, 10) +
                  pad("%d/%d" % (m["success_n"], m["total"]), 10) +
                  pad("%.2f" % m["avg_expanded"], 12) +
                  pad("%.2f" % m["avg_depth"], 12))

    # ---------- 断言 ----------
    title("【断言】正确性与可复现性")
    failures = []

    for r in rows:
        qa = r["problem"]["qa"]
        for algo in ("bfs", "astar", "ga", "mcts"):
            if not r[algo]["found"]:
                failures.append("%s %s 未找到路径" % (qa["id"], algo))
            elif len(r[algo]["path"]) > r["problem"]["hops_typed"]:
                failures.append("%s %s 路径超过跳数预算" % (qa["id"], algo))

    # A* 在可采纳 h（w1=1，其余 0）下必须与 BFS 同长
    for p in typed_problems:
        h_adm = make_h(graph, p["goals"], (1.0, 0.0, 0.0, 0.0))
        found, path, _st = astar_search(p["start"], p["goals"], graph, h=h_adm,
                                        hops=p["hops_typed"],
                                        relations=p["relations"])
        bfs_found, bfs_path, _b = bfs_search(p["start"], p["goals"], graph,
                                             hops=p["hops_typed"],
                                             relations=p["relations"])
        if not (found and bfs_found):
            failures.append("%s 未命中" % p["qa"]["id"])
        elif len(path) != len(bfs_path):
            failures.append("%s 可采纳 h 的 A* 与 BFS 路径长度不一致（%d vs %d）"
                            % (p["qa"]["id"], len(path), len(bfs_path)))

    # MCTS 同种子可复现
    m1 = mcts_search("2023005", ["数据结构"], graph, hops=4,
                     relations=("选修", "先修", "先修", "先修"), budget=200, seed=7)
    m2 = mcts_search("2023005", ["数据结构"], graph, hops=4,
                     relations=("选修", "先修", "先修", "先修"), budget=200, seed=7)
    if m1[1] != m2[1]:
        failures.append("MCTS 同种子结果不一致，随机性未受控")

    if failures:
        print("[FAIL] 断言失败：")
        for item in failures:
            print("   -", item)
        sys.exit(1)
    print("[OK] %d 条 typed QA 全部命中；可采纳 h 的 A* 与 BFS 同长；"
          "MCTS 同种子可复现" % len(typed_problems))
    print("\n完成。跑完整版（20 代 GA）：python run_r2_r3.py")


if __name__ == "__main__":
    main()
