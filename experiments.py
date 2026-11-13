# -*- coding: utf-8 -*-
"""
==========================================================================
实验主流程：对比实验（eval/metrics.py + eval/report.py）
==========================================================================
一条命令跑完对比实验要求的全部实验，并做硬断言：

  E1 主对比      BFS / A*(h=0) / A*(固定 h) / A*(GA-h) / MCTS(5 seeds)
  E3 启发式消融  (0,0,0,0) / 仅 dist / dist+type / 全四特征 / GA-h
  E4 可采纳代价  free 模式下可采纳 h vs GA 权重（长度冗余）
  E5 R5 注入     A*(+value_net) / MCTS(+policy)
  E6 抗幻觉      4 种融合 × 干净 / 幻觉（Q8 标准路径）
  E7 LLM 区分度  标准链 / 2 跳前缀 / 自环异常（默认 mock，--live 走真实 API）

断言（全部配置必须命中、口径自洽、可复现）：
  1. 各配置全部命中且不超过跳数预算
  2. typed 下长度冗余 ≡ 0；free 下 ≥ 0
  3. MCTS 同种子可复现，且报 5 seeds 的均值与极差
  4. 消融到全零权重时，A* 与盲搜的扩展数逐题相同（口径自洽）
  5. 三段式分析每段五要素齐全（缺则 build_report 抛错）

用法：python experiments.py [--quick] [--live]
  --quick   GA 8 代、随机搜索 400 组，用于快速回归（默认 20 代 / 2000 组）
  --live    用真实 LLM（需要 LLM_API_KEY），否则全程离线 mock、0 token
"""

import sys
import time

from data.qa import QA_SET
from data.students import KG_QA_STAR
from expert.rules import build_policy
from ml.path_value_clf import PathValueBN
from optimize.ga import evaluate_weights, optimize
from search.graph import build_knowledge_graph
from search.heuristic import DEFAULT_WEIGHTS, WEIGHT_BOUNDS
from eval import metrics as M
from eval import report as R

SEEDS = (42, 43, 44, 45, 46)


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
def _avg_expanded(rows):
    return M.summarize(rows)["avg_expanded"]


def _random_search(qa_train, graph, trials, seed=0):
    """同区间随机搜索的最优适应度：用来判断 GA 是否已到该图的上限。"""
    import random
    rng = random.Random(seed)
    best = None
    for _ in range(trials):
        cand = tuple(rng.uniform(lo, hi) for lo, hi in WEIGHT_BOUNDS)
        f = evaluate_weights(cand, qa_train, graph)["fitness"]
        if best is None or f > best:
            best = f
    return best


def _llm_tables(graph, live=False):
    """E6 / E7：抗幻觉对照 + 三条路径的（真实）模型打分。"""
    from llm.assist import LLMAssistant, MockProvider

    q8 = QA_SET[7]["path"]                      # Q8：4 跳标准链
    selfloop = [q8[0], q8[1], ("人工智能", "先修", "机器学习")]   # 绕回起点实体
    paths = [("标准 4 跳链", q8), ("2 跳前缀", q8[:2]), ("含自环异常链", selfloop)]

    mock = M.llm_table(LLMAssistant(provider=MockProvider(), graph=graph), paths)
    fusion = M.fusion_table(q8, graph)

    real = None
    if live:
        from llm.assist import LLMAssistant as _A, build_provider_from_env
        provider, why = build_provider_from_env()
        if provider is None:
            # 不静默退回 mock：配置不全/密钥格式错就明确报错（R4.7 的约定）
            raise RuntimeError(why)
        real = M.llm_table(_A(provider=provider, graph=graph), paths)
    return paths, mock, real, fusion


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main(quick=None, live=None):
    """跑完整实验矩阵。quick / live 显式传值时优先于命令行参数（供 collect_silent 复用）。"""
    if quick is None:
        quick = "--quick" in sys.argv
    if live is None:
        live = "--live" in sys.argv
    t_start = time.time()

    graph = build_knowledge_graph()
    problems = M.load_problems()
    typed = [p for p in problems if p["relations"]]
    gsum = graph.summary()

    print("=" * 78)
    print("对比实验自检")
    print("=" * 78)
    print("图谱 %d 三元组 / %d 实体 / %d 关系 | 题目 %d 条（typed %d）"
          % (gsum["triples"], gsum["entities"], gsum["relations"],
             len(problems), len(typed)))

    # ---------------- R3：先训 GA（后面要用它的权重） ----------------
    qa_train = [dict(p["qa"], relations=p["relations"], hops=p["hops_typed"])
                for p in typed if p["split"] == "train"]
    qa_val = [dict(p["qa"], relations=p["relations"], hops=p["hops_typed"])
              for p in typed if p["split"] == "val"]
    gens = 8 if quick else 20
    t0 = time.time()
    ga = optimize(qa_train, graph, qa_val=qa_val, pop_size=24,
                  generations=gens, seed=42)
    w_ga = ga["best_weights"]
    trials = 400 if quick else 2000
    random_best = _random_search(qa_train, graph, trials)
    print("GA %d 代 / %d 次评估：最优权重 %s，适应度 %.4f"
          % (gens, ga["evaluations"],
             tuple(round(w, 2) for w in w_ga), ga["best_fitness"]))
    print("随机搜索 %d 组的最优适应度 %.4f（GA 同值 ⇒ 已到该图上限）"
          % (trials, random_best))

    # ---------------- E1 主对比 ----------------
    print("\n[E1] 主对比（typed，%d 题）……" % len(problems))
    main_rows = {
        "bfs": M.evaluate(problems, "bfs", graph),
        "astar_blind": M.evaluate(problems, "astar", graph, weights=None),
        "astar_fixed": M.evaluate(problems, "astar", graph,
                                  weights=DEFAULT_WEIGHTS),
        "astar_ga": M.evaluate(problems, "astar", graph, weights=w_ga),
        "mcts": M.evaluate(problems, "mcts", graph, seeds=SEEDS),
    }
    for k, rows in main_rows.items():
        s = M.summarize(rows)
        print("  %-12s 扩展 %6.2f | 命中 %.0f%% | 一致 %.0f%% | 重合 %.2f%s"
              % (k, s["avg_expanded"], s["success_rate"] * 100,
                 s["exact_rate"] * 100, s["avg_overlap"],
                 "" if "simulations" not in s else
                 " | 模拟 %.2f [%d~%d]" % (s["simulations"]["mean"],
                                          s["simulations"]["min"],
                                          s["simulations"]["max"])))

    # ---------------- E3 消融 ----------------
    print("\n[E3] 启发式消融……")
    ablation = {
        "全零 (0,0,0,0)": M.evaluate(problems, "astar", graph,
                                     weights=(0.0, 0.0, 0.0, 0.0)),
        "仅 dist (1,0,0,0)": M.evaluate(problems, "astar", graph,
                                        weights=(1.0, 0.0, 0.0, 0.0)),
        "dist+type (1,.6,0,0)": M.evaluate(problems, "astar", graph,
                                           weights=(1.0, 0.6, 0.0, 0.0)),
        "全四特征 (固定 h)": main_rows["astar_fixed"],
        "GA-h": main_rows["astar_ga"],
    }
    for k, rows in ablation.items():
        print("  %-22s 扩展 %6.2f" % (k, _avg_expanded(rows)))

    # ---------------- E4 free 模式：可采纳性代价 ----------------
    print("\n[E4] free 模式：可采纳 h vs GA 权重 vs 极端贪心……")
    free_rows = {
        "bfs": M.evaluate(problems, "bfs", graph, mode="free"),
        "astar_adm": M.evaluate(problems, "astar", graph, mode="free",
                                weights=(1.0, 0.0, 0.0, 0.0)),
        "astar_ga": M.evaluate(problems, "astar", graph, mode="free", weights=w_ga),
        # 极端贪心：w1=3 且叠加 hub 惩罚，专门用来验证「h 不可采纳会不会绕路」
        "astar_greedy": M.evaluate(problems, "astar", graph, mode="free",
                                   weights=(3.0, 0.0, 0.0, 4.0)),
    }
    detour = [r["id"] for r in free_rows["astar_greedy"] if r["len_excess"]]
    for k, rows in free_rows.items():
        s = M.summarize(rows)
        print("  %-13s 扩展 %6.2f | 平均步数 %.2f | 长度冗余 %s | 一致 %.0f%%"
              % (k, s["avg_expanded"], s["avg_steps"],
                 ("%.3f" % s["redundancy"]["len_excess_mean"]
                  if s["redundancy"]["len_excess_mean"] is not None else "—"),
                 s["exact_rate"] * 100))
    print("  出现绕路的题：%s" % ("、".join(detour) or "无"))

    # ---------------- E5 R5 注入 ----------------
    print("\n[E5] R5 注入（路径价值分类器 + 专家规则）……")
    clf = PathValueBN(graph).fit(QA_SET, graph)
    inject = {
        "astar_value": M.evaluate(problems, "astar", graph,
                                  weights=DEFAULT_WEIGHTS, value_net=clf),
        "mcts_policy": M.evaluate(problems, "mcts", graph, seeds=SEEDS,
                                  policy=build_policy(graph)),
    }
    print("  A*(+value_net) 扩展 %.2f（原 %.2f）| MCTS(+policy) 模拟 %s（原 %s）"
          % (_avg_expanded(inject["astar_value"]),
             _avg_expanded(main_rows["astar_fixed"]),
             ("%.2f" % M.summarize(inject["mcts_policy"])["simulations"]["mean"]),
             ("%.2f" % M.summarize(main_rows["mcts"])["simulations"]["mean"])))

    # ---------------- E6 / E7 LLM ----------------
    print("\n[E6/E7] LLM：抗幻觉对照 + 路径区分度（%s）……"
          % ("真实 API" if live else "离线 mock"))
    try:
        paths, llm_mock, llm_real, fusion = _llm_tables(graph, live=live)
    except Exception as exc:
        print("[FAIL] LLM 环节失败：%s" % exc)
        print("       → 检查 LLM_API_KEY / LLM_MODEL / LLM_ENDPOINT；"
              "或去掉 --live 用离线 mock（0 token）。")
        sys.exit(2)
    for row in fusion:
        print("  %-24s 干净 %.3f → 幻觉 %.3f（跌 %.3f，未知 %.3f）"
              % (row["fusion"], row["clean"], row["hallucinated"],
                 row["drop"], row["ignorance"]))
    for i, row in enumerate(llm_mock):
        real = ("%.3f" % llm_real[i]["credibility"]) if llm_real else "待补"
        print("  %-12s mock %.3f | 真实 %s" % (row["path"], row["credibility"], real))

    # ---------------- 汇总数据 ----------------
    all_fixed = M.evaluate(problems, "astar", graph, weights=DEFAULT_WEIGHTS)
    all_ga = M.evaluate(problems, "astar", graph, weights=w_ga)
    free_data = {k: M.summarize(v) for k, v in free_rows.items()}
    free_data["detour_ids"] = detour

    data = {
        "meta": {
            "triples": gsum["triples"], "entities": gsum["entities"],
            "relations": gsum["relations"], "n_problems": len(problems),
            "n_multi": sum(1 for p in problems if len(p["qa"]["goal"]) > 1),
            "seeds": "42~46", "llm": "live" if live else "mock",
            "ga_generations": gens,
        },
        "main": main_rows,
        "ablation": ablation,
        "free": free_data,
        "inject": inject,
        "ga": {
            "train": ga["train"], "val": ga["val"],
            "fixed_train": evaluate_weights(DEFAULT_WEIGHTS, qa_train, graph),
            "fixed_val": evaluate_weights(DEFAULT_WEIGHTS, qa_val, graph),
            "best_weights": w_ga, "best_fitness": ga["best_fitness"],
            "evaluations": ga["evaluations"],
            "random_trials": trials, "random_best": random_best,
            "val_ids": [q["id"] for q in qa_val],
        },
        "all": {"fixed": M.summarize(all_fixed), "ga": M.summarize(all_ga)},
        "llm": {"mock": llm_mock, "real": llm_real, "fusion": fusion},
        "failures": M.failure_rows(main_rows["astar_fixed"]),
    }

    # ---------------- 断言 ----------------
    print("\n" + "=" * 78)
    print("断言")
    print("=" * 78)
    failures = []

    for name, rows in list(main_rows.items()) + list(ablation.items()) + \
            list(free_rows.items()) + list(inject.items()):
        for r in rows:
            if not r["found"]:
                failures.append("%s %s 未命中" % (name, r["id"]))
            elif len(r["path"]) > r["hops"]:
                failures.append("%s %s 超过跳数预算" % (name, r["id"]))

    for r in main_rows["astar_fixed"]:
        if r["len_excess"] not in (None, 0, 0.0):
            failures.append("%s typed 长度冗余应为 0，实际 %s"
                            % (r["id"], r["len_excess"]))
    for r in free_rows["astar_ga"]:
        if r["len_excess"] is not None and r["len_excess"] < 0:
            failures.append("%s free 长度冗余不应为负" % r["id"])

    from search.mcts import search as mcts_search
    m1 = mcts_search(KG_QA_STAR, ["数据结构"], graph, hops=4,
                     relations=("选修", "先修", "先修", "先修"),
                     budget=200, seed=7)
    m2 = mcts_search(KG_QA_STAR, ["数据结构"], graph, hops=4,
                     relations=("选修", "先修", "先修", "先修"),
                     budget=200, seed=7)
    if m1[1] != m2[1]:
        failures.append("MCTS 同种子结果不一致")

    blind_exp = {r["id"]: r["stats"]["expanded"] for r in main_rows["astar_blind"]}
    zero_exp = {r["id"]: r["stats"]["expanded"]
                for r in ablation["全零 (0,0,0,0)"]}
    for qid, exp in blind_exp.items():
        if zero_exp.get(qid) != exp:
            failures.append("%s 全零权重未退化为盲搜（%s vs %s）"
                            % (qid, zero_exp.get(qid), exp))

    report = R.build_report(data)          # 五要素缺失会在这里抛错
    for key, part in report["parts"].items():
        for k in ("现象", "机制", "证据", "边界", "结论"):
            if not part.get(k):
                failures.append("%s 缺少要素 %s" % (key, k))

    if failures:
        print("[FAIL] 断言失败：")
        for item in failures:
            print("   -", item)
        sys.exit(1)
    print("[OK] %d 个配置全部命中；typed 冗余恒 0；MCTS 同种子可复现；"
          "消融自洽；三段式分析五要素齐全"
          % (len(main_rows) + len(ablation) + len(free_rows) + len(inject)))
    print("耗时 %.2f s" % (time.time() - t_start))

    # ---------------- 打印三段式分析 ----------------
    print()
    R.render_text(report)
    # 返回同一份数据，供 /kg 页面复用；命令行调用方忽略返回值，行为不变。
    return {"data": data, "report": report}


def collect_silent(quick=False, live=False):
    """
    静默跑一遍全量实验，返回 {"data", "report", "output"}。

    直接调用 main()，不另写一份组装逻辑 —— 网页与控制台拿到的数字和
    `python experiments.py` 逐位一致，避免口径漂移。断言仍由 main() 执行，
    失败时照样抛 SystemExit，不会被静默吞掉。
    """
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = main(quick=quick, live=live)
    result["output"] = buf.getvalue()
    return result


if __name__ == "__main__":
    main()
