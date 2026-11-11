# -*- coding: utf-8 -*-
"""
==========================================================================
R6-1 指标层：对比实验的统一口径（eval/metrics.py）
==========================================================================
R6 要回答的四个指标，全部在这里定义一次，任何地方都从这里取：

  答案准确率    三级：L1 命中 / L2 链一致 / L3 边重合
  平均扩展节点  A*/BFS 取 stats["expanded"]；MCTS 另报 simulations
  推理步数      len(path)；MCTS 另报 simulations
  冗余路径占比  长度冗余 / 边冗余 / 题级比例（三个口径分别报）

为什么要把「准确率」拆成三级
------------------------------
R2.7 里四种算法的命中率都是 100%，但那是 typed 口径造成的**恒真**——
关系序列与跳数都被题面钉死，任何合法解都会落到目标上。真正有区分度的是
「解是否与标准路径逐位相同」（L2）与「边重合度」（L3）。因此本模块不提供
一个模糊的「准确率」，而是分别给 hit / exact / overlap 三个数。

量纲纪律
--------
A* 的 expanded 是出堆状态数，MCTS 的 simulations 是博弈轮次，**不可直接
相减**。需要横向比时用 work_unit()（图搜索 = expanded + generated，
MCTS = expanded + rollout_steps），并且只用于量级比较。

符号校验（融合点 1）
--------------------
symbolic_check() 把三元组编成一组一阶子句（事实 E/3 + 链规则 T_k 或 A_k），
用 resolution_engine.prove() 反证「k 跳内是否可达」。它不依赖 BFS/A*/MCTS
的任何代码，因此是搜索层之外的**独立 ground truth**：搜索说找到、归结说
不可达，就是搜索层或编码有 bug。

公开接口
--------
  load_problems()            复用 run_r2_r3.build_problems，口径唯一
  evaluate() / run_suite()   跑一个配置（+ 自动标注 L1/L2/L3 与长度冗余）
  summarize() / redundancy() 四指标汇总
  work_unit()                搬运当量
  paired_delta()             逐题配对差（胜 / 负 / 平）
  symbolic_check()           归结可达性（typed / free 两种口径）
  symbolic_suite()           对一整套题做符号校验并和 BFS 比对
  llm_table() / fusion_table()  LLM 打分与抗幻觉对照
  failure_rows()             失败案例（R6.7 字段）
"""

import time

from search.graph import build_knowledge_graph
from search.bfs import search as bfs_search
from search.astar import search as astar_search
from search.mcts import search as mcts_search
from search.heuristic import make_h

_GRAPH = {}


# --------------------------------------------------------------------------
# 0. 底座：图谱与题目（口径唯一来源）
# --------------------------------------------------------------------------
def get_graph():
    """进程内复用同一张图，避免各实验拿到不同的实体/边序。"""
    if "kg" not in _GRAPH:
        _GRAPH["kg"] = build_knowledge_graph()
    return _GRAPH["kg"]


def load_problems():
    """
    题目编码直接复用 run_r2_r3.build_problems()：hops 与 relations 只有
    一处定义，R6 不另写一份，防止口径漂移。
    （run_r2_r3.py 顶层只有函数定义，main() 在 __main__ 保护下，import 无副作用。）
    """
    from run_r2_r3 import build_problems
    return build_problems()


def _rel_hops(problem, mode):
    """当前模式下的 (关系序列, 跳数预算)。"""
    if mode == "typed":
        return tuple(problem["relations"]), problem["hops_typed"]
    return None, problem["hops_free"]


# --------------------------------------------------------------------------
# 1. 跑一个配置
# --------------------------------------------------------------------------
def _dispatch(problem, algorithm, graph, mode, weights, seed, budget,
              value_net, policy, reward_fn, max_expansions):
    """按算法名分派到三套内核，返回 (found, path, stats)。"""
    relations, hops = _rel_hops(problem, mode)
    start, goals = problem["start"], problem["goals"]

    if algorithm == "bfs":
        return bfs_search(start, goals, graph, hops=hops, relations=relations,
                          max_expansions=max_expansions)
    if algorithm == "astar":
        h = make_h(graph, goals, weights) if weights is not None else None
        return astar_search(start, goals, graph, h=h, hops=hops,
                            relations=relations, value_net=value_net,
                            max_expansions=max_expansions)
    if algorithm == "mcts":
        return mcts_search(start, goals, graph, hops=hops,
                           relations=relations, budget=budget, seed=seed,
                           policy=policy, reward_fn=reward_fn)
    raise ValueError("未知算法：%s" % algorithm)


def run_suite(problems, algorithm, graph=None, mode="typed", weights=None,
              seeds=(42,), budget=200, value_net=None, policy=None,
              reward_fn=None, max_expansions=None, label=None):
    """
    跑一个配置，返回逐题 rows（未标注 L1/L2/L3，用 evaluate() 会自动标注）。

    seeds 只对 MCTS 有意义（其余算法只跑一次）；MCTS 传 (42..46) 即 5 个种子。
    """
    graph = graph or get_graph()
    rows = []
    for p in problems:
        relations, hops = _rel_hops(p, mode)
        for seed in seeds:
            t0 = time.perf_counter()
            found, path, stats = _dispatch(
                p, algorithm, graph, mode, weights, seed, budget,
                value_net, policy, reward_fn, max_expansions)
            ms = (time.perf_counter() - t0) * 1000.0
            rows.append({
                "id": p["qa"]["id"],
                "algorithm": algorithm,
                "label": label or algorithm,
                "mode": mode,
                "seed": seed,
                "hops": hops,
                "found": bool(found),
                "path": [list(t) for t in path],
                "stats": stats,
                "ms": round(ms, 3),
                "qa": p["qa"],
                "relations": list(relations) if relations else None,
            })
    return rows


# --------------------------------------------------------------------------
# 2. 三级准确率 + 长度冗余
# --------------------------------------------------------------------------
def bfs_optimums(problems, graph=None, mode="typed"):
    """同一模式下 BFS 的最少跳数 —— 长度冗余的分母。"""
    graph = graph or get_graph()
    out = {}
    for p in problems:
        relations, hops = _rel_hops(p, mode)
        found, path, _stats = bfs_search(p["start"], p["goals"], graph,
                                         hops=hops, relations=relations)
        out[p["qa"]["id"]] = len(path) if found else None
    return out


_OPT_CACHE = {}


def optimums_for(problems, mode, graph=None):
    """按 (模式, 题号集合) 缓存最优跳数，避免重复跑 BFS。"""
    key = (mode, tuple(p["qa"]["id"] for p in problems))
    if key not in _OPT_CACHE:
        _OPT_CACHE[key] = bfs_optimums(problems, graph, mode)
    return _OPT_CACHE[key]


def score_solution(path, qa, hops):
    """
    单条解的三级准确率。

      hit     终点落在 goal 集合里
      exact   解的三元组序列与标准路径**同长且逐位相同**
              （typed 下长度被钉死，所以只看序列；free 下长度不同即 False）
      overlap 解边集 ∩ 标准边集 / 标准边集（分叉题、多解题的软指标）
    """
    got = [tuple(t) for t in path]
    gt = [tuple(t) for t in qa["path"]]
    goals = set(qa["goal"])
    end = got[-1][2] if got else qa["start"]
    exact = got == [tuple(t) for t in qa["path"][:hops]]
    denom = float(max(len(gt), 1))
    return {
        "hit": end in goals,
        "exact": exact,
        "overlap": round(len(set(got) & set(gt)) / denom, 4),
    }


def annotate(rows, problems, mode="typed", optim=None):
    """给 rows 补上 hit / exact / overlap / edge_red / len_excess / optimum。"""
    by_id = {p["qa"]["id"]: p for p in problems}
    optim = optim if optim is not None else optimums_for(problems, mode)
    for r in rows:
        p = by_id[r["id"]]
        hops = len(p["relations"]) if mode == "typed" else p["qa"]["hops"]
        got = [tuple(t) for t in r["path"]]
        gt = [tuple(t) for t in p["qa"]["path"]]
        r.update(score_solution(r["path"], p["qa"], hops))
        r["edge_red"] = round(len(set(got) - set(gt)) / float(max(len(got), 1)), 4)
        opt = optim.get(r["id"])
        r["optimum"] = opt
        r["len_excess"] = (round((len(got) - opt) / float(opt), 4)
                           if (opt and r["found"]) else None)
    return rows


def evaluate(problems, algorithm, graph=None, mode="typed", **kw):
    """run_suite + annotate 的便捷入口（绝大多数实验用这个）。"""
    rows = run_suite(problems, algorithm, graph=graph, mode=mode, **kw)
    return annotate(rows, problems, mode=mode, optim=optimums_for(problems, mode, graph))


# --------------------------------------------------------------------------
# 3. 汇总
# --------------------------------------------------------------------------
def _mean(xs):
    xs = list(xs)
    return sum(xs) / float(len(xs)) if xs else None


def work_unit(stats):
    """
    搬运当量：被创建 / 访问过的节点数。

      图搜索（BFS/A*）：expanded + generated
      MCTS            ：expanded + rollout_steps

    只用于量级比较，**不能**当成「谁更省」的精确论断（口径不同源）。
    """
    if "simulations" in stats:
        return stats["expanded"] + stats.get("rollout_steps", 0)
    return stats["expanded"] + stats.get("generated", 0)


def redundancy(rows):
    """三个冗余口径分别报，不合并成单一数字。"""
    excess = [r["len_excess"] for r in rows if r.get("len_excess") is not None]
    edge = [r.get("edge_red", 0.0) for r in rows]
    red_q = sum(1 for r in rows if not r.get("exact"))
    return {
        "len_excess_mean": round(_mean(excess), 4) if excess else None,
        "edge_red_mean": round(_mean(edge), 4),
        "red_query_ratio": round(red_q / float(max(len(rows), 1)), 4),
        "exact_rate": round((len(rows) - red_q) / float(max(len(rows), 1)), 4),
    }


def summarize(rows):
    """一个配置的四指标汇总（+ 逐题明细，供报告取极值）。"""
    n = max(len(rows), 1)
    expanded = [r["stats"]["expanded"] for r in rows]
    steps = [len(r["path"]) for r in rows]
    works = [work_unit(r["stats"]) for r in rows]
    sims = [r["stats"]["simulations"] for r in rows if "simulations" in r["stats"]]

    out = {
        "mode": rows[0]["mode"] if rows else None,
        "n": len(rows),
        # L1 命中率按口径定义是「找到解且终点 ∈ goal」：内核的 found 只说明
        # 它认为解了，终点是否落在 goal 由 annotate() 的 hit 独立判定。
        # 两个判据都过才算命中，避免内核目标判定的 bug 被 100% 掩盖。
        "success_rate": round(sum(1 for r in rows
                                  if r["found"] and r.get("hit", True)) / float(n), 4),
        "exact_rate": round(sum(1 for r in rows if r.get("exact")) / float(n), 4),
        "avg_overlap": round(_mean([r.get("overlap", 0.0) for r in rows]) or 0.0, 4),
        "avg_expanded": round(_mean(expanded), 4),
        "avg_steps": round(_mean(steps), 4),
        "avg_work": round(_mean(works), 4),
        "avg_ms": round(_mean([r["ms"] for r in rows]), 4),
        "redundancy": redundancy(rows),
        "per_query": [{"id": r["id"], "seed": r["seed"],
                       "expanded": r["stats"]["expanded"],
                       "steps": len(r["path"]),
                       "work": work_unit(r["stats"]),
                       "hit": r.get("hit"), "exact": r.get("exact"),
                       "overlap": r.get("overlap"),
                       "len_excess": r.get("len_excess")} for r in rows],
    }
    if sims:
        out["simulations"] = {"mean": round(_mean(sims), 3),
                              "min": min(sims), "max": max(sims)}
        out["reward_sum"] = round(_mean([r["stats"].get("reward_sum", 0.0)
                                         for r in rows]), 3)
    return out


def paired_delta(rows_a, rows_b, metric="expanded"):
    """
    逐题配对差（按 (题号, 种子) 对齐）。d = A − B：
    d < 0 记 A 胜（更省），d > 0 记 B 胜，相等记平。
    """
    def value(r):
        if metric == "expanded":
            return r["stats"]["expanded"]
        if metric == "steps":
            return len(r["path"])
        if metric == "simulations":
            return r["stats"].get("simulations")
        if metric == "work":
            return work_unit(r["stats"])
        raise ValueError("未知指标：%s" % metric)

    bmap = {(r["id"], r["seed"]): r for r in rows_b}
    deltas, wins, losses, ties = [], 0, 0, 0
    for ra in rows_a:
        rb = bmap.get((ra["id"], ra["seed"]))
        if rb is None:
            continue
        d = value(ra) - value(rb)
        deltas.append(d)
        if d < 0:
            wins += 1
        elif d > 0:
            losses += 1
        else:
            ties += 1
    return {
        "metric": metric,
        "n": len(deltas),
        "wins": wins,        # A 更省
        "losses": losses,    # B 更省
        "ties": ties,
        "mean_delta": round(_mean(deltas), 4) if deltas else None,
        "min_delta": min(deltas) if deltas else None,
        "max_delta": max(deltas) if deltas else None,
    }


def per_query_delta(rows_a, rows_b, metric="expanded"):
    """逐题差（不分种子，取每题首次出现），便于报告点名具体题号。"""
    seen, bmap, out = set(), {(r["id"], r["seed"]): r for r in rows_b}, []
    for ra in rows_a:
        if (ra["id"], ra["seed"]) in seen:
            continue
        seen.add((ra["id"], ra["seed"]))
        rb = bmap.get((ra["id"], ra["seed"]))
        if rb is None:
            continue
        if metric == "expanded":
            a, b = ra["stats"]["expanded"], rb["stats"]["expanded"]
        else:
            a, b = len(ra["path"]), len(rb["path"])
        out.append({"id": ra["id"], "a": a, "b": b, "delta": a - b})
    return out


# --------------------------------------------------------------------------
# 4. 符号校验（融合点 1）：归结可达性
# --------------------------------------------------------------------------
def _fact_clauses(triples):
    """每条三元组一个单位子句 E(头, 关系, 尾)。"""
    from resolution_engine import Literal
    return [{"lits": [Literal.pos("E", h, r, t)],
             "name": "E:%s-%s->%s" % (h, r, t)} for h, r, t in triples]


def _typed_kb(triples, relations):
    """
    typed 口径的子句集（链从左往右拼，第 k 条边必须用 r_k）：
        T1(x,z) ← E(x,r1,z)
        Tk(x,z) ← T(k-1)(x,y) ∧ E(y,r_k,z)
    T_k 的语义 = 「从 x 出发、恰好按 r1..rk 走 k 跳能到 z」。
    变量以 '?' 开头（resolution_engine 的 VARPREFIX），每条会被自动标准分离名。
    """
    from resolution_engine import Literal
    k_max = len(relations)
    kb = _fact_clauses(triples)
    kb.append({"lits": [Literal.neg_lit("E", "?x", relations[0], "?z"),
                        Literal.pos("T1", "?x", "?z")], "name": "R_T1"})
    for k in range(2, k_max + 1):
        kb.append({"lits": [
            Literal.neg_lit("T%d" % (k - 1), "?x", "?y"),
            Literal.neg_lit("E", "?y", relations[k - 1], "?z"),
            Literal.pos("T%d" % k, "?x", "?z"),
        ], "name": "R_T%d" % k})
    return kb


def _free_kb(triples, k_max):
    """
    free 口径的子句集（任意关系，不钉序列）：
        AnyEdge(x,y) ← E(x,r,y)
        A1(x,z) ← AnyEdge(x,z)
        Ak(x,z) ← A(k-1)(x,y) ∧ AnyEdge(y,z)
    """
    from resolution_engine import Literal
    kb = _fact_clauses(triples)
    kb.append({"lits": [Literal.neg_lit("E", "?x", "?r", "?y"),
                        Literal.pos("AnyEdge", "?x", "?y")], "name": "R_AE"})
    kb.append({"lits": [Literal.neg_lit("AnyEdge", "?x", "?z"),
                        Literal.pos("A1", "?x", "?z")], "name": "R_A1"})
    for k in range(2, k_max + 1):
        kb.append({"lits": [
            Literal.neg_lit("A%d" % (k - 1), "?x", "?y"),
            Literal.neg_lit("AnyEdge", "?y", "?z"),
            Literal.pos("A%d" % k, "?x", "?z"),
        ], "name": "R_A%d" % k})
    return kb


def _prove_one(pred, start, goal, kb):
    from resolution_engine import Literal, prove
    _ok, _steps, metrics, _tree = prove(
        Literal.pos(pred, start, goal), mode="optimized", kb=kb,
        record_proof=False)
    return metrics


def symbolic_check(qa, graph=None, relations=None, hops=None, triples=None):
    """
    用归结反证「按题面关系序列能否从 start 走到 goal」。

    relations 给出 ⇒ typed 口径，一次证明 T_k（k = 序列长度）；
    relations 为 None ⇒ free 口径，k 从 1 递增到 hops，首次证明成功即最少跳数。

    返回 {proved, min_hops, goal, iterations, search_space, runtime_ms, mode}。
    口径统一用 optimized（支持集 + 单位优先）：baseline 在本项目已证明更慢，
    195 条事实下更不划算。
    """
    graph = graph or get_graph()
    triples = triples if triples is not None else graph.triples
    start = qa["start"]
    goals = list(qa["goal"])

    if relations is not None:
        k = len(relations)
        kb = _typed_kb(triples, relations)
        for g in goals:
            m = _prove_one("T%d" % k, start, g, kb)
            if m["proved"]:
                return {"mode": "typed", "proved": True, "min_hops": k,
                        "goal": g, "iterations": m["iterations"],
                        "search_space": m["search_space"],
                        "runtime_ms": m["runtime_ms"]}
        m = _prove_one("T%d" % k, start, goals[0], kb)
        return {"mode": "typed", "proved": False, "min_hops": None,
                "goal": None, "iterations": m["iterations"],
                "search_space": m["search_space"],
                "runtime_ms": m["runtime_ms"]}

    hops = hops if hops is not None else qa["hops"]
    total_iter, total_space, total_ms = 0, 0, 0.0
    for k in range(1, hops + 1):
        kb = _free_kb(triples, k)
        for g in goals:
            m = _prove_one("A%d" % k, start, g, kb)
            total_iter += m["iterations"]
            total_space = max(total_space, m["search_space"])
            total_ms += m["runtime_ms"]
            if m["proved"]:
                return {"mode": "free", "proved": True, "min_hops": k,
                        "goal": g, "iterations": total_iter,
                        "search_space": total_space,
                        "runtime_ms": round(total_ms, 4)}
    return {"mode": "free", "proved": False, "min_hops": None, "goal": None,
            "iterations": total_iter, "search_space": total_space,
            "runtime_ms": round(total_ms, 4)}


def symbolic_suite(problems, graph=None, mode="typed"):
    """对一整套题做符号校验，并与 BFS 最少跳数逐题比对。"""
    graph = graph or get_graph()
    optim = optimums_for(problems, mode, graph)
    rows = []
    for p in problems:
        relations = p["relations"] if mode == "typed" else None
        hops = p["hops_typed"] if relations else p["hops_free"]
        r = symbolic_check(p["qa"], graph, relations=relations, hops=hops)
        r["id"] = p["qa"]["id"]
        r["bfs_hops"] = optim.get(p["qa"]["id"])
        r["agree_with_bfs"] = bool(r["proved"] and r["min_hops"] == r["bfs_hops"])
        rows.append(r)
    return rows


# --------------------------------------------------------------------------
# 5. LLM 相关：打分表与抗幻觉对照
# --------------------------------------------------------------------------
def llm_table(assistant, paths):
    """对若干条路径打分（paths = [(名字, 三元组列表), ...]）。"""
    rows = []
    for name, path in paths:
        s = assistant.score_path(path)
        rows.append({
            "path": name,
            "credibility": round(s["credibility"], 4),
            "belief": round(s["belief"], 4),
            "plausibility": round(s["plausibility"], 4),
            "ignorance": round(s["ignorance"], 4),
            "conflict": round(s["conflict"], 4),
            "naive_mean": round(s["naive_mean"], 4),
            # 每维 (评分, 置信度)，便于在报告里指出幻觉源
            "dimensions": {k: (round(v[0], 3), round(v[1], 3))
                           for k, v in s["dimensions"].items()},
            "discounted": s.get("discounted"),
        })
    return rows


def fusion_table(path, graph=None):
    """
    抗幻觉对照（R4.5 的表）：同一路径在 4 种融合方式下的干净 / 幻觉得分。

    「简单平均（无 D-S）」不是 LLMAssistant 的模式，直接用 naive_mean。
    """
    from llm.assist import HallucinatingProvider, LLMAssistant, MockProvider

    configs = [
        ("简单平均（无 D-S）", None),
        ("标准 Dempster", dict(conflict_to_ignorance=False, source_discount=False)),
        ("冲突归未知（无折扣）", dict(conflict_to_ignorance=True, source_discount=False)),
        ("冲突归未知 + 源折扣（默认）", dict(conflict_to_ignorance=True, source_discount=True)),
    ]
    rows = []
    for name, kw in configs:
        kw = kw or {}
        clean = LLMAssistant(provider=MockProvider(), graph=graph, **kw)
        hall = LLMAssistant(provider=HallucinatingProvider(), graph=graph, **kw)
        sc, sh = clean.score_path(path), hall.score_path(path)
        if kw == {}:
            c, h = sc["naive_mean"], sh["naive_mean"]
        else:
            c, h = sc["credibility"], sh["credibility"]
        rows.append({
            "fusion": name,
            "clean": round(c, 3),
            "hallucinated": round(h, 3),
            "drop": round(c - h, 3),
            "ignorance": round(sh["ignorance"], 3),
            "mode": clean.mode,
        })
    return rows


# --------------------------------------------------------------------------
# 6. 原三法基线（融合点 1 / 5 的对照列）
# --------------------------------------------------------------------------
def three_method_baseline():
    """
    原三法的量化基线，供 R6 对照表使用：

      归结  —— 优化版 vs 基础版的迭代 / 搜索空间 / 耗时，以及 5 名学生等级
      D-S   —— 每名学生的 pignistic 分布、未知质量、决策等级
      BN    —— 每名学生的后验分布、决策等级、训练样本数

    只调用各模块的纯函数（learning / 组合 / 决策），不触发它们的打印逻辑。
    """
    from data.students import STUDENTS
    from resolution_engine import optimization_compare, run_resolution_inference
    from uncertainty_reasoning import (THETA, THETA_SET, absence_mass,
                                       combine_all, credit_mass, decide_level,
                                       failed_mass, gpa_mass, pignistic,
                                       trend_mass)
    from bayesian_network import (BAYESIAN_TRAINING_RECORDS, discretize, infer,
                                  learn_parameters)

    # ---- 归结 ----
    res = run_resolution_inference()
    cmp_ = optimization_compare()

    # ---- D-S ----
    ds_levels, ds_ign, ds_conf = {}, [], []
    for sid, s in STUDENTS.items():
        mg, _ = gpa_mass(s["gpa"])
        ma, _ = absence_mass(s["absence_rate"])
        mf, _ = failed_mass(s["failed_courses"], s["failed_credits"])
        mt, _ = trend_mass(s["trend"], s["failed_courses"])
        mc, _ = credit_mass(s["failed_courses"], s["failed_credits"])
        comb = combine_all([mg, ma, mf, mt, mc])
        bet = pignistic(comb)
        ds_levels[sid] = decide_level(bet)
        ds_ign.append(comb.get(THETA_SET, 0.0))
        ds_conf.append(max(bet.values()))

    # ---- BN ----
    prior, likelihood, n = learn_parameters(BAYESIAN_TRAINING_RECORDS)
    bn_levels, bn_max = {}, []
    for sid, s in STUDENTS.items():
        _u, post, _c, level = infer(prior, likelihood, discretize(s))
        bn_levels[sid] = level
        bn_max.append(max(post.values()))

    def _by_name(levels):
        return {STUDENTS[sid]["name"]: levels[sid] for sid in levels}

    agree = {"res_ds": 0, "res_bn": 0, "all3": 0, "n": len(STUDENTS), "diff": []}
    for sid, s in STUDENTS.items():
        a, b, c = res[sid]["level"], ds_levels[sid], bn_levels[sid]
        agree["res_ds"] += int(a == b)
        agree["res_bn"] += int(a == c)
        agree["all3"] += int(a == b == c)
        if not (a == b == c):
            agree["diff"].append({"name": s["name"], "resolution": a,
                                  "ds": b, "bn": c})

    return {
        "resolution": {
            "levels": _by_name({sid: res[sid]["level"] for sid in res}),
            "base_iter": cmp_["sum_base_iter"], "opt_iter": cmp_["sum_opt_iter"],
            "iter_ratio": round(cmp_["sum_base_iter"] / max(cmp_["sum_opt_iter"], 1), 2),
            "base_space": cmp_["sum_base_space"], "opt_space": cmp_["sum_opt_space"],
            "space_ratio": round(cmp_["sum_base_space"] / max(cmp_["sum_opt_space"], 1), 2),
            "base_ms": cmp_["sum_base_time"], "opt_ms": cmp_["sum_opt_time"],
        },
        "ds": {
            "levels": _by_name(ds_levels),
            "ignorance_mean": round(_mean(ds_ign), 4),
            "confidence_mean": round(_mean(ds_conf), 4),
        },
        "bn": {
            "levels": _by_name(bn_levels),
            "sample_size": n,
            "confidence_mean": round(_mean(bn_max), 4),
        },
        "agreement": agree,
    }


# --------------------------------------------------------------------------
# 7. 失败案例（R6.7 字段）
# --------------------------------------------------------------------------
def failure_rows(rows):
    """
    从逐题结果里挑出「不完美」的案例。

    注意：exact=False 不等于「错误」——typed 只钉关系不钉实体，同一关系链
    可能有多条合法实体链（Q6/Q7 是多解题）。因此分类要区分「偏差」与「失效」。
    """
    out = []
    for r in rows:
        if r["found"] and r.get("exact"):
            continue
        qa = r.get("qa") or {}
        path_txt = " → ".join("%s-%s->%s" % tuple(t) for t in r["path"][:4])
        if not r["found"]:
            kind = "F1"
            symptom = "未找到路径"
            root, action = "搜索预算 / 剪枝过强", "调大预算或放宽 policy"
        elif not r.get("hit"):
            kind = "F1"
            symptom = "终点不是目标：%s" % path_txt
            root, action = "状态空间或目标判定有误", "查编码"
        else:
            kind = "偏差"
            symptom = "与标准路径不同但同样合法：%s" % path_txt
            if len(qa.get("goal", [])) > 1:
                root = "多解题（goal 含 %d 个实体，任一命中都算对）" % len(qa["goal"])
            else:
                root = "同一关系链存在多条合法实体链（等价解，非错误）"
            action = "单列说明，不记为错误"
        out.append({
            "qa_id": r["id"], "algorithm": r["label"], "kind": kind,
            "symptom": symptom, "root_cause": root, "action": action,
            "path": r["path"], "seed": r["seed"],
            "reproducible": "python run_r6.py",
        })
    for i, c in enumerate(out, 1):
        c["case_id"] = "C%02d" % i
    return out
