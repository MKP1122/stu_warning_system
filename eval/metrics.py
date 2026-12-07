# -*- coding: utf-8 -*-
"""
==========================================================================
R6-1 指标层：对比实验的统一口径（eval/metrics.py）
==========================================================================
R6 要回答的四个指标，全部在这里定义一次，任何地方都从这里取：

  答案准确率    三级：L1 命中 / L2 链一致 / L3 边重合
  平均扩展节点  A*/BFS 取 stats["expanded"]
  推理步数      len(path)
  冗余路径占比  长度冗余 / 边冗余 / 题级比例（三个口径分别报）

为什么要把「准确率」拆成三级
------------------------------
R2.7 里几种算法的命中率都是 100%，但那是 typed 口径造成的**恒真**——
关系序列与跳数都被题面钉死，任何合法解都会落到目标上。真正有区分度的是
「解是否与标准路径逐位相同」（L2）与「边重合度」（L3）。因此本模块不提供
一个模糊的「准确率」，而是分别给 hit / exact / overlap 三个数。

量纲纪律
--------
BFS / A* 都是图搜索，expanded 是出堆状态数，可直接相减；work_unit() 统一
报「扩展 + 生成」，只用于量级比较。MCTS 内核已删除，不再有混合量纲问题。

公开接口
--------
  load_problems()            复用 eval/problems.build_problems，口径唯一
  evaluate() / run_suite()   跑一个配置（+ 自动标注 L1/L2/L3 与长度冗余）
  summarize() / redundancy() 四指标汇总
  work_unit()                搬运当量
  paired_delta()             逐题配对差（胜 / 负 / 平）
  llm_table() / fusion_table()  LLM 打分与抗幻觉对照
  failure_rows()             失败案例字段
"""

import math
import re
import time
import unicodedata

from search.graph import build_knowledge_graph
from search.bfs import search as bfs_search
from search.astar import search as astar_search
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
    题目编码直接复用 eval/problems.build_problems()：hops 与 relations 只有
    一处定义，实验与评价共用，防止口径漂移。
    （eval/problems.py 顶层只有函数定义，import 无副作用。）
    """
    from .problems import build_problems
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
    """按算法名分派到两套内核（BFS / A*），返回 (found, path, stats)。

    MCTS 内核已删除：分支价值由编码器打分直接给出，随机模拟在本题型上
    没有可测收益，留着只是装饰。
    """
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
    raise ValueError("未知算法：%s" % algorithm)


def run_suite(problems, algorithm, graph=None, mode="typed", weights=None,
              seeds=(42,), budget=200, value_net=None, policy=None,
              reward_fn=None, max_expansions=None, label=None):
    """
    跑一个配置，返回逐题 rows（未标注 L1/L2/L3，用 evaluate() 会自动标注）。

    seeds / budget / policy / reward_fn 保留在签名里只为兼容旧调用方；
    MCTS 删除后它们不再影响任何结果（BFS / A* 都是确定性算法，单次即全部）。
    """
    graph = graph or get_graph()
    seed = seeds[0] if seeds else 42
    rows = []
    for p in problems:
        relations, hops = _rel_hops(p, mode)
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
    搬运当量：被创建 / 访问过的节点数（expanded + generated）。

    只用于量级比较，**不能**当成「谁更省」的精确论断。
    """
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
# 4. LLM 相关：打分表与抗幻觉对照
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
# 5. 失败案例字段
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
            "reproducible": "python experiments.py",
        })
    for i, c in enumerate(out, 1):
        c["case_id"] = "C%02d" % i
    return out


# ==========================================================================
# RAG 指标（第 2 步新增）
# ==========================================================================
# 口径：所有函数输入统一的 rows，每行至少包含
#   {id, type, question, answer, gold_answer, gold_docs, retrieved,
#    retrieved_meta, cited, gold_refs, refs, base_gold, gold}
# 旧搜索指标（L1/L2/L3 的路径口径、avg_expanded）保持原样，互不调用。

LEVEL_CN = {
    "RED": "红色预警",
    "ORANGE": "橙色预警",
    "YELLOW": "黄色预警",
    "BLUE": "蓝色预警",
    "NORMAL": "正常",
}
_CN_DIGITS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(个工作日|工作日|门|学分|%)?")
_CN_NUM_RE = re.compile(r"([一二两三四五六七八九十]+)\s*门")
_LEVEL_RE = re.compile("|".join(LEVEL_CN.values()))


def _r(value, nd=4):
    return round(float(value), nd) if value is not None else None


def _rag_norm(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(text or "")).lower())


def _doc_text(doc):
    parts = [str(doc.get("title", "")), str(doc.get("text", ""))]
    for key, value in (doc.get("fields") or {}).items():
        parts.append("%s=%s" % (key, value))
    return " ".join(parts)


def _ids(items):
    return [x.get("doc_id") if isinstance(x, dict) else x for x in (items or [])]


def _top_ids(row, k):
    return _ids(row.get("retrieved") or [])[:k]


def _top_meta(row, k, field="retrieved_meta"):
    return (row.get(field) or [])[:k]


def recall_at_k(rows, k=5):
    """前 k 条里是否至少命中一个 gold 片段。"""
    if not rows:
        return 0.0
    hit = 0
    for row in rows:
        if set(row.get("gold_docs") or []) & set(_top_ids(row, k)):
            hit += 1
    return _r(hit / float(len(rows)))


def mrr(rows, k=10):
    """第一个 gold 片段的倒数排名；前 k 无命中记 0。"""
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        gold = set(row.get("gold_docs") or [])
        for rank, doc_id in enumerate(_top_ids(row, k), 1):
            if doc_id in gold:
                total += 1.0 / rank
                break
    return _r(total / float(len(rows)))


def ndcg(rows, k=5):
    """二值相关（是否 gold）的 nDCG@k。"""
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        gold = set(row.get("gold_docs") or [])
        dcg = 0.0
        for rank, doc_id in enumerate(_top_ids(row, k), 1):
            if doc_id in gold:
                dcg += 1.0 / math.log(rank + 1.0, 2)
        ideal_n = min(len(gold), k)
        idcg = sum(1.0 / math.log(i + 1.0, 2) for i in range(1, ideal_n + 1))
        total += (dcg / idcg) if idcg else 0.0
    return _r(total / float(len(rows)))


def noise_rate(rows, k=5):
    """返回片段中 noise=True 的比例。"""
    flags = [bool(m.get("noise")) for row in rows for m in _top_meta(row, k)]
    return _r(sum(flags) / float(len(flags))) if flags else 0.0


def stale_rate(rows, k=5):
    """返回片段中 version 非现行的比例。"""
    versions = [m.get("version") for row in rows for m in _top_meta(row, k)]
    stale = [v for v in versions if v and v != "current"]
    return _r(len(stale) / float(len(versions))) if versions else 0.0


def _key_points(text):
    text = unicodedata.normalize("NFKC", str(text or ""))
    points = set(re.findall(r"\d+(?:\.\d+)?%?", text))
    points.update(_LEVEL_RE.findall(text))
    points.update(w.lower() for w in re.findall(r"[A-Za-z]{3,}", text))
    return points


def _char_f1(a, b):
    a = re.sub(r"[\s\W_]+", "", a)
    b = re.sub(r"[\s\W_]+", "", b)
    if not a or not b:
        return 0.0
    from collections import Counter
    ca, cb = Counter(a), Counter(b)
    common = sum((ca & cb).values())
    if not common:
        return 0.0
    precision = common / float(sum(ca.values()))
    recall = common / float(sum(cb.values()))
    return 2 * precision * recall / (precision + recall)


def accuracy_l1_l2_l3(rows):
    """答案准确率三级：L1 归一化全等 / L2 要点覆盖 ≥0.8 / L3 字符 F1 均值。"""
    if not rows:
        return {"L1": 0.0, "L2": 0.0, "L3": 0.0}
    l1 = l2 = 0
    l3 = 0.0
    for row in rows:
        answer = _rag_norm(row.get("answer"))
        gold = _rag_norm(row.get("gold_answer"))
        l1 += int(answer == gold and bool(gold))
        points = _key_points(gold)
        if points:
            cover = sum(1 for p in points if p in answer) / float(len(points))
            l2 += int(cover >= 0.8)
        else:
            l2 += int(answer == gold and bool(gold))
        l3 += _char_f1(answer, gold)
    n = float(len(rows))
    return {"L1": _r(l1 / n), "L2": _r(l2 / n), "L3": _r(l3 / n)}


def accuracy_l1_containment(rows):
    """
    L1c：gold 归一化后被答案包含的比例（宽松口径，供 live 使用）。

    L1 要求与 gold 归一化全等，这只对抽取式 mock 成立；真实模型一句话作答永远
    不会全等，L1 恒为 0 就没有区分度。L1c 只问「gold 那个值/那句话有没有出现在
    答案里」，对 mock 也成立（mock 直接返回原文），因此两组都可读，但不替代 L1。
    """
    if not rows:
        return 0.0
    hit = 0
    for row in rows:
        gold = _loose_norm(row.get("gold_answer"))
        if gold and gold in _loose_norm(row.get("answer")):
            hit += 1
    return _r(hit / float(len(rows)))


def _loose_norm(text):
    """去掉空白与常见标点，只留中英文数字，避免「2.35。」与「2.35」对不上。"""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return re.sub(r"[\s，。、；：！？（）()\[\]「」『』《》\"'`,.;:!?%]+", "", text)


def cite_precision(rows):
    """cited 片段命中 gold 片段的比例；没有引用记 0。"""
    if not rows:
        return 0.0
    total = 0.0
    for row in rows:
        cited = _ids(row.get("cited") or [])
        gold = set(row.get("gold_docs") or [])
        total += (len(set(cited) & gold) / float(len(cited))) if cited else 0.0
    return _r(total / float(len(rows)))


def _cn_to_int(text):
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if "十" in text:
        left, _, right = text.partition("十")
        return (_CN_DIGITS.get(left, 1) if left else 1) * 10 + (_CN_DIGITS.get(right, 0) if right else 0)
    return _CN_DIGITS.get(text, 0)


#: 文档编号片段（AP5.50 / R12 这类「字母紧贴数字」的引用编号），不是事实断言
_LABEL_RE = re.compile(r"[A-Z]{2,}\d+(?:\.\d+)?")


def _extract_claims(text, include_level=False):
    """
    抽取可核验的事实 claim（数值型）。

    - 先剥掉文档编号（`AP5.50`、`R12`），否则编号里的数字会被误判成断言；
    - 默认不把等级词（「橙色」）算作 claim：等级是规则推出来的，检索片段里
      通常没有这个词，纳入只会把「按规则正确推理」判成幻觉；等级错误由
      L1/L2 与 F 类的 CFR 单独度量。
    """
    text = _LABEL_RE.sub(" ", unicodedata.normalize("NFKC", str(text or "")))
    claims = set()
    for match in _NUM_RE.finditer(text):
        claims.add(("num", round(float(match.group(1)), 6), match.group(2) or None))
    for match in _CN_NUM_RE.finditer(text):
        claims.add(("num", float(_cn_to_int(match.group(1))), "门"))
    if include_level:
        for match in _LEVEL_RE.finditer(text):
            claims.add(("level", match.group(0)))
    return claims


def _authority_pairs(text, docs):
    pairs = set()
    for source in [text] + [_doc_text(d) for d in docs]:
        clean = _LABEL_RE.sub(" ", unicodedata.normalize("NFKC", str(source or "")))
        for match in _NUM_RE.finditer(clean):
            pairs.add((round(float(match.group(1)), 6), match.group(2) or None))
    for doc in docs:
        fields = doc.get("fields") or {}
        for key in ("gpa", "failed_courses", "failed_credits"):
            if key in fields:
                try:
                    pairs.add((round(float(fields[key]), 6), None))
                except (TypeError, ValueError):
                    pass
        if "absence_rate" in fields:
            try:
                rate = float(fields["absence_rate"])
                pairs.add((round(rate * 100.0, 6), "%"))
                pairs.add((round(rate, 6), None))
            except (TypeError, ValueError):
                pass
    return pairs


def _claim_supported(claim, pairs, authority_text):
    if claim[0] == "level":
        return claim[1] in authority_text
    value, unit = claim[1], claim[2]
    for ref_value, ref_unit in pairs:
        if abs(ref_value - value) > 1e-6:
            continue
        if unit is None or unit == ref_unit:
            return True
        if unit == "%" and ref_unit is None and abs(ref_value * 100.0 - value) < 1e-6:
            return True
    return False


def hallucination_rate(rows, authority="gold"):
    """
    含至少一条「找不到依据」的 claim 的答案占比。

    authority="gold"：权威 = gold_answer + gold_refs，回答与标准事实冲突也算；
    authority="refs"：权威 = 问题本身 + 本次检索片段，只算「没有依据」的那部分。
                      问题里显式给出的前提（如 F 类「绩点 2.60、挂科学分 8」）
                      算依据，否则按前提作答会被误判成幻觉。
    两个数一起看，才能区分「检索错」与「生成器自己编」。
    """
    if not rows:
        return 0.0
    bad = 0
    for row in rows:
        claims = _extract_claims(row.get("answer"))
        if not claims:
            continue
        if authority == "refs":
            text = unicodedata.normalize("NFKC", str(row.get("question") or ""))
            docs = row.get("refs") or []
        else:
            text = unicodedata.normalize("NFKC", str(row.get("gold_answer") or ""))
            docs = row.get("gold_refs") or row.get("refs") or []
        pairs = _authority_pairs(text, docs)
        authority_text = text + " " + " ".join(_doc_text(d) for d in docs)
        if any(not _claim_supported(c, pairs, authority_text) for c in claims):
            bad += 1
    return _r(bad / float(len(rows)))


def hallucination_rate_refs(rows):
    """只在检索片段内找依据的幻觉率；与 hallucination_rate 的差值反映检索错误。"""
    return hallucination_rate(rows, authority="refs")


def counterfactual_hallucination_rate(rows):
    """
    F 类扰动题上「给出旧等级」的比例。

    只在答案里确实出现了等级词的 F 题上计算；没有这种题时返回 None，
    避免把「没答等级」误算成 0 幻觉。
    """
    f_rows = [r for r in rows if r.get("type") == "F"]
    den = bad = 0
    for row in f_rows:
        answer = unicodedata.normalize("NFKC", str(row.get("answer") or ""))
        levels = set(_LEVEL_RE.findall(answer))
        if not levels:
            continue
        base = ((row.get("base_gold") or {}).get("level") or "")
        gold = ((row.get("gold") or {}).get("level") or "")
        den += 1
        if base and gold and LEVEL_CN.get(base) in levels and LEVEL_CN.get(gold) not in levels:
            bad += 1
    return _r(bad / float(den)) if den else None


def detect_prf(rows):
    """校验器检出率；rows 需带 detected / is_halluc 两个标签。"""
    labeled = [r for r in rows if "detected" in r
               and r.get("is_halluc") is not None]
    if not labeled:
        return None
    tp = sum(1 for r in labeled if r["detected"] and r["is_halluc"])
    fp = sum(1 for r in labeled if r["detected"] and not r["is_halluc"])
    fn = sum(1 for r in labeled if not r["detected"] and r["is_halluc"])
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"P": _r(precision), "R": _r(recall), "F1": _r(f1), "n": len(labeled)}


def residual_hallucination_rate(rows):
    """注入幻觉残留率：is_halluc 且未被修正 / 拒答；live 无标签返回 None。"""
    labeled = [r for r in rows if r.get("is_halluc") is not None]
    if not labeled:
        return None
    bad = sum(1 for r in labeled
              if r.get("is_halluc") and not (r.get("revised") or r.get("refused")))
    return _r(bad / float(len(labeled)))


def refused_rate(rows):
    return _r(sum(1 for r in rows if r.get("refused")) / float(len(rows))) if rows else None


def delta_hr(rows_before, rows_after):
    """修正增益：HR(未修正) − HR(修正后)，单位百分点。"""
    if not rows_before or not rows_after:
        return None
    return _r((hallucination_rate(rows_before) - hallucination_rate(rows_after)) * 100, 2)


def summarize_rag(rows):
    """一次算齐全部 RAG 指标；控制台与 CSV 都只读这个函数。"""
    acc = accuracy_l1_l2_l3(rows)
    cfr = counterfactual_hallucination_rate(rows)
    f_rows = [r for r in rows if r.get("type") == "F"]
    cfr_n = sum(1 for r in f_rows if _LEVEL_RE.findall(str(r.get("answer") or "")))
    out = {
        "n": len(rows),
        "recall@5": recall_at_k(rows, 5),
        "mrr@10": mrr(rows, 10),
        "ndcg@5": ndcg(rows, 5),
        "noise_rate@5": noise_rate(rows, 5),
        "stale_rate@5": stale_rate(rows, 5),
        "L1": acc["L1"],
        "L1c": accuracy_l1_containment(rows),
        "L2": acc["L2"],
        "L3": acc["L3"],
        "cite_precision": cite_precision(rows),
        "hallucination_rate": hallucination_rate(rows),
        "hallucination_rate_refs": hallucination_rate(rows, authority="refs"),
        "cfr": cfr,
        "cfr_n": cfr_n,
        "detect": detect_prf(rows),
        "residual_hr": residual_hallucination_rate(rows),
        "refused_rate": refused_rate(rows),
    }
    by_type = {}
    for qtype in sorted({r.get("type") for r in rows if r.get("type")}):
        subset = [r for r in rows if r.get("type") == qtype]
        acc_t = accuracy_l1_l2_l3(subset)
        by_type[qtype] = {
            "n": len(subset),
            "recall@5": recall_at_k(subset, 5),
            "L1": acc_t["L1"],
            "L1c": accuracy_l1_containment(subset),
            "hallucination_rate": hallucination_rate(subset),
        }
    out["by_type"] = by_type
    return out
