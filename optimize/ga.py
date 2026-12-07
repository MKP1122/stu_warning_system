# -*- coding: utf-8 -*-
"""
==========================================================================
R3-2 遗传算法优化启发式权重
==========================================================================
问题：h(n) 的四个权重 (w1, w2, w3, w4) 手工给定（DEFAULT_WEIGHTS），
      换一道题、换一张图就未必合适。能不能让数据自己挑权重？

编码  染色体 = [w1, w2, w3, w4]（实数向量，各自限制在 WEIGHT_BOUNDS 内）
适应度 在**训练集** QA 上跑 A*：
        fitness = 成功率 − α × 扩展节点比 − β × 路径长度比
        扩展节点比 = 平均扩展节点数 / 无启发式基线（h=None 的 A*）的平均扩展节点数
        路径长度比 = 平均路径跳数 / 题目跳数预算
        → 既要「找得到」，也要「找得省、不绕路」；两个比值归一到 0~1 量级，
          避免 α、β 的量纲被图规模绑架。
选择   锦标赛（k=3），适应度高者胜
交叉   混合交叉（BLX-α）：child = a·p1 + (1−a)·p2，a ~ U(−0.1, 1.1)，逐基因
变异   每个基因以 p=0.25 加 N(0, 0.15·区间) 噪声，再裁剪回区间
精英   每代保留最优 2 个个体，防止退化
终止   固定代数（默认 20），全程固定随机种子 ⇒ 结果可复现

为什么要留出验证集
    只有 10 条 QA，直接在全部题目上挑权重容易「背题」（R6 的过拟合风险）。
    因此默认 Q1~Q7 训练、Q8~Q10 留出：训练集上的收益如果不能在留出集上
    复现，就说明 GA 只是在拟合这 7 条题的具体结构。

公开接口
    evaluate_weights(weights, qa_list, graph) → 一组指标（含逐题明细）
    optimize(...)                             → 最优权重 + 收敛曲线 + 训练/留出指标
"""

import random

from search.astar import search as astar_search
from search.heuristic import (DEFAULT_WEIGHTS, FEATURE_NAMES, WEIGHT_BOUNDS,
                              make_h)

ALPHA_DEFAULT = 0.50    # 扩展节点惩罚
BETA_DEFAULT = 0.30     # 路径长度惩罚


def _clip(weights):
    """把权重裁剪回各自的搜索区间。"""
    return tuple(min(max(float(v), lo), hi)
                 for v, (lo, hi) in zip(weights, WEIGHT_BOUNDS))


def _baseline_expansions(qa_list, graph):
    """无启发式基线：f = g（A* 的 h=None 退化形式）。"""
    base = []
    for qa in qa_list:
        _found, _path, stats = astar_search(
            qa["start"], qa["goal"], graph, h=None, hops=qa["hops"],
            relations=qa.get("relations"))
        base.append(max(stats["expanded"], 1))
    return base


def evaluate_weights(weights, qa_list, graph, baseline=None,
                     alpha=ALPHA_DEFAULT, beta=BETA_DEFAULT, with_rows=False):
    """
    用给定权重在 qa_list 上跑 A*，返回汇总指标。

    返回字典：success_rate / avg_expanded / avg_depth /
              exp_ratio / depth_ratio / fitness（+ 可选 rows 逐题明细）
    """
    if baseline is None:
        baseline = _baseline_expansions(qa_list, graph)

    total = max(len(qa_list), 1)
    found_n = 0
    sum_exp = 0
    sum_depth = 0
    sum_hops = 0
    rows = []

    for qa, base_exp in zip(qa_list, baseline):
        h = make_h(graph, qa["goal"], weights)
        found, path, stats = astar_search(
            qa["start"], qa["goal"], graph, h=h, hops=qa["hops"],
            relations=qa.get("relations"))
        found_n += int(found)
        sum_exp += stats["expanded"]
        sum_depth += len(path)
        sum_hops += qa["hops"]
        if with_rows:
            rows.append({
                "id": qa["id"],
                "found": found,
                "expanded": stats["expanded"],
                "baseline_expanded": base_exp,
                "depth": len(path),
                "hops": qa["hops"],
                "path": path,
            })

    success_rate = found_n / total
    avg_exp = sum_exp / total
    avg_depth = sum_depth / total
    base_avg = sum(baseline) / total
    exp_ratio = avg_exp / max(base_avg, 1.0)
    depth_ratio = avg_depth / max(sum_hops / total, 1.0)
    fitness = success_rate - alpha * exp_ratio - beta * depth_ratio

    out = {
        "weights": tuple(weights),
        "success_rate": success_rate,
        "avg_expanded": avg_exp,
        "avg_depth": avg_depth,
        "exp_ratio": exp_ratio,
        "depth_ratio": depth_ratio,
        "fitness": fitness,
        "success_n": found_n,
        "total": total,
    }
    if with_rows:
        out["rows"] = rows
    return out


def _tournament(pop, rng, k=3):
    """锦标赛选择：随机抽 k 个，取适应度最高者。"""
    contenders = [rng.choice(pop) for _ in range(k)]
    return max(contenders, key=lambda ind: ind["fitness"])


def _crossover(p1, p2, rng):
    """BLX-α 混合交叉，逐基因。"""
    child = []
    for a, b in zip(p1, p2):
        alpha = rng.uniform(-0.1, 1.1)
        child.append(alpha * a + (1.0 - alpha) * b)
    return _clip(child)


def _mutate(weights, rng, rate=0.25, scale=0.15):
    """高斯变异：每个基因独立以 rate 概率加噪。"""
    out = list(weights)
    for i, (lo, hi) in enumerate(WEIGHT_BOUNDS):
        if rng.random() < rate:
            out[i] += rng.gauss(0.0, scale * (hi - lo))
    return _clip(out)


def optimize(qa_train, graph, qa_val=None, pop_size=24, generations=20,
             seed=42, alpha=ALPHA_DEFAULT, beta=BETA_DEFAULT):
    """
    遗传算法主入口。

    参数
      qa_train / qa_val 训练集 / 留出集（val 为空则只在训练集上评估）
      pop_size          种群规模
      generations       代数
      seed              随机种子（全程固定，结果可复现）
    返回
      {"best_weights", "best_fitness", "history", "train", "val", "evaluations"}
    """
    rng = random.Random(seed)
    baseline_train = _baseline_expansions(qa_train, graph)

    cache = {}

    def fitness_of(weights):
        key = tuple(round(w, 6) for w in weights)
        if key not in cache:
            cache[key] = evaluate_weights(
                weights, qa_train, graph, baseline=baseline_train,
                alpha=alpha, beta=beta)["fitness"]
        return cache[key]

    # ---- 初始化：一个手工基线 + 其余随机 ----
    pop = []
    for i in range(pop_size):
        if i == 0:
            genes = _clip(DEFAULT_WEIGHTS)
        else:
            genes = _clip(tuple(rng.uniform(lo, hi) for lo, hi in WEIGHT_BOUNDS))
        pop.append({"weights": genes, "fitness": fitness_of(genes)})

    history = []
    for gen in range(generations):
        pop.sort(key=lambda ind: ind["fitness"], reverse=True)
        best = pop[0]
        history.append({
            "generation": gen + 1,
            "best_fitness": best["fitness"],
            "mean_fitness": sum(ind["fitness"] for ind in pop) / len(pop),
            "best_weights": best["weights"],
        })

        # ---- 精英 ----
        new_pop = [dict(ind) for ind in pop[:2]]

        # ---- 繁殖 ----
        while len(new_pop) < pop_size:
            p1 = _tournament(pop, rng)["weights"]
            p2 = _tournament(pop, rng)["weights"]
            child = _mutate(_crossover(p1, p2, rng), rng)
            new_pop.append({"weights": child, "fitness": fitness_of(child)})
        pop = new_pop

    pop.sort(key=lambda ind: ind["fitness"], reverse=True)
    best_weights = pop[0]["weights"]

    train = evaluate_weights(best_weights, qa_train, graph,
                             baseline=baseline_train, alpha=alpha, beta=beta,
                             with_rows=True)
    val = None
    if qa_val:
        val = evaluate_weights(best_weights, qa_val, graph,
                               alpha=alpha, beta=beta, with_rows=True)

    return {
        "best_weights": best_weights,
        "best_fitness": pop[0]["fitness"],
        "history": history,
        "train": train,
        "val": val,
        "evaluations": len(cache),
        "feature_names": FEATURE_NAMES,
    }


# ==========================================================================
# 第 6 步：RAG 超参 GA（λ1 / λ2 / τ_keep / keep_n）
# ==========================================================================
class _EncChannel(object):
    """把一次训练的编码器包成 rerank 需要的 score(query) 通道。"""

    def __init__(self, docs, encoder):
        self.docs = docs
        self.doc_ids = [d["doc_id"] for d in docs]
        self.encoder = encoder
        self.encoder.index(docs)

    def score(self, question):
        vec = self.encoder.encode_questions([question])[0]
        sims = self.encoder.doc_matrix @ vec
        return {doc_id: float(sims[i]) for i, doc_id in enumerate(self.doc_ids)}

    def search(self, question, k=20):
        return self.encoder.search(question, k=k)


def _rag_decode(genes):
    lam_rank = min(max(float(genes[0]), 0.0), 1.0)
    lam_fact = min(max(float(genes[1]), 0.0), 1.0)
    tau = min(max(float(genes[2]), 0.0), 0.6)
    keep_n = 5 if genes[3] < 5.5 else 6
    return lam_rank, lam_fact, tau, keep_n


def _rag_fitness(genes, ctx):
    """适应度 = 0.5×稠密 dev nDCG@5 + 0.5×重排 dev nDCG@5。"""
    from enc import dual_encoder as dual
    from eval import ablation
    from retrieve import rerank

    lam_rank, lam_fact, tau, keep_n = _rag_decode(genes)
    key = (round(lam_rank, 3), round(lam_fact, 3), round(tau, 3), keep_n)
    if key in ctx["cache"]:
        return ctx["cache"][key]

    model, _info = dual.train(epochs=ctx["search_epochs"], lam_rank=lam_rank,
                              lam_fact=lam_fact, verbose=False,
                              mapping=ctx["mapping"])
    channel = _EncChannel(ctx["docs"], model)

    dense_rows, rerank_rows = [], []
    for item in ctx["dev_items"]:
        scores = channel.score(item["question"])
        top = [d for d, _s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
               if ctx["doc_by_id"][d].get("split") == "dev"][:5]
        dense_rows.append({"id": item["id"], "gold_docs": item["doc_ids"],
                           "retrieved": top})

        candidates, intent = rerank.collect_candidates(
            item["question"], ctx["index"], channel, ctx["graph"], split="dev")
        ranked = rerank.rank(item["question"], candidates, intent,
                             ctx["model"], ctx["doc_by_id"])
        kept = [r["doc_id"] for r in ranked if r["score"] >= tau][:min(keep_n, 5)]
        if not kept and ranked:
            kept = [ranked[0]["doc_id"]]
        rerank_rows.append({"id": item["id"], "gold_docs": item["doc_ids"],
                            "retrieved": kept})

    dense_ndcg = sum(ablation.row_ndcg(r) for r in dense_rows) / float(len(dense_rows))
    rerank_ndcg = sum(ablation.row_ndcg(r) for r in rerank_rows) / float(len(rerank_rows))
    fitness = 0.5 * dense_ndcg + 0.5 * rerank_ndcg
    ctx["cache"][key] = fitness
    return fitness


def _rag_clip(genes):
    return [min(max(float(genes[0]), 0.0), 1.0),
            min(max(float(genes[1]), 0.0), 1.0),
            min(max(float(genes[2]), 0.0), 0.6),
            5.0 if genes[3] < 5.5 else 6.0]


def optimize_rag(pop_size=4, generations=2, search_epochs=4, seed=6,
                 output=None):
    """
    GA 搜 λ1 / λ2 / τ_keep / keep_n，落 `results/rag/runs/ga.json`。

    适应度只读 dev；短轮训练用于搜索，最终是否采纳由报告给出，不静默覆盖
    第 3 步已验证的 encoder.npz。
    """
    import json
    import os
    import random

    from data.corpus import load_corpus
    from data.qa_rag import load_qa
    from eval.equivalence import gold_classes
    from retrieve import bm25, rerank
    from search.graph import DocGraph

    docs = load_corpus()["docs"]
    items = load_qa()["items"]
    dev_items = [it for it in items if it.get("split") == "dev"]
    mapping, _ = gold_classes(docs)
    ctx = {
        "docs": docs,
        "doc_by_id": {d["doc_id"]: d for d in docs},
        "dev_items": dev_items,
        "index": bm25.build_index(docs),
        "graph": DocGraph(docs),
        "model": rerank.load(),
        "mapping": mapping,
        "search_epochs": search_epochs,
        "cache": {},
    }
    if ctx["model"] is None:
        raise RuntimeError("先跑 python -m retrieve.rerank 生成重排权重")

    rng = random.Random(seed)
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 0.6), (5.0, 6.0)]
    pop = []
    for i in range(pop_size):
        if i == 0:
            genes = _rag_clip([0.5, 0.5, 0.0, 5.0])
        else:
            genes = _rag_clip([rng.uniform(lo, hi) for lo, hi in bounds])
        pop.append({"genes": genes, "fitness": _rag_fitness(genes, ctx)})

    history = []
    for gen in range(generations):
        pop.sort(key=lambda ind: ind["fitness"], reverse=True)
        history.append({"generation": gen + 1,
                        "best_fitness": pop[0]["fitness"],
                        "best_genes": pop[0]["genes"]})
        new_pop = [dict(ind) for ind in pop[:2]]
        while len(new_pop) < pop_size:
            p1 = max(rng.sample(pop, min(3, len(pop))), key=lambda x: x["fitness"])["genes"]
            p2 = max(rng.sample(pop, min(3, len(pop))), key=lambda x: x["fitness"])["genes"]
            child = []
            for a, b in zip(p1, p2):
                alpha = rng.uniform(-0.1, 1.1)
                child.append(alpha * a + (1.0 - alpha) * b)
            for i, (lo, hi) in enumerate(bounds):
                if rng.random() < 0.25:
                    child[i] += rng.gauss(0.0, 0.15 * (hi - lo))
            child = _rag_clip(child)
            new_pop.append({"genes": child, "fitness": _rag_fitness(child, ctx)})
        pop = new_pop

    pop.sort(key=lambda ind: ind["fitness"], reverse=True)
    best = pop[0]
    lam_rank, lam_fact, tau, keep_n = _rag_decode(best["genes"])
    result = {
        "best": {"lambda_rank": round(lam_rank, 4),
                 "lambda_fact": round(lam_fact, 4),
                 "tau_keep": round(tau, 4), "keep_n": keep_n},
        "best_fitness": round(best["fitness"], 6),
        "history": history,
        "evaluations": len(ctx["cache"]),
        "search_epochs": search_epochs,
        "adopted": False,
        "note": "GA 只搜参并报告；encoder 仍用第 3 步权重，除非人工确认重训。",
    }
    if output is None:
        output = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "results", "rag", "runs", "ga.json")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, sort_keys=True)
    print("GA 最优：λ1=%.3f λ2=%.3f τ=%.3f keep_n=%d  fitness=%.4f"
          % (lam_rank, lam_fact, tau, keep_n, best["fitness"]))
    print("  → %s" % output)
    return result


if __name__ == "__main__":
    optimize_rag()
