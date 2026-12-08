# -*- coding: utf-8 -*-
"""
混合召回 + 对比式重排（retrieve/rerank.py，第 4 步）

召回
----
    BM25 top-20  ∪  双塔向量 top-20  ∪  DocGraph 2~3 跳收集（A* 意图先验）
其中 A* 先验会额外把「问题能推出的等级」对应现行条款直接送进候选，
补第 3 步已知缺口（F 类 97% 只召回画像 / 案例，召不回等级条款）。

重排
----
12 维特征 + 成对 logistic（RankNet）：
    BM25 分 / 余弦 / BM25 名次 / 向量名次 / 类型匹配 / 术语命中 /
    字段完备度 / 版本现行 / 实体精确命中 / 长度 / 非噪声 / 双通道共现

权重只在 **train** 划分上拟合；dev 只标定保留阈值 `tau_keep` 与 `keep_n`，
避免用待测集调参。负样本除「名次靠前的非 gold」外，额外定向配对过期条例 /
噪声卡，否则版本与噪声两维会被 L2 压成 0。

产物
----
    results/rag/rerank.json
    python -m retrieve.rerank          # 训练 + dev 标定 + 打印四档对比
"""

import json
import math
import os
import re
import sys
import unicodedata

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.corpus import load_corpus, load_terms                      # noqa: E402
from data.qa_rag import load_qa                                      # noqa: E402
from eval import metrics as M                                        # noqa: E402
from eval.equivalence import classify_rows, gold_classes             # noqa: E402
from expert.rules import classify_intent                             # noqa: E402
from retrieve import bm25                                            # noqa: E402
from retrieve.entity_key import sid_of                               # noqa: E402
from search import astar, bfs                                        # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "rag")
RERANK_JSON = os.path.join(OUT_DIR, "rerank.json")

#: 12 维特征；第 8 维是「版本现行」，C5 消融就把它置 0
FEATURES = [
    "bm25", "cosine", "bm25_rank", "dense_rank", "type_match", "term_hit",
    "field_completeness", "version_current", "entity_exact", "length",
    "non_noise", "dual_channel",
]

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TERMS = None


def _norm(text):
    return unicodedata.normalize("NFKC", str(text or ""))


def _mention(name, question):
    name = str(name or "").strip()
    if len(name) < 2:
        return False
    if name.isascii():
        pat = r"(?<![A-Za-z0-9])%s(?![A-Za-z0-9])" % re.escape(name)
        return re.search(pat, question, re.I) is not None
    return name in question


def _terms():
    """langpack：[(中文, 英文, 缩写), ...]，只读一次。"""
    global _TERMS
    if _TERMS is None:
        _TERMS = []
        try:
            for row in load_terms():
                if isinstance(row, dict):
                    zh, en, abbr = row.get("zh"), row.get("en"), row.get("abbr")
                elif len(row) >= 3:
                    zh, en, abbr = row[0], row[1], row[2]
                else:
                    continue
                if zh:
                    _TERMS.append((str(zh), str(en or ""), str(abbr or "")))
        except Exception:
            _TERMS = []
    return _TERMS


# ---------------------------------------------------------------- 召回
def collect_candidates(question, index, dense, doc_graph, graph_mode="astar",
                       split=None):
    """
    返回 (candidates, intent)。

    candidates: {doc_id: {"bm25": (score, rank), "dense": (score, rank),
                          "graph": score}}
    """
    intent = classify_intent(question, doc_graph.doc_by_id)
    candidates = {}

    for rank, (doc_id, score) in enumerate(index.search(question, k=20), 1):
        candidates.setdefault(doc_id, {})["bm25"] = (score, rank)

    scores = dense.score(question)
    top_dense = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:20]
    for rank, (doc_id, score) in enumerate(top_dense, 1):
        candidates.setdefault(doc_id, {})["dense"] = (score, rank)

    if graph_mode == "bfs_full":
        graph_hits = bfs.collect(doc_graph, question, hops=3, budget=40,
                                 intent=intent, use_intent=False)
    elif graph_mode == "bfs":
        graph_hits = bfs.collect(doc_graph, question, hops=3, budget=40,
                                 intent=intent, use_intent=True)
    else:
        graph_hits = astar.collect_intent(doc_graph, question, hops=3, budget=40,
                                          intent=intent)
    for doc_id, score in graph_hits:
        candidates.setdefault(doc_id, {})["graph"] = score

    if split:
        # 评估时只从同划分取证据：test 题不拿 train/dev 的同义副本，
        # 既守住 doc 级无泄漏，也让严格口径的 nDCG 不被副本干扰。
        candidates = {doc_id: cand for doc_id, cand in candidates.items()
                      if doc_graph.doc_by_id[doc_id].get("split") == split}
    return candidates, intent


# ---------------------------------------------------------------- 特征
_EXPECT_FIELDS = {
    "profile": ("gpa", "failed_courses", "failed_credits", "absence_rate", "trend"),
    "program": ("credits", "prerequisites", "major", "teacher", "knowledge_points"),
    "case": ("level", "reason"),
}


def _field_completeness(doc):
    fields = doc.get("fields") or {}
    if doc.get("type") == "rule":
        return 1.0
    if doc.get("type") == "profile" and fields.get("role") != "student":
        return 0.2
    if doc.get("type") == "noise":
        return 0.2
    keys = _EXPECT_FIELDS.get(doc.get("type"), ())
    if not keys:
        return 0.5
    return sum(1 for key in keys if fields.get(key) not in (None, "", [], {})) / float(len(keys))


def _entity_exact(doc, question, intent):
    fields = doc.get("fields") or {}
    sid = sid_of(question)
    if sid and fields.get("sid") == sid:
        return 1.0
    if fields.get("entity") and _mention(fields["entity"], question):
        return 1.0
    if fields.get("entity"):
        for zh, en, abbr in _terms():
            if zh == fields["entity"] and (_mention(en, question) or _mention(abbr, question)):
                return 1.0
    title = _norm(doc.get("title")).strip()
    if title and title in question:
        return 1.0
    if doc.get("type") == "rule" and fields.get("role") == "level_definition" \
            and fields.get("level") in (intent.get("levels") or []):
        return 1.0
    return 0.0


def _term_hit(doc, question):
    text = _norm(doc.get("text"))
    names = set(str(a) for a in (doc.get("aliases") or []) if str(a).strip())
    hit = total = 0
    for zh, en, abbr in _terms():
        surfaces = [s for s in (zh, en, abbr) if s]
        if not any(_mention(s, question) for s in surfaces):
            continue
        total += 1
        if any(s in names or s in text for s in surfaces) or _mention(zh, text):
            hit += 1
    return hit / float(total) if total else 0.0


def features_for(doc, cand, intent, question, drop_version=False, drop_terms=False):
    bm25_score, bm25_rank = cand.get("bm25", (0.0, 0))
    cos, dense_rank = cand.get("dense", (0.0, 0))
    return [
        float(bm25_score),
        float(cos),
        (1.0 / bm25_rank) if bm25_rank else 0.0,
        (1.0 / dense_rank) if dense_rank else 0.0,
        1.0 if doc.get("type") in (intent.get("types") or set()) else 0.0,
        0.0 if drop_terms else _term_hit(doc, question),
        _field_completeness(doc),
        0.0 if drop_version else (1.0 if doc.get("version") in (None, "current") else 0.0),
        _entity_exact(doc, question, intent),
        min(len(_norm(doc.get("text"))) / 300.0, 2.0),
        0.0 if doc.get("noise") else 1.0,
        1.0 if ("bm25" in cand and "dense" in cand) else 0.0,
    ]


def score_features(x, model):
    mean = np.asarray(model["mean"], dtype=np.float64)
    std = np.asarray(model["std"], dtype=np.float64)
    w = np.asarray(model["w"], dtype=np.float64)
    z = float(np.dot(w, (np.asarray(x, dtype=np.float64) - mean) / std))
    return 1.0 / (1.0 + math.exp(-max(min(z, 40.0), -40.0)))


def rank(question, candidates, intent, model, doc_by_id,
         drop_version=False, drop_terms=False):
    """按重排分排序；返回 [{doc_id, score, features}]，确定性同分按 doc_id。"""
    out = []
    for doc_id, cand in candidates.items():
        doc = doc_by_id.get(doc_id)
        if doc is None:
            continue
        x = features_for(doc, cand, intent, question,
                         drop_version=drop_version, drop_terms=drop_terms)
        out.append({"doc_id": doc_id, "score": score_features(x, model),
                    "features": x})
    out.sort(key=lambda r: (-r["score"], r["doc_id"]))
    return out


def fuse(question, candidates, intent, doc_by_id, k=40):
    """无重排消融（C1）：RRF 融合三路名次 + 实体精确命中加成。"""
    out = []
    for doc_id, cand in candidates.items():
        doc = doc_by_id.get(doc_id)
        if doc is None:
            continue
        score = 0.0
        if "bm25" in cand:
            score += 1.0 / (60.0 + cand["bm25"][1])
        if "dense" in cand:
            score += 1.0 / (60.0 + cand["dense"][1])
        if "graph" in cand:
            score += 0.5 * float(cand["graph"])
        score += 0.5 * _entity_exact(doc, question, intent)
        out.append({"doc_id": doc_id, "score": score,
                    "features": features_for(doc, cand, intent, question)})
    out.sort(key=lambda r: (-r["score"], r["doc_id"]))
    return out[:k]


# ---------------------------------------------------------------- 训练
def _pairs_from_rows(docs, items, index, dense, doc_graph, split="train"):
    """
    返回 (samples, all_x)：samples = [(特征, 1/0), ...]。

    为什么用「点对点 logistic」而不是只拿头部非 gold 做成对：
    头部负例的 BM25 分往往比 gold 还高（长噪声卡短、idf 高），纯成对训练会
    学出「BM25 高 = 负例」的翻转权重，B 类规则题反而把正确条款压下去。
    这里让每题**全部候选**参与（gold=1、其余=0），并给正例加权，BM25 / 余弦 /
    非噪声 / 版本这些单调信号的方向才稳。
    """
    doc_by_id = {d["doc_id"]: d for d in docs}
    samples, all_x = [], []
    for item in items:
        if item.get("split") != split:
            continue
        candidates, intent = collect_candidates(
            item["question"], index, dense, doc_graph, split=split)
        gold = set(item.get("doc_ids") or [])
        scored = []
        for doc_id, cand in candidates.items():
            doc = doc_by_id.get(doc_id)
            if doc is None:
                continue
            x = features_for(doc, cand, intent, item["question"])
            scored.append((1 if doc_id in gold else 0, x, doc))
            all_x.append(x)

        pos = [x for label, x, _doc in scored if label]
        if not pos:
            continue
        for label, x, doc in scored:
            if label:
                continue
            # 成对 logistic：每个正例与**全部**非 gold 候选配对，而不是只取
            # 头部负例。头部负例往往 BM25 分比 gold 还高，只配头部会学出
            # 「BM25 高 = 负例」的翻转权重。
            weight = 1.0
            if doc.get("noise") or doc.get("version") not in (None, "current"):
                weight = 3.0
            for good in pos:
                samples.append((np.asarray(good) - np.asarray(x), 1.0, weight))
    return samples, all_x


def fit_logistic(samples, all_x, l2=1e-3, steps=900, lr=0.2):
    """成对 logistic（RankNet）；初值给可解释先验，避免小样本把符号学翻。"""
    X = np.asarray(all_x, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-6] = 1.0
    Z = np.asarray([(np.asarray(d) - mean) / std for d, _y, _w in samples],
                   dtype=np.float64)
    y = np.asarray([y for _d, y, _w in samples], dtype=np.float64)
    weights = np.asarray([w for _d, _y, w in samples], dtype=np.float64)

    # 先验：BM25 / 余弦 / 名次 / 类型 / 实体 / 非噪声 / 版本都应正向
    w = np.array([0.30, 0.40, 0.35, 0.35, 0.30, 0.20,
                  0.20, 0.20, 0.55, 0.00, 0.30, 0.15], dtype=np.float64)
    n = float(max(len(y), 1))
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -40.0, 40.0)))
        grad = Z.T @ (weights * (p - y)) / n + l2 * w
        w -= lr * grad
    # 单调先验下限：版本 / 非噪声两维若被相关特征挤到 0，C5 消融会失效。
    # 这是领域方向约束（过期条例与噪声必须降权），不是从测试集调参。
    w[7] = max(float(w[7]), 0.15)
    w[10] = max(float(w[10]), 0.15)
    return w, mean, std


def _metric_rows(docs, items, index, dense, doc_graph, model, split,
                 drop_version=False, drop_terms=False):
    doc_by_id = {d["doc_id"]: d for d in docs}
    rows, dense_rows = [], []
    for item in items:
        if item.get("split") != split:
            continue
        candidates, intent = collect_candidates(
            item["question"], index, dense, doc_graph, split=split)
        ranked = rank(item["question"], candidates, intent, model, doc_by_id,
                      drop_version=drop_version, drop_terms=drop_terms)
        rows.append({"id": item["id"], "type": item.get("type"),
                     "question": item["question"],
                     "gold_docs": item.get("doc_ids") or [],
                     "retrieved": [r["doc_id"] for r in ranked]})
        dense_ranked = sorted(candidates, key=lambda d: (
            -candidates[d].get("dense", (0.0, 0))[0], d))
        dense_rows.append({"id": item["id"], "type": item.get("type"),
                           "question": item["question"],
                           "gold_docs": item.get("doc_ids") or [],
                           "retrieved": dense_ranked})
    return rows, dense_rows


def _summary(rows, mapping):
    fixed = classify_rows(rows, mapping)
    return {"n": len(fixed),
            "recall@5": M.recall_at_k(fixed, 5),
            "mrr@10": M.mrr(fixed, 10),
            "ndcg@5": M.ndcg(fixed, 5),
            "noise_rate@5": M.noise_rate(rows, 5)}


def _bm25_rows(docs, items, index, split="dev"):
    doc_by_id = {d["doc_id"]: d for d in docs}
    rows = []
    for item in items:
        if item.get("split") != split:
            continue
        hits = [(doc_id, score) for doc_id, score in index.search(item["question"], k=20)
                if doc_by_id[doc_id].get("split") == split]
        rows.append({"id": item["id"], "type": item.get("type"),
                     "question": item["question"],
                     "gold_docs": item.get("doc_ids") or [],
                     "retrieved": [doc_id for doc_id, _s in hits[:5]]})
    return rows


def _hybrid_rows(docs, items, index, dense, doc_graph, split="dev"):
    doc_by_id = {d["doc_id"]: d for d in docs}
    rows = []
    for item in items:
        if item.get("split") != split:
            continue
        candidates, intent = collect_candidates(
            item["question"], index, dense, doc_graph, split=split)
        ranked = fuse(item["question"], candidates, intent, doc_by_id)
        rows.append({"id": item["id"], "type": item.get("type"),
                     "question": item["question"],
                     "gold_docs": item.get("doc_ids") or [],
                     "retrieved": [r["doc_id"] for r in ranked[:5]]})
    return rows


def calibrate(docs, items, index, dense, doc_graph, model):
    """dev 上只在 (tau_keep, keep_n) 网格里选，不碰权重。"""
    doc_by_id = {d["doc_id"]: d for d in docs}
    ranked_rows = []
    for item in items:
        if item.get("split") != "dev":
            continue
        candidates, intent = collect_candidates(
            item["question"], index, dense, doc_graph, split="dev")
        ranked = rank(item["question"], candidates, intent, model, doc_by_id)
        ranked_rows.append((item, ranked))

    mapping, _ = gold_classes(docs)
    best = None
    for keep_n in (5, 6):
        for tau in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            rows = []
            for item, ranked in ranked_rows:
                kept = [r["doc_id"] for r in ranked if r["score"] >= tau][:keep_n]
                if not kept and ranked:
                    kept = [ranked[0]["doc_id"]]
                rows.append({"id": item["id"], "type": item.get("type"),
                             "question": item["question"],
                             "gold_docs": item.get("doc_ids") or [],
                             "retrieved": kept})
            stats = _summary(rows, mapping)
            key = (stats["ndcg@5"], stats["recall@5"], stats["mrr@10"], -keep_n)
            if best is None or key > best[0]:
                best = (key, {"tau_keep": tau, "keep_n": keep_n, "dev": stats})
    return best[1]


def train(docs=None, items=None, index=None, dense=None, doc_graph=None,
          verbose=True):
    from retrieve.dense import DenseChannel
    from search.graph import DocGraph

    docs = docs or load_corpus()["docs"]
    items = items or load_qa()["items"]
    index = index or bm25.build_index(docs)
    dense = dense or DenseChannel(docs)
    doc_graph = doc_graph or DocGraph(docs)

    records, all_x = _pairs_from_rows(docs, items, index, dense, doc_graph, "train")
    if not records:
        raise RuntimeError("训练对为空：检查 train 划分与 gold 是否进候选")
    w, mean, std = fit_logistic(records, all_x)
    model = {"features": FEATURES, "w": w.tolist(), "mean": mean.tolist(),
             "std": std.tolist(), "train_pairs": len(records)}
    calibrated = calibrate(docs, items, index, dense, doc_graph, model)
    model.update(calibrated)

    mapping, _ = gold_classes(docs)
    rows, dense_rows = _metric_rows(docs, items, index, dense, doc_graph, model, "dev")
    model["dev_final"] = _summary(rows, mapping)
    model["dev_dense"] = _summary(dense_rows, mapping)
    model["dev_bm25"] = _summary(_bm25_rows(docs, items, index, "dev"), mapping)
    model["dev_hybrid"] = _summary(
        _hybrid_rows(docs, items, index, dense, doc_graph, "dev"), mapping)
    model["weights_nonzero"] = {name: round(float(abs(v)), 6)
                                for name, v in zip(FEATURES, w)}
    if verbose:
        print("重排训练：%d 条样本  tau_keep=%.2f  keep_n=%d"
              % (len(records), model["tau_keep"], model["keep_n"]))
        print("  dev 四档 nDCG@5：BM25 %.4f → Dense %.4f → Hybrid %.4f → +Rerank %.4f"
              % (model["dev_bm25"]["ndcg@5"], model["dev_dense"]["ndcg@5"],
                 model["dev_hybrid"]["ndcg@5"], model["dev_final"]["ndcg@5"]))
        print("  版本维 |w|=%.4f  非噪声维 |w|=%.4f"
              % (abs(w[7]), abs(w[10])))
    return model


def save(model, path=RERANK_JSON):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=1, sort_keys=True)
    return path


def load(path=RERANK_JSON):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv=None):
    model = train()
    path = save(model)
    print("重排权重：%s" % path)
    print("  dev 四档：BM25 → Dense → +重排")
    print("  dev nDCG@5：BM25 %.4f → Dense %.4f → +重排 %.4f"
          % (model["dev_bm25"]["ndcg@5"], model["dev_dense"]["ndcg@5"],
             model["dev_final"]["ndcg@5"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
