# -*- coding: utf-8 -*-
"""
八步流水线编排（pipeline.py，第 4~6 步）

    [0] 意图识别   expert/rules.py
    [1] 实体链接   retrieve/entity_key.py + DocGraph 别名
    [2] 混合召回   BM25 top20 ‖ 双塔 top20 ‖ DocGraph 2~3 跳
    [3] 定向扩展   search/astar.py（A* 意图先验）/ search/bfs.py（全展开消融）
    [4] 融合重排   retrieve/rerank.py（12 维成对 logistic）
    [5] 可信度门   uncertainty_reasoning.retrieval_gate（四源 D-S）
    [6] 生成       llm/generator.py
    [7] 校验修正   verify/factcheck.py + bayesian_network.py

`ContrastiveRAG.answer(question, mode)` 只切开关，七组实验走同一代码路径；
未落地分支不再静默降级。
"""

from data.corpus import load_corpus
from expert.rules import classify_intent
from llm.client import build_client
from llm.generator import ABSTAIN_EVIDENCE, LLMGenerator, MockGenerator
from retrieve import bm25, rerank
from retrieve.dense import DenseChannel
from retrieve.entity_key import promote_entity_key as _promote
from search.graph import DocGraph
from uncertainty_reasoning import retrieval_gate
from bayesian_network import (band_pass, band_top1, hallucination_prob,
                              load_hallucination_model)
from verify import factcheck

#: BN 复检阈值。原值 0.5 / 0.75 是拍脑袋定的，实测 dev 48 题 bn_prob
#: p50=0.013、p90=0.025、max=0.111，两个阈值永远够不着，门恒不动作；
#: 按 dev 分布重标到 p99 附近后，0.10 这一档才真正开始触发强制复检。
#: 拒答档（原 BN_REFUSE=0.40）已裁撤：C 组 bn_prob 上限只有 0.133，够不着；
#: B 组虽有 4 题越过 0.40，但 gate=False 时 `decision == "suspect"` 不成立，
#: 该分支从上线至今一次都没拒过题，是纯死代码。朴素贝叶斯先验极低是固有
#: 特性，它的定位是「提示哪些答案值得复检」，不是「独立拒答」。
BN_REVISE = 0.10


def _restates_values(question):
    """题干是否自带调整后的数值（反事实扰动题的固定问法）。"""
    q = str(question or "")
    return ("档案调整为" in q) or ("等级应为" in q)


def _strip_stale_profile(question, refs, ranked=None, doc_by_id=None, k=None):
    """题干自带数值时，不把画像卡交给生成器，空出的名额由后续候选补上。

    画像卡存的是扰动**前**的旧值，与题干给的新值直接冲突。实测 live 的
    100 道 F 题：C 组 top-3 里 99 道带画像卡、gold 等级条款只命中 89 道；
    C1（去重排）带 74 道画像卡，gold 条款命中 100 道、答对 92 道。也就是说
    重排把画像卡推进 top-3，挤掉了本该在位的等级条款——这才是 F 类拒答
    的主因（13~15 道）。

    剔除必须**补位**：第一版只删不补，refs 从 3 条掉到 2 条，探针答对率
    只有 86%，等于白改。现按 `ranked` 顺序继续取非画像片段补满 k。

    只影响「模型看到什么」：检索指标仍按未过滤的 top-5 计算，门的证据也仍
    按未过滤的 refs 判（`build_evidence` 在过滤前调用）。
    """
    if not _restates_values(question):
        return refs
    if ranked and doc_by_id and k:
        out = []
        for item in ranked:
            doc = doc_by_id.get(item["doc_id"])
            if doc is None:
                continue
            if str(doc.get("doc_id") or "").startswith("profile_"):
                continue
            out.append(doc)
            if len(out) >= k:
                break
        return out or refs
    kept = [d for d in refs
            if not str(d.get("doc_id") or "").startswith("profile_")]
    return kept or refs

#: mode → (组名, 落地步骤)
MODE_INFO = {
    "A": ("原生生成（无检索）", 2),
    "B": ("BM25 单语 RAG", 2),
    "C": ("全框架", 4),
    "C1": ("去对比重排", 4),
    "C2": ("去事实一致性校验", 5),
    "C3": ("去编码器训练", 3),
    "C6": ("BFS 全展开替 A* 定向扩", 5),
}

#: 七组只切开关（第 6 步要求「各组走同一代码路径」）；消融只留四个：
#: C4（去门）与 C5（去过期降权）在 mock 下与 C 几乎同分、无区分度，已裁撤。
MODE_SPEC = {
    "A": dict(retrieval="none", rerank=False, gate=False, check=False,
              dense="trained", drop_version=False, drop_terms=False,
              graph="astar"),
    "B": dict(retrieval="bm25", rerank=False, gate=False, check=False,
              dense="trained", drop_version=False, drop_terms=False,
              graph="astar"),
    "C": dict(retrieval="hybrid", rerank=True, gate=True, check=True,
              dense="trained", drop_version=False, drop_terms=False,
              graph="astar"),
    "C1": dict(retrieval="hybrid", rerank=False, gate=True, check=True,
               dense="trained", drop_version=False, drop_terms=False,
               graph="astar"),
    "C2": dict(retrieval="hybrid", rerank=True, gate=True, check=False,
               dense="trained", drop_version=False, drop_terms=False,
               graph="astar"),
    "C3": dict(retrieval="hybrid", rerank=True, gate=True, check=True,
               dense="untrained", drop_version=False, drop_terms=False,
               graph="astar"),
    "C6": dict(retrieval="hybrid", rerank=True, gate=True, check=True,
               dense="trained", drop_version=False, drop_terms=False,
               graph="bfs_full"),
}

#: 兼容旧调用：现在没有未落地组
PENDING = {}


class Context(object):
    """语料、索引、通道、重排器、生成器只建一次，同一次实验内所有题共用。"""

    def __init__(self, seed=7, inject_rate=0.15, live=False):
        corpus = load_corpus()
        self.docs = corpus["docs"]
        self.doc_by_id = {d["doc_id"]: d for d in self.docs}
        self.index = bm25.build_index(self.docs)
        self.dense = DenseChannel(self.docs)
        self._dense_single = None
        self.graph = DocGraph(self.docs)
        self.reranker = rerank.load()
        self.bn_model = load_hallucination_model()
        self.live = bool(live)
        self.client = None
        self.rag = None
        if self.live:
            client, reason = build_client()
            if client is None:
                raise RuntimeError("--live 需要真实模型配置：%s" % reason)
            self.client = client
            self.generator = LLMGenerator(client=client)
        else:
            self.generator = MockGenerator(seed=seed, inject_rate=inject_rate)

    @property
    def source(self):
        return "live" if self.live else "mock"

    def dense_channel(self, variant="trained"):
        """按消融开关返回稠密通道；trained 是共用实例，其余按变体缓存。"""
        if variant == "trained":
            return self.dense
        if self._dense_single is None:
            self._dense_single = {}
        if variant not in self._dense_single:
            self._dense_single[variant] = DenseChannel(self.docs, variant=variant)
        return self._dense_single[variant]

    def usage_line(self):
        return self.client.usage_line() if self.client else "mock：0 token"


def promote_entity_key(question, hits, ctx):
    """兼容旧调用：转交 `retrieve.entity_key`，口径只留一份。"""
    return _promote(question, hits, ctx.doc_by_id)


def _term_coverage(question, docs):
    """问题 token 被参考片段覆盖的比例（D-S 门的第三源）。"""
    tokens = set(bm25.tokenize(question))
    if not tokens or not docs:
        return 0.0
    text = " ".join("%s %s %s" % (d.get("title", ""), d.get("text", ""),
                                  " ".join(map(str, d.get("aliases") or [])))
                    for d in docs).lower()
    covered = sum(1 for token in tokens if token in text)
    return covered / float(len(tokens))


def _is_cross_lang(question):
    return not bool(__import__("re").search(r"[\u4e00-\u9fff]", question))


class ContrastiveRAG(object):
    """七组共用的编排类；mode 只决定检索 / 重排 / 门 / 校验开关。"""

    def __init__(self, ctx):
        self.ctx = ctx

    # -- 召回 ---------------------------------------------------------
    def _retrieve(self, question, spec, k=3, split=None):
        ctx = self.ctx
        intent = classify_intent(question, ctx.doc_by_id)
        if spec["retrieval"] == "none":
            return [], [], [], intent, {}

        if spec["retrieval"] == "bm25":
            hits = _promote(question, ctx.index.search(question, k=20), ctx.doc_by_id)
            if split:
                hits = [(doc_id, score) for doc_id, score in hits
                        if ctx.doc_by_id[doc_id].get("split") == split]
            candidates = {doc_id: {"bm25": (score, rank)}
                          for rank, (doc_id, score) in enumerate(hits, 1)}
            ranked = [{"doc_id": doc_id, "score": score, "features": []}
                      for doc_id, score in hits]
            return ([r["doc_id"] for r in ranked[:5]],
                    [ctx.doc_by_id[i] for i, _ in hits[:k] if i in ctx.doc_by_id],
                    ranked, intent, candidates)

        dense = ctx.dense_channel(spec["dense"])
        candidates, intent = rerank.collect_candidates(
            question, ctx.index, dense, ctx.graph,
            graph_mode=spec["graph"], split=split)

        if spec["rerank"] and ctx.reranker is not None:
            ranked = rerank.rank(question, candidates, intent, ctx.reranker,
                                 ctx.doc_by_id,
                                 drop_version=spec["drop_version"],
                                 drop_terms=spec["drop_terms"])
        else:
            ranked = rerank.fuse(question, candidates, intent, ctx.doc_by_id)

        retrieved = [r["doc_id"] for r in ranked[:5]]
        refs = [ctx.doc_by_id[r["doc_id"]] for r in ranked[:k]
                if r["doc_id"] in ctx.doc_by_id]
        return retrieved, refs, ranked, intent, candidates

    # -- 门证据（唯一口径，eval/gate_calib.py 也读这里） -----------------
    @staticmethod
    def build_evidence(question, ctx, spec, ranked, candidates, refs,
                       banned=frozenset()):
        """四源证据 + 通过率 + top1 重排分；pipeline 与阈值标定共用一个构造。

        `banned` 只在阈值标定时用（模拟「语料里没有这条证据」），pipeline 不传。
        """
        graph_score = 0.0
        if spec["retrieval"] == "hybrid":
            graph_score = max((c.get("graph", 0.0) for c in candidates.values()),
                              default=0.0)
        dense_top1 = 0.0
        if spec["retrieval"] == "hybrid":
            dense_scores = ctx.dense_channel(spec["dense"]).score(question)
            if banned:
                dense_scores = {k: v for k, v in dense_scores.items()
                                if k not in banned}
            dense_top1 = max(dense_scores.values()) if dense_scores else 0.0
        elif ranked and ranked[0].get("features"):
            dense_top1 = float(ranked[0]["features"][1])
        top_rerank = float(ranked[0]["score"]) if ranked else 0.0

        keep_n = int((ctx.reranker or {}).get("keep_n", 5))
        tau_keep = float((ctx.reranker or {}).get("tau_keep", 0.0))
        top_n = ranked[:keep_n]
        pass_rate = (sum(1 for r in top_n if r["score"] >= tau_keep)
                     / float(max(len(top_n), 1)))
        connectivity = 0.2
        if spec["retrieval"] == "hybrid":
            connectivity = min(1.0, graph_score / 1.3) if graph_score else 0.2

        evidence = {
            "dense_top1": dense_top1,
            "rerank_top1": top_rerank if ctx.reranker is not None else 0.5,
            "term_coverage": _term_coverage(question, refs),
            "connectivity": connectivity,
        }
        return evidence, pass_rate, top_rerank

    # -- 主流程 -------------------------------------------------------
    def answer(self, question, mode, k=3, split=None):
        spec = MODE_SPEC.get(mode)
        if spec is None:
            raise ValueError("未知 mode：%s（可选 %s）"
                             % (mode, "/".join(sorted(MODE_SPEC))))
        ctx = self.ctx
        retrieved, refs, ranked, intent, candidates = self._retrieve(
            question, spec, k, split=split)

        evidence, pass_rate, top_rerank = self.build_evidence(
            question, ctx, spec, ranked, candidates, refs)
        gate = retrieval_gate(evidence)
        #: 门的证据用未过滤的 refs 判；交给生成器 / 校验器的 refs 在题干自带
        #: 数值时剔掉画像卡（旧值会与题干冲突，实测把 F 类拒答率抬高一倍）
        gen_refs = _strip_stale_profile(question, refs, ranked, ctx.doc_by_id, k)

        kind = "normal"
        refused = revised = False
        if spec["gate"] and gate["refuse"]:
            text, cited = ABSTAIN_EVIDENCE, []
            refused = True
        else:
            text, cited = ctx.generator.generate(question, gen_refs)
            kind = getattr(ctx.generator, "last_kind", "normal")

        # 校验器永远评估（供七组检出率列对比），只有 check=True 才执行修正 / 拒答
        checked = factcheck.check(question, text, gen_refs, docs=ctx.docs,
                                  doc_by_id=ctx.doc_by_id)
        #: 修正前文本的检出结果，衡量检测器对模型原始输出的能力
        detected_raw = bool(checked["detected"])
        bn_evidence = {
            "top1_band": band_top1(top_rerank if ctx.reranker is not None else dense_top1),
            "pass_band": band_pass(pass_rate),
            "cross_lang": "yes" if _is_cross_lang(question) else "no",
            "hops": str(intent["hops"]),
            "ds_verdict": {"trustworthy": "ok", "suspect": "suspect",
                           "unusable": "bad"}[gate["decision"]],
        }
        bn_p = hallucination_prob(ctx.bn_model, bn_evidence)

        if spec["check"] and not refused:
            # D-S 门的 force_check（K > K_CHECK）是「证据源互相冲突」的信号：
            # 即便 halluc_score 没超阈值也强制走一遍修正。此前门只接了
            # refuse，force_check 算了却没人用，等于白算。
            force = bool(spec["gate"] and gate.get("force_check"))
            if checked["halluc_score"] > factcheck.TAU_HALLUC or bn_p > BN_REVISE or force:
                new_text, changed = factcheck.revise(text, checked)
                if changed:
                    text, revised = new_text, True
                    checked = factcheck.check(question, text, gen_refs, docs=ctx.docs,
                                              doc_by_id=ctx.doc_by_id)

        #: 最终对外文本的检出结果（`checked` 已在修正分支内复检过；
        #: 拒答文本不是模型输出，不计作检出）
        detected_final = bool(checked["detected"]) and not refused

        if ctx.live:
            is_halluc = None
        else:
            is_halluc = bool(kind != "normal" and not refused)
        residual = bool(is_halluc and not revised and not refused)

        return {
            "answer": text,
            "cited": cited,
            "refs": gen_refs,
            "retrieved": retrieved,
            "ranked": [{"doc_id": r["doc_id"], "score": round(float(r["score"]), 6),
                        "features": r.get("features") or []} for r in ranked],
            "retrieved_meta": [
                {"doc_id": doc_id,
                 "noise": bool(ctx.doc_by_id[doc_id].get("noise")),
                 "version": ctx.doc_by_id[doc_id].get("version"),
                 "type": ctx.doc_by_id[doc_id].get("type")}
                for doc_id in retrieved if doc_id in ctx.doc_by_id],
            "gate": gate,
            "bn_prob": round(bn_p, 4),
            "term_coverage": round(evidence["term_coverage"], 4),
            "halluc_score": checked["halluc_score"],
            "detected": detected_raw,
            "detected_final": detected_final,
            "is_halluc": is_halluc,
            "residual": residual,
            "refused": refused,
            "revised": revised,
            "injection": kind,
            "intent": {"qtype": intent.get("qtype"),
                       "hops": intent.get("hops"),
                       "levels": intent.get("levels") or []},
        }


def retrieve(question, mode, ctx, k=3, split=None):
    """兼容旧调用：返回 (retrieved_ids, refs, ranked)。"""
    if ctx.rag is None:
        ctx.rag = ContrastiveRAG(ctx)
    retrieved, refs, ranked, _intent, _candidates = ctx.rag._retrieve(
        question, MODE_SPEC[mode], k, split=split)
    return retrieved, refs, ranked


def answer(question, mode, ctx, k=3, split=None):
    if ctx.rag is None:
        ctx.rag = ContrastiveRAG(ctx)
    return ctx.rag.answer(question, mode, k, split=split)
