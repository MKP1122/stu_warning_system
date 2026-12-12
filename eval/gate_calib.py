# -*- coding: utf-8 -*-
"""
可信度门的阈值标定（eval/gate_calib.py）

要回答的问题
------------
`uncertainty_reasoning.retrieval_gate` 的阈值（K>0.4 可疑 / K>0.6 拒答）是拍的，
实测七组 `refused` 全为 0。到底是「阈值没调好」还是「证据根本没有分辨力」？

做法
----
在 dev 划分上造两组题：

* **可答**：dev 48 题原样；
* **不可答**：同一批题，把 gold 文档从候选与稠密打分里屏蔽掉（模拟「语料里没有
  这条证据」），门本应判可疑 / 拒答。

然后对每个证据信号算 AUC（正类 = 不可答，期望得分更低）并扫阈值找最优工作点。
AUC≈0.5 说明该信号对「有没有答案」没有信息，调阈值不可能救回来；AUC 明显高于
0.5 才值得标定。

结论（2026-12 实测，见 `results/rag/gate_calib.json`）
------------------------------------------------------
四源信号与两个候选信号（证据一致性、证据纯净度）的 AUC 全部落在 0.5±0.05，
不可答与可答的 K / 可信质量分布完全重叠。原因不是阈值，是判据：
**重排已经把所有「看起来对」的卡排在前面，屏蔽 gold 后次优卡同样干净、同样
高分**，检索侧证据无法区分「有答案」与「看起来像有答案」。

因此本模块只产出**建议阈值**（按 dev 可答分布的 p50 / p99 分位），并把
「门为什么不会拒答」固化成可复现的数字。真正要让门有动作，必须引入答案侧
证据（校验器的冲突数），那是第 5 步 factcheck 的职责，不是加阈值能解决的。

    python -m eval.gate_calib          # 打印标定表 + 落盘
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.params import TOP_K                        # noqa: E402
from data.qa_rag import load_qa                     # noqa: E402
from pipeline import MODE_SPEC, Context, ContrastiveRAG  # noqa: E402
from retrieve import rerank                          # noqa: E402
from uncertainty_reasoning import (GATE_REFUSE_K, GATE_REFUSE_OK,  # noqa: E402
                                   GATE_SUSPECT_K, gate_refuse, retrieval_gate)

OUT_JSON = os.path.join(ROOT, "results", "rag", "gate_calib.json")
SPEC = MODE_SPEC["C"]


def _views(items, ctx, split):
    """返回 [(evidence, gate, 额外信号 dict, 是否不可答, 问题原文)]。"""
    out = []
    for item in items:
        if item.get("split") != split:
            continue
        q = item["question"]
        gold = set(item.get("doc_ids") or [])
        for banned in (frozenset(), frozenset(gold)):
            cands, intent = rerank.collect_candidates(
                q, ctx.index, ctx.dense, ctx.graph, split=split)
            cands = {k: v for k, v in cands.items() if k not in banned}
            ranked = rerank.rank(q, cands, intent, ctx.reranker, ctx.doc_by_id)
            refs = [ctx.doc_by_id[r["doc_id"]] for r in ranked[:TOP_K]
                    if r["doc_id"] in ctx.doc_by_id]
            ev, _pass, _top1 = ContrastiveRAG.build_evidence(
                q, ctx, SPEC, ranked, cands, refs, banned=banned)
            gate = retrieval_gate(ev)
            top = [r["doc_id"] for r in ranked[:TOP_K]]
            extra = {
                "type_cons": _type_consistency(top, ctx.doc_by_id),
                "purity": _purity(top, ctx.doc_by_id),
            }
            out.append((ev, gate, extra, bool(banned), q))
    return out


def _type_consistency(ids, doc_by_id):
    types = [doc_by_id[i].get("type") for i in ids if i in doc_by_id]
    if not types:
        return 0.0
    return max(types.count(t) for t in set(types)) / float(len(types))


def _purity(ids, doc_by_id):
    if not ids:
        return 0.0
    clean = sum(1 for i in ids
                if i in doc_by_id and not doc_by_id[i].get("noise")
                and doc_by_id[i].get("version") in (None, "current"))
    return clean / float(len(ids))


def _auc(neg_scores, pos_scores):
    """AUC：正类（不可答）得分更低时视为判对。"""
    if not neg_scores or not pos_scores:
        return None
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p < n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos_scores) * len(neg_scores))


def _pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(len(xs) * q))]


def _scan(ans, una):
    """在 (K, OK) 网格上扫拒答工作点：可答误拒率 vs 不可答拒答率。

    判据本体不在这里复写，直接按阈值覆盖调用 uncertainty_reasoning.gate_refuse。
    """
    rows = []
    for k_th in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
        for ok_th in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
            def hit(views):
                return sum(1 for v in views
                           if gate_refuse(v[1]["K"], v[1]["pignistic"]["OK"],
                                          k_th, ok_th))
            fpr = hit(ans) / float(max(len(ans), 1))
            tpr = hit(una) / float(max(len(una), 1))
            rows.append({"k": k_th, "ok": ok_th, "fpr": round(fpr, 3),
                         "tpr": round(tpr, 3)})
    return rows


def _workpoint(rows, budget=0.02):
    """误拒率不超过 budget 时，不可答拒答率最高的那个点。"""
    ok = [r for r in rows if r["fpr"] <= budget]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["tpr"], -r["fpr"]))


def calibrate(split="dev", report_split="test"):
    ctx = Context(seed=7)
    items = load_qa()["items"]
    views = _views(items, ctx, split)
    ans = [v for v in views if not v[3]]
    una = [v for v in views if v[3]]

    signals = {
        "K": (lambda v: v[1]["K"], True),
        "OK": (lambda v: v[1]["pignistic"]["OK"], False),
        "term_coverage": (lambda v: v[0]["term_coverage"], False),
        "dense_top1": (lambda v: v[0]["dense_top1"], False),
        "type_consistency": (lambda v: v[2]["type_cons"], False),
        "purity": (lambda v: v[2]["purity"], False),
    }

    table = {}
    print("")
    print("可信度门证据信号的判别力（%s，可答 %d / 不可答 %d）"
          % (split, len(ans), len(una)))
    print("-" * 74)
    print("%-18s %9s %9s %7s %s" % ("信号", "可答 p50", "不可答 p50", "AUC", "判读"))
    for name, (get, higher_bad) in signals.items():
        a = [get(v) for v in ans]
        u = [get(v) for v in una]
        auc = _auc(a, u) if not higher_bad else _auc([-x for x in a], [-x for x in u])
        verdict = "无信息" if auc is None or abs(auc - 0.5) < 0.05 else "有区分度"
        table[name] = {"answer_p50": _pct(a, 0.5), "unanswerable_p50": _pct(u, 0.5),
                       "auc": None if auc is None else round(auc, 3),
                       "verdict": verdict}
        print("%-18s %9.3f %9.3f %7s %s"
              % (name, _pct(a, 0.5) or 0.0, _pct(u, 0.5) or 0.0,
                 "-" if auc is None else "%.3f" % auc, verdict))

    rows = _scan(ans, una)
    work = _workpoint(rows)
    current = {"suspect_k": GATE_SUSPECT_K, "refuse_k": GATE_REFUSE_K,
               "refuse_ok": GATE_REFUSE_OK}
    print("-" * 74)
    for budget in (0.0, 0.02, 0.05):
        wp = _workpoint(rows, budget=budget)
        if wp is None:
            continue
        print("  误拒预算 %.0f%%：K>%.2f 且 OK<%.2f → dev 误拒 %.0f%% / 不可答拒答 %.0f%%"
              % (budget * 100, wp["k"], wp["ok"], wp["fpr"] * 100, wp["tpr"] * 100))
    if work is None:
        print("在误拒率 ≤2%% 的约束下没有可用工作点：不可答与可答分不开。")
    else:
        print("取保守工作点（误拒 ≤2%%）：拒答条件 K>%.2f 且 OK<%.2f"
              % (work["k"], work["ok"]))
    print("当前阈值：可疑 K>%.2f、拒答 K>%.2f 且 OK<%.2f"
          % (current["suspect_k"], current["refuse_k"], current["refuse_ok"]))

    # 泛化验证：只在 report_split 上确认工作点，不再回头调参；
    # F 类（反事实）本来就没有直接证据，门对它不生效，故单独列出
    holdout = {}
    if report_split and work is not None:
        hv = _views(items, ctx, report_split)
        h_ans = [v for v in hv if not v[3]]
        h_una = [v for v in hv if v[3]]
        qtype_of = {}
        for item in items:
            if item.get("split") == report_split:
                qtype_of.setdefault(item["question"], item.get("type"))

        def rate(views, only_fact=True):
            views = [v for v in views
                     if not only_fact or qtype_of.get(v[4]) != "F"]
            if not views:
                return None
            return sum(1 for v in views
                       if gate_refuse(v[1]["K"], v[1]["pignistic"]["OK"],
                                      work["k"], work["ok"])) / float(len(views))

        holdout = {"split": report_split,
                   "fpr_fact": rate(h_ans), "fpr_all": rate(h_ans, only_fact=False),
                   "tpr_fact": rate(h_una), "tpr_all": rate(h_una, only_fact=False)}
        print("  %s 泛化（排除 F 类）：可答误拒 %.1f%%   不可答拒答 %.1f%%"
              % (report_split, (holdout["fpr_fact"] or 0) * 100,
                 (holdout["tpr_fact"] or 0) * 100))
        print("  %s 泛化（含 F 类）  ：可答误拒 %.1f%%   不可答拒答 %.1f%%"
              % (report_split, (holdout["fpr_all"] or 0) * 100,
                 (holdout["tpr_all"] or 0) * 100))

    out = {"split": split, "n_answerable": len(ans), "n_unanswerable": len(una),
           "signals": table, "scan": rows, "workpoint": work,
           "holdout": holdout, "current": current}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
    print("  → %s" % OUT_JSON)
    return out


if __name__ == "__main__":
    calibrate()
