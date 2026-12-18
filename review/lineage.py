# -*- coding: utf-8 -*-
"""
主线 B 谱系基线组（review/lineage.py）

七组实验（A / B / C / C1 / C2 / C3 / C5）都落在「大模型推理」与「检索增强」
两代范式上；四段脉络里的「符号推理」与「神经推理」缺少同口径的基线组。
本模块补这两个组，产物写到 results/review/runs/，不动 results/rag/：

    S  符号推理基线：规则引擎（resolution_engine.classify_profile）直判 +
       模板作答。不检索、不调用生成模型。
    N  神经推理基线：双塔稠密通道（DenseChannel）top-k 检索 +
       MockGenerator 模板作答。不做混合召回、重排、D-S 门与修正。

两组与七组共用同一批 test 题（experiments.pick_items）、同一套指标
（eval.metrics.summarize_rag）与同一套 CSV 列（experiments._csv_row），
行结构与 experiments.run_group 完全相同，后续 review/matrix.py 可直接并表。

口径备注（写进 config.lineage，矩阵与论文都要照抄）：
  * S 的答案由与 gold 同源的规则引擎复算，F/C/D 类存在同源泄漏，
    config.lineage.oracle_overlap=True —— 它给的是「可验证性上界」，不是能力估计；
    B（规章条文）与 E（培养方案事实）不在其覆盖范围，显式拒答。
  * N 用项目现有模板生成器充当「神经网络输出」，没有独立的神经生成模型，
    config.lineage.generator 如实标注。
  * 两组的范式归属（symbolic / neural）与模块清单只在 taxonomy.json 的
    lineage_groups 里，代码不写死字面量；python -m taxonomy.check 会双向
    核对本模块的 LINEAGE_INFO 与 JSON。
  * 并表口径（review/matrix.py）：S 没有生成与校验环节，L1c 与 L1 恒等、
    HR / CFR 恒为 0，不是测量；config.lineage.unmeasured 显式列出这些列，
    并表写 n/a。两组 summary 都另给 coverage（非拒答占比，refused 标记或
    拒答措辞任一即算拒答）与 L1_cov（仅非拒答子集上的 L1），避免高拒答组
    拿全量 L1 直接跟七组比。
  * 落盘体积：指标在内存全量行上计算，写 JSON 时 rows 里的 refs /
    gold_refs 只存 doc_id 列表（config.rows_refs="doc_id"，片段正文按
    doc_id 回查 data/corpus.json）。N.json 由约 1.5 MB 降到约 0.35 MB。

    python -m review.lineage                 # 默认跑 S,N
    python -m review.lineage --groups S      # 只跑一组
    python -m review.lineage --n 20 --tag smoke
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.params import RETRIEVED_TOP_K, TOP_K                       # noqa: E402
from data.corpus import LEVEL_CN, reason_of                           # noqa: E402
from data.qa_rag import FIELD_CN, _fmt, load_qa                        # noqa: E402
from eval import metrics as M                                          # noqa: E402
from expert.rules import classify_intent                               # noqa: E402
import experiments                                                     # noqa: E402
import pipeline                                                        # noqa: E402
from taxonomy.load import lineage_of_group                             # noqa: E402
from verify import factcheck                                           # noqa: E402

REVIEW_DIR = os.path.join(ROOT, "results", "review")
RUNS_DIR = os.path.join(REVIEW_DIR, "runs")

#: 符号推理覆盖不到的题型（规章条文 / 培养方案事实）拒答文案；
#: 含「无法作答」，与 eval.metrics._REFUSAL_RE 的拒答口径一致。
S_REFUSAL = "符号推理引擎只覆盖画像事实与判级，无法作答。"

#: group → (组名, source 标签)；范式归属与模块清单只在 taxonomy.json 的
#: lineage_groups（taxonomy.check 会双向核对）
LINEAGE_INFO = {
    "S": ("符号推理基线（规则引擎直判）", "rule"),
    "N": ("神经推理基线（稠密检索 + 模板生成）", "mock"),
}

#: 对 S 组不成立的并表列 → 原因码；并表时这些格子写 n/a，不写 0 / 恒等值。
#: 列名必须是 review.matrix.COLUMNS 里的列（matrix 会校验，写错直接报错）。
#: identity_with_L1：模板直出 gold 或拒答，L1c 必然等于 L1；
#: no_generation：无生成、无注入，HR / CFR 的 0 是「没测」不是「零幻觉」。
#: （hallucination_rate_refs 同样没测，但不在并表列里，只在 summary 保留，不声明。）
S_UNMEASURED = {
    "L1c": "identity_with_L1",
    "hallucination_rate": "no_generation",
    "cfr": "no_generation",
}

#: D 类题面里可变的字段（与 data.qa_rag.D_CASES 的标签保持一致）
_D_FIELDS = ("gpa", "failed_courses", "failed_credits", "absence_rate", "trend")

#: 落盘时 rows 的 refs / gold_refs 只存 doc_id 列表（写进 config.rows_refs）；
#: 指标仍在内存里的完整文档对象上算，不受影响。
ROWS_REFS = "doc_id"


# -- 共用小工具 -----------------------------------------------------------
def _profile_doc_id(item):
    p = item.get("profile") or {}
    return item.get("profile_doc") or ("profile_%s" % (p.get("sid") or item.get("student")))


def _level_docs(docs):
    """(level, split) → 同划分的等级条款 doc_id（三份来源各自覆盖一个 split）。"""
    out = {}
    for doc in docs:
        doc_id = doc.get("doc_id") or ""
        if not doc_id.startswith("rule_lvl_"):
            continue
        fields = doc.get("fields") or {}
        key = (fields.get("level"), doc.get("split"))
        if key[0] and key not in out:
            out[key] = doc_id
    return out


def _retrieved_meta(ids, doc_by_id):
    return [{"doc_id": did,
             "noise": bool(doc_by_id[did].get("noise")),
             "version": doc_by_id[did].get("version"),
             "type": doc_by_id[did].get("type")}
            for did in ids if did in doc_by_id]


def _base_row(item):
    gold_docs = item.get("doc_ids") or []
    return {
        "id": item["id"],
        "type": item.get("type"),
        "split": item.get("split"),
        "question": item["question"],
        "gold_answer": item.get("answer"),
        "gold_docs": gold_docs,
        "base_gold": item.get("base_gold"),
        "gold": item.get("gold"),
    }


# -- S：符号推理基线 -------------------------------------------------------
def _answer_fact(item, profile):
    """A 类：从结构化画像直接取字段，格式与题库标准答案同源（qa_rag._fmt）。"""
    q = item.get("question") or ""
    if "修过哪些课程" in q:
        return _fmt("courses", list(profile.get("courses") or {}))
    for field in ("gpa", "failed_courses", "absence_rate"):
        word = FIELD_CN[field]
        if word in q:
            value = profile.get(field)
            return None if value is None else _fmt(field, value)
    return None


def _symbolic_answer(item, lvl_docs):
    """返回 (answer, cited, refused)；只读题目附带的 profile / profile_a,b。"""
    qtype = item.get("type")
    split = item.get("split")
    profile = item.get("profile") or {}

    if qtype == "A":
        text = _answer_fact(item, profile)
        if text is None:
            return S_REFUSAL, [], True
        return text, [_profile_doc_id(item)], False

    if qtype == "C":
        level, reason = reason_of(profile)
        if not level:
            return S_REFUSAL, [], True
        level_cn = LEVEL_CN[level]
        cited = [_profile_doc_id(item)]
        doc = lvl_docs.get((level, split))
        if doc:
            cited.append(doc)
        return ("该生%s，依据%s判定条件，判为%s。" % (reason, level_cn, level_cn),
                cited, False)

    if qtype == "D":
        a = item.get("profile_a") or {}
        b = item.get("profile_b") or {}
        la, lb = reason_of(a)[0], reason_of(b)[0]
        if not la or not lb:
            return S_REFUSAL, [], True
        field = next((f for f in _D_FIELDS if a.get(f) != b.get(f)), None)
        if field is None:
            return S_REFUSAL, [], True
        cited = []
        for lv in (la, lb):
            doc = lvl_docs.get((lv, split))
            if doc and doc not in cited:
                cited.append(doc)
        return ("%s → %s（%s：%s）。" % (LEVEL_CN[la], LEVEL_CN[lb],
                                        FIELD_CN[field], _fmt(field, b[field])),
                cited, False)

    if qtype == "F":
        level, reason = reason_of(profile)
        if not level:
            return S_REFUSAL, [], True
        cited = [_profile_doc_id(item)]
        doc = lvl_docs.get((level, split))
        if doc:
            cited.append(doc)
        return ("%s。判定依据：%s。" % (LEVEL_CN[level], reason), cited, False)

    # B（规章条文）与 E（培养方案事实）不在符号推理引擎的知识范围内
    return S_REFUSAL, [], True


def _run_symbolic(ctx, items):
    lvl_docs = _level_docs(ctx.docs)
    rows = []
    for item in items:
        answer, cited, refused = _symbolic_answer(item, lvl_docs)
        row = _base_row(item)
        row.update({
            "answer": answer,
            "cited": cited,
            "gold_refs": [ctx.doc_by_id[i] for i in row["gold_docs"]
                          if i in ctx.doc_by_id],
            "retrieved": [],
            "retrieved_meta": [],
            "refs": [],
            "gate": None,
            "bn_prob": None,
            "term_coverage": None,
            "halluc_score": None,
            "detected": None,
            "detected_final": None,
            "is_halluc": None,
            "residual": None,
            "refused": refused,
            "revised": False,
            "injection": "symbolic",
            "intent": None,
        })
        rows.append(row)
    return rows


# -- N：神经推理基线 -------------------------------------------------------
def _run_neural(ctx, items, split, k):
    rows = []
    for item in items:
        question = item["question"]
        split_i = item.get("split") or split
        intent = classify_intent(question, ctx.doc_by_id)

        # 纯稠密通道：全库余弦打分，只保留同划分片段（与七组同口径）
        scores = ctx.dense_channel("trained").score(question)
        ranked_ids = [did for did, _ in
                      sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
                      if ctx.doc_by_id[did].get("split") == split_i]
        retrieved = ranked_ids[:RETRIEVED_TOP_K]
        refs = [ctx.doc_by_id[did] for did in ranked_ids[:k]
                if did in ctx.doc_by_id]

        answer, cited = ctx.generator.generate(question, refs)
        kind = getattr(ctx.generator, "last_kind", "normal")
        checked = factcheck.check(question, answer, refs, docs=ctx.docs,
                                  doc_by_id=ctx.doc_by_id)
        is_halluc = bool(kind != "normal")
        detected = bool(checked["detected"])

        row = _base_row(item)
        row.update({
            "answer": answer,
            "cited": cited,
            "gold_refs": [ctx.doc_by_id[i] for i in row["gold_docs"]
                          if i in ctx.doc_by_id],
            "retrieved": retrieved,
            "retrieved_meta": _retrieved_meta(retrieved, ctx.doc_by_id),
            "refs": refs,
            "gate": None,
            "bn_prob": None,
            "term_coverage": None,
            "halluc_score": checked["halluc_score"],
            "detected": detected,
            "detected_final": detected,
            "is_halluc": is_halluc,
            "residual": is_halluc,
            "refused": False,
            "revised": False,
            "injection": kind,
            "intent": {"qtype": intent.get("qtype"),
                       "hops": intent.get("hops"),
                       "levels": intent.get("levels") or []},
        })
        rows.append(row)
    return rows


# -- 跑一组 ---------------------------------------------------------------
def run_group(group, n=0, split="test", types=None, k=TOP_K, seed=7,
              inject_rate=0.15):
    group = group.upper()
    if group not in LINEAGE_INFO:
        raise ValueError("未知谱系组：%s（可选 %s）" % (group, "/".join(sorted(LINEAGE_INFO))))
    qa = load_qa()
    ctx = pipeline.Context(seed=seed, inject_rate=inject_rate, live=False)
    items = experiments.pick_items(qa["items"], n, split, types)

    if group == "S":
        rows = _run_symbolic(ctx, items)
    else:
        rows = _run_neural(ctx, items, split, k)

    summary = M.summarize_rag(rows)
    summary["coverage"], summary["L1_cov"] = M.coverage_stats(rows)
    name, source = LINEAGE_INFO[group]
    paradigm = lineage_of_group(group)["paradigm"]
    usage = {"line": ctx.usage_line(), "calls": 0, "failures": 0,
             "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    is_symbolic = group == "S"
    config = {
        "group": group,
        "name": name,
        "source": source,
        "n": len(rows),
        "split": split,
        "k": k,
        "seed": seed,
        "inject_rate": inject_rate,
        "types": list(types) if types else None,
        "usage": usage,
        # 落盘时 refs / gold_refs 的表示：doc_id 列表
        "rows_refs": ROWS_REFS,
        "lineage": {
            "paradigm": paradigm,
            "retrieval": "none" if is_symbolic else "dense",
            "generator": "rule-template" if is_symbolic else "MockGenerator",
            "oracle_overlap": is_symbolic,
            # 答题闭环内有无门控 / 校验 / 修正环节（N 的 factcheck 仅作事后评估）
            "verification": False,
            # 幻觉标签来源：S 无生成无注入；N 为 MockGenerator 注入
            "halluc_source": "none" if is_symbolic else "injected",
            # 并表写 n/a 的列（列名 → 原因码）
            "unmeasured": dict(S_UNMEASURED) if is_symbolic else {},
        },
    }
    return summary, rows, config


# -- 落盘 -----------------------------------------------------------------
def _slim_row(row):
    """落盘前把 refs / gold_refs 压成 doc_id 列表（正文按 doc_id 回查语料）。"""
    out = dict(row)
    for key in ("refs", "gold_refs"):
        out[key] = [d.get("doc_id") if isinstance(d, dict) else d
                    for d in (row.get(key) or [])]
    return out


def save_run(label, summary, rows, config):
    os.makedirs(RUNS_DIR, exist_ok=True)
    path = os.path.join(RUNS_DIR, "%s.json" % label)
    payload = {"label": label, "config": config, "summary": summary,
               "rows": [_slim_row(row) for row in rows]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, sort_keys=True)
    return path


def parse_groups(text):
    groups = [g.strip().upper() for g in text.split(",") if g.strip()]
    unknown = [g for g in groups if g not in LINEAGE_INFO]
    if unknown:
        raise SystemExit("未知谱系组：%s（可选 %s）"
                         % ("/".join(unknown), "/".join(sorted(LINEAGE_INFO))))
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description="主线 B 谱系基线组（S 符号 / N 神经）")
    parser.add_argument("--groups", default="S,N", help="组名，逗号分隔：S / N")
    parser.add_argument("--n", type=int, default=0, help="取题数，0 表示全取")
    parser.add_argument("--split", default="test", choices=("train", "dev", "test"))
    parser.add_argument("--types", default="", help="只跑指定题型，如 A,B,C,D,E")
    parser.add_argument("--k", type=int, default=TOP_K, help="送入生成器的参考片段数")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--inject-rate", type=float, default=0.15)
    parser.add_argument("--tag", default="", help="附加标记，落盘为 <组>_<tag>")
    args = parser.parse_args(argv)

    types = tuple(t.strip().upper() for t in args.types.split(",") if t.strip()) or None
    ran = []
    for group in parse_groups(args.groups):
        summary, rows, config = run_group(group, args.n, args.split, types,
                                          args.k, args.seed, args.inject_rate)
        label = group + ("_" + args.tag if args.tag else "")
        path = save_run(label, summary, rows, config)
        row = experiments._csv_row(label, config, summary)
        row["coverage"] = summary.get("coverage")
        row["L1_cov"] = summary.get("L1_cov")
        row["_unmeasured"] = config["lineage"].get("unmeasured") or {}
        experiments.print_run(row, summary)
        print("  覆盖率 %.3f（L1_cov %.3f）"
              % (row["coverage"] or 0.0, row["L1_cov"] or 0.0))
        print("  明细已写入 %s" % path)
        ran.append(row)

    if not ran:
        print("没有可跑的组。")
        return 2

    def cell(row, key, fmt="%.3f"):
        if key in row["_unmeasured"]:
            return "n/a"
        value = row.get(key)
        return "-" if value in ("", None) else fmt % value

    print("")
    print("=" * 116)
    print("%-4s %4s %-5s %6s %7s %7s %7s %7s %7s %7s %7s"
          % ("run", "n", "src", "cov", "R@5", "nDCG@5", "L1", "L1c", "HR",
             "CFR", "refuse"))
    print("-" * 116)
    for row in ran:
        print("%-4s %4d %-5s %6.3f %7.3f %7.3f %7.3f %7s %7s %7s %7s" % (
            row["run"], int(row["n"]), row["source"], row["coverage"],
            row["recall@5"], row["ndcg@5"], row["L1"],
            cell(row, "L1c"), cell(row, "hallucination_rate"),
            cell(row, "cfr"), cell(row, "refused_rate")))
    print("=" * 116)
    print("  明细目录：%s（不写入 results/rag/metrics.csv）" % RUNS_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
