# -*- coding: utf-8 -*-
"""
主线 B 并表（review/matrix.py）——并表口径 v1（2026-12-18）
====================================================================
把七组主实验（results/rag/runs/A..C5.json）与两个谱系基线组
（results/review/runs/S.json、N.json）并成一张同口径对比表，写
results/review/matrix.csv + matrix.json。只读既有产物，不跑模型、不改
metrics.csv。

口径 v1（四条约定）：
    1. 覆盖率与选择性准确率（实现见 eval.metrics.coverage_stats）
       coverage = 非拒答题数 / 总题数（refused 标记或答案命中拒答措辞任一即拒答）
       L1       全量分母（拒答记错，七组原指标口径不动）
       L1_cov   仅非拒答子集上的 L1
     高拒答组（S 对 B/E 全拒答，A 无检索大面积回「未覆盖」）不能只拿全量
     L1 跟满覆盖组比，两列并排报。
  2. 「没测」写 n/a，不写 0 也不写恒等值
     哪些列对该组成立由 run 自带的 config.lineage.unmeasured（列 → 原因码）
     声明，矩阵只照抄，不在此处硬编码组名；声明的列名必须出现在 COLUMNS 里，
     写错直接 raise（不静默丢 n/a）。S 组无生成、无校验：
       L1c（模板直出 gold 或拒答，恒等于 L1）、hallucination_rate、cfr
       （0 是没测，不是零幻觉）→ n/a；hallucination_rate_refs 同样没测但不在
       并表列里，只在 summary 中保留，不在 unmeasured 里声明。
     原因码 identity_with_L1 会另在 notes 解释「L1c 为恒等值故不列；L1_cov 是
     拒答子集重算，仍可用」，避免 n/a 与相邻列看起来矛盾（见 REASON_NOTES）。
  3. 幻觉指标带来源限定 halluc_source
       injected  mock 注入（inject_rate），非真实模型幻觉——七组 mock 与 N 同此；
       model     live 真实模型（results/rag/runs/<g>_live.json）；
       none      无生成环节（S），对应列 n/a。
     并表保留数值，但在 notes 标注「mock 注入口径」，不把注入残留说成模型幻觉。
  4. live 行口径（source=live，halluc_source=model）
     收录：taxonomy.experiment_groups 里凡存在 <组>_live.json 的组，自动追加一行
     （当前为 B/C/C1/C2/C3/C5；A 不跑 live——无检索时 refs 为空直接拒答，无基线
     价值；C4_live 是去门探针、不在七组，不并入）。
     n/a：L1 与 L1_cov 写 n/a。live 是自由生成整句，归一化全等口径（L1）不适用
     且实测恒 0，0 是口径产物不是错误率；准确率看 L1c（宽松包含，metrics.py 里
     就是为 live 准备的）。
     幻觉三列（hallucination_rate / hallucination_rate_refs / cfr）是真实模型输出
     实测：factcheck 抽出数值断言，在 gold_answer + 题干 + gold_refs（或只检索
     片段）里找不到依据的答案占比；cfr 是 F 类断言旧等级比例。与 injected 口径
     不是同一量，不得跨口径直接比。
     无注入标签（is_halluc=None），detect / residual_hr 不适用，矩阵不列这两项。
     模型名不入产物 config，矩阵不臆造，见 readme 第九节。

其他描述列：
  paradigm        taxonomy.json 里的范式归属（七组看 experiment_groups，
                  谱系组看 lineage_groups）
  verification    答题闭环内是否启用事实一致性校验 / 修正：谱系组读
                  config.lineage.verification，七组读 pipeline.MODE_SPEC.check
  oracle_overlap  S 与 gold 同源，给的是可验证性上界
  notes           低覆盖率提示：coverage < LOW_COVERAGE 时自动追加「大量拒答，
                  准确率不可与满覆盖组直接比」（A 组与 B_live 会命中）

    python -m review matrix
"""

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval import metrics as M                                        # noqa: E402
import pipeline                                                      # noqa: E402
from taxonomy.load import load as tax_load, paradigm_of_group   # noqa: E402

REVIEW_DIR = os.path.join(ROOT, "results", "review")
RAG_RUNS_DIR = os.path.join(ROOT, "results", "rag", "runs")
LINEAGE_RUNS_DIR = os.path.join(REVIEW_DIR, "runs")
MATRIX_CSV = os.path.join(REVIEW_DIR, "matrix.csv")
MATRIX_JSON = os.path.join(REVIEW_DIR, "matrix.json")

COLUMNS = [
    "group", "paradigm", "source", "n", "coverage", "recall@5", "ndcg@5",
    "L1", "L1_cov", "L1c", "hallucination_rate", "cfr",
    "verification", "halluc_source", "oracle_overlap", "notes",
]

#: 覆盖率低于该值时，notes 自动追加「大量拒答」提示
LOW_COVERAGE = 0.5

#: 口径说明随 matrix.json 一起落盘，脚本/论文引用时照抄
CONVENTIONS = {
    "version": "v1",
    "date": "2026-12-18",
    "coverage": "coverage = 非拒答题数 / 总题数（refused 标记或拒答措辞任一即拒答）；"
                "L1 为全量分母原指标；L1_cov 为仅非拒答子集上的 L1（选择性准确率）",
    "na": "config.lineage.unmeasured 声明的列在并表里写 n/a（没测 ≠ 0）",
    "halluc_source": {
        "injected": "mock 注入（inject_rate）口径，非真实模型幻觉",
        "model": "live 真实模型口径：真实模型输出中「至少一条数值断言找不到依据」"
                 "的答案占比（gold 口径权威 = gold_answer + 题干 + gold_refs；"
                 "refs 口径权威 = 题干 + 本次检索片段）；cfr 为 F 类断言旧等级比例。"
                 "与 injected 不是同一量，不得跨口径直接比较",
        "none": "无生成环节，幻觉 / 校验类指标写 n/a",
    },
    "live": {
        "scope": "source=live 的行来自 results/rag/runs/<组>_live.json，"
                 "按 taxonomy.experiment_groups 自动收录存在的 live 产物"
                 "（当前 B/C/C1/C2/C3/C5；A 不跑 live，C4_live 为去门探针不入表）",
        "na": "live 下 L1 与 L1_cov 写 n/a（自由生成整句，归一化全等不适用，"
              "实测恒 0）；准确率看 L1c（宽松包含口径）",
        "unlabeled": "live 无注入标签（is_halluc=None），detect / residual_hr "
                     "不适用，矩阵不列这两项",
    },
    "verification": "答题闭环内是否启用事实一致性校验 / 修正"
                    "（谱系组读 config.lineage.verification，七组读 MODE_SPEC.check）",
    "low_coverage": "coverage < %.2f 的行在 notes 自动追加「大量拒答，准确率不可与"
                    "满覆盖组直接比」（按 coverage = 非拒答占比计算）" % LOW_COVERAGE,
    "unmeasured_notes": "原因码（config.lineage.unmeasured 的值）若在 REASON_NOTES 里，"
                        "notes 追加对应解释，不按组名判断",
    "corrections": [
        {
            "date": "2026-12-19",
            "group": "S",
            "before": {"L1": 0.7722, "L1_cov": 0.8968},
            "after": {"L1": 0.8611, "L1_cov": 1.0},
            "reason": "语料阈值文案原按 %g 输出「低于 3」，而 gold 与已落盘语料是"
                      "「低于 3.0」，S 组模板直出的答案因此被判错；data/corpus.py 的 "
                      "_gpa() 统一为一位小数后重建结果与磁盘语料逐条一致（0 条正文"
                      "差异），S 组重跑即与 gold 逐字相同。属文案口径更正，非模型能力"
                      "变化；results/rag/ 七组基线与 metrics.csv 未受影响。",
        },
    ],
}

#: 原因码 → 补充说明：解释为什么某个相关列仍有值
#: （identity_with_L1：L1c 与 L1 恒等故不列，L1_cov 是拒答子集上的重算，可用）
REASON_NOTES = {
    "identity_with_L1": "L1c 为恒等值故不列；L1_cov 是拒答子集重算，仍可用",
}

#: live 行的不适用列（原因码）：自由生成整句，归一化全等口径不成立
LIVE_UNMEASURED = {"L1": "free_form", "L1_cov": "free_form"}


def _read_run(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def coverage_stats(rows):
    """(coverage, L1_cov)：口径实现在 eval.metrics.coverage_stats。"""
    return M.coverage_stats(rows)


def _rag_meta(group, data):
    """七组记录：范式看 taxonomy.experiment_groups，校验看 MODE_SPEC.check。"""
    config = data.get("config") or {}
    spec = pipeline.MODE_SPEC.get(group) or {}
    live = config.get("source") == "live"
    return {
        "summary": data.get("summary") or {},
        "rows": data.get("rows") or [],
        "paradigm": paradigm_of_group(group),
        "source": config.get("source") or "mock",
        "verification": bool(spec.get("check")),
        "halluc_source": "model" if live else "injected",
        "oracle_overlap": False,
        "unmeasured": {},
    }


def _live_meta(group, base, data):
    """live 行（source=live）：范式取 base 组，校验口径同 MODE_SPEC，L1 类列 n/a。"""
    config = data.get("config") or {}
    spec = pipeline.MODE_SPEC.get(base) or {}
    return {
        "summary": data.get("summary") or {},
        "rows": data.get("rows") or [],
        "paradigm": paradigm_of_group(base),
        "source": config.get("source") or "live",
        "verification": bool(spec.get("check")),
        "halluc_source": "model",
        "oracle_overlap": False,
        "unmeasured": dict(LIVE_UNMEASURED),
    }


def _lineage_meta(group, data):
    """谱系组记录：并表口径全部读 config.lineage，缺字段直接报错不猜。"""
    lin = (data.get("config") or {}).get("lineage")
    if not isinstance(lin, dict):
        raise ValueError("谱系组 %s 缺少 config.lineage（先重跑 python -m review lineage）"
                         % group)
    for key in ("paradigm", "verification", "halluc_source", "oracle_overlap",
                "unmeasured"):
        if key not in lin:
            raise ValueError("谱系组 %s 的 config.lineage 缺少字段 %s"
                             "（先重跑 python -m review lineage）" % (group, key))
    return {
        "summary": data.get("summary") or {},
        "rows": data.get("rows") or [],
        "paradigm": lin["paradigm"],
        "source": (data.get("config") or {}).get("source") or "",
        "verification": bool(lin["verification"]),
        "halluc_source": lin["halluc_source"],
        "oracle_overlap": bool(lin["oracle_overlap"]),
        "unmeasured": lin["unmeasured"] or {},
    }


def _notes(meta, coverage=None):
    notes = []
    if meta["oracle_overlap"]:
        notes.append("与 gold 同源，可验证性上界")
    if meta["halluc_source"] == "injected":
        notes.append("幻觉指标为 mock 注入口径")
    if meta["halluc_source"] == "model":
        notes.append("真实模型口径，勿与 mock 注入列直接比；无注入标签，检出/残留不适用")
    if coverage is not None and coverage < LOW_COVERAGE:
        notes.append("覆盖率<%.2f：大量拒答，准确率不可与满覆盖组直接比"
                     % LOW_COVERAGE)
    if meta["unmeasured"]:
        for reason in sorted({r for r in meta["unmeasured"].values()
                              if r in REASON_NOTES}):
            notes.append(REASON_NOTES[reason])
        notes.append("n/a: " + "; ".join(
            "%s(%s)" % (k, v) for k, v in sorted(meta["unmeasured"].items())))
    return "；".join(notes)


def _matrix_row(group, meta):
    rows = meta["rows"]
    summary = meta["summary"]
    coverage, l1_cov = coverage_stats(rows)
    row = {
        "group": group,
        "paradigm": meta["paradigm"],
        "source": meta["source"],
        "n": summary.get("n", len(rows)),
        "coverage": coverage,
        "recall@5": summary.get("recall@5"),
        "ndcg@5": summary.get("ndcg@5"),
        "L1": summary.get("L1"),
        "L1_cov": l1_cov,
        "L1c": summary.get("L1c"),
        "hallucination_rate": summary.get("hallucination_rate"),
        "cfr": summary.get("cfr"),
        "verification": meta["verification"],
        "halluc_source": meta["halluc_source"],
        "oracle_overlap": meta["oracle_overlap"],
    }
    unmeasured = meta["unmeasured"] or {}
    unknown = sorted(col for col in unmeasured if col not in COLUMNS)
    if unknown:
        raise ValueError("%s 的 unmeasured 声明了并表里不存在的列 %s"
                         "（可用列：%s）"
                         % (group, ", ".join(unknown), ", ".join(COLUMNS)))
    for col in unmeasured:
        row[col] = "n/a"
    row["notes"] = _notes(meta, coverage)
    return row


def build_matrix():
    """按范式的演进顺序（taxonomy.paradigms 的排列）拼出并表行。"""
    doc = tax_load()
    order = [p.get("id") for p in (doc.get("paradigms") or [])
             if isinstance(p, dict)]
    built = []
    for group in sorted(doc.get("experiment_groups") or {}):
        path = os.path.join(RAG_RUNS_DIR, "%s.json" % group)
        if not os.path.exists(path):
            raise FileNotFoundError("缺少七组明细：%s" % path)
        built.append(_matrix_row(group, _rag_meta(group, _read_run(path))))
        live_label = group + "_live"
        live_path = os.path.join(RAG_RUNS_DIR, "%s.json" % live_label)
        if os.path.exists(live_path):
            built.append(_matrix_row(
                live_label, _live_meta(live_label, group, _read_run(live_path))))
    for group in sorted(doc.get("lineage_groups") or {}):
        path = os.path.join(LINEAGE_RUNS_DIR, "%s.json" % group)
        if not os.path.exists(path):
            raise FileNotFoundError("缺少谱系组明细：%s（先跑 python -m review lineage）"
                                    % path)
        built.append(_matrix_row(group, _lineage_meta(group, _read_run(path))))
    rank = {pid: i for i, pid in enumerate(order)}

    def _base(group):
        return group[:-5] if group.endswith("_live") else group

    # 同一组 mock 行在前、live 行紧随其后；组内按 base 名排，避免 "_" 把 C_live 排到末尾
    built.sort(key=lambda r: (rank.get(r["paradigm"], len(rank)),
                              _base(r["group"]), r["source"] == "live",
                              r["group"]))
    return built


def write_matrix(rows):
    os.makedirs(REVIEW_DIR, exist_ok=True)
    with open(MATRIX_CSV, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: ("" if row.get(c) is None else row.get(c))
                             for c in COLUMNS})
    payload = {"schema": "review-matrix/1", "conventions": CONVENTIONS,
               "columns": COLUMNS, "rows": rows}
    with open(MATRIX_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=True)


def _fmt(value, spec="%.3f"):
    if value in ("", None):
        return "-"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "Y" if value else "N"
    return spec % value


def print_table(rows):
    print("")
    print("=" * 116)
    print("%-8s %-9s %4s %6s %7s %7s %7s %7s %7s %5s %-8s %s"
          % ("grp", "paradigm", "n", "cov", "R@5", "L1", "L1_cov", "L1c",
             "HR", "cfr", "hsrc", "notes"))
    print("-" * 116)
    for row in rows:
        print("%-8s %-9s %4d %6s %7s %7s %7s %7s %7s %5s %-8s %s"
              % (row["group"], row["paradigm"], int(row["n"]),
                 _fmt(row["coverage"]), _fmt(row["recall@5"]), _fmt(row["L1"]),
                 _fmt(row["L1_cov"]), _fmt(row["L1c"]),
                 _fmt(row["hallucination_rate"]), _fmt(row["cfr"]),
                 row["halluc_source"], row["notes"]))
    print("=" * 116)


def main(argv=None):
    rows = build_matrix()
    write_matrix(rows)
    print_table(rows)
    print("  CSV ：%s" % MATRIX_CSV)
    print("  JSON：%s" % MATRIX_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
