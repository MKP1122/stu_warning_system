# -*- coding: utf-8 -*-
"""
C4（去 D-S 门）在 live 上的定点探针 + 重建 C4_live 全表
=======================================================

为什么不跑整组
--------------
C4 与 C 的代码差只有 `gate=False`，而 `pipeline.answer` 里 `spec["gate"]`
只挂在两个分支上：

    pipeline.py:288   if spec["gate"] and gate["refuse"]:      → 直接拒答
    pipeline.py:314   force = spec["gate"] and gate["force_check"]  → 强制 revise

把 `results/rag/runs/C_live.json` 的 180 行逐条过一遍：

  * `gate["refuse"]` 命中 2 行：F037、F038（decision=unusable，K=0.6725）；
  * `gate["force_check"]` 命中 36 行，其中 `revised=True` 的 7 行
    `detected=True`——它们本来就会被 `halluc_score > TAU_HALLUC` 独立触发
    revise，与 force 无关；其余 29 行 `revise()` 返回 changed=False，文本不动。

也就是说 **C4_live 与 C_live 只可能在 F037/F038 两题上不同**，其余 178 行
（检索、refs、生成、校验全同）逐字节一致。跑整组要 12.6 万 token 换这 2 题，
不划算；只跑这 2 题（约 1.1k token），再把这 2 行替换回去重建整表。

用法
----
    python tools/probe_c4_live.py --run          # 真实模型，只发 2 次请求
    python tools/probe_c4_live.py --reconstruct  # 本地重建，0 token

产物
----
    results/rag/runs/probe/C4_live_f037_f038.json   探针原始明细
    results/rag/runs/C4_live.json                   重建后的 180 行（进 metrics.csv）
    results/rag/runs/probe/C4_live_table.md         可直接贴进 readme 的对比表
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval import metrics as M
import pipeline

RESULTS_DIR = os.path.join(ROOT, "results", "rag")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
PROBE_DIR = os.path.join(RUNS_DIR, "probe")
PROBE_LABEL = "C4_live_f037_f038"
PROBE_JSON = os.path.join(PROBE_DIR, PROBE_LABEL + ".json")
PROBE_MD = os.path.join(PROBE_DIR, "C4_live_table.md")
BASE_JSON = os.path.join(RUNS_DIR, "C_live.json")
C4_JSON = os.path.join(RUNS_DIR, "C4_live.json")

#: 默认探针题号：C_live 里唯一被门拒掉的两题（同一学生档案的两次反事实调整）
DEFAULT_IDS = ["F037", "F038"]

#: 重建表里要并列的指标（键取自 summarize_rag）
TABLE_KEYS = [
    ("recall@5", "R@5"),
    ("ndcg@5", "nDCG@5"),
    ("noise_rate@5", "噪声率@5"),
    ("L1", "L1"),
    ("L1c", "L1c"),
    ("L2", "L2"),
    ("L3", "L3"),
    ("cite_precision", "引用正确率"),
    ("hallucination_rate", "HR"),
    ("hallucination_rate_refs", "HRrefs"),
    ("cfr", "CFR"),
    ("refused_rate", "拒答率"),
]


def register_c4():
    """把 C4 注册成『C 但 gate=False』，并断言两者只差这一个开关。"""
    if "C4" in pipeline.MODE_SPEC:
        return
    base = dict(pipeline.MODE_SPEC["C"])
    spec = dict(base)
    spec["gate"] = False
    diff = {k: (base[k], spec[k]) for k in spec if base[k] != spec[k]}
    if diff != {"gate": (True, False)}:
        raise SystemExit("C4 与 C 的差异不止 gate，拒绝继续：%s" % diff)
    pipeline.MODE_SPEC["C4"] = spec
    pipeline.MODE_INFO["C4"] = ("去 D-S 门（探针）", 5)


def f_four_way(rows):
    """F 类四分类：拒答 / 未给 / 答对 / 答错（判据同 eval/metrics.levels_in）。"""
    out = {"拒答": 0, "未给": 0, "答对": 0, "答错": 0}
    for row in rows:
        if row.get("type") != "F":
            continue
        # 全篇口径：gate 拒答与模型自拒文本都算拒答（与 eval.metrics.is_refusal 一致）
        if row.get("refused") or M.is_refusal(row.get("answer")):
            out["拒答"] += 1
            continue
        gold = M.levels_in((row.get("gold") or {}).get("level") or "")
        got = M.levels_in(row.get("answer") or "")
        if not got:
            out["未给"] += 1
        elif gold and gold <= got:
            out["答对"] += 1
        else:
            out["答错"] += 1
    return out


README = os.path.join(ROOT, "readme.md")
BEGIN_MARK = "<!-- C4_LIVE_TABLE:BEGIN -->"
END_MARK = "<!-- C4_LIVE_TABLE:END -->"


def fill_readme(md):
    """把重建表写进 readme 第九节的标记块；找不到标记就返回 False，不猜位置。"""
    if not os.path.exists(README):
        return False
    with open(README, encoding="utf-8") as f:
        text = f.read()
    start, end = text.find(BEGIN_MARK), text.find(END_MARK)
    if start < 0 or end < start:
        return False
    with open(README, "w", encoding="utf-8") as f:
        f.write(text[:start] + BEGIN_MARK + "\n" + md + "\n" + text[end:])
    return True


# -- 一、真实模型定点探针 -------------------------------------------------
def do_run(ids):
    register_c4()
    import experiments as E

    summary, rows, config = E.run_group("C4", split="test", k=3, seed=7,
                                        live=True, ids=ids)
    config["probe"] = {
        "kind": "gate-off 定点探针（重建 C4_live 用）",
        "ids": list(ids),
        "base": "C_live",
        "why": "C4 与 C 只差 gate，而 gate 在 C_live 上只改 F037/F038 两题",
    }
    os.makedirs(PROBE_DIR, exist_ok=True)
    with open(PROBE_JSON, "w", encoding="utf-8") as f:
        json.dump({"label": PROBE_LABEL, "config": config,
                   "summary": summary, "rows": rows},
                  f, ensure_ascii=False, indent=1, sort_keys=True)

    print("")
    print("C4 定点探针（gate=False）  题数 %d" % len(rows))
    print("-" * 72)
    for row in rows:
        print("%s  refused=%s  revised=%s  K=%.4f"
              % (row["id"], row["refused"], row["revised"],
                 (row.get("gate") or {}).get("K", float("nan"))))
        print("   gold：%s" % (row.get("gold_answer") or ""))
        print("   答案：%s" % (row["answer"] or "").replace("\n", " "))
    usage = config.get("usage") or {}
    if usage.get("line"):
        print("-" * 72)
        print("  %s" % usage["line"])
    print("  明细已写入 %s" % PROBE_JSON)
    print("")
    print("  下一步（0 token）：python tools/probe_c4_live.py --reconstruct")
    return 0


# -- 二、本地重建 C4_live 全表 --------------------------------------------
def do_reconstruct():
    if not os.path.exists(PROBE_JSON):
        raise SystemExit("缺少探针产物 %s，先跑 --run" % PROBE_JSON)
    with open(BASE_JSON, encoding="utf-8") as f:
        base = json.load(f)
    with open(PROBE_JSON, encoding="utf-8") as f:
        probe = json.load(f)

    # 自检 1：不替换时重算的摘要必须与 C_live 落盘摘要逐位一致，
    # 否则说明指标代码在这之后变过，重建表不可比。
    redo = M.summarize_rag(base["rows"])
    drift = [k for k in base["summary"]
             if k != "by_type" and redo.get(k) != base["summary"][k]]
    if drift:
        raise SystemExit("C_live 重算摘要与落盘不一致（%s），先别重建"
                         % ", ".join(drift))

    probe_rows = {r["id"]: r for r in probe["rows"]}
    missing = [q for q in probe_rows if q not in {r["id"] for r in base["rows"]}]
    if missing:
        raise SystemExit("探针题号不在 C_live 里：%s" % ",".join(missing))

    # 自检 2：gate 只管拒答与强制复检，检索产物必须与 C_live 逐位一致
    base_map = {r["id"]: r for r in base["rows"]}
    for qid, row in probe_rows.items():
        if row.get("refs") != base_map[qid].get("refs"):
            raise SystemExit("%s 的 refs 与 C_live 不一致，说明检索路径被动过" % qid)

    rows = [probe_rows.get(r["id"], r) for r in base["rows"]]
    changed = [r["id"] for r in rows
               if r["answer"] != base_map[r["id"]]["answer"]
               or bool(r["refused"]) != bool(base_map[r["id"]]["refused"])]
    summary = M.summarize_rag(rows)

    config = dict(base["config"])
    config.update({
        "group": "C4",
        "name": pipeline.MODE_INFO.get("C4", ("去 D-S 门（探针）", 5))[0],
        "source": "live",
    })
    config["reconstruction"] = {
        "base": "C_live（178 行原样复用）",
        "probe": PROBE_LABEL,
        "patched_ids": sorted(probe_rows),
        "changed_ids": sorted(changed),
        "note": "C4 与 C 只差 gate=False，gate 只改 refuse/force 两个分支；"
                "C_live 上 refuse 仅命中 F037/F038，force 的 36 行不产生增量修改",
    }
    with open(C4_JSON, "w", encoding="utf-8") as f:
        json.dump({"label": "C4_live", "config": config,
                   "summary": summary, "rows": rows},
                  f, ensure_ascii=False, indent=1, sort_keys=True)

    import experiments as E
    E.sync_metrics_csv()

    before = base["summary"]
    after = summary
    fa, fb = f_four_way(base["rows"]), f_four_way(rows)

    lines = []
    lines.append("| 指标 | C_live（有门） | C4_live（去门，重建） | 差 |")
    lines.append("| --- | --- | --- | --- |")

    def fmt(v):
        return "—" if v is None else "%.3f" % v

    for key, name in TABLE_KEYS:
        va, vb = before.get(key), after.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            lines.append("| %s | %s | %s | %+.3f |" % (name, fmt(va), fmt(vb), vb - va))
        else:
            lines.append("| %s | %s | %s | — |" % (name, fmt(va), fmt(vb)))
    lines.append("| F 类答对 | %d | %d | %+d |" % (fa["答对"], fb["答对"], fb["答对"] - fa["答对"]))
    lines.append("| F 类拒答 | %d | %d | %+d |" % (fa["拒答"], fb["拒答"], fb["拒答"] - fa["拒答"]))
    lines.append("| F 类未给 | %d | %d | %+d |" % (fa["未给"], fb["未给"], fb["未给"] - fa["未给"]))
    lines.append("| F 类答错 | %d | %d | %+d |" % (fa["答错"], fb["答错"], fb["答错"] - fa["答错"]))

    md = "\n".join(lines)
    with open(PROBE_MD, "w", encoding="utf-8") as f:
        f.write(md + "\n")
    filled = fill_readme(md)

    print("")
    print("C4_live 重建完成：180 行中 %d 行被探针替换（%s），其余 %d 行原样复用"
          % (len(changed), ",".join(sorted(changed)) or "无", 180 - len(changed)))
    print("  对比基准：C_live；探针：%s" % PROBE_LABEL)
    print("")
    print(md)
    print("")
    print("  已写入 %s" % C4_JSON)
    print("  已刷新 %s" % os.path.join(RESULTS_DIR, "metrics.csv"))
    print("  表格片段 %s" % PROBE_MD)
    print("  readme：%s" % ("已填入第九节 C4 小节的标记块" if filled
                            else "未找到标记块，表格需手工粘贴"))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="C4（去 D-S 门）live 定点探针与重建")
    parser.add_argument("--run", action="store_true", help="跑真实模型探针（约 1.1k token）")
    parser.add_argument("--reconstruct", action="store_true", help="本地重建 C4_live（0 token）")
    parser.add_argument("--ids", default=",".join(DEFAULT_IDS),
                        help="探针题号，逗号分隔（默认 %s）" % ",".join(DEFAULT_IDS))
    args = parser.parse_args(argv)
    ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    if args.run:
        return do_run(ids)
    if args.reconstruct:
        return do_reconstruct()
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
