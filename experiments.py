# -*- coding: utf-8 -*-
"""
实验唯一入口（experiments.py）

一条命令跑指定组，控制台只打一张表，同一份数据落 `results/rag/metrics.csv`，
逐题明细落 `results/rag/runs/<run>.json`。

    python experiments.py --groups B                          # 单组全量
    python experiments.py --groups B --types A,B,C,D,E --tag base
    python experiments.py --groups all                        # 所有已落地组
    python experiments.py --groups B --live --n 40            # 真实模型，需环境变量

组定义见 pipeline.MODE_INFO：A 原生生成 / B BM25 单语 RAG / C 与 C1、C2、C3、C5 四个消融组。
C 及消融按方案第 4~5 步落地，未落地时明确报缺哪一步，不静默降级成 B。

默认离线 mock（幻觉率是注入参数，只能证明机制有效）；`--live` 走 llm/client.py
请求真实模型，配置缺失或调用失败都显式报错，不退回 mock。CSV 的 `source` 列
标明每行来自 mock 还是 live，两批数字不可混读。
"""

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from data.qa_rag import load_qa
from eval import metrics as M
import pipeline

RESULTS_DIR = os.path.join(HERE, "results", "rag")
RUNS_DIR = os.path.join(RESULTS_DIR, "runs")
METRICS_CSV = os.path.join(RESULTS_DIR, "metrics.csv")

#: CSV 列顺序（控制台同源）
COLUMNS = [
    "run", "mode", "source", "n", "split", "k", "seed", "inject_rate", "types",
    "recall@5", "mrr@10", "ndcg@5", "noise_rate@5", "stale_rate@5",
    "L1", "L1c", "L2", "L3", "cite_precision",
    "hallucination_rate", "hallucination_rate_refs", "cfr", "cfr_n",
    "detect_p", "detect_r", "detect_f1",
    "detect_final_p", "detect_final_r", "detect_final_f1",
    "residual_hr", "refused_rate",
    "delta_ndcg_B", "ci_low", "ci_high", "mcnemar_p",
]


# -- 取题 ---------------------------------------------------------------
def pick_items(items, n=0, split="test", types=None):
    """按题型轮转取题，保证指定题型均覆盖；n=0 表示全取。"""
    pool = [it for it in items if it.get("split") == split]
    if types:
        pool = [it for it in pool if it.get("type") in types]
    if not pool:
        raise SystemExit("没有符合条件的题目：split=%s types=%s" % (split, types))
    pool.sort(key=lambda x: x["id"])
    if not n or n >= len(pool):
        return pool
    buckets = {}
    for item in pool:
        buckets.setdefault(item.get("type"), []).append(item)
    picked, order = [], sorted(buckets)
    while len(picked) < n:
        moved = False
        for qtype in order:
            if buckets[qtype]:
                picked.append(buckets[qtype].pop(0))
                moved = True
                if len(picked) >= n:
                    break
        if not moved:
            break
    return picked


# -- 跑一组 -------------------------------------------------------------
def run_group(mode, n=0, split="test", types=None, k=3, seed=7,
              inject_rate=0.15, live=False, ids=None):
    qa = load_qa()
    ctx = pipeline.Context(seed=seed, inject_rate=inject_rate, live=live)
    rows = []
    items = pick_items(qa["items"], n, split, types)
    if ids:
        #: 定点探针用（tools/probe_c4_live.py）：只跑指定题号，题号必须存在
        wanted = set(ids)
        items = [it for it in items if it["id"] in wanted]
        missing = wanted - {it["id"] for it in items}
        if missing:
            raise SystemExit("题号不存在或不在 split=%s 里：%s"
                             % (split, ",".join(sorted(missing))))

    for item in items:
        try:
            out = pipeline.answer(item["question"], mode, ctx, k,
                                  split=item.get("split") or split)
        except Exception as exc:
            # live 失败必须指名道姓地停下来，不把空答案混进指标。
            raise RuntimeError("%s 生成失败（%s）：%s"
                               % (item["id"], ctx.source, exc))
        gold_docs = item.get("doc_ids") or []
        rows.append({
            "id": item["id"],
            "type": item.get("type"),
            "split": item.get("split"),
            "question": item["question"],
            "answer": out["answer"],
            "cited": out["cited"],
            "gold_answer": item.get("answer"),
            "gold_docs": gold_docs,
            "gold_refs": [ctx.doc_by_id[i] for i in gold_docs if i in ctx.doc_by_id],
            "base_gold": item.get("base_gold"),
            "gold": item.get("gold"),
            "retrieved": out["retrieved"],
            "retrieved_meta": out["retrieved_meta"],
            "refs": out["refs"],
            "gate": out.get("gate"),
            "bn_prob": out.get("bn_prob"),
            "term_coverage": out.get("term_coverage"),
            "halluc_score": out.get("halluc_score"),
            "detected": out.get("detected"),
            "detected_final": out.get("detected_final"),
            "is_halluc": out.get("is_halluc"),
            "residual": out.get("residual"),
            "refused": out.get("refused"),
            "revised": out.get("revised"),
            "injection": out.get("injection"),
            "intent": out.get("intent"),
        })

    summary = M.summarize_rag(rows)
    usage = {"line": ctx.usage_line(), "calls": 0, "failures": 0,
             "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if ctx.client is not None:
        usage.update({
            "calls": ctx.client.calls,
            "failures": ctx.client.failures,
            "prompt_tokens": ctx.client.usage["prompt_tokens"],
            "completion_tokens": ctx.client.usage["completion_tokens"],
            "total_tokens": ctx.client.usage["total_tokens"],
        })
    config = {
        "group": mode,
        "name": pipeline.MODE_INFO[mode][0],
        "source": ctx.source,
        "n": len(rows),
        "split": split,
        "k": k,
        "seed": seed,
        "inject_rate": inject_rate,
        "types": list(types) if types else None,
        "usage": usage,
    }
    return summary, rows, config


# -- 落盘 ---------------------------------------------------------------
def save_run(label, summary, rows, config):
    os.makedirs(RUNS_DIR, exist_ok=True)
    path = os.path.join(RUNS_DIR, "%s.json" % label)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"label": label, "config": config, "summary": summary, "rows": rows},
                  f, ensure_ascii=False, indent=1, sort_keys=True)
    return path


def _cell(value):
    """CSV 单元格：None 与缺失一律留空，避免写出 "None"。"""
    return "" if value is None else value


def _csv_row(label, config, summary, stats=None):
    detect = summary.get("detect") or {}
    detect_final = summary.get("detect_final") or {}
    stats = stats or {}
    ci = stats.get("ci95") or [None, None]
    return {
        "run": label,
        "mode": config["group"],
        "source": config.get("source", "mock"),
        "n": summary["n"],
        "split": config["split"],
        "k": config["k"],
        "seed": config["seed"],
        "inject_rate": config["inject_rate"],
        "types": ",".join(config["types"] or []),
        "recall@5": summary["recall@5"],
        "mrr@10": summary["mrr@10"],
        "ndcg@5": summary["ndcg@5"],
        "noise_rate@5": summary["noise_rate@5"],
        "stale_rate@5": summary["stale_rate@5"],
        "L1": summary["L1"],
        "L1c": summary.get("L1c", ""),
        "L2": summary["L2"],
        "L3": summary["L3"],
        "cite_precision": summary["cite_precision"],
        "hallucination_rate": summary["hallucination_rate"],
        "hallucination_rate_refs": summary["hallucination_rate_refs"],
        "cfr": "" if summary["cfr"] is None else summary["cfr"],
        "cfr_n": summary["cfr_n"],
        "detect_p": detect.get("P", ""),
        "detect_r": detect.get("R", ""),
        "detect_f1": detect.get("F1", ""),
        "detect_final_p": _cell(detect_final.get("P")),
        "detect_final_r": _cell(detect_final.get("R")),
        "detect_final_f1": _cell(detect_final.get("F1")),
        "residual_hr": "" if summary.get("residual_hr") is None
        else summary["residual_hr"],
        "refused_rate": "" if summary.get("refused_rate") is None
        else summary["refused_rate"],
        "delta_ndcg_B": stats.get("delta_ndcg@5", ""),
        "ci_low": ci[0] if ci[0] is not None else "",
        "ci_high": ci[1] if ci[1] is not None else "",
        "mcnemar_p": stats.get("mcnemar_p", ""),
    }


def sync_metrics_csv():
    """把 runs/ 下全部明细汇总成一张表，保证 CSV、控制台、明细三者同源。"""
    from eval import ablation

    os.makedirs(RUNS_DIR, exist_ok=True)
    loaded, rows = {}, []
    for name in sorted(os.listdir(RUNS_DIR)):
        if not name.endswith(".json") or name.startswith("_"):
            continue
        with open(os.path.join(RUNS_DIR, name), encoding="utf-8") as f:
            data = json.load(f)
        if "config" not in data or "summary" not in data:
            continue
        label = data.get("label") or name[:-5]
        loaded[label] = data
        rows.append((label, data))

    # 与 B 组逐题配对：nDCG 差 + 1000 次 bootstrap 95% CI + 幻觉 McNemar
    stats = ablation.compare(loaded, base="B")
    out = [_csv_row(label, data["config"], data["summary"], stats.get(label))
           for label, data in rows]
    rows = out
    rows.sort(key=lambda r: r["run"])
    with open(METRICS_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return rows


# -- 呈现 ---------------------------------------------------------------
def print_run(row, summary):
    print("")
    print("%s   n=%d  split=%s  k=%d  seed=%d  inject=%.2f  source=%s"
          % (row["run"], int(row["n"]), row["split"], int(row["k"]),
             int(row["seed"]), float(row["inject_rate"]), row["source"]))
    print("-" * 72)
    print("  Recall@5 %6.3f   MRR@10 %6.3f   nDCG@5 %6.3f"
          % (row["recall@5"], row["mrr@10"], row["ndcg@5"]))
    print("  噪声率@5 %6.3f   过期率@5 %6.3f   引用正确率 %6.3f"
          % (row["noise_rate@5"], row["stale_rate@5"], row["cite_precision"]))
    l1c = row["L1c"] if row["L1c"] != "" else float("nan")
    print("  L1 %6.3f   L1c %6.3f   L2 %6.3f   L3 %6.3f"
          % (row["L1"], l1c, row["L2"], row["L3"]))
    print("  HR(对gold) %6.3f   HR(对检索) %6.3f   CFR %s（可判 %d 题）"
          % (row["hallucination_rate"], row["hallucination_rate_refs"],
             "n/a" if row["cfr"] == "" else "%6.3f" % row["cfr"], int(row["cfr_n"])))
    print("  检出 P/R/F1 %s/%s/%s（原始输出）  %s/%s/%s（闭环后残留）"
          % tuple(["-" if row[x] == "" else "%.3f" % row[x]
                   for x in ("detect_p", "detect_r", "detect_f1",
                             "detect_final_p", "detect_final_r",
                             "detect_final_f1")]))
    by_type = (summary or {}).get("by_type") or {}
    if by_type:
        print("-" * 72)
        for qtype in sorted(by_type):
            item = by_type[qtype]
            print("    %s n=%2d  R@5=%.3f  nDCG=%.3f  L1=%.3f  HR=%.3f"
                  % (qtype, item["n"], item["recall@5"], item["ndcg@5"],
                     item["L1"], item["hallucination_rate"]))


def print_table(rows):
    print("")
    print("=" * 110)
    print("%-12s %4s %-4s %7s %7s %7s %7s %7s %7s %7s %7s"
          % ("run", "n", "src", "R@5", "nDCG@5", "L1", "L1c", "HR", "HRrefs", "CFR", "noise@5"))
    print("-" * 110)
    for row in rows:
        l1c = row["L1c"] if row["L1c"] != "" else "-"
        print("%-12s %4d %-4s %7.3f %7.3f %7.3f %7s %7.3f %7.3f %7s %7.3f" % (
            row["run"], int(row["n"]), row["source"], row["recall@5"], row["ndcg@5"],
            row["L1"], "-" if l1c == "-" else "%.3f" % l1c, row["hallucination_rate"],
            row["hallucination_rate_refs"],
            "-" if row["cfr"] == "" else "%.3f" % row["cfr"], row["noise_rate@5"]))
    print("=" * 110)
    print("  CSV：%s" % METRICS_CSV)
    print("  明细：%s" % RUNS_DIR)


# -- 入口 ---------------------------------------------------------------
def parse_groups(text):
    groups = [g.strip().upper() for g in text.split(",") if g.strip()]
    unknown = [g for g in groups if g not in pipeline.MODE_INFO and g != "ALL"]
    if unknown:
        raise SystemExit("未知组：%s（可选 %s 或 all）"
                         % ("/".join(unknown), "/".join(sorted(pipeline.MODE_INFO))))
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description="对比式 RAG 实验入口")
    parser.add_argument("--groups", default="B",
                        help="组名，逗号分隔：A,B,C,C1,C2,C3,C5 或 all")
    parser.add_argument("--n", type=int, default=0, help="取题数，0 表示全取")
    parser.add_argument("--split", default="test", choices=("train", "dev", "test"))
    parser.add_argument("--types", default="", help="只跑指定题型，如 A,B,C,D,E")
    parser.add_argument("--k", type=int, default=3, help="送入生成器的参考片段数")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--inject-rate", type=float, default=0.15)
    parser.add_argument("--live", action="store_true",
                        help="走真实模型（需 LLM_ENDPOINT/LLM_MODEL/LLM_API_KEY）；"
                             "默认离线 mock，幻觉率是注入参数")
    parser.add_argument("--tag", default="", help="同一组的附加标记，落盘为 <组>_<tag>")
    args = parser.parse_args(argv)

    types = tuple(t.strip().upper() for t in args.types.split(",") if t.strip()) or None
    groups = parse_groups(args.groups)
    if "ALL" in groups:
        groups = list(pipeline.MODE_INFO)

    for mode in groups:
        if mode in pipeline.PENDING:
            print("[跳过] %s（%s）未落地：%s"
                  % (mode, pipeline.MODE_INFO[mode][0], pipeline.PENDING[mode]))

    ran = []
    for mode in groups:
        if mode in pipeline.PENDING:
            continue
        try:
            summary, rows, config = run_group(mode, args.n, args.split, types,
                                              args.k, args.seed, args.inject_rate,
                                              live=args.live)
        except RuntimeError as exc:
            print("[错误] %s" % exc)
            print("       live 组不退回 mock；修正后重跑，或去掉 --live 用离线基线。")
            return 2
        label = mode + ("_live" if args.live else "") + ("_" + args.tag if args.tag else "")
        path = save_run(label, summary, rows, config)
        row = _csv_row(label, config, summary)
        print_run(row, summary)
        usage = config.get("usage") or {}
        if usage.get("line"):
            print("  %s" % usage["line"])
        print("  明细已写入 %s" % path)
        ran.append(row)

    if not ran:
        print("没有可跑的组。")
        return 2

    print_table(sync_metrics_csv())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
