# -*- coding: utf-8 -*-
"""
消融统计（eval/ablation.py，第 6 步）

逐题配对：
    对同一批题算每组与 B 组的 nDCG@5 差，再对差值做 1000 次 bootstrap，
    给 95% 置信区间（百分位法，固定 seed，重跑逐位一致）。

幻觉：
    对「注入幻觉是否残留」做 McNemar 精确检验（小样本用二项精确尾概率，
    不依赖卡方近似）。residual = is_halluc 且未被修正 / 拒答。

    python -m eval.ablation            # 读 runs/*.json，写 ablation.json
"""

import json
import math
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS_DIR = os.path.join(ROOT, "results", "rag", "runs")
OUT_JSON = os.path.join(ROOT, "results", "rag", "ablation.json")


def row_ndcg(row, k=5):
    gold = set(row.get("gold_docs") or [])
    if not gold:
        return 0.0
    retrieved = (row.get("retrieved") or [])[:k]
    dcg = sum(1.0 / math.log2(i + 2) for i, doc_id in enumerate(retrieved)
              if doc_id in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return dcg / ideal if ideal else 0.0


def paired_diffs(rows_a, rows_b, k=5):
    """逐题配对差 a-b；只比较两组都有的题号。"""
    by_id = {r["id"]: r for r in rows_b}
    diffs = []
    for row in rows_a:
        other = by_id.get(row.get("id"))
        if other is not None:
            diffs.append(row_ndcg(row, k) - row_ndcg(other, k))
    return diffs


def bootstrap_ci(diffs, n=1000, seed=7):
    if not diffs:
        return [0.0, 0.0]
    rnd = random.Random(seed)
    m = len(diffs)
    means = []
    for _ in range(n):
        means.append(sum(diffs[rnd.randrange(m)] for _ in range(m)) / float(m))
    means.sort()
    lo = means[int(0.025 * n)]
    hi = means[min(int(0.975 * n), n - 1)]
    return [lo, hi]


def mcnemar(rows_a, rows_b, key="residual"):
    """精确 McNemar：返回 (p, (a=1/b=0, a=0/b=1))。"""
    by_id = {r["id"]: r for r in rows_b}
    n10 = n01 = 0
    for row in rows_a:
        other = by_id.get(row.get("id"))
        if other is None:
            continue
        x, y = bool(row.get(key)), bool(other.get(key))
        if x and not y:
            n10 += 1
        elif y and not x:
            n01 += 1
    n = n10 + n01
    if n == 0:
        return 1.0, (n10, n01)
    tail = sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / float(2 ** n)
    return min(1.0, 2.0 * tail), (n10, n01)


def load_runs(runs_dir=RUNS_DIR):
    runs = {}
    if not os.path.isdir(runs_dir):
        return runs
    for name in sorted(os.listdir(runs_dir)):
        if not name.endswith(".json"):
            continue
        path = os.path.join(runs_dir, name)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if "rows" in data and "config" in data:
            runs[data.get("label") or name[:-5]] = data
    return runs


def compare(runs, base="B", k=5):
    """每组与 base 组的配对差 / bootstrap CI / McNemar。"""
    if base not in runs:
        return {}
    base_rows = runs[base]["rows"]
    out = {}
    for label in sorted(runs):
        if label == base:
            continue
        rows = runs[label]["rows"]
        if len(rows) != len(base_rows):
            continue
        diffs = paired_diffs(rows, base_rows, k)
        p, cells = mcnemar(rows, base_rows, "residual")
        out[label] = {
            "base": base,
            "n": len(diffs),
            "delta_ndcg@5": round(sum(diffs) / float(len(diffs)), 6) if diffs else 0.0,
            "ci95": [round(v, 6) for v in bootstrap_ci(diffs)],
            "mcnemar_p": round(p, 6),
            "mcnemar_cells": {"a1_b0": cells[0], "a0_b1": cells[1]},
        }
    return out


def main(argv=None):
    runs = load_runs()
    result = compare(runs)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, sort_keys=True)
    print("%-8s %10s %18s %10s" % ("group", "ΔnDCG@5", "95% CI", "McNemar p"))
    print("-" * 52)
    for label, item in result.items():
        print("%-8s %+10.4f [%+.4f, %+.4f] %10.4f"
              % (label, item["delta_ndcg@5"], item["ci95"][0], item["ci95"][1],
                 item["mcnemar_p"]))
    print("消融统计：%s" % OUT_JSON)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
