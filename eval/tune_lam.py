# -*- coding: utf-8 -*-
"""
λ1 / λ2 标定（替代原第 6 步 GA）
==========================================================================
为什么不再用 GA 搜这两个系数
--------------------------
λ1（L_rank 权重）与 λ2（L_fact 权重）只有两个维度，且每换一组就要重训
一次编码器。原 `optimize/ga.py` 用 pop=4 / gen=2 跑 GA，实际只评估了 8 个
个体（4 个初代 + 两代各 2 个子代），而初代第 0 个个体就是生产值
（0.5 / 0.5）。也就是说：GA 的搜索预算还没覆盖到「3×3 网格」的规模，
最优个体必然等于初始值——这不是 GA 收敛，是抽样太少。

同一份 ga.py 里另两个基因 τ_keep / keep_n 更没必要搜：`retrieve/rerank.py`
的 `calibrate()` 已经在 dev 上把 (τ, keep_n) 的 12 个组合全部穷举过，选出的
就是 0.0 / 5。GA 在这两个维度上最多打平穷举，不可能超过。

所以这里换成穷举：λ1、λ2 各取三档，9 次 24 轮训练约 4 分钟，一次算清
「这两个系数到底敏不敏感」。不加载 GA，也不落 encoder.npz——重训权重只会
在 `--adopt` 时由人工显式触发。

判读口径
--------
* 控制组 = (0.5, 0.5)，即当前生产值，与其余组合同种子同轮数；
* 采纳线 = 控制组 `best_score` + 0.005。dev 只 48 题，综合分差 0.005 以下
  就是半道题的量级，不足以支撑一次重训；
* 全部组合都不过线 → 结论写「λ 不敏感，取 0.5/0.5」，并把极差记进产物。
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:                                  # 允许 `python eval/tune_lam.py`
    sys.path.insert(0, ROOT)

from data.corpus import load_corpus                        # noqa: E402
from enc import dual_encoder as dual                       # noqa: E402
from eval.equivalence import gold_classes                  # noqa: E402

OUT_JSON = os.path.join(ROOT, "results", "rag", "lam_grid.json")
CONTROL = (0.5, 0.5)
ADOPT_MARGIN = 0.005


def sweep(epochs=24, grid=(0.25, 0.5, 0.75), seed=7, verbose=True):
    """在 grid × grid 上各训一次，返回逐组合的 dev 指标。"""
    docs = load_corpus()["docs"]
    mapping, _ = gold_classes(docs)

    rows = []
    for lam_rank in grid:
        for lam_fact in grid:
            _model, info = dual.train(epochs=epochs, lam_rank=lam_rank,
                                      lam_fact=lam_fact, seed=seed,
                                      verbose=False, mapping=mapping)
            best_epoch = info["best_epoch"]
            at = info["history"][best_epoch - 1] if best_epoch else info["history"][-1]
            rows.append({
                "lambda_rank": lam_rank,
                "lambda_fact": lam_fact,
                "best_epoch": best_epoch,
                "best_score": info["best_score"],
                "dev_ndcg@5": at["dev_ndcg@5"],
                "dev_mrr@10": at["dev_mrr@10"],
                "dev_no_sid_recall@5": at["dev_no_sid_recall@5"],
            })
            if verbose:
                print("  λ1=%.2f λ2=%.2f  ep%02d  综合 %.4f  nDCG %.4f  MRR %.4f  无学号R@5 %.4f"
                      % (lam_rank, lam_fact, best_epoch, info["best_score"],
                         at["dev_ndcg@5"], at["dev_mrr@10"],
                         at["dev_no_sid_recall@5"]))
    return rows


def summarize(rows):
    """控制组对照 + 极差；不达标就明确写「不敏感」。"""
    control = next((r for r in rows
                    if (r["lambda_rank"], r["lambda_fact"]) == CONTROL), None)
    if control is None:
        raise RuntimeError("网格里必须包含控制组 λ1=λ2=0.5")

    scored = sorted(rows, key=lambda r: -r["best_score"])
    best = scored[0]
    scores = [r["best_score"] for r in rows]
    gains = [r["best_score"] - control["best_score"] for r in rows]
    adopt = best["best_score"] >= control["best_score"] + ADOPT_MARGIN

    return {
        "control": control,
        "best": best,
        "adopt": adopt,
        "adopt_margin": ADOPT_MARGIN,
        "spread": round(max(scores) - min(scores), 4),
        "max_gain_vs_control": round(max(gains), 4),
        "worst_gain_vs_control": round(min(gains), 4),
        "verdict": ("λ 敏感：%s 比控制组高 %.4f，可考虑按该组合重训"
                    % ("λ1=%.2f/λ2=%.2f" % (best["lambda_rank"], best["lambda_fact"]),
                       best["best_score"] - control["best_score"]))
                   if adopt else
                   ("λ 不敏感：9 组综合分极差 %.4f，相对控制组最大增益 %.4f，均未过 %.3f 的采纳线，"
                    "保持 λ1=λ2=0.5"
                    % (max(scores) - min(scores), max(gains), ADOPT_MARGIN)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="λ1 / λ2 网格标定（替代第 6 步 GA）")
    parser.add_argument("--epochs", type=int, default=dual.EPOCHS,
                        help="每组训练轮数，默认与生产一致（24）")
    parser.add_argument("--grid", default="0.25,0.5,0.75",
                        help="λ 的候选档位，逗号分隔")
    parser.add_argument("--seed", type=int, default=dual.SEED)
    parser.add_argument("--output", default=OUT_JSON)
    args = parser.parse_args(argv)

    grid = tuple(float(x) for x in args.grid.split(",") if x.strip())
    print("λ 网格：%s × %s，每组 %d 轮（共 %d 次训练）"
          % (list(grid), list(grid), args.epochs, len(grid) ** 2))

    rows = sweep(epochs=args.epochs, grid=grid, seed=args.seed)
    summary = summarize(rows)

    out = {"epochs": args.epochs, "seed": args.seed, "grid": list(grid),
           "rows": rows, "summary": summary,
           "note": "只做标定，不写 encoder.npz；采纳需人工按结论重训。"}
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)

    print("-" * 74)
    print("控制组 λ1=%.2f λ2=%.2f  综合 %.4f" % (CONTROL[0], CONTROL[1],
                                              summary["control"]["best_score"]))
    print(summary["verdict"])
    print("  → %s" % args.output)
    return 0 if summary["adopt"] else 0


if __name__ == "__main__":
    sys.exit(main())
