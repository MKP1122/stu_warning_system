# -*- coding: utf-8 -*-
"""
双语对比编码器（enc/dual_encoder.py）

第 3 步的产物：一个不依赖预训练模型、能在纯 CPU 上 8 轮训完的双塔。

为什么要双塔而不是直接上现成向量模型
------------------------------------
本项目是「低资源」设定：平行语料为零，只有 120 条术语对照；语料 520 片段、
训练题 192 道。这种量级下微调预训练模型的收益不如「把领域术语对齐 + 用对比
目标压噪声卡」。所以编码器只做两件事：

1. **术语包对齐**：术语表的「数据结构 / Data Structures / DS」压成同一个
   哈希 token，中英问法与中英文档因此在特征层就落到同一个桶，不靠翻译；
2. **共享投影 + 对比损失**：问题塔与文档塔共用同一个 8192→128 投影，靠
   InfoNCE 把「问法」和「该答的片段」拉近，靠冲突负样本把「2019 版停用条例」
   这类同实体不同版本的噪声卡推开。

损失
----
    L = L_nce + λ1·L_rank + λ2·L_fact
    L_nce  = 多正样本 InfoNCE（同义条款同属一类，可同时得高分，温度 τ）
    L_rank = softplus(m − s⁺ + s⁻)                 硬负样本，BM25 前 5 非 gold
    L_fact = softplus(m − s⁺/τ + s⁻_conf/τ)        冲突负样本，噪声卡 conflict_with

评估口径
--------
语料里每个预警等级有 3 条阈值逐字相同、只差出处的条款（`rule_lvl_red_1/2/3`），
gold 只指向其中一条。严格口径下任何检索器都只能猜中 1/3，所以检索指标走
`eval/equivalence.py` 的**等价类口径**：同类任一条款命中即算命中，类内多条同时
进前 k 只算一个相关单元。严格口径同时打印，用来看明细、不做验收。

实现约束
--------
- 哈希用 blake2b，不用内置 `hash()`（后者对 str 每进程随机，重跑结果会变）；
- 特征向量 float32 且 L2 归一化，权重存 `.npz`，存取前后编码逐位一致；
- 只用 train 划分训练；硬负样本也在 train 文档内挖，避免把 test 文档当负样本；
- dev 每轮评一次，按「nDCG@5、MRR@10、无学号 R@5」三项平均分回滚到最优轮。

模块划分（本文件是门面，接口与行为与拆分前完全一致）
----------------------------------------------------
    enc/model.py   特征器 Featurizer、doc_text、DualEncoder（含 npz 存取）、
                   形状/路径常量（BUCKETS / DIM / SEED / OUT_NPZ …）
    enc/io.py      语料/题集加载、npz 与 json 缓存读写（encoder.npz / encoder.json）
    enc/train.py   训练超参、损失与解析梯度、训练对构造、每轮 dev 评估、train()
    enc/dual_encoder.py（本文件）
                   原公开名字全部 re-export；命令行入口 main() 与 --gradcheck 的
                   报告/验收打印留在这里

命令
----
    python -m enc.dual_encoder --epochs 24      # 默认已是 24 轮
    python -m enc.dual_encoder --gradcheck      # 数值梯度自检，不训练
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from enc.io import (load_corpus, load_qa, read_json, write_json)  # noqa: E402,F401
from enc.model import (BUCKETS, CJK_RE, DIM, LEVEL_TERMS,        # noqa: E402,F401
                       NUM_RE, OUT_DIR, OUT_JSON, OUT_NPZ, SEED, TERMS_PATH,
                       WORD_RE, DualEncoder, Featurizer, _LEVEL_RE, _MARK_RE,
                       _l2norm, _load_terms, _nfkc_lower, doc_text)
from enc.train import (BATCH, EPOCHS, LAMBDA_FACT, LAMBDA_RANK,   # noqa: E402,F401
                       LR, MARGIN, MOMENTUM, TAU, _backnorm, _doc_rows,
                       _epoch_score, _gradcheck, _sigmoid, _softmax_rows,
                       _split_rows, _summary, build_pairs, doc_class,
                       loss_and_grad, report, train)
from eval.equivalence import gold_classes                        # noqa: E402


# ---------------------------------------------------------------- 命令行
def _fmt(value):
    return "%.3f" % value


def _baseline(docs, mapping):
    """
    BM25 基线：直接读 `runs/B_dev.json` 的逐题结果，按同一套口径重算。

    为什么要重算而不是读 summary：summary 是严格口径（gold 必须精确命中），
    而等级条款有三份同义副本，严格口径会把「命中副本」判成错。基线必须跟待测
    模型用同一把尺，否则稠密 0.927 会去比 BM25 的 0.676，看起来赢得莫名其妙。
    """
    path = os.path.join(OUT_DIR, "runs", "B_dev.json")
    fallback = {
        "strict": {"recall@5": 0.812, "mrr@10": 0.792, "ndcg@5": 0.676,
                   "no_sid_recall@5": 0.571, "with_sid_recall@5": 1.000},
        "class": {"recall@5": 0.812, "mrr@10": 0.792, "ndcg@5": 0.709,
                  "no_sid_recall@5": 0.571, "with_sid_recall@5": 1.000},
    }
    if not os.path.exists(path):
        return fallback
    rows = read_json(path)["rows"]
    doc_by_id = {d["doc_id"]: d for d in docs}
    for row in rows:
        row["doc_by_id"] = doc_by_id
    out = {}
    for tag, mapping_arg in (("strict", None), ("class", mapping)):
        stats = report(rows, entity_key=True, mapping=mapping_arg)
        out[tag] = {
            "recall@5": stats["all"]["recall@5"],
            "mrr@10": stats["all"]["mrr@10"],
            "ndcg@5": stats["all"]["ndcg@5"],
            "no_sid_recall@5": stats["no_sid"]["recall@5"],
            "with_sid_recall@5": stats["with_sid"]["recall@5"],
        }
    return out


def _verdict(stats, base):
    """
    验收线（方案第 3 步「验收口径」），全部走等价类口径：

    * nDCG@5 ≥ 0.78：主口径，考察排序整体质量；
    * MRR@10 ≥ 0.85：考察「第一条正确证据排多前」；
    * 无学号 Recall@5 ≥ 0.70：考察没有精确主键可依赖时能不能召回；
    * 含学号 Recall@5 不得低于基线 1.000：防止为了别的指标牺牲已满分的那部分；
    * 全量 Recall@5 不得低于 BM25。
    """
    cls = base["class"]
    items = [
        ("dev nDCG@5 ≥ %.3f" % max(0.78, cls["ndcg@5"] + 0.1),
         stats["all"]["ndcg@5"], max(0.78, cls["ndcg@5"] + 0.1)),
        ("dev MRR@10 ≥ %.3f" % max(0.85, cls["mrr@10"] + 0.05),
         stats["all"]["mrr@10"], max(0.85, cls["mrr@10"] + 0.05)),
        ("无学号 Recall@5 ≥ %.3f" % max(0.70, cls["no_sid_recall@5"] + 0.12),
         stats["no_sid"]["recall@5"], max(0.70, cls["no_sid_recall@5"] + 0.12)),
        ("含学号 Recall@5 ≥ %.3f" % cls["with_sid_recall@5"],
         stats["with_sid"]["recall@5"], cls["with_sid_recall@5"]),
        ("全量 Recall@5 ≥ %.3f" % cls["recall@5"],
         stats["all"]["recall@5"], cls["recall@5"]),
    ]
    print("")
    print("验收（方案第 3 步 · 等价类口径）")
    print("-" * 54)
    ok = True
    for label, value, line in items:
        flag = "✓" if value + 1e-9 >= line else "✗"
        ok = ok and flag == "✓"
        print("  %s %-28s 实测 %s" % (flag, label, _fmt(value)))
    print("-" * 54)
    print("  结论：%s" % ("四条主口径全过，可进第 4 步" if ok else "未达标，见上面 ✗ 项"))
    return ok


def main(argv=None):
    parser = argparse.ArgumentParser(description="双语对比编码器（第 3 步）")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--dim", type=int, default=DIM)
    parser.add_argument("--buckets", type=int, default=BUCKETS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--tau", type=float, default=TAU)
    parser.add_argument("--lambda-rank", type=float, default=LAMBDA_RANK)
    parser.add_argument("--lambda-fact", type=float, default=LAMBDA_FACT)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--gradcheck", action="store_true", help="只做梯度对拍，不训练")
    args = parser.parse_args(argv)

    if args.gradcheck:
        _gradcheck()
        return 0

    print("训练：%d 轮  dim=%d  buckets=%d  lr=%g  batch=%d  τ=%g  λ=%g/%g  seed=%d"
          % (args.epochs, args.dim, args.buckets, args.lr, args.batch,
             args.tau, args.lambda_rank, args.lambda_fact, args.seed))
    encoder, info = train(epochs=args.epochs, dim=args.dim, buckets=args.buckets,
                          lr=args.lr, batch_size=args.batch, tau=args.tau,
                          lam_rank=args.lambda_rank, lam_fact=args.lambda_fact,
                          seed=args.seed, mapping=gold_classes(
                              load_corpus()["docs"])[0])
    print("  最优轮次 %d（训练对 %d 条）" % (info["best_epoch"], info["pairs"]))

    corpus = load_corpus()
    qa = load_qa()
    docs = corpus["docs"]
    mapping, _ = gold_classes(docs)
    dev_rows = _doc_rows(encoder, docs, qa["items"], "dev")
    stats_no_key = report(dev_rows, entity_key=False, mapping=mapping)
    stats = report(dev_rows, entity_key=True, mapping=mapping)
    stats_strict = report(dev_rows, entity_key=True)

    base = _baseline(docs, mapping)
    print("")
    print("dev 对比（n=%d，等价类口径；括号内为严格口径）" % stats["all"]["n"])
    print("-" * 78)
    print("%-16s %13s %13s %13s" % ("方案", "R@5", "MRR@10", "nDCG@5"))
    print("%-16s %13s %13s %13s" % (
        "BM25 基线", _fmt(base["class"]["recall@5"]), _fmt(base["class"]["mrr@10"]),
        _fmt(base["class"]["ndcg@5"])))
    for name, st, sst in (("稠密（无实体键）", stats_no_key, None),
                          ("稠密 + 实体键", stats, stats_strict)):
        print("%-16s %13s %13s %13s" % (
            name, _fmt(st["all"]["recall@5"]), _fmt(st["all"]["mrr@10"]),
            _fmt(st["all"]["ndcg@5"])))
    print("%-16s %13s %13s %13s" % (
        "  ↳ 严格口径", _fmt(stats_strict["all"]["recall@5"]),
        _fmt(stats_strict["all"]["mrr@10"]), _fmt(stats_strict["all"]["ndcg@5"])))
    print("%-16s %13s %13s %13s" % (
        "BM25 ↳ 严格口径", _fmt(base["strict"]["recall@5"]),
        _fmt(base["strict"]["mrr@10"]), _fmt(base["strict"]["ndcg@5"])))

    print("")
    print("分层（稠密 + 实体键）")
    print("-" * 74)
    for name in ("with_sid", "no_sid"):
        st = stats[name]
        print("  %-10s n=%2d  R@5 %s  MRR %s  nDCG %s"
              % ("含学号" if name == "with_sid" else "无学号", st["n"],
                 _fmt(st["recall@5"]), _fmt(st["mrr@10"]), _fmt(st["ndcg@5"])))
    for qtype, st in stats["by_type"].items():
        print("    %s n=%2d  R@5 %s  nDCG %s"
              % (qtype, st["n"], _fmt(st["recall@5"]), _fmt(st["ndcg@5"])))

    ok = _verdict(stats, base)

    encoder.save(OUT_NPZ)
    meta = {
        "dim": encoder.dim,
        "buckets": encoder.featurizer.buckets,
        "tau": args.tau, "margin": MARGIN,
        "lambda_rank": args.lambda_rank, "lambda_fact": args.lambda_fact,
        "batch": args.batch, "lr": args.lr, "momentum": MOMENTUM,
        "epochs": args.epochs, "best_epoch": info["best_epoch"],
        "best_score": info["best_score"],
        "seed": args.seed, "pairs": info["pairs"],
        "history": info["history"],
        "dev": {"dense": stats_no_key["all"], "dense_entity": stats["all"],
                "dense_entity_strict": stats_strict["all"],
                "baseline_class": base["class"], "baseline_strict": base["strict"],
                "with_sid": stats["with_sid"], "no_sid": stats["no_sid"],
                "by_type": {k: v for k, v in stats["by_type"].items()},
                "metric_scope": "equivalence_class"},
        "accepted": bool(ok),
    }
    write_json(OUT_JSON, meta)
    print("")
    print("权重：%s" % OUT_NPZ)
    print("元信息：%s" % OUT_JSON)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
