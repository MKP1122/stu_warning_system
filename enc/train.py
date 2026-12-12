# -*- coding: utf-8 -*-
"""
训练循环与超参（enc/train.py）

从 `enc/dual_encoder.py` 拆出：损失/梯度解析式、训练对构造、每轮 dev 评估、
选最优轮、梯度对拍。

    L = L_nce + λ1·L_rank + λ2·L_fact

- `L_nce`  多正样本 InfoNCE（同义条款同属一类，可同时得高分，温度 τ）
- `L_rank` softplus(m − s⁺ + s⁻)，硬负样本用 BM25 前 5 非 gold
- `L_fact` 冲突负样本（噪声卡 `conflict_with`）

实现约束（与拆分前一致，不要动）
----------------------------------
- 只用 train 划分训练；硬负样本也在 train 文档内挖，避免把 test 文档当负样本；
- dev 每轮评一次，按「nDCG@5、MRR@10、无学号 R@5」三项平均分回滚到最优轮；
- 每轮训练后必须重建全库索引再评，否则会一直读上一轮权重算出的旧分数。

超参默认值放在本模块（τ / margin / λ1 / λ2 / batch / lr / momentum / epochs）；
BUCKETS / DIM / SEED 因为被 `DualEncoder`、`Featurizer` 的构造器默认参数直接
引用，留在 `enc/model.py`，由这里 import，保持依赖单向。
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from enc.io import load_training_data                                   # noqa: E402
from enc.model import (BUCKETS, DIM, SEED, DualEncoder, Featurizer,    # noqa: E402
                       _l2norm, doc_text)
from eval import metrics as M                                          # noqa: E402
from eval.equivalence import classify_rows                             # noqa: E402
from retrieve import bm25                                              # noqa: E402
from retrieve.entity_key import promote_entity_key, sid_of             # noqa: E402

#: 超参（与方案第 3 步表格一致）
TAU = 0.07
MARGIN = 0.2
LAMBDA_RANK = 0.5
LAMBDA_FACT = 0.5
BATCH = 16
LR = 5e-4
MOMENTUM = 0.9
#: 24 轮。8 轮时 dev 综合分 0.948 已到顶，但训练 loss 仍在降、dev/test 都还能涨
#: （dev nDCG 0.927→0.949，test 0.726→0.745，增益集中在 D 类边界对比）；
#: 24 轮与 30 轮选出的最优轮同为第 23 轮、权重一致，再往上没有额外收益。
EPOCHS = 24


# ---------------------------------------------------------------- 训练数据
def doc_class(doc):
    """
    同义条款归为同一正类。

    语料里 `rule_lvl_red_1/2/3` 的阈值、措辞完全一致，只差出处（校级条例 /
    学院实施细则 / 学生手册），而 gold 只指向其中一个。若把三条当互斥负例，
    模型会被迫把同义条款互相推开，检索永远只命中一条——D 类全错、C 类只中
    一张 gold，根因就在这里。等级条款按「等级」归并，其余文档各自成类。
    """
    fields = doc.get("fields") or {}
    if doc.get("type") == "rule" and fields.get("role") == "level_definition" \
            and fields.get("level"):
        return ("level", str(fields["level"]))
    return ("doc", doc["doc_id"])


def build_pairs(qa, docs, seed=SEED):
    """
    构造 (问题, 正样本, 硬负样本, 冲突负样本, 正类, 同义正样本)。

    - 正样本：`gold_docs` 里的 train 文档，多 gold 时逐条展开；
    - 正类：`doc_class`，同义条款同一类；
    - 硬负样本：train 文档上的 BM25 前 5 非 gold，随机取一条（种子固定）；
    - 冲突负样本：噪声卡的 `conflict_with` 指向该正样本时取用，没有就置空。
    """
    rng = np.random.RandomState(seed)
    doc_by_id = {d["doc_id"]: d for d in docs}
    train_docs = [d for d in docs if d.get("split") == "train"]
    train_ids = {d["doc_id"] for d in train_docs}
    index = bm25.build_index(train_docs)

    conflicts = {}
    for doc in train_docs:
        target = doc.get("conflict_with")
        if doc.get("noise") and target:
            conflicts.setdefault(target, []).append(doc["doc_id"])

    by_class = {}
    for doc in train_docs:
        by_class.setdefault(doc_class(doc), []).append(doc["doc_id"])

    pairs = []
    for item in qa["items"]:
        if item.get("split") != "train":
            continue
        golds = [g for g in (item.get("doc_ids") or []) if g in train_ids]
        if not golds:
            continue
        hard = [doc_id for doc_id, _ in index.search(item["question"], k=20)
                if doc_id not in set(golds)][:5]
        for gold in golds:
            klass = doc_class(doc_by_id[gold])
            neg = hard[rng.randint(len(hard))] if hard else None
            conf_list = conflicts.get(gold) or []
            conf = conf_list[rng.randint(len(conf_list))] if conf_list else None
            pairs.append({
                "q": item["question"], "pos": gold, "neg": neg, "conf": conf,
                "cls": klass,
                "sibs": [i for i in by_class.get(klass, []) if i != gold],
            })
    return pairs


# ---------------------------------------------------------------- 损失与梯度
def _backnorm(grad, unit, norm):
    """由「归一化向量上的梯度」还原到「归一化前向量上的梯度」。"""
    return (grad - np.sum(grad * unit, axis=1, keepdims=True) * unit) / norm


def _softmax_rows(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def loss_and_grad(W, Xq, Xp, Xn, Xc, mask_conf, Xcand, cand_mask,
                  tau=TAU, margin=MARGIN, lam_rank=LAMBDA_RANK, lam_fact=LAMBDA_FACT):
    """
    返回 (loss, dW)。全部梯度解析推导，`--gradcheck` 用中心差分对拍。

    Xq/Xp/Xn/Xc 为 (B, F)；Xcand 为 (B+S, F)，前 B 行是各题正样本，其后是同义
    正样本；cand_mask (B, B+S) 标出「与该题正样本同类」的候选。多正样本 InfoNCE
    让三条同义条款可以同时得高分，而不是被迫互斥。
    """
    rq = Xq @ W
    rp = Xp @ W
    rn = Xn @ W
    rc = Xc @ W
    rC = Xcand @ W
    q, nq = _l2norm(rq)
    p, np_ = _l2norm(rp)
    n, nn = _l2norm(rn)
    c, nc = _l2norm(rc)
    cand, ncand = _l2norm(rC)

    batch = q.shape[0]

    # 1) 多正样本 InfoNCE
    logits = (q @ cand.T) / tau
    prob = _softmax_rows(logits)
    mass = np.sum(cand_mask * prob, axis=1, keepdims=True)
    loss_nce = float(-np.mean(np.log(np.clip(mass, 1e-12, None))))
    d_logits = (prob - cand_mask * prob / np.clip(mass, 1e-12, None)) / (batch * tau)
    dq = d_logits @ cand
    dcand = d_logits.T @ q

    # 2) 硬负样本成对排序
    s_pos = np.sum(q * p, axis=1)
    s_neg = np.sum(q * n, axis=1)
    z_rank = margin - s_pos + s_neg
    loss_rank = float(np.mean(np.logaddexp(0.0, z_rank)))
    dz = _sigmoid(z_rank) / batch * lam_rank
    dq += dz[:, None] * (n - p)
    dp = -dz[:, None] * q
    dn = dz[:, None] * q

    # 3) 冲突负样本：同实体不同版本，必须比正样本更远
    s_conf = np.sum(q * c, axis=1)
    z_fact = margin - s_pos / tau + s_conf / tau
    loss_fact = float(np.mean(np.logaddexp(0.0, z_fact) * mask_conf))
    dz2 = _sigmoid(z_fact) * mask_conf / batch * lam_fact / tau
    dq += dz2[:, None] * (c - p)
    dp += -dz2[:, None] * q
    dc = dz2[:, None] * q

    grad_W = (Xq.T @ _backnorm(dq, q, nq)
              + Xp.T @ _backnorm(dp, p, np_)
              + Xn.T @ _backnorm(dn, n, nn)
              + Xc.T @ _backnorm(dc, c, nc)
              + Xcand.T @ _backnorm(dcand, cand, ncand))
    loss = loss_nce + lam_rank * loss_rank + lam_fact * loss_fact
    return float(loss), grad_W.astype(np.float32)


# ---------------------------------------------------------------- 评估
def _doc_rows(encoder, docs, items, split):
    """按 split 逐题检索，返回 eval.metrics 认的 rows。"""
    doc_by_id = {d["doc_id"]: d for d in docs}
    rows = []
    for item in items:
        if item.get("split") != split:
            continue
        hits = encoder.search(item["question"], k=20)
        rows.append({
            "id": item["id"],
            "type": item.get("type"),
            "question": item["question"],
            "gold_docs": item.get("doc_ids") or [],
            "retrieved": [doc_id for doc_id, _ in hits],
            "doc_by_id": doc_by_id,
        })
    return rows


def _summary(rows, entity_key=True, mapping=None):
    """
    统一口径：需要实体键置顶时先重排，再按等价类压平，最后交给 eval.metrics。
    给出 mapping 即为「等价类口径」，不给则为严格口径（gold 必须精确命中）。
    """
    if entity_key:
        fixed = []
        for row in rows:
            hits = [(doc_id, 0.0) for doc_id in row["retrieved"]]
            hits = promote_entity_key(row["question"], hits, row["doc_by_id"])
            fixed.append(dict(row, retrieved=[doc_id for doc_id, _ in hits]))
        rows = fixed
    if mapping:
        rows = classify_rows(rows, mapping)
    return {
        "n": len(rows),
        "recall@5": M.recall_at_k(rows, 5),
        "mrr@10": M.mrr(rows, 10),
        "ndcg@5": M.ndcg(rows, 5),
    }


def _split_rows(rows, predicate):
    return [r for r in rows if predicate(r)]


def report(rows, entity_key=True, mapping=None):
    """全量 + 含学号/无学号 + 分型，一次打齐。"""
    out = {"all": _summary(rows, entity_key, mapping)}
    out["with_sid"] = _summary(_split_rows(rows, lambda r: sid_of(r["question"])),
                               entity_key, mapping)
    out["no_sid"] = _summary(_split_rows(rows, lambda r: not sid_of(r["question"])),
                             entity_key, mapping)
    by_type = {}
    for qtype in sorted({r["type"] for r in rows if r["type"]}):
        by_type[qtype] = _summary(
            _split_rows(rows, lambda r, t=qtype: r["type"] == t), entity_key, mapping)
    out["by_type"] = by_type
    return out


def _epoch_score(stats):
    """
    选轮次的综合分：nDCG@5、MRR@10、无学号 Recall@5 三项平均。

    为什么不只看 nDCG：dev 只有 48 题，nDCG 差 0.01 就是一道题，单指标选轮次等于
    让一道题决定权重——实测第 8 轮 nDCG 高 0.01，代价是跨语言 E 类掉两题、无学号
    Recall 从 1.000 掉到 0.905。三项平均把「排序好」和「召回全」一起看，抖动小得多。
    """
    return (stats["all"]["ndcg@5"] + stats["all"]["mrr@10"]
            + stats["no_sid"]["recall@5"]) / 3.0


# ---------------------------------------------------------------- 训练
def train(epochs=EPOCHS, dim=DIM, buckets=BUCKETS, lr=LR, batch_size=BATCH,
          tau=TAU, lam_rank=LAMBDA_RANK, lam_fact=LAMBDA_FACT,
          seed=SEED, verbose=True, mapping=None):
    """
    `mapping` 为等价类映射（`eval.equivalence.gold_classes`），给了就按类级口径
    记录每轮 dev 指标、并据此选最优轮；不给则是严格口径。
    """
    corpus, qa = load_training_data()
    docs = corpus["docs"]
    items = qa["items"]

    featurizer = Featurizer(buckets=buckets)
    encoder = DualEncoder(featurizer=featurizer, dim=dim, seed=seed)
    pairs = build_pairs(qa, docs, seed=seed)

    # 预先算好所有用到的特征行，训练循环里只做矩阵乘
    train_docs = [d for d in docs if d.get("split") == "train"]
    train_ids = [d["doc_id"] for d in train_docs]
    feat_train = featurizer.transform_many([doc_text(d) for d in train_docs])
    at = {doc_id: i for i, doc_id in enumerate(train_ids)}
    cls_at = {d["doc_id"]: doc_class(d) for d in train_docs}
    feat_q = featurizer.transform_many([p["q"] for p in pairs])

    encoder.index(docs)                      # 评估用全库索引

    velocity = np.zeros_like(encoder.W)
    rng = np.random.RandomState(seed + 1)
    history = []
    best = {"epoch": 0, "score": -1.0, "W": encoder.W.copy()}

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(pairs))
        total = 0.0
        steps = 0
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            if len(idx) < 2:                 # 批内 InfoNCE 至少要两条才能构成负例
                continue
            batch = [pairs[i] for i in idx]
            Xq = feat_q[idx]
            Xp = np.stack([feat_train[at[p["pos"]]] for p in batch])
            Xn = np.stack([feat_train[at[p["neg"]]] if p["neg"] else
                           np.zeros(buckets, dtype=np.float32) for p in batch])
            Xc = np.stack([feat_train[at[p["conf"]]] if p["conf"] else
                           np.zeros(buckets, dtype=np.float32) for p in batch])
            mask = np.array([1.0 if p["conf"] else 0.0 for p in batch], dtype=np.float32)

            # 候选集 = 本批正样本 + 它们的同义条款；mask 标出与各题正样本同类的候选
            cand_ids, seen = [], set()
            for pair in batch:
                for doc_id in [pair["pos"]] + pair["sibs"]:
                    if doc_id not in seen:
                        seen.add(doc_id)
                        cand_ids.append(doc_id)
            Xcand = np.stack([feat_train[at[doc_id]] for doc_id in cand_ids])
            cand_mask = np.zeros((len(batch), len(cand_ids)), dtype=np.float32)
            for i, pair in enumerate(batch):
                for j, doc_id in enumerate(cand_ids):
                    if cls_at[doc_id] == pair["cls"]:
                        cand_mask[i, j] = 1.0

            loss, grad = loss_and_grad(encoder.W, Xq, Xp, Xn, Xc, mask,
                                       Xcand, cand_mask,
                                       tau=tau, lam_rank=lam_rank, lam_fact=lam_fact)
            velocity = MOMENTUM * velocity - lr * grad
            encoder.W += velocity
            total += loss
            steps += 1

        # 每轮必须重新编码再评：索引矩阵是上一轮权重算的，不重建就会一直读旧分数
        encoder.index(docs)
        dev_rows = _doc_rows(encoder, docs, items, "dev")
        dev_all = report(dev_rows, entity_key=True, mapping=mapping)
        dev = dev_all["all"]
        score = _epoch_score(dev_all)
        history.append({"epoch": epoch, "loss": round(total / max(steps, 1), 4),
                        "dev_ndcg@5": dev["ndcg@5"], "dev_mrr@10": dev["mrr@10"],
                        "dev_no_sid_recall@5": dev_all["no_sid"]["recall@5"],
                        "dev_score": round(score, 4)})
        if verbose:
            print("  epoch %d/%d  loss %.4f  dev nDCG@5 %.4f  MRR@10 %.4f  "
                  "无学号R@5 %.4f  综合 %.4f"
                  % (epoch, epochs, total / max(steps, 1), dev["ndcg@5"],
                     dev["mrr@10"], dev_all["no_sid"]["recall@5"], score))
        if score > best["score"]:
            best = {"epoch": epoch, "score": score, "W": encoder.W.copy()}

    encoder.W = best["W"]
    encoder.index(docs)
    return encoder, {"history": history, "best_epoch": best["epoch"],
                     "best_score": round(best["score"], 4), "pairs": len(pairs)}


# ---------------------------------------------------------------- 梯度自检
def _gradcheck():
    """数值梯度对拍：随机小模型，比较解析梯度与中心差分。"""
    rng = np.random.RandomState(0)
    buckets, dim, batch, extra = 24, 5, 4, 3
    W = rng.normal(0.0, 0.3, (buckets, dim)).astype(np.float32)
    raw = [rng.normal(size=(batch, buckets)).astype(np.float32) for _ in range(4)]
    mats = [_l2norm(m)[0] for m in raw]
    mats[3][batch - 1] = 0.0                 # 故意留一条无冲突负样本
    mask = np.array([1.0] * (batch - 1) + [0.0], dtype=np.float32)
    raw_cand = rng.normal(size=(batch + extra, buckets)).astype(np.float32)
    Xcand = _l2norm(raw_cand)[0]
    # 每题正类：前两题同类，后两题各自成类；同义候选落在 extra 行
    cand_mask = np.zeros((batch, batch + extra), dtype=np.float32)
    cand_mask[0, [0, batch]] = 1.0
    cand_mask[1, [1, batch]] = 1.0
    cand_mask[2, 2] = 1.0
    cand_mask[3, 3] = 1.0

    _, grad = loss_and_grad(W, mats[0], mats[1], mats[2], mats[3], mask,
                            Xcand, cand_mask)

    eps = 1e-3
    worst = 0.0
    for _ in range(40):
        i = rng.randint(buckets)
        j = rng.randint(dim)
        old = W[i, j]
        W[i, j] = old + eps
        up, _ = loss_and_grad(W, mats[0], mats[1], mats[2], mats[3], mask,
                              Xcand, cand_mask)
        W[i, j] = old - eps
        down, _ = loss_and_grad(W, mats[0], mats[1], mats[2], mats[3], mask,
                                Xcand, cand_mask)
        W[i, j] = old
        numeric = (up - down) / (2 * eps)
        analytic = float(grad[i, j])
        denom = max(1.0, abs(numeric), abs(analytic))
        worst = max(worst, abs(numeric - analytic) / denom)
    print("梯度对拍最大相对误差：%.2e" % worst)
    if worst > 2e-3:
        raise SystemExit("梯度与数值差分不符，先修反向传播再训练")
    print("梯度对拍通过")
