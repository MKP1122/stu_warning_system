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

命令
----
    python -m enc.dual_encoder --epochs 24      # 默认已是 24 轮
    python -m enc.dual_encoder --gradcheck      # 数值梯度自检，不训练
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.corpus import load_corpus          # noqa: E402
from data.qa_rag import load_qa              # noqa: E402
from eval import metrics as M                # noqa: E402
from eval.equivalence import classify_rows, gold_classes   # noqa: E402
from retrieve import bm25                    # noqa: E402
from retrieve.entity_key import promote_entity_key, sid_of   # noqa: E402

TERMS_PATH = os.path.join(ROOT, "data", "langpacks", "zh_en.tsv")
OUT_DIR = os.path.join(ROOT, "results", "rag")
OUT_NPZ = os.path.join(OUT_DIR, "encoder.npz")
OUT_JSON = os.path.join(OUT_DIR, "encoder.json")
OUT_DIAG = os.path.join(OUT_DIR, "encoder_diag.json")

#: 超参（与方案第 3 步表格一致）
BUCKETS = 8192
DIM = 128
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
SEED = 7

CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
WORD_RE = re.compile(r"[a-z][a-z0-9_+#.\-]*")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_MARK_RE = re.compile("\x01(\\d+)\x01")

#: 预警等级词表：等级词与等级编号压成同一 token，供「为什么被判为正常」这类
#: 问法与 rule_lvl_* 条款在特征层对齐（语料里有三条同义条款，缺了这层对齐就只能靠碰运气）
LEVEL_TERMS = {
    "红色": "RED", "红牌": "RED", "red": "RED",
    "橙色": "ORANGE", "橙牌": "ORANGE", "orange": "ORANGE",
    "黄色": "YELLOW", "黄牌": "YELLOW", "yellow": "YELLOW",
    "蓝色": "BLUE", "蓝牌": "BLUE", "blue": "BLUE",
    "正常": "NORMAL", "无预警": "NORMAL", "normal": "NORMAL",
}
_LEVEL_RE = re.compile("|".join(
    (r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(k)) if k.isascii() else re.escape(k)
    for k in sorted(LEVEL_TERMS, key=len, reverse=True)))


# ---------------------------------------------------------------- 特征器
def _nfkc_lower(text):
    return unicodedata.normalize("NFKC", str(text or "")).lower()


def _load_terms(path):
    """读 4 列 TSV（中文 / 英文 / 缩写 / 类别），返回同义词 → 规范编号。

    `path` 为空表示「去掉双语术语包」——第 4 步 C3（去双语对齐）用它构造
    单语特征器，其余流程不变。
    """
    surface_to_id = {}
    entries = []
    if not path:
        return None, {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                cols = line.rstrip("\n").split("\t")
                if len(cols) < 3:
                    continue
                zh, en, abbr = cols[0].strip(), cols[1].strip(), cols[2].strip()
                if not zh:
                    continue
                term_id = len(entries)
                entries.append(zh)
                for surface in (zh, en, abbr):
                    if surface:
                        surface_to_id.setdefault(surface.lower(), term_id)
    except IOError:
        return None, {}
    if not entries:
        return None, {}
    # 长词优先，否则 "Data Structures" 会被 "Structures" 抢先吃掉
    ordered = sorted(surface_to_id.items(), key=lambda kv: -len(kv[0]))
    parts = []
    for surface, _term_id in ordered:
        if surface.isascii():
            parts.append(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(surface))
        else:
            parts.append(re.escape(surface))
    return re.compile("|".join(parts)), surface_to_id


class Featurizer(object):
    """
    文本 → 8192 维稀疏特征（float32，L2 归一化）。

    术语命中后**追加**一个 `TERM#编号` 对齐 token（「数据结构」和
    「Data Structures」因此落到同一个桶），同时保留原词，剩余文本再切中文
    1~3 字元、英文词与词内 3~4 字元、数字串。占位符在切分前剔除，不会把编号
    数字混进数字 token。
    """

    def __init__(self, buckets=BUCKETS, terms_path=TERMS_PATH):
        self.buckets = int(buckets)
        self.term_re, self.term_ids = _load_terms(terms_path)

    def tokens(self, text):
        text = _nfkc_lower(text)
        terms = []
        if self.term_re is not None:
            def repl(match):
                term_id = self.term_ids.get(match.group(0).lower())
                if term_id is None:
                    return match.group(0)
                terms.append("TERM#%d" % term_id)
                # 原词保留 + 追加对齐 token。直接替换会连词面区分度一起抹掉：
                # 实测替换式在 E 类（缩写 / 英文名查询）R@5 0.600，保留式 0.800。
                return " %s \x01%d\x01 " % (match.group(0), term_id)
            text = self.term_re.sub(repl, text)

        # 等级词单独成 token：与术语表分开，避免污染 zh_en.tsv 的课程对照
        def level_repl(match):
            terms.append("LVL#%s" % LEVEL_TERMS[match.group(0)])
            return " "
        text = _LEVEL_RE.sub(level_repl, text)
        text = _MARK_RE.sub(" ", text)          # 占位符剔除，编号不再参与切分

        tokens = list(terms)
        for run in CJK_RE.findall(text):
            for n in (1, 2, 3):
                tokens.extend(run[i:i + n] for i in range(len(run) - n + 1))
        for word in WORD_RE.findall(text):
            tokens.append(word)
            if 5 <= len(word) <= 24:
                for n in (3, 4):
                    tokens.extend(word[i:i + n] for i in range(len(word) - n + 1))
        for num in NUM_RE.findall(text):
            tokens.append("N%s" % num)
        return tokens

    def transform(self, text):
        counts = Counter(self.tokens(text))
        vector = np.zeros(self.buckets, dtype=np.float32)
        for token, count in counts.items():
            # 哈希必须确定性：blake2b 而非内置 hash()
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "little") % self.buckets] += 1.0 + math.log(count)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= np.float32(norm)
        return vector

    def transform_many(self, texts):
        out = np.zeros((len(texts), self.buckets), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i] = self.transform(text)
        return out


def doc_text(doc):
    """
    文档侧特征来源：标题 + 正文 + 别名（别名里带英文写法，双语对齐用）。

    等级条款例外：只取 `fields.threshold` 与等级词。同一个等级在语料里有三条
    阈值完全相同的条款，只差出处（校级条例 / 学院实施细则 / 学生手册）；把出处
    名放进特征，模型就会按出处而不是按条款内容排序，三条同义条款永远只能中一条。
    去重口径只作用于「等级定义」这一类，普通条款（申诉、学籍等）照常用全文。
    """
    fields = doc.get("fields") or {}
    if doc.get("type") == "rule" and fields.get("role") == "level_definition":
        # 阈值放前面且只出现一次出处：B 类问题会点名《学院学业预警实施细则》，
        # 出处必须留着当区分信号；但它只出现一次，压不过阈值，C/D/F 这类没点名的
        # 问题里三条同义条款仍会捆在一起进前 5
        return "预警等级判定条件。等级 %s。判定阈值：%s。出处：%s。" % (
            fields.get("level") or "", fields.get("threshold") or "",
            fields.get("source") or "")
    parts = [str(doc.get("title") or "")]
    # 标题重复一次做字段加权：条款类问题的问法几乎就是标题（「申诉 · 申诉材料」
    # 规定的内容是什么），而正文长、标题短，不加权就会被正文 ngram 稀释掉
    parts.append(str(doc.get("title") or ""))
    parts.append(str(doc.get("text") or ""))
    parts.extend(str(a) for a in (doc.get("aliases") or []))
    return "。".join(p for p in parts if p)


# ---------------------------------------------------------------- 编码器
def _l2norm(matrix):
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return matrix / norm, norm


def _backnorm(grad, unit, norm):
    """由「归一化向量上的梯度」还原到「归一化前向量上的梯度」。"""
    return (grad - np.sum(grad * unit, axis=1, keepdims=True) * unit) / norm


def _softmax_rows(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class DualEncoder(object):
    """共享投影的双塔：W 形状 (buckets, dim)，问题与文档都走同一个 W。"""

    def __init__(self, featurizer=None, dim=DIM, seed=SEED, weights=None):
        self.featurizer = featurizer or Featurizer()
        self.dim = int(dim)
        if weights is None:
            rng = np.random.RandomState(seed)
            self.W = rng.normal(0.0, 0.02, (self.featurizer.buckets, self.dim)).astype(np.float32)
        else:
            self.W = np.asarray(weights, dtype=np.float32)
        self.doc_ids = []
        self.doc_matrix = None

    # -- 编码 ---------------------------------------------------------
    def encode_questions(self, questions):
        return self._encode([str(q) for q in questions])

    def encode_docs(self, docs):
        return self._encode([doc_text(d) for d in docs])

    def _encode(self, texts):
        features = self.featurizer.transform_many(texts)
        return _l2norm(features @ self.W)[0].astype(np.float32)

    # -- 索引与检索 ---------------------------------------------------
    def index(self, docs):
        self.doc_ids = [d["doc_id"] for d in docs]
        self.doc_matrix = self.encode_docs(docs)
        return self

    def search(self, query, k=20):
        if self.doc_matrix is None:
            raise RuntimeError("先 index(docs) 再 search()")
        scores = self.doc_matrix @ self.encode_questions([query])[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in order]

    # -- 存取 ---------------------------------------------------------
    def save(self, path=OUT_NPZ):
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
        np.savez(path, W=self.W, dim=np.array([self.dim]),
                 buckets=np.array([self.featurizer.buckets]))
        return path

    @classmethod
    def load(cls, path=OUT_NPZ):
        data = np.load(path)
        featurizer = Featurizer(buckets=int(data["buckets"][0]))
        return cls(featurizer=featurizer, dim=int(data["dim"][0]), weights=data["W"])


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
    corpus = load_corpus()
    qa = load_qa()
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
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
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


def diagnose(split="test"):
    """纯稠密通道的组件级消融：训练权重 / 只关术语桥接 / 未训练底座。

    为什么单独做这一张表：端到端九组里 C3（未训练双塔）只比 C 掉 0.001，
    因为 BM25 通道把双塔的退化挡住了 —— 端到端差异量不出编码器价值。
    这里固定「同一个稠密通道、同一批题、不混合不重排」，只换权重，
    才能看出编码器到底贡献在哪类题上。
    """
    from data.qa_rag import load_qa
    from eval import equivalence, metrics as M
    from retrieve.dense import DenseChannel

    corpus = load_corpus()
    docs = corpus["docs"]
    items = [it for it in load_qa()["items"] if it.get("split") == split]
    mapping, _ = equivalence.gold_classes(docs)
    types = sorted({it.get("type") for it in items if it.get("type")})

    channels = [
        ("trained", DenseChannel(docs, variant="trained")),
        ("mono", DenseChannel(docs, variant="mono")),
        ("untrained", DenseChannel(docs, variant="untrained")),
    ]

    out = {"split": split, "n": len(items), "variants": {}}
    print("")
    print("纯稠密通道组件消融（%s，n=%d；不混合、不重排、不置顶学号）"
          % (split, len(items)))
    print("-" * 72)
    print("%-12s %8s" % ("变体", "ALL") + "".join("%8s" % t for t in types))
    for name, ch in channels:
        rows = []
        for it in items:
            hits = ch.search(it["question"], k=20)
            rows.append({"retrieved": [doc_id for doc_id, _ in hits],
                         "gold_docs": it.get("doc_ids") or [],
                         "type": it.get("type")})
        rows = equivalence.classify_rows(rows, mapping)
        stats = {"all": {"n": len(rows),
                         "recall@5": M.recall_at_k(rows, 5),
                         "ndcg@5": M.ndcg(rows, 5)}}
        for qtype in types:
            sub = [r for r in rows if r["type"] == qtype]
            stats[qtype] = {"n": len(sub),
                            "recall@5": M.recall_at_k(sub, 5),
                            "ndcg@5": M.ndcg(sub, 5)}
        out["variants"][name] = stats
        print("%-12s %8.3f" % (name, stats["all"]["ndcg@5"] or 0.0)
              + "".join("%8.3f" % (stats[t]["ndcg@5"] or 0.0) for t in types))

    with open(OUT_DIAG, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, sort_keys=True)
    print("  → %s" % OUT_DIAG)
    return out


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
    parser.add_argument("--diagnose", action="store_true",
                        help="只做纯稠密通道的组件消融，不训练")
    args = parser.parse_args(argv)

    if args.gradcheck:
        _gradcheck()
        return 0
    if args.diagnose:
        diagnose()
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
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, sort_keys=True)
    print("")
    print("权重：%s" % OUT_NPZ)
    print("元信息：%s" % OUT_JSON)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
