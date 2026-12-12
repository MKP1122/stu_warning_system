# -*- coding: utf-8 -*-
"""
特征器与双塔定义（enc/model.py）

从 `enc/dual_encoder.py` 拆出：文本 → 8192 维哈希特征 → 128 维共享投影。
这里只有「表示层」，不含训练循环（`enc/train.py`）与语料/缓存读写（`enc/io.py`）。

- `Featurizer`：术语包对齐 token（数据结构 / Data Structures / DS 压进同一个桶）、
  等级词 token、中文 1~3 字元、英文词与词内 3~4 字元、数字串；blake2b 哈希
  （不用内置 `hash()`，避免每进程随机），float32 + L2 归一化；
- `doc_text`：文档侧特征来源（等级条款只取阈值与等级词，避免按出处排序）；
- `DualEncoder`：问题塔与文档塔共用同一个 W，权重存 `.npz`。

本模块只放**形状与路径**这类被构造器默认参数直接引用的常量（BUCKETS / DIM /
SEED / OUT_NPZ / TERMS_PATH）；τ、λ、batch、lr 等训练超参在 `enc/train.py`，
这样 `enc.train` 依赖 `enc.model` 单向引入，不会循环。
"""

import hashlib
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

from enc.io import load_npz, save_npz    # noqa: E402

TERMS_PATH = os.path.join(ROOT, "data", "langpacks", "zh_en.tsv")
OUT_DIR = os.path.join(ROOT, "results", "rag")
OUT_NPZ = os.path.join(OUT_DIR, "encoder.npz")
OUT_JSON = os.path.join(OUT_DIR, "encoder.json")

#: 特征桶数与投影维度（与方案第 3 步表格一致）
BUCKETS = 8192
DIM = 128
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
        """写 `W` / `dim` / `buckets` 三个字段，字段名与路径规则保持不变。"""
        return save_npz(path, W=self.W, dim=np.array([self.dim]),
                        buckets=np.array([self.featurizer.buckets]))

    @classmethod
    def load(cls, path=OUT_NPZ):
        data = load_npz(path)
        featurizer = Featurizer(buckets=int(data["buckets"][0]))
        return cls(featurizer=featurizer, dim=int(data["dim"][0]), weights=data["W"])
