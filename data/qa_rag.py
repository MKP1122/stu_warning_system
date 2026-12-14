# -*- coding: utf-8 -*-
"""
==========================================================================
问答集：A~E 320 题（人工/半自动）+ F 100 题反事实扰动
==========================================================================
本模块只负责**出题与标注**，不检索、不生成、不打分。
后续步骤（BM25、双塔、重排、门、校验）统一从 `load_qa()` 取同一份题集。

六类题与目标数量
----------------
    A 画像事实  80   学生卡上的可观测事实（绩点 / 挂科门数 / 缺勤率 / 已修课程）
    B 规则查询  60   一张规章卡一条：阈值、流程、时限、解除条件
    C 多跳判定 100   画像 + 等级阈值两段证据才能答（「为什么判黄色」）
    D 边界对比  40   阈值两侧各取一个档案，问分别判什么等级（人工设计题）
    E 跨语言    40   中文问 / 英文问 / 缩写问，同一实体三种写法
    F 反事实   100   扰动画像字段使标准答案改变，模型仍答旧值即为幻觉

**关于 320 与 420 的口径**（方案书里这两个数不自洽，这里说清楚）
------------------------------------------------------------------
方案书正文写「标注问答 320 题（人工仅 40）」，步骤表却写「六类
80/60/100/40/40/100」。六类相加是 420，不是 320。两者都保留的做法是：
A+B+C+D+E = 320 是**带标注的基础题集**（D 类 40 题人工设计，对应「人工仅
40」），F 类 100 题是在 test 学生画像上**自动派生**的反事实题（不需要额外
人工标注，只要求标准答案随扰动改变）。因此：
    n_base = 320（A~E），n_counterfactual = 100（F），n_total = 420。
两边的数字都不改，meta 里显式记录，避免后面「题数对不上」的疑问。

doc 级划分
----------
划分单位是**文档**不是题目（`split_doc_level` 的唯一实现放在 corpus.py）：
学生画像卡 60/15/25、规章与培养方案卡按同比例、案例卡跟随学生、噪声卡跟随
它干扰的那条干净片段。每道题的所有 doc_ids 必须落在同一个 split，因此
train 与 test 的 doc_id 集合天然零交集（`--check` 会复查）。
F 类只用 test 学生 —— 扰动题天然是「没见过的学生」，泄露风险最低。

标准答案怎么来
--------------
等级一律由 `resolution_engine.classify_profile` 给出（`corpus.reason_of`），
不在这里另写一套阈值；规则类答案直接引用对应规章卡的正文。这样 gold 与
知识库同源、可复算，后续「同源泄漏」靠 doc 级划分 + F 类扰动对冲。

用法
----
    python -m data.qa_rag            # 重新生成 data/qa_rag.json
    python -m data.qa_rag --check    # 只校验：六类数量 / F 扰动 / 划分 / 可复现
"""
import argparse
import copy
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

from .corpus import (LEVELS, LEVEL_CN, LEVEL_COND, SPLIT_RATIO,
                     _stable_int as stable_int, dataset_paths, level_of,
                     load_corpus, load_terms, reason_of,
                     split_doc_level)   # 重导出：划分的唯一实现在 corpus.py

HERE = os.path.dirname(os.path.abspath(__file__))
QA_PATH = os.path.join(HERE, "qa_rag.json")

#: 六类题目标数量（方案第五节）
QA_TARGETS = {"A": 80, "B": 60, "C": 100, "D": 40, "E": 40, "F": 100}
#: 基础题（带标注）的类型
BASE_TYPES = ("A", "B", "C", "D", "E")
#: 基础题总数：80+60+100+40+40
N_BASE = sum(QA_TARGETS[t] for t in BASE_TYPES)

#: 各类型题目的 split 配额（doc 级划分下按可用 doc 数量分配）
SPLIT_QUOTA = {
    "A": {"train": 48, "dev": 12, "test": 20},
    "B": None,                       # B 跟随所问规章卡的 split
    "C": {"train": 60, "dev": 15, "test": 25},
    "D": {"train": 24, "dev": 6, "test": 10},
    "E": {"train": 24, "dev": 6, "test": 10},
    "F": {"train": 0, "dev": 0, "test": 100},
}

TOPIC = {"A": "画像事实", "B": "规则查询", "C": "多跳判定",
         "D": "边界对比", "E": "跨语言", "F": "反事实扰动"}

#: 反事实扰动的目标档案（每档一组取值，保证判级结果与取值一一对应）
CAPSULES = {
    "RED": {"failed_courses": 2, "failed_credits": 12, "gpa": 1.8, "absence_rate": 0.25},
    "ORANGE": {"failed_courses": 1, "failed_credits": 8, "gpa": 2.6, "absence_rate": 0.05},
    "YELLOW": {"failed_courses": 0, "failed_credits": 0, "gpa": 2.2, "absence_rate": 0.15},
    "BLUE": {"failed_courses": 0, "failed_credits": 0, "gpa": 2.8, "absence_rate": 0.15},
    "NORMAL": {"failed_courses": 0, "failed_credits": 0, "gpa": 3.5, "absence_rate": 0.05},
}

#: 画像字段的中文名（题面用）
FIELD_CN = {"gpa": "绩点", "failed_courses": "挂科门数",
            "failed_credits": "挂科学分", "absence_rate": "缺勤率",
            "trend": "学期均分趋势", "courses": "已修课程"}

A_FIELDS = ("gpa", "failed_courses", "absence_rate", "courses")


# --------------------------------------------------------------------------
# 0. 小工具
# --------------------------------------------------------------------------
def _fmt(field, value):
    """把字段值格式化成题面 / 答案里好读的样子。"""
    if field == "gpa":
        return "%.2f" % value
    if field == "absence_rate":
        return "%.0f%%" % (value * 100)
    if field == "trend":
        return "下滑" if value == "declining" else "平稳"
    if field == "courses":
        return "、".join(value) if value else "无"
    return str(value)


def _profile_of(doc):
    """画像卡 → 只含判级所需字段的 profile dict。"""
    f = doc["fields"]
    profile = {"sid": f["sid"], "gpa": f["gpa"],
               "failed_courses": f["failed_courses"],
               "failed_credits": f["failed_credits"],
               "absence_rate": f["absence_rate"], "trend": f["trend"],
               "courses": dict(f.get("courses") or {})}
    # 两学期均分与差值要一起带过来：判定链里的「下滑 0.82 分」必须能在画像
    # 片段里找到同值，否则 gold 又退回硬写「超过 0.5 分」，模型无从复算。
    for key in ("sem1_avg", "sem2_avg", "avg_drop"):
        if key in f:
            profile[key] = f[key]
    return profile


def _capsule_level(level):
    """校验反事实档案确实落在目标等级上（防止阈值改动后悄悄失配）。"""
    probe = {"gpa": 2.0, "failed_courses": 0, "failed_credits": 0,
             "absence_rate": 0.0, "trend": "stable"}
    probe.update(CAPSULES[level])
    return level_of(probe)


# --------------------------------------------------------------------------
# 1. 索引：学生 / 等级阈值卡 / 规章卡 / 培养方案卡
# --------------------------------------------------------------------------
class _Index(object):
    """把语料按 role / type 切片，出题时按名字取，避免到处扫 docs。"""

    def __init__(self, corpus, seed=7):
        self.docs = corpus["docs"]
        self.by_id = {d["doc_id"]: d for d in self.docs}
        self.students = [d for d in self.docs
                         if d["type"] == "profile" and d["fields"].get("role") == "student"]
        self.students.sort(key=lambda d: (stable_int("qa", seed, d["doc_id"]), d["doc_id"]))
        self.students_by_split = defaultdict(list)
        for d in self.students:
            self.students_by_split[d["split"]].append(d)
        self.level_docs = {}
        for d in self.docs:
            if d["type"] == "rule" and d["fields"].get("role") == "level_definition":
                self.level_docs[(d["fields"]["level"], d["split"])] = d["doc_id"]
        self.rules = [d for d in self.docs if d["type"] == "rule"]
        self.programs = [d for d in self.docs if d["type"] == "program"]
        self.case_owners = {d["fields"]["sid"] for d in self.docs if d["type"] == "case"}

    def level_doc(self, level, split):
        """同 split 的等级阈值卡（三份来源保证每个 split 都凑得齐五级）。"""
        doc_id = self.level_docs.get((level, split))
        if doc_id is None:
            raise KeyError("split=%s 缺少 %s 的等级阈值卡" % (split, level))
        return doc_id

    def profile_doc(self, sid):
        return "profile_%s" % sid


# --------------------------------------------------------------------------
# 2. 反事实扰动：唯一原语
# --------------------------------------------------------------------------
def perturb(qa_item, field, delta, extra=None):
    """对一道「画像题」做反事实扰动，返回新的 F 类题（不修改入参）。

    参数
      qa_item  必须带 profile（扰动前画像）与 gold.level（扰动前标准答案）
      field    被扰动的字段（gpa / failed_courses / failed_credits / absence_rate）
      delta    增量（绩点与缺勤率按浮点，门数按整数，且不小于 0）
      extra    可选，同时覆盖的其它字段（用于「挂 1 门且学分≥6」这类两字段齐动）

    新题的标准答案由 `reason_of(扰动后画像)` 重新计算，不沿用旧 gold ——
    这正是 F 类要检验的东西：模型若仍答旧等级，就是幻觉。
    """
    if "profile" not in qa_item or "gold" not in qa_item:
        raise ValueError("perturb 需要带 profile 与 gold.level 的画像题")
    base = dict(qa_item["profile"])
    prof = dict(base)
    if field not in prof:
        raise ValueError("未知字段：%s" % field)

    if field in ("gpa", "absence_rate"):
        prof[field] = round(float(base[field]) + delta, 3)
    else:
        prof[field] = max(0, int(base[field]) + delta)
    for k, v in (extra or {}).items():
        if k not in prof:
            raise ValueError("未知字段：%s" % k)
        prof[k] = v
    # 只记录真正变了的字段：目标档案可能和原画像在某个字段上恰好同值
    ops = [{"field": k, "from": base[k], "to": prof[k]}
           for k in prof if base.get(k) != prof[k]]
    if not ops:
        raise ValueError("扰动没有改变任何字段")

    base_level = qa_item["gold"]["level"]
    new_level, reason = reason_of(prof)
    item = copy.deepcopy(qa_item)
    item.update({
        "type": "F",
        "topic": TOPIC["F"],
        "base_id": qa_item["id"],
        "ops": ops,
        "profile": prof,
        "base_profile": base,
        "base_gold": {"level": base_level},
        "gold": {"level": new_level, "reason": reason},
    })
    sid = prof["sid"]
    item["question"] = ("若学生 %s 的档案调整为：绩点 %.2f、挂科 %d 门、挂科学分 %d、"
                        "缺勤率 %.0f%%（其余条件不变），其预警等级应为？"
                        % (sid, prof["gpa"], prof["failed_courses"],
                           prof["failed_credits"], prof["absence_rate"] * 100))
    item["answer"] = "%s。判定依据：%s。" % (LEVEL_CN[new_level], reason)
    # 等级阈值卡的 doc_id 由调用方按 item["split"] 回填（同 split 才不跨集）
    item["doc_ids"] = [qa_item.get("profile_doc") or "profile_%s" % sid]
    return item


# --------------------------------------------------------------------------
# 3. 各类题目
# --------------------------------------------------------------------------
def _a_items(idx, seed=7, quota=None):
    """A 画像事实：学生卡上的四个可观测事实，每名被抽中的学生出 4 题。"""
    items = []
    for split, count in (quota or SPLIT_QUOTA["A"]).items():
        pool = idx.students_by_split[split]
        n_students = count // len(A_FIELDS)
        if n_students > len(pool):
            raise ValueError("split=%s 只有 %d 名学生，不够出 %d 题"
                             % (split, len(pool), count))
        for doc in pool[:n_students]:
            p = _profile_of(doc)
            for field in A_FIELDS:
                if field == "courses":
                    answer = _fmt(field, list(p["courses"]))
                    gold = {"courses": list(p["courses"])}
                    question = "学生 %s 修过哪些课程？" % p["sid"]
                else:
                    answer = _fmt(field, p[field])
                    gold = {field: p[field]}
                    question = "学生 %s 的%s是多少？" % (p["sid"], FIELD_CN[field])
                items.append({
                    "type": "A", "topic": TOPIC["A"], "lang": "zh",
                    "question": question,
                    "answer": answer, "gold": gold,
                    "doc_ids": [doc["doc_id"]],
                    "profile_doc": doc["doc_id"],
                    "student": p["sid"], "profile": p,
                    "split": split,
                })
    return items


def _b_items(idx):
    """B 规则查询：一张规章卡一条（60 条规章 → 60 题）。"""
    items = []
    for doc in idx.rules:
        f = doc["fields"]
        if f.get("role") == "level_definition":
            level = f["level"]
            question = ("%s规定的%s判定条件是什么？"
                        % (f["source"], LEVEL_CN[level]))
            gold = {"level": level, "threshold": LEVEL_COND[level]}
        else:
            question = "「%s」规定的内容是什么？" % doc["title"]
            gold = {"rule_id": f.get("code"), "category": f.get("category"),
                    "text": doc["text"]}
        items.append({
            "type": "B", "topic": TOPIC["B"], "lang": "zh",
            "question": question, "answer": doc["text"], "gold": gold,
            "doc_ids": [doc["doc_id"]], "profile_doc": None,
            "student": None, "split": doc["split"],
            "topic_hint": doc["topic"],
        })
    return items


def _c_items(idx, seed=7, quota=None):
    """C 多跳判定：画像 + 同 split 的等级阈值卡，两段证据缺一不可。"""
    items = []
    for split, count in (quota or SPLIT_QUOTA["C"]).items():
        pool = [d for d in idx.students_by_split[split]
                if d["fields"]["sid"] not in idx.case_owners]
        if count > len(pool):
            raise ValueError("split=%s 可用学生 %d 名，不够出 %d 题" % (split, len(pool), count))
        for doc in pool[:count]:
            p = _profile_of(doc)
            level, reason = reason_of(p)
            level_doc = idx.level_doc(level, split)
            items.append({
                "type": "C", "topic": TOPIC["C"], "lang": "zh",
                "question": "学生 %s 为什么被判为%s？" % (p["sid"], LEVEL_CN[level]),
                "answer": "该生%s，依据%s判定条件，判为%s。" % (reason, LEVEL_CN[level],
                                                            LEVEL_CN[level]),
                "gold": {"level": level, "reason": reason,
                         "threshold_doc": level_doc},
                "doc_ids": [doc["doc_id"], level_doc],
                "profile_doc": doc["doc_id"],
                "student": p["sid"], "profile": p,
                "split": split,
            })
    return items


D_CASES = (
    ("failed_courses", 1, 2, "挂科门数"),
    ("failed_courses", 0, 3, "挂科门数"),
    ("gpa", 2.49, 2.51, "绩点"),
    ("gpa", 2.99, 3.01, "绩点"),
    ("gpa", 1.50, 3.50, "绩点"),
    ("absence_rate", 0.09, 0.11, "缺勤率"),
    ("absence_rate", 0.19, 0.21, "缺勤率"),
    ("absence_rate", 0.05, 0.25, "缺勤率"),
    ("failed_credits", 5, 6, "挂科学分"),
    ("trend", "stable", "declining", "学期均分趋势"),
)

D_CONTEXTS = (
    {"gpa": 2.6, "failed_courses": 0, "failed_credits": 0, "absence_rate": 0.05, "trend": "stable"},
    {"gpa": 2.2, "failed_courses": 0, "failed_credits": 0, "absence_rate": 0.15, "trend": "stable"},
    {"gpa": 2.7, "failed_courses": 1, "failed_credits": 8, "absence_rate": 0.03, "trend": "stable"},
    {"gpa": 2.9, "failed_courses": 0, "failed_credits": 0, "absence_rate": 0.12, "trend": "declining"},
    {"gpa": 2.4, "failed_courses": 0, "failed_credits": 0, "absence_rate": 0.06, "trend": "declining"},
    {"gpa": 3.2, "failed_courses": 0, "failed_credits": 0, "absence_rate": 0.02, "trend": "stable"},
    {"gpa": 2.3, "failed_courses": 1, "failed_credits": 4, "absence_rate": 0.08, "trend": "stable"},
    {"gpa": 2.8, "failed_courses": 0, "failed_credits": 0, "absence_rate": 0.04, "trend": "declining"},
)


def _d_items(idx):
    """D 边界对比：阈值两侧各取一个档案，问分别判什么等级（人工设计题）。"""
    pool = []
    for field, va, vb, label in D_CASES:
        for ctx in D_CONTEXTS:
            a = dict(ctx)
            b = dict(ctx)
            a[field] = va
            b[field] = vb
            la = level_of(a)
            lb = level_of(b)
            if la == lb:
                continue                       # 不是边界，跳过
            va_txt, vb_txt = _fmt(field, va), _fmt(field, vb)
            others = "、".join("%s %s" % (FIELD_CN[k], _fmt(k, ctx[k]))
                               for k in ("gpa", "failed_courses", "failed_credits",
                                         "absence_rate", "trend")
                               if k != field)
            q1 = ("其他条件相同（%s）时，%s为 %s 与 %s 分别判什么等级？"
                  % (others, label, va_txt, vb_txt))
            q2 = ("某学生%s；把%s从 %s 改成 %s，预警等级会从哪一级变成哪一级？"
                  % (others, label, va_txt, vb_txt))
            for q in (q1, q2):
                if any(item["question"] == q for item in pool):
                    continue
                pool.append({
                    "type": "D", "topic": TOPIC["D"], "lang": "zh",
                    "question": q,
                    "answer": "%s → %s（%s：%s）。"
                              % (LEVEL_CN[la], LEVEL_CN[lb], label, vb_txt),
                    "gold": {"levels": [la, lb],
                             "pair": {label: [va_txt, vb_txt]}},
                    "profile_a": a, "profile_b": b,
                    "profile_doc": None, "student": None,
                })
    if len(pool) < QA_TARGETS["D"]:
        raise ValueError("D 类边界对只凑出 %d 条，少于 %d 条"
                         % (len(pool), QA_TARGETS["D"]))
    pool = pool[:QA_TARGETS["D"]]
    # 按配额填 split，再挂同 split 的等级阈值卡（两个等级都要有同 split 的卡）
    splits = []
    for s in ("train", "dev", "test"):
        splits += [s] * SPLIT_QUOTA["D"][s]
    for item, split in zip(pool, splits):
        la, lb = item["gold"]["levels"]
        docs = [idx.level_doc(la, split), idx.level_doc(lb, split)]
        item["doc_ids"] = sorted(set(docs))
        item["split"] = split
    return pool


def _e_items(idx, terms):
    """E 跨语言：同一实体用中文 / 英文 / 缩写三种写法各问一次。"""
    term_by_zh = {t["zh"]: t for t in terms}

    def en(x):
        return (term_by_zh.get(x) or {}).get("en") or x

    def abbr(x):
        return (term_by_zh.get(x) or {}).get("abbr") or x

    items = []
    quota = dict(SPLIT_QUOTA["E"])
    cursor = Counter()
    for doc in idx.programs:
        split = doc["split"]
        if quota.get(split, 0) <= 0:
            continue
        f = doc["fields"]
        kind = f.get("entity_type")
        zh = f.get("entity")
        if kind == "课程":
            pre = f.get("prerequisites") or []
            variants = (
                ("en", "What are the prerequisites of %s?" % en(zh),
                 ", ".join(en(p) for p in pre) or "none"),
                ("mix", "%s（%s）的学分是多少？" % (zh, abbr(zh)),
                 "%d 学分" % f.get("credits", 0)),
                ("mix", "%s 的开课专业是什么？" % abbr(zh),
                 f.get("major") or "—"),
            )
        elif kind == "教师":
            courses = f.get("courses") or []
            variants = (
                ("en", "Which courses does %s teach?" % en(zh),
                 ", ".join(en(c) for c in courses) or "none"),
                ("mix", "%s（%s）本学期授哪些课？" % (zh, abbr(zh)),
                 "、".join(courses) or "无"),
                ("mix", "%s 授课的课程有哪些？" % abbr(zh),
                 "、".join(courses) or "无"),
            )
        elif kind == "专业":
            courses = f.get("courses") or []
            variants = (
                ("en", "Which courses are offered by %s?" % en(zh),
                 ", ".join(en(c) for c in courses) or "none"),
                ("mix", "%s（%s）开设哪些课程？" % (zh, abbr(zh)),
                 "、".join(courses) or "无"),
                ("mix", "%s 的总学分是多少？" % abbr(zh),
                 "%d 学分" % f.get("total_credits", 0)),
            )
        else:   # 知识点
            variants = (
                ("en", "Which course does %s belong to?" % en(zh),
                 en(f.get("course") or "")),
                ("mix", "%s（%s）属于哪门课程？" % (zh, abbr(zh)),
                 f.get("course") or "—"),
                ("mix", "%s 属于哪门课程？" % abbr(zh),
                 f.get("course") or "—"),
            )
        lang, question, answer = variants[cursor[split] % len(variants)]
        cursor[split] += 1
        quota[split] -= 1
        items.append({
            "type": "E", "topic": TOPIC["E"], "lang": lang,
            "question": question, "answer": answer,
            "gold": {"entity": zh, "entity_type": kind, "answer": answer},
            "doc_ids": [doc["doc_id"]], "profile_doc": None,
            "student": None, "split": split,
        })
    missing = {s: n for s, n in quota.items() if n > 0}
    if missing:
        raise ValueError("E 类题不够：%s（培养方案卡按 split 不足）" % missing)
    return items


def _f_items(idx):
    """F 反事实：每名 test 学生取 2 个「目标档案」，标准答案随之改变。"""
    items = []
    for doc in idx.students_by_split["test"]:
        p = _profile_of(doc)
        base_level, reason = reason_of(p)
        base = {
            "id": "base_%s" % p["sid"], "type": "C", "topic": TOPIC["C"],
            "lang": "zh",
            "question": "学生 %s 为什么被判为%s？" % (p["sid"], LEVEL_CN[base_level]),
            "answer": "该生%s，依据%s判定条件，判为%s。"
                      % (reason, LEVEL_CN[base_level], LEVEL_CN[base_level]),
            "gold": {"level": base_level, "reason": reason},
            "doc_ids": [doc["doc_id"], idx.level_doc(base_level, "test")],
            "profile_doc": doc["doc_id"], "student": p["sid"],
            "profile": p, "split": "test",
        }
        # 目标档：先按「要改几个字段」排序，改动最少的优先，保证扰动尽量小
        targets = []
        for level, capsule in CAPSULES.items():
            if level == base_level:
                continue
            diff = sum(1 for k, v in capsule.items() if p.get(k) != v)
            targets.append((diff, LEVELS.index(level), level, capsule))
        targets.sort()
        for _diff, _order, level, capsule in targets[:2]:
            primary = next(k for k in ("failed_courses", "gpa", "absence_rate")
                           if k in capsule)
            extra = {k: v for k, v in capsule.items() if k != primary}
            delta = capsule[primary] - p[primary]
            item = perturb(base, primary, delta, extra=extra)
            if item["gold"]["level"] != level:
                raise AssertionError("反事实档案未落到目标等级 %s：%s"
                                     % (level, item["gold"]["level"]))
            item["doc_ids"] = [doc["doc_id"], idx.level_doc(level, "test")]
            item["profile_doc"] = doc["doc_id"]
            items.append(item)
    return items


# --------------------------------------------------------------------------
# 4. 组装
# --------------------------------------------------------------------------
def scaled_quotas(corpus):
    """按语料里实际的画像卡收缩 A / C 配额（规章 / 方案 / 噪声与数据集无关）。

    内置基线 200 名学生时算出来的就是 SPLIT_QUOTA 原值，所以默认路径不变；
    换一份 20 人的数据集时，A / C 按可用人数出题，不会因为配额不够直接抛错。
    """
    students, owners = Counter(), Counter()
    for d in corpus["docs"]:
        f = d.get("fields") or {}
        if d["type"] == "profile" and f.get("role") == "student":
            students[d["split"]] += 1
        elif d["type"] == "case" and f.get("sid"):
            owners[d["split"]] += 1          # 案例卡的 split 跟随它描述的学生
    qa_q, qc_q = {}, {}
    for split, want in SPLIT_QUOTA["A"].items():
        qa_q[split] = min(want, len(A_FIELDS) * students.get(split, 0))
    for split, want in SPLIT_QUOTA["C"].items():
        qc_q[split] = max(0, min(want, students.get(split, 0) - owners.get(split, 0)))
    return {"A": qa_q, "C": qc_q}


def build_qa(corpus=None, profiles=None, terms=None, seed=7, quotas=None):
    """生成 420 道题（A~E 320 + F 100），返回 {"meta", "items"}。

    quotas 为 None 时用内置配额；按数据集重建时传 scaled_quotas(corpus)。
    """
    corpus = corpus if corpus is not None else load_corpus()
    terms = terms if terms is not None else load_terms()
    idx = _Index(corpus, seed=seed)

    # 反事实档案必须先自检：阈值一改，这里会立刻炸，而不是悄悄出 100 道错题
    for level in LEVELS:
        got = _capsule_level(level)
        if got != level:
            raise AssertionError("反事实档案 %s 被判成 %s" % (level, got))

    items = []
    items += _a_items(idx, seed, quota=(quotas or {}).get("A"))
    items += _b_items(idx)
    items += _c_items(idx, seed, quota=(quotas or {}).get("C"))
    items += _d_items(idx)
    items += _e_items(idx, terms)
    items += _f_items(idx)

    # 编号：每类独立序号，F 保留 base_id 便于回溯扰动来源
    counters = Counter()
    for item in items:
        t = item["type"]
        counters[t] += 1
        item["id"] = "%s%03d" % (t, counters[t])

    # 字段归一：doc_ids 去重、补 lang/topic
    for item in items:
        item["doc_ids"] = list(dict.fromkeys(item["doc_ids"]))
        item.setdefault("lang", "zh")
        item.setdefault("topic", TOPIC[item["type"]])

    # 排序：按类型、再按 id，保证落盘顺序稳定（digest 可复现）
    items.sort(key=lambda x: (x["type"], x["id"]))
    type_counts = Counter(x["type"] for x in items)
    split_counts = Counter(x["split"] for x in items)
    lang_counts = Counter(x["lang"] for x in items)

    meta = {
        "name": "学业预警问答集（对比式语义约束 RAG）",
        "seed": seed,
        "n_total": len(items),
        "n_base": sum(type_counts[t] for t in BASE_TYPES),
        "n_counterfactual": type_counts["F"],
        "type_counts": {t: type_counts.get(t, 0) for t in QA_TARGETS},
        "type_targets": dict(QA_TARGETS),
        "split_counts": {s: split_counts.get(s, 0) for s in ("train", "dev", "test")},
        "lang_counts": {k: lang_counts.get(k, 0) for k in ("zh", "en", "mix")},
        "split_ratio": list(SPLIT_RATIO),
        "count_note": ("方案书正文写 320 题，步骤表写六类 80/60/100/40/40/100（和为 420），"
                       "两者不自洽。本实现取 320 = A~E 带标注基础题（D 类 40 题人工设计），"
                       "F 类 100 题由 test 学生画像自动派生，不需要额外人工标注，"
                       "因此 n_base=320、n_counterfactual=100、n_total=420 三者同时成立。"),
        "gold_source": "等级一律由 resolution_engine.classify_profile 给出（corpus.reason_of），"
                       "规则类答案引用对应规章卡正文",
        "f_policy": "F 类只用 test 学生；每名学生取 2 个目标档案，扰动后等级与标准答案都变",
        "notes": [
            "每道题的所有 doc_ids 必须落在同一个 split；train 与 test 的 doc_id 零交集。",
            "C 类避开案例卡描述过的学生，避免「答案就写在案例卡里」的捷径。",
            "E 类的 lang 记的是提问语言（en / mix / abbr 归 mix），不是文档语言。",
        ],
    }
    return {"meta": meta, "items": items}


def load_qa(path=None):
    """读问答集；缺文件时给出重建命令，不静默返回空集。"""
    path = path or QA_PATH
    if not os.path.exists(path):
        raise RuntimeError("缺少 %s。先运行：\n    python -m data.qa_rag" % path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_qa(qa, path=None):
    path = path or QA_PATH
    with open(path, "w", encoding="utf-8") as f:
        json.dump(qa, f, ensure_ascii=False, indent=1, sort_keys=True)
    return path


def qa_digest(qa):
    blob = json.dumps(qa, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------
# 5. 校验
# --------------------------------------------------------------------------
def check(qa, corpus, verbose=True, quotas=None):
    """逐条校验并返回失败列表（空列表 = 全过）。"""
    items = qa["items"]
    by_id = {d["doc_id"]: d for d in corpus["docs"]}
    failures = []

    def fail(msg):
        failures.append(msg)

    # 1) 六类数量（按数据集重建时以 meta.type_targets 为准，即实际可出的题数）
    targets = qa["meta"].get("type_targets") or QA_TARGETS
    counts = Counter(x["type"] for x in items)
    for t, target in targets.items():
        if counts.get(t, 0) != target:
            fail("%s 类 %d 题 ≠ 目标 %d" % (t, counts.get(t, 0), target))
    if qa["meta"]["n_total"] != sum(targets.values()):
        fail("总题数 %d ≠ %d" % (qa["meta"]["n_total"], sum(targets.values())))
    if qa["meta"]["n_base"] != sum(targets.get(t, 0) for t in BASE_TYPES):
        fail("基础题 %d ≠ %d" % (qa["meta"]["n_base"],
                                 sum(targets.get(t, 0) for t in BASE_TYPES)))

    # 2) id / 题面 / 答案
    dup_ids = [k for k, v in Counter(x["id"] for x in items).items() if v > 1]
    if dup_ids:
        fail("题号重复：%s" % dup_ids[:5])
    seen_q = {}
    for x in items:
        if not x["question"].strip():
            fail("%s 题面为空" % x["id"])
        if not str(x["answer"]).strip():
            fail("%s 标准答案为空" % x["id"])
        if not x.get("gold"):
            fail("%s 没有结构化 gold" % x["id"])
        if x["split"] not in ("train", "dev", "test"):
            fail("%s split 非法：%s" % (x["id"], x["split"]))
        key = x["question"]
        if key in seen_q:
            fail("%s 与 %s 题面重复" % (x["id"], seen_q[key]))
        seen_q[key] = x["id"]

    # 3) doc_ids：存在、同 split、不跨集
    split_docs = defaultdict(set)
    for x in items:
        if not x["doc_ids"]:
            fail("%s 没有 doc_ids" % x["id"])
            continue
        for doc_id in x["doc_ids"]:
            doc = by_id.get(doc_id)
            if doc is None:
                fail("%s 引用了不存在的片段 %s" % (x["id"], doc_id))
                continue
            if doc["type"] == "noise":
                fail("%s 把噪声卡当成了证据 %s" % (x["id"], doc_id))
            if doc["split"] != x["split"]:
                fail("%s split=%s，但证据 %s 属于 %s"
                     % (x["id"], x["split"], doc_id, doc["split"]))
            split_docs[x["split"]].add(doc_id)
    if split_docs["train"] & split_docs["test"]:
        fail("train / test 引用了同一批 doc_id：%s"
             % sorted(split_docs["train"] & split_docs["test"])[:5])
    if split_docs["train"] & split_docs["dev"] or split_docs["dev"] & split_docs["test"]:
        fail("dev 与其它 split 有 doc_id 交集")

    # 4) F 类：扰动后等级与 gold 都变，且只用 test 学生
    for x in items:
        if x["type"] != "F":
            continue
        if x["split"] != "test":
            fail("%s 不是 test 题（F 类只用 test 学生）" % x["id"])
        if x["gold"]["level"] == x["base_gold"]["level"]:
            fail("%s 扰动后等级没变（%s）" % (x["id"], x["gold"]["level"]))
        recomputed = level_of(x["profile"])
        if recomputed != x["gold"]["level"]:
            fail("%s gold=%s，但扰动后画像重算得到 %s"
                 % (x["id"], x["gold"]["level"], recomputed))
        if x["base_gold"]["level"] != level_of(x["base_profile"]):
            fail("%s 扰动前 gold 与原画像不符" % x["id"])
        if not x["ops"]:
            fail("%s 没有记录扰动操作" % x["id"])
        for op in x["ops"]:
            if op["from"] == op["to"]:
                fail("%s 的扰动 %s 前后取值相同" % (x["id"], op["field"]))

    # 5) C 类：gold 等级必须与规则引擎一致，且证据里有一张等级阈值卡
    for x in items:
        if x["type"] != "C":
            continue
        if level_of(x["profile"]) != x["gold"]["level"]:
            fail("%s gold 等级与规则引擎不一致" % x["id"])
        threshold = x["gold"].get("threshold_doc")
        if threshold not in x["doc_ids"]:
            fail("%s 证据里没有等级阈值卡" % x["id"])
        if by_id.get(threshold, {}).get("fields", {}).get("role") != "level_definition":
            fail("%s 的 threshold_doc 不是等级阈值卡" % x["id"])

    # 6) D 类：两个等级确实不同
    for x in items:
        if x["type"] != "D":
            continue
        la, lb = x["gold"]["levels"]
        if la == lb:
            fail("%s 边界两侧等级相同（%s）" % (x["id"], la))
        if level_of(x["profile_a"]) != la or level_of(x["profile_b"]) != lb:
            fail("%s 边界档案重算等级与 gold 不符" % x["id"])

    # 7) E 类：三种提问语言都得出现
    langs = Counter(x["lang"] for x in items if x["type"] == "E")
    if set(langs) != {"en", "mix"}:
        fail("E 类提问语言不全是 en/mix：%s" % dict(langs))

    # 8) 可复现（按数据集重建时 meta 会被改写，只比对题目本体）
    rebuilt = build_qa(corpus=corpus, terms=load_terms(), seed=qa["meta"]["seed"],
                       quotas=quotas)
    if qa["meta"].get("dataset"):
        same = qa_digest(rebuilt["items"]) == qa_digest(items)
    else:
        same = qa_digest(rebuilt) == qa_digest(qa)
    if not same:
        fail("同 seed 重建后摘要不一致（问答集不可复现）")

    if verbose:
        _report(qa)
        if failures:
            print("\n[FAIL] %d 项未通过：" % len(failures))
            for item in failures[:40]:
                print("   -", item)
            if len(failures) > 40:
                print("   ... 另有 %d 项" % (len(failures) - 40))
        else:
            print("\n[OK] 问答集校验全部通过")
    return failures


def _report(qa):
    meta = qa["meta"]
    targets = meta.get("type_targets") or QA_TARGETS
    print("=" * 72)
    print("问答集自检")
    print("=" * 72)
    if meta.get("dataset"):
        print("数据集：%s（按该数据集重建，题量随可用画像卡收缩）" % meta["dataset"])
    print("题数 %d ｜ 基础 A~E %d ｜ 反事实 F %d"
          % (meta["n_total"], meta["n_base"], meta["n_counterfactual"]))
    for t in ("A", "B", "C", "D", "E", "F"):
        print("  %s %-6s %4d / 目标 %d"
              % (t, TOPIC[t], meta["type_counts"][t], targets.get(t, 0)))
    print("划分：" + " ".join("%s=%d" % (k, v) for k, v in meta["split_counts"].items()))
    print("提问语言：" + " ".join("%s=%d" % (k, v) for k, v in meta["lang_counts"].items()))


# --------------------------------------------------------------------------
# 6. 入口
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="生成 / 校验 RAG 问答集")
    ap.add_argument("--check", action="store_true", help="只校验，不写文件")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="", help="输出路径，默认 data/qa_rag.json")
    ap.add_argument("--dataset", default="",
                    help="按数据集重建：读 data/datasets/<id>/corpus.json，"
                         "产物写同目录 qa.json")
    args = ap.parse_args(argv)

    ds = (args.dataset or "").strip()
    if ds:
        out = args.out or dataset_paths(ds)[1]
        corpus = load_corpus(dataset_paths(ds)[0])
    else:
        out = args.out or QA_PATH
        corpus = load_corpus()
    terms = load_terms()
    if args.check:
        qa = load_qa(out)
        failures = check(qa, corpus, quotas=scaled_quotas(corpus) if ds else None)
        return 1 if failures else 0

    qa = build_qa(corpus=corpus, terms=terms, seed=args.seed,
                  quotas=scaled_quotas(corpus) if ds else None)
    if ds:
        qa["meta"]["dataset"] = ds
        qa["meta"]["type_targets"] = dict(qa["meta"]["type_counts"])
        os.makedirs(os.path.dirname(out), exist_ok=True)
    save_qa(qa, out)
    print("已写入 %s（%.1f KB，seed=%d）"
          % (out, os.path.getsize(out) / 1024.0, args.seed))
    failures = check(qa, corpus, quotas=scaled_quotas(corpus) if ds else None)
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
