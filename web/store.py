# -*- coding: utf-8 -*-
"""数据层：读语料 / 题库 / 指标 / 学生档案，并做 mtime 缓存。

这里只有「读文件 → 缓存 → 转成页面要的样子」，不含任何路由。
缓存键都带 mtime + size：`python -m data.corpus` 之类重写数据后不用重启进程。
"""
import csv
import json
import os
import time
from collections import Counter

import pipeline
from data.corpus import CORPUS_PATH, load_corpus
from data.qa_rag import QA_PATH, load_qa
from data.warnings import LEVEL_CN, LEVEL_COLORS, LEVEL_ORDER, WARNING_LEVELS
from resolution_engine import classify_profile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "rag")
METRICS_CSV = os.path.join(RESULTS, "metrics.csv")
RUNS_DIR = os.path.join(RESULTS, "runs")
FIGURES_DIR = os.path.join(ROOT, "results", "figures", "live")
STUDENTS_JSON = os.path.join(ROOT, "data", "students_real.json")

DEFAULT_MODE = "C"
DEFAULT_GROUP = "C"

#: 六类题的中文短名（只用于页面标签，不改任何口径）
TYPE_LABEL = {"A": "画像事实", "B": "规则查询", "C": "多跳判定",
              "D": "边界对比", "E": "跨语言", "F": "反事实"}

#: 语料类型的中文短名
DOC_LABEL = {"profile": "学生画像", "rule": "制度条款", "case": "判级案例",
             "program": "培养方案", "noise": "噪声"}

#: 判级规则的中文表述，与 resolution_engine 的一阶规则一一对应（只做展示，不改口径）
RULE_SPEC = [
    ("R1", "RED", "挂科门数 ≥ 2"),
    ("R2", "RED", "绩点 < 2.5 且缺勤率 > 20%（且不满足 R3）"),
    ("R3", "ORANGE", "挂 1 门且挂科学分 ≥ 6"),
    ("R4", "YELLOW", "绩点 < 2.5 且（缺勤率 > 10% 或均分下滑）"),
    ("R5", "BLUE", "绩点 < 3.0 且（缺勤率 > 10% 或均分下滑）"),
    ("R6", "NORMAL", "以上均未触发"),
]

#: 分级处置建议（业务动作，不是推理结论）
DESK_ADVICE = {
    "RED": "3 日内辅导员约谈并联系家长，同步教务锁定重修名单，纳入一级学业帮扶，双周回访。",
    "ORANGE": "一周内约谈，核查高学分课程（≥6 学分）重修安排，指定学习小组并每周签到。",
    "YELLOW": "两周内约谈，督促补考重修，按周跟踪缺勤与作业提交，期中后再复算一次。",
    "BLUE": "纳入常规关注名单，推送学业辅导资源，期末前复算一次即可。",
    "NORMAL": "无需干预，保持每学期常规复算。",
}


# ------------------------------------------------------------------ 缓存骨架
def stat_key(*paths):
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.extend([st.st_mtime, st.st_size])
        except OSError:
            out.extend([0, 0])
    return tuple(out)


def pct(n, top):
    return round(100.0 * n / top, 1) if top else 0.0


_corpus_cache = {"key": None, "docs": None}
_qa_cache = {"key": None, "items": None}
_meta_cache = {"key": None, "value": None}


def docs():
    key = stat_key(CORPUS_PATH)
    if _corpus_cache["key"] != key:
        _corpus_cache["docs"] = load_corpus()["docs"]
        _corpus_cache["key"] = key
    return _corpus_cache["docs"]


def items():
    key = stat_key(QA_PATH)
    if _qa_cache["key"] != key:
        _qa_cache["items"] = load_qa()["items"]
        _qa_cache["key"] = key
    return _qa_cache["items"]


def students_count():
    try:
        with open(STUDENTS_JSON, encoding="utf-8") as f:
            return len(json.load(f).get("students") or {})
    except (OSError, ValueError):
        return 0


# -------------------------------------------------------------------- 概览
def meta():
    key = stat_key(CORPUS_PATH, QA_PATH)
    if _meta_cache["key"] == key and _meta_cache["value"] is not None:
        return _meta_cache["value"]

    all_docs = docs()
    all_items = items()

    by_type = Counter(d["type"] for d in all_docs)
    by_topic = Counter(d.get("topic") or "—" for d in all_docs)
    by_lang = Counter(d.get("lang") or "—" for d in all_docs)
    by_ver = Counter(d.get("version") or "—" for d in all_docs)
    clean = sum(1 for d in all_docs if not d.get("noise"))
    noise = len(all_docs) - clean
    alias = 0
    try:
        alias = len(load_corpus().get("alias_index") or {})
    except Exception:
        alias = 0

    # 语料构成：按「和判级的关系」排序，不按数量排——噪声放第二行是为了提醒它是干扰项
    order = [("profile", "学生画像", ""), ("noise", "噪声", "dim"),
             ("rule", "制度条款", ""), ("case", "判级案例", ""),
             ("program", "培养方案", "alt")]
    top_doc = max(by_type.values()) if by_type else 1
    corpus_dist = [{"label": label, "n": by_type.get(k, 0), "cls": cls,
                    "pct": pct(by_type.get(k, 0), top_doc),
                    "key": k} for k, label, cls in order]

    by_qtype = Counter(it["type"] for it in all_items)
    qa_order = ["C", "F", "A", "B", "D", "E"]
    top_q = max(by_qtype.values()) if by_qtype else 1
    qa_dist = [{"label": "%s %s" % (t, TYPE_LABEL.get(t, "")), "n": by_qtype.get(t, 0),
                "cls": "dim" if t == "E" else "", "pct": pct(by_qtype.get(t, 0), top_q),
                "key": t} for t in qa_order if by_qtype.get(t)]

    value = {
        "doc_count": len(all_docs),
        "item_count": len(all_items),
        "clean": clean,
        "noise": noise,
        "alias": alias,
        "students": students_count(),
        "corpus_dist": corpus_dist,
        "qa_dist": qa_dist,
        "qa_types": [{"key": t, "label": TYPE_LABEL.get(t, ""), "n": by_qtype.get(t, 0)}
                     for t in sorted(by_qtype)],
        "qa_topics": dict(Counter(it.get("topic") or "—" for it in all_items).most_common()),
        "facets": {
            "type": dict(by_type.most_common()),
            "topic": dict(by_topic.most_common()),
            "lang": dict(by_lang.most_common()),
            "version": dict(by_ver.most_common()),
        },
    }
    _meta_cache.update(key=key, value=value)
    return value


def doc_ref_counts():
    """每个片段在 420 题里被当作 gold 文档引用的次数。"""
    out = Counter()
    for it in items():
        for doc_id in it.get("doc_ids") or []:
            out[doc_id] += 1
    return out


# ------------------------------------------------------------------ 序列化
def public_ref(doc, score=None):
    """回答卡对外视图：不暴露 fields / triples，只留标题、正文与角标。"""
    item = {
        "doc_id": doc.get("doc_id"),
        "title": doc.get("title"),
        "text": doc.get("text"),
        "type": doc.get("type"),
        "lang": doc.get("lang"),
        "noise": bool(doc.get("noise")),
        "version": doc.get("version"),
    }
    if score is not None:
        item["score"] = round(float(score), 4)
    return item


def doc_brief(doc):
    """语料列表项：只要标题、正文摘要和角标，正文全文留到详情接口。"""
    return {
        "doc_id": doc.get("doc_id"),
        "title": doc.get("title"),
        "text": doc.get("text"),
        "type": doc.get("type"),
        "topic": doc.get("topic"),
        "lang": doc.get("lang"),
        "split": doc.get("split"),
        "noise": bool(doc.get("noise")),
        "version": doc.get("version"),
    }


# ------------------------------------------------------------ 指标 / 逐题产物
def read_metrics():
    if not os.path.exists(METRICS_CSV):
        return {"columns": [], "rows": [], "updated": None}
    with open(METRICS_CSV, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    return {"columns": columns, "rows": rows,
            "updated": time.strftime("%Y-%m-%d %H:%M",
                                     time.localtime(os.path.getmtime(METRICS_CSV)))}


def read_run(group):
    """按组读逐题明细；`_live` 后缀的文件优先，便于 live 跑完后直接能查。"""
    for name in ("%s_live.json" % group, "%s.json" % group):
        path = os.path.join(RUNS_DIR, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f), name
    return None, None


# --------------------------------------------------------------- 模式与图表
def modes():
    """mode 列表从 MODE_SPEC 现取，页面不另写一份开关表。"""
    out = []
    for mode in ("A", "B", "C", "C1", "C2", "C3", "C5"):
        if mode not in pipeline.MODE_SPEC:
            continue
        label, step = pipeline.MODE_INFO.get(mode, (mode, 0))
        out.append({"value": mode, "label": label, "step": step})
    return out


def mode_specs():
    """七组的完整开关表，评测页用它解释「七组只差在哪」。"""
    RETR = {"none": "不检索", "bm25": "BM25", "hybrid": "混合"}
    out = []
    for m in modes():
        spec = pipeline.MODE_SPEC.get(m["value"]) or {}
        out.append({
            "value": m["value"], "label": m["label"],
            "retrieval": RETR.get(spec.get("retrieval"), spec.get("retrieval") or "—"),
            "rerank": bool(spec.get("rerank")),
            "gate": bool(spec.get("gate")),
            "check": bool(spec.get("check")),
            "dense": spec.get("dense") or "trained",
            # 原始值下发，中文标签交给模板判断，避免这里映射完模板再比一次图标
            "graph": spec.get("graph") or "astar",
        })
    return out


def figures():
    """评测图清单：标题与文件名一一对应，缺图直接跳过，页面不留破图。"""
    spec = [
        ("fig1_live_overview.png", "七组主指标总览", "检索、答案、幻觉三层的横向对比"),
        ("fig2_live_delta_vs_C.png", "各组相对 C 组的差值", "消融代价，按百分点计，正值更好"),
        ("fig3_live_by_type.png", "题型 × 组的热力图", "定位哪类题被消融拖累"),
        ("fig4_mock_vs_live.png", "mock 与 live 对照", "同一代码路径、两种生成后端"),
        ("fig5_live_verify.png", "C 组校验链路", "检出 → 修正 → 拒答 → 残留"),
        ("fig6_live_question_dist.png", "逐题分布", "均值之外的离散度与 0/满分结构"),
        ("fig7_live_gate_sensitivity.png", "门控分档的实际分辨率", "每档题数与真实引用错误率"),
    ]
    out = []
    for name, title, note in spec:
        if os.path.exists(os.path.join(FIGURES_DIR, name)):
            out.append({"src": name, "title": title, "note": note})
    return out


# ------------------------------------------------------- 预警工作台（业务口径）
_desk_cache = {"key": None, "rows": None, "by_sid": None, "info": None}


def desk_rules(s):
    """逐条判断 6 条规则是否命中，并给出实际生效条款（最严重优先）。"""
    gpa = float(s.get("gpa") or 0)
    ab = float(s.get("absence_rate") or 0)
    fc = int(s.get("failed_courses") or 0)
    fcr = int(s.get("failed_credits") or 0)
    bad_trend = s.get("trend") == "declining"
    orange = fc == 1 and fcr >= 6
    hits = {
        "R1": fc >= 2,
        "R2": gpa < 2.5 and ab > 0.20 and not orange,
        "R3": orange,
        "R4": gpa < 2.5 and (ab > 0.10 or bad_trend),
        "R5": gpa < 3.0 and (ab > 0.10 or bad_trend),
    }
    basis = next((k for k, _, _ in RULE_SPEC if hits.get(k)), "R6")
    hits["R6"] = basis == "R6"
    return basis, [{"key": k, "level": lv, "text": t, "hit": bool(hits.get(k))}
                   for k, lv, t in RULE_SPEC]


def desk():
    """全量学生档案 + 规则复算等级，按文件 mtime 缓存（4424 人判级一次约几十毫秒）。"""
    key = stat_key(STUDENTS_JSON)
    if _desk_cache["key"] == key and _desk_cache["rows"] is not None:
        return _desk_cache

    try:
        with open(STUDENTS_JSON, encoding="utf-8") as f:
            raw = json.load(f).get("students") or {}
    except (OSError, ValueError):
        raw = {}

    rows, by_sid = [], {}
    for sid, s in raw.items():
        level = classify_profile(s)
        by_sid[sid] = s
        rows.append({
            "sid": sid,
            "level": level,
            "gpa": round(float(s.get("gpa") or 0), 2),
            "failed_courses": int(s.get("failed_courses") or 0),
            "failed_credits": int(s.get("failed_credits") or 0),
            "absence": round(100.0 * float(s.get("absence_rate") or 0), 1),
            "trend": s.get("trend"),
            "major": s.get("major") or "—",
            "dataset_level": s.get("dataset_level"),
        })
    # 严重度优先；同级内挂科多的在前，再按绩点从低到高
    rows.sort(key=lambda r: (LEVEL_ORDER.index(r["level"]), -r["failed_courses"],
                             r["gpa"], r["sid"]))

    counts = Counter(r["level"] for r in rows)
    agree = sum(1 for r in rows if r["level"] == by_sid[r["sid"]].get("dataset_level"))
    total = len(rows) or 1
    info = {
        "total": len(rows),
        "agree": agree,
        "agree_pct": pct(agree, len(rows)),
        "by_level": [{"code": c, "cn": LEVEL_CN[c], "label": WARNING_LEVELS[c],
                      "color": LEVEL_COLORS[c], "n": counts.get(c, 0),
                      "pct": pct(counts.get(c, 0), total)} for c in LEVEL_ORDER],
        "majors": [(m, n) for m, n in Counter(r["major"] for r in rows).most_common()],
    }
    _desk_cache.update(key=key, rows=rows, by_sid=by_sid, info=info)
    return _desk_cache


def desk_filter(rows, level="", major="", q=""):
    out = rows
    if level:
        out = [r for r in out if r["level"] == level]
    if major:
        out = [r for r in out if r["major"] == major]
    if q:
        ql = q.lower()
        out = [r for r in out if ql in r["sid"].lower() or ql in str(r["major"]).lower()]
    return out
