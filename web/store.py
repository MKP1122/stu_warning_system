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
from rules import engine as rule_engine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results", "rag")
METRICS_CSV = os.path.join(RESULTS, "metrics.csv")
REVIEW_MATRIX = os.path.join(ROOT, "results", "review", "matrix.csv")
RUNS_DIR = os.path.join(RESULTS, "runs")
FIGURES_DIR = os.path.join(ROOT, "results", "figures", "live")
STUDENTS_JSON = os.path.join(ROOT, "data", "students_real.json")
DATASETS_DIR = os.path.join(ROOT, "data", "datasets")
DATASETS_INDEX = os.path.join(DATASETS_DIR, "index.json")

DEFAULT_MODE = "C"
DEFAULT_GROUP = "C"

#: 六类题的中文短名（只用于页面标签，不改任何口径）
TYPE_LABEL = {"A": "画像事实", "B": "规则查询", "C": "多跳判定",
              "D": "边界对比", "E": "跨语言", "F": "反事实"}

#: 语料类型的中文短名
DOC_LABEL = {"profile": "学生画像", "rule": "制度条款", "case": "判级案例",
             "program": "培养方案", "noise": "噪声"}

#: 判级规则清单与处置建议直接取自规则集（rules/default.rules.json）。
#: 每次渲染现读（规则集按 mtime 缓存），运行中改 JSON 不必重启服务。
def rule_rows():
    return [(r["id"], r["level"], r["text"]) for r in rule_engine.rule_spec()]


def advice_map():
    return rule_engine.advice()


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


_corpus_cache = {}
_qa_cache = {}
_meta_cache = {}
_review_cache = {}


def dataset_asset(dataset_id, name):
    """数据集本地产物路径；没有该产物就返回 None，由调用方回落全局基线。"""
    if not dataset_id:
        return None
    path = os.path.join(DATASETS_DIR, dataset_id, name)
    return path if os.path.exists(path) else None


def corpus_path(dataset_id=None):
    return dataset_asset(dataset_id, "corpus.json") or CORPUS_PATH


def qa_path(dataset_id=None):
    return dataset_asset(dataset_id, "qa.json") or QA_PATH


def docs(dataset_id=None):
    path = corpus_path(dataset_id)
    key = stat_key(path)
    cache = _corpus_cache.get(path)
    if cache is None or cache["key"] != key:
        cache = {"key": key, "docs": load_corpus(path)["docs"]}
        _corpus_cache[path] = cache
    return cache["docs"]


def items(dataset_id=None):
    path = qa_path(dataset_id)
    key = stat_key(path)
    cache = _qa_cache.get(path)
    if cache is None or cache["key"] != key:
        cache = {"key": key, "items": load_qa(path)["items"]}
        _qa_cache[path] = cache
    return cache["items"]


def review_matrix():
    """谱系基线（S / N）并表：只取 results/review/matrix.csv 里属于两条谱系的行。

    matrix.csv 同时并了七组消融，它们的 paradigm 是 llm / rag；
    谱系基线的 paradigm 只有 symbolic / neural 两种，据此过滤。
    """
    key = stat_key(REVIEW_MATRIX)
    cache = _review_cache.get(REVIEW_MATRIX)
    if cache is None or cache["key"] != key:
        rows = []
        try:
            with open(REVIEW_MATRIX, encoding="utf-8-sig") as f:
                rows = [r for r in csv.DictReader(f)
                        if (r.get("paradigm") or "").strip() in ("symbolic", "neural")]
        except (OSError, ValueError):
            rows = []
        cache = {"key": key, "rows": rows}
        _review_cache[REVIEW_MATRIX] = cache
    return cache["rows"]


def students_count():
    try:
        with open(STUDENTS_JSON, encoding="utf-8") as f:
            return len(json.load(f).get("students") or {})
    except (OSError, ValueError):
        return 0


# -------------------------------------------------------------------- 概览
def meta(dataset_id=None):
    """语料 / 题库概览；dataset_id 有本地产物时算这一份，否则回落全局基线。"""
    cpath, qpath = corpus_path(dataset_id), qa_path(dataset_id)
    key = tuple([cpath, qpath] + list(stat_key(cpath, qpath)))
    cached = _meta_cache.get((cpath, qpath))
    if cached is not None and cached["key"] == key:
        return cached["value"]

    all_docs = docs(dataset_id)
    all_items = items(dataset_id)

    by_type = Counter(d["type"] for d in all_docs)
    by_topic = Counter(d.get("topic") or "—" for d in all_docs)
    by_lang = Counter(d.get("lang") or "—" for d in all_docs)
    by_ver = Counter(d.get("version") or "—" for d in all_docs)
    clean = sum(1 for d in all_docs if not d.get("noise"))
    noise = len(all_docs) - clean
    alias = 0
    try:
        alias = len(load_corpus(cpath).get("alias_index") or {})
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
        "students": students_count() if not dataset_id else desk(dataset_id)["info"]["total"],
        "dataset": dataset_id or "",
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
    _meta_cache[(cpath, qpath)] = {"key": key, "value": value}
    return value


def doc_ref_counts(dataset_id=None):
    """每个片段在题库里被当作 gold 文档引用的次数。"""
    out = Counter()
    for it in items(dataset_id):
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
#: 判级要用的字段；全表都没有才算出「缺失」，避免个别空值被误报
_LEVEL_NEED = ("gpa", "failed_courses", "failed_credits", "absence_rate", "trend")


def datasets():
    """索引里的数据集清单；文件不存在的也列出来，标 exists=False。"""
    try:
        with open(DATASETS_INDEX, encoding="utf-8") as f:
            idx = json.load(f)
    except (OSError, ValueError):
        return []
    out = []
    for d in idx.get("datasets") or []:
        item = dict(d)
        item["exists"] = os.path.exists(os.path.join(ROOT, d.get("path") or ""))
        out.append(item)
    return out


def default_dataset_id():
    try:
        with open(DATASETS_INDEX, encoding="utf-8") as f:
            idx = json.load(f)
    except (OSError, ValueError):
        return "uci697"
    return idx.get("default") or ((idx.get("datasets") or [{}])[0].get("id")) or "uci697"


def dataset_options():
    """语料页的数据集下拉：只列真实存在的数据集，并标出产物来源。"""
    default_id = default_dataset_id()
    out = []
    for d in datasets():
        if not d.get("exists"):
            continue
        out.append({"id": d["id"], "name": d.get("name") or d["id"],
                    "has_local": bool(dataset_asset(d["id"], "corpus.json")),
                    "is_default": d["id"] == default_id})
    return out


def dataset(dataset_id=None):
    """按 id 取数据集元信息；指定的不存在就回落默认，不抛异常。"""
    all_ds = datasets()
    want = dataset_id or default_dataset_id()
    hit = next((d for d in all_ds if d.get("id") == want and d.get("exists")), None)
    if hit is None:
        hit = next((d for d in all_ds if d.get("exists")), None)
    if hit is None:
        return {"id": "uci697", "name": "UCI #697 · 内置基线",
                "path": "data/students_real.json", "source": "",
                "exists": os.path.exists(STUDENTS_JSON), "fallback": True}
    return hit


_desk_cache = {}


#: 缺字段时的兜底等级：既不判红也不判正常，单列一档交给人工补数据
UNKNOWN_LEVEL = {"code": "UNKNOWN", "cn": "待补", "label": "数据不足，无法判级",
                 "color": "#8b95a7"}
LEVEL_META = dict((c, {"code": c, "cn": LEVEL_CN[c], "label": WARNING_LEVELS[c],
                       "color": LEVEL_COLORS[c]}) for c in LEVEL_ORDER)
LEVEL_META["UNKNOWN"] = dict(UNKNOWN_LEVEL)
_LEVEL_ORDER = {c: i for i, c in enumerate(list(LEVEL_ORDER) + ["UNKNOWN"])}


def desk_rules(s):
    """逐条给出规则状态；真值与「因缺字段判不了」都来自规则集。"""
    res = rule_engine.evaluate(s)
    basis = res["basis"]
    out = []
    for r in rule_engine.rule_spec():
        rid = r["id"]
        if rid in (res.get("undecidable") or []):
            state = "unknown"
        elif res["hits"].get(rid):
            state = "hit"
        else:
            state = "miss"
        out.append({"key": rid, "level": r["level"], "text": r["text"], "state": state})
    return basis, out


def missing_of(s):
    """该学生缺哪些判级字段（整表缺列与个别空值都算）。"""
    return [f for f in _LEVEL_NEED if (s or {}).get(f) in (None, "")]


def level_of(s):
    """复算等级；判不了（缺字段且缺的是更严重条款要用的）就返回 UNKNOWN，不按 0 兜底。"""
    return rule_engine.evaluate(s)["level"] or "UNKNOWN"


def desk(dataset_id=None):
    """某数据集的全量档案 + 规则复算等级，按 dataset_id + mtime 缓存。

    不传 dataset_id 时用索引里的默认数据集，行为与改造前一致。
    """
    ds = dataset(dataset_id)
    path = os.path.join(ROOT, ds.get("path") or "")
    key = tuple([ds["id"]] + list(stat_key(path)))
    cached = _desk_cache.get(ds["id"])
    if cached and cached["key"] == key and cached["rows"] is not None:
        return cached

    raw, meta = {}, {}
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, list):          # 也接受裸记录数组：[{sid, gpa, ...}, ...]
            payload = {"students": {r.get("sid"): r for r in payload if r.get("sid")}}
        raw = payload.get("students") or {}
        meta = payload.get("meta") or {}
    except (OSError, ValueError):
        pass

    rows, by_sid = [], {}
    for sid, s in raw.items():
        level = level_of(s)
        by_sid[sid] = s
        # 缺值保留 None（页面显示 —），不用 0 冒充真实数据
        gpa = None if s.get("gpa") in (None, "") else round(float(s["gpa"]), 2)
        fc = None if s.get("failed_courses") in (None, "") else int(s["failed_courses"])
        fcr = None if s.get("failed_credits") in (None, "") else int(s["failed_credits"])
        ab = None if s.get("absence_rate") in (None, "") else round(100.0 * float(s["absence_rate"]), 1)
        rows.append({
            "sid": sid,
            "level": level,
            "gpa": gpa,
            "failed_courses": fc,
            "failed_credits": fcr,
            "absence": ab,
            "trend": s.get("trend"),
            "major": s.get("major") or "—",
            "dataset_level": s.get("dataset_level"),
            "missing": missing_of(s),
        })
    # 严重度优先；同级内挂科多的在前，再按绩点从低到高；待补数据的排最后
    rows.sort(key=lambda r: (
        _LEVEL_ORDER.get(r["level"], 9),
        r["failed_courses"] is None, -(r["failed_courses"] or 0),   # 缺值只影响排序位次
        r["gpa"] is None, r["gpa"] if r["gpa"] is not None else 0.0,
        r["sid"]))

    counts = Counter(r["level"] for r in rows)
    # 判级字段是整体缺失还是个别空值，只看「全表都没有」才算缺
    missing = [f for f in _LEVEL_NEED
               if raw and all(s.get(f) in (None, "") for s in raw.values())]
    has_label = any(s.get("dataset_level") for s in raw.values())
    agree = sum(1 for r in rows if r["level"] == by_sid[r["sid"]].get("dataset_level")) \
        if has_label else None
    total = len(rows) or 1
    info = {
        "id": ds["id"],
        "name": ds.get("name") or ds["id"],
        "source": ds.get("source") or "",
        "imported_at": meta.get("imported_at") or ds.get("imported_at"),
        "total": len(rows),
        "agree": agree,
        "agree_pct": pct(agree, len(rows)) if agree is not None else None,
        "missing_fields": missing,
        "fallback": bool(ds.get("fallback")),
        "by_level": [dict(LEVEL_META[c], n=counts.get(c, 0), pct=pct(counts.get(c, 0), total))
                     for c in list(LEVEL_ORDER) + ["UNKNOWN"] if c != "UNKNOWN" or counts.get(c)],
        "unknown_n": counts.get("UNKNOWN", 0),
        "majors": [(m, n) for m, n in Counter(r["major"] for r in rows).most_common()],
    }
    cache = {"key": key, "rows": rows, "by_sid": by_sid, "info": info}
    _desk_cache[ds["id"]] = cache
    return cache


def desk_filter(rows, level="", major="", q=""):
    out = rows
    if level:
        out = [r for r in out if r["level"] == level]
    if major:
        out = [r for r in out if r["major"] == major]
    if q:
        ql = q.lower()
        out = [r for r in out if ql in r["sid"].lower()]
    return out
