# -*- coding: utf-8 -*-
"""
第 7 步：页面（app.py + templates/ + static/）
==========================================================================
五个页面一个职责，共用 templates/base.html 的导航：

    GET  /                 概览：语料/题库构成、八步流水线、三条结论
    GET  /ask              问答：提问 + 回答 + 四源证据 + 引用片段
    GET  /corpus           语料：520 片段按类型/主题/语言/版本/噪声筛，看正文与三元组
    GET  /qa               题库：420 题按六类分组，看 gold 怎么由规则复算得出
    GET  /runs             评测：九组指标、九组开关对照、按题号回看

数据接口（页面异步取，服务端只注入计数与下拉项）

    POST /api/ask           {question, mode} → pipeline.answer()
    GET  /api/metrics       results/rag/metrics.csv → {columns, rows, updated}
    GET  /api/case/<qid>    某题的逐题明细（?group=C，默认 C 组）
    GET  /api/corpus        片段列表（?type=&topic=&lang=&version=&noise=&q=&limit=&offset=）
    GET  /api/corpus/<id>   单片段详情（含 fields / triples / aliases）
    GET  /api/qa            题目列表（?type=&split=&topic=&q=&limit=&offset=）
    GET  /api/qa/<qid>      单题详情（含 gold、doc_ids、题面画像）
    GET  /api/stats         计数与分布（概览页调试用）
    GET  /api/health        上下文是否已建、数据来源、mode 列表

三处刻意的取舍
--------------
1. **mock 生成器每次提问重置种子**。`MockGenerator` 内部是带状态的随机数，
   连问同一题会越问越不一样，页面演示会显得"时好时坏"。每问重建实例后，
   同一问题反复提问结果一致；live 模式不重置（真实模型的随机性本就该保留）。
2. **回答卡只下发片段的 title / text / 角标**。`fields` 里有整张画像的课程分数表，
   页面不需要，不下发；但 `/corpus` 是专门看语料的页面，那里下发完整字段。
   `doc_id` 本身是脱敏的 `P-<sha256[:10]>`，任何页面都不出现姓名。
3. **统计按文件 mtime 缓存**。语料/题库会被 `python -m data.corpus` 重写，
   缓存键带 mtime + size，重建后无需重启进程。
"""

import argparse
import csv
import json
import os
import threading
import time
from collections import Counter

from flask import Flask, jsonify, render_template, request

import pipeline
from data.corpus import CORPUS_PATH, load_corpus
from data.qa_rag import QA_PATH, load_qa

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results", "rag")
METRICS_CSV = os.path.join(RESULTS, "metrics.csv")
RUNS_DIR = os.path.join(RESULTS, "runs")
STUDENTS_JSON = os.path.join(ROOT, "data", "students_real.json")

DEFAULT_MODE = "C"
DEFAULT_GROUP = "C"

#: 六类题的中文短名（只用于页面标签，不改任何口径）
TYPE_LABEL = {"A": "画像事实", "B": "规则查询", "C": "多跳判定",
              "D": "边界对比", "E": "跨语言", "F": "反事实"}

#: 语料类型的中文短名
DOC_LABEL = {"profile": "学生画像", "rule": "制度条款", "case": "判级案例",
             "program": "培养方案", "noise": "噪声"}

app = Flask(__name__, static_folder="static", template_folder="templates")
app.json.ensure_ascii = False
# 演示页改样式时希望刷新就生效：Jinja 默认会缓存编译后的模板，非 debug 下
# 改了 html 不重启看不到，排查起来很费劲，这里直接打开自动重载。
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

_lock = threading.Lock()
_state = {"ctx": None, "live": False, "error": None}


# ---------------------------------------------------------------- 懒建上下文
def get_context():
    """第一次提问时才建索引（约 2~3 秒），导入 app 不触发任何重活。"""
    with _lock:
        if _state["ctx"] is not None:
            return _state["ctx"]
        if _state["error"]:
            raise RuntimeError(_state["error"])
        try:
            _state["ctx"] = pipeline.Context(seed=7, live=_state["live"])
        except Exception as exc:                     # 配置缺失时保留原因，不静默退化
            _state["error"] = "%s: %s" % (exc.__class__.__name__, exc)
            raise
        return _state["ctx"]


# ------------------------------------------------------------ 数据（带缓存）
_corpus_cache = {"key": None, "docs": None}
_qa_cache = {"key": None, "items": None}
_meta_cache = {"key": None, "value": None}


def _stat_key(*paths):
    out = []
    for p in paths:
        try:
            st = os.stat(p)
            out.extend([st.st_mtime, st.st_size])
        except OSError:
            out.extend([0, 0])
    return tuple(out)


def _docs():
    key = _stat_key(CORPUS_PATH)
    if _corpus_cache["key"] != key:
        _corpus_cache["docs"] = load_corpus()["docs"]
        _corpus_cache["key"] = key
    return _corpus_cache["docs"]


def _items():
    key = _stat_key(QA_PATH)
    if _qa_cache["key"] != key:
        _qa_cache["items"] = load_qa()["items"]
        _qa_cache["key"] = key
    return _qa_cache["items"]


def _students_count():
    try:
        with open(STUDENTS_JSON, encoding="utf-8") as f:
            return len(json.load(f).get("students") or {})
    except (OSError, ValueError):
        return 0


def _pct(n, top):
    return round(100.0 * n / top, 1) if top else 0.0


def _meta():
    key = _stat_key(CORPUS_PATH, QA_PATH)
    if _meta_cache["key"] == key and _meta_cache["value"] is not None:
        return _meta_cache["value"]

    docs = _docs()
    items = _items()

    by_type = Counter(d["type"] for d in docs)
    by_topic = Counter(d.get("topic") or "—" for d in docs)
    by_lang = Counter(d.get("lang") or "—" for d in docs)
    by_ver = Counter(d.get("version") or "—" for d in docs)
    clean = sum(1 for d in docs if not d.get("noise"))
    noise = len(docs) - clean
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
                    "pct": _pct(by_type.get(k, 0), top_doc),
                    "key": k} for k, label, cls in order]

    by_qtype = Counter(it["type"] for it in items)
    qa_order = ["C", "F", "A", "B", "D", "E"]
    top_q = max(by_qtype.values()) if by_qtype else 1
    qa_dist = [{"label": "%s %s" % (t, TYPE_LABEL.get(t, "")), "n": by_qtype.get(t, 0),
                "cls": "dim" if t == "E" else "", "pct": _pct(by_qtype.get(t, 0), top_q),
                "key": t} for t in qa_order if by_qtype.get(t)]

    value = {
        "doc_count": len(docs),
        "item_count": len(items),
        "clean": clean,
        "noise": noise,
        "alias": alias,
        "students": _students_count(),
        "corpus_dist": corpus_dist,
        "qa_dist": qa_dist,
        "qa_types": [{"key": t, "label": TYPE_LABEL.get(t, ""), "n": by_qtype.get(t, 0)}
                     for t in sorted(by_qtype)],
        "qa_topics": dict(Counter(it.get("topic") or "—" for it in items).most_common()),
        "facets": {
            "type": dict(by_type.most_common()),
            "topic": dict(by_topic.most_common()),
            "lang": dict(by_lang.most_common()),
            "version": dict(by_ver.most_common()),
        },
    }
    _meta_cache.update(key=key, value=value)
    return value


def _doc_ref_counts():
    """每个片段在 420 题里被当作 gold 文档引用的次数。"""
    out = Counter()
    for it in _items():
        for doc_id in it.get("doc_ids") or []:
            out[doc_id] += 1
    return out


# ------------------------------------------------------------------ 序列化
def _public_ref(doc, score=None):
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


def _doc_brief(doc):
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


def _read_metrics():
    if not os.path.exists(METRICS_CSV):
        return {"columns": [], "rows": [], "updated": None}
    with open(METRICS_CSV, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    return {"columns": columns, "rows": rows,
            "updated": time.strftime("%Y-%m-%d %H:%M",
                                     time.localtime(os.path.getmtime(METRICS_CSV)))}


def _read_run(group):
    """按组读逐题明细；`_live` 后缀的文件优先，便于 live 跑完后直接能查。"""
    for name in ("%s_live.json" % group, "%s.json" % group):
        path = os.path.join(RUNS_DIR, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f), name
    return None, None


def _modes():
    """mode 列表从 MODE_SPEC 现取，页面不另写一份开关表。"""
    out = []
    for mode in ("A", "B", "C", "C1", "C2", "C3", "C4", "C5", "C6"):
        if mode not in pipeline.MODE_SPEC:
            continue
        label, step = pipeline.MODE_INFO.get(mode, (mode, 0))
        out.append({"value": mode, "label": label, "step": step})
    return out


def _mode_specs():
    """九组的完整开关表，评测页用它解释「九组只差在哪」。"""
    RETR = {"none": "不检索", "bm25": "BM25", "hybrid": "混合"}
    out = []
    for m in _modes():
        spec = pipeline.MODE_SPEC.get(m["value"]) or {}
        out.append({
            "value": m["value"], "label": m["label"],
            "retrieval": RETR.get(spec.get("retrieval"), spec.get("retrieval") or "—"),
            "rerank": bool(spec.get("rerank")),
            "gate": bool(spec.get("gate")),
            "check": bool(spec.get("check")),
            "dense": spec.get("dense") or "trained",
            "drop_version": bool(spec.get("drop_version")),
            # 原始值下发，中文标签交给模板判断，避免这里映射完模板再比一次图标
            "graph": spec.get("graph") or "astar",
        })
    return out


def _base(page, **extra):
    meta = _meta()
    ctx = {
        "page": page,
        "source": "live" if _state["live"] else "mock",
        "doc_count": meta["doc_count"],
        "item_count": meta["item_count"],
    }
    ctx.update(extra)
    return ctx


# -------------------------------------------------------------------- 页面
@app.route("/")
def overview():
    return render_template("overview.html", **_base("overview", stats=_meta()))


@app.route("/ask")
def ask_page():
    return render_template("ask.html", **_base(
        "ask",
        modes=_modes(),
        default_mode=DEFAULT_MODE,
        # 只有 mock 才自动跑首屏示例：live 下自动提问会直接烧真实 token
        auto_demo=not _state["live"],
        examples=[
            "《学生手册》规定的黄色预警判定条件是什么？",
            "学生 P-8fd4cdbc6a 为什么被判为黄色预警？",
            "What are the prerequisites of Machine Learning?",
            "其他条件相同（绩点 2.80、挂科学分 0、缺勤率 4%）时，挂科门数为 0 与 3 分别判什么等级？",
        ],
    ))


@app.route("/corpus")
def corpus_page():
    return render_template("corpus.html", **_base("corpus", stats=_meta()))


@app.route("/qa")
def qa_page():
    return render_template("qa.html", **_base("qa", stats=_meta()))


@app.route("/runs")
def runs_page():
    return render_template("runs.html", **_base(
        "runs", modes=_modes(), mode_specs=_mode_specs(), default_mode=DEFAULT_GROUP))


# -------------------------------------------------------------------- 接口
@app.route("/api/health")
def health():
    return jsonify({
        "ok": True,
        "context_ready": _state["ctx"] is not None,
        "source": "live" if _state["live"] else "mock",
        "modes": [m["value"] for m in _modes()],
    })


@app.route("/api/stats")
def api_stats():
    return jsonify(_meta())


@app.route("/api/corpus")
def api_corpus():
    try:
        limit = max(1, min(int(request.args.get("limit", 60)), 300))
        offset = max(0, int(request.args.get("offset", 0)))
    except ValueError:
        return jsonify({"error": "limit / offset 必须是整数"}), 400

    f_type = (request.args.get("type") or "").strip()
    f_topic = (request.args.get("topic") or "").strip()
    f_lang = (request.args.get("lang") or "").strip()
    f_ver = (request.args.get("version") or "").strip()
    f_noise = (request.args.get("noise") or "").strip()
    f_q = (request.args.get("q") or "").strip().lower()

    rows = []
    for d in _docs():
        if f_type and d.get("type") != f_type:
            continue
        if f_topic and (d.get("topic") or "") != f_topic:
            continue
        if f_lang and (d.get("lang") or "") != f_lang:
            continue
        if f_ver and (d.get("version") or "") != f_ver:
            continue
        if f_noise in ("0", "1") and bool(d.get("noise")) != (f_noise == "1"):
            continue
        if f_q:
            blob = ("%s %s %s" % (d.get("title") or "", d.get("text") or "",
                                  " ".join(d.get("aliases") or []))).lower()
            if f_q not in blob:
                continue
        rows.append(d)

    return jsonify({
        "total": len(rows),
        "rows": [_doc_brief(d) for d in rows[offset:offset + limit]],
        "offset": offset,
        "limit": limit,
    })


@app.route("/api/corpus/<doc_id>")
def api_corpus_doc(doc_id):
    doc = next((d for d in _docs() if d.get("doc_id") == doc_id), None)
    if doc is None:
        return jsonify({"error": "没有这个片段：%s" % doc_id}), 404
    out = dict(doc)
    out["noise"] = bool(doc.get("noise"))
    out["referenced_by"] = _doc_ref_counts().get(doc_id, 0)
    return jsonify(out)


@app.route("/api/qa")
def api_qa():
    try:
        limit = max(1, min(int(request.args.get("limit", 120)), 420))
        offset = max(0, int(request.args.get("offset", 0)))
    except ValueError:
        return jsonify({"error": "limit / offset 必须是整数"}), 400

    f_type = (request.args.get("type") or "").strip()
    f_split = (request.args.get("split") or "").strip()
    f_topic = (request.args.get("topic") or "").strip()
    f_q = (request.args.get("q") or "").strip().lower()

    rows = []
    for it in _items():
        if f_type and it.get("type") != f_type:
            continue
        if f_split and it.get("split") != f_split:
            continue
        if f_topic and (it.get("topic") or "") != f_topic:
            continue
        if f_q and f_q not in ("%s %s" % (it.get("id", ""), it.get("question", ""))).lower():
            continue
        rows.append(it)

    # 列表不下发 answer / gold，减小体积也避免在列表里先看答案
    return jsonify({
        "total": len(rows),
        "rows": [{"id": it.get("id"), "type": it.get("type"), "split": it.get("split"),
                  "topic": it.get("topic"), "question": it.get("question"),
                  "lang": it.get("lang")} for it in rows[offset:offset + limit]],
        "offset": offset,
        "limit": limit,
    })


@app.route("/api/qa/<qid>")
def api_qa_item(qid):
    it = next((x for x in _items() if x.get("id") == qid), None)
    if it is None:
        return jsonify({"error": "没有这道题：%s" % qid}), 404
    out = dict(it)
    out["type_label"] = TYPE_LABEL.get(it.get("type"), "")
    return jsonify(out)


@app.route("/api/ask", methods=["POST"])
def api_ask():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    mode = (payload.get("mode") or DEFAULT_MODE).strip()
    if not question:
        return jsonify({"error": "question 不能为空"}), 400
    if mode not in pipeline.MODE_SPEC:
        return jsonify({"error": "未知 mode：%s" % mode}), 400

    try:
        ctx = get_context()
    except Exception as exc:
        return jsonify({"error": "上下文初始化失败：%s" % exc}), 503

    started = time.perf_counter()
    with _lock:                                  # mock 生成器带状态，串行化提问
        if not ctx.live:
            # 同一问题反复问要给同一份答案：整台页面共用一个种子
            from llm.generator import MockGenerator
            ctx.generator = MockGenerator(seed=7, inject_rate=0.15)
        try:
            out = pipeline.answer(question, mode, ctx)
        except Exception as exc:
            return jsonify({"error": "%s: %s" % (exc.__class__.__name__, exc)}), 500
    elapsed = (time.perf_counter() - started) * 1000.0

    scores = {r.get("doc_id"): r.get("score") for r in (out.get("ranked") or [])}
    refs = [_public_ref(d, scores.get(d.get("doc_id"))) for d in out.get("refs") or []]
    gate = out.get("gate") or {}
    bet = gate.get("pignistic") or {}
    spec = pipeline.MODE_SPEC.get(mode) or {}

    return jsonify({
        "question": question,
        "mode": mode,
        "mode_label": pipeline.MODE_INFO.get(mode, (mode, 0))[0],
        "source": ctx.source,
        "answer": out.get("answer"),
        "cited": out.get("cited") or [],
        "refs": refs,
        "switches": {
            "retrieval": spec.get("retrieval"),
            "rerank": bool(spec.get("rerank")),
            "gate": bool(spec.get("gate")),
            "check": bool(spec.get("check")),
        },
        "gate": {
            "decision": gate.get("decision"),
            "K": gate.get("K"),
            "OK": bet.get("OK"),
            "SUSPECT": bet.get("SUSPECT"),
            "BAD": bet.get("BAD"),
            "force_check": gate.get("force_check"),
            "refuse": gate.get("refuse"),
            "sources": gate.get("sources") or [],
        },
        "bn_prob": out.get("bn_prob"),
        "term_coverage": out.get("term_coverage"),
        "halluc_score": out.get("halluc_score"),
        "injection": out.get("injection"),
        "flags": {
            "refused": bool(out.get("refused")),
            "revised": bool(out.get("revised")),
            "is_halluc": bool(out.get("is_halluc")),
            "residual": bool(out.get("residual")),
            "detected": bool(out.get("detected")),
            "detected_final": bool(out.get("detected_final")),
        },
        "intent": out.get("intent") or {},
        "latency_ms": round(elapsed, 1),
        "usage": ctx.usage_line(),
    })


@app.route("/api/metrics")
def api_metrics():
    data = _read_metrics()
    data["mode_labels"] = {m["value"]: m["label"] for m in _modes()}
    return jsonify(data)


@app.route("/api/case/<qid>")
def api_case(qid):
    group = (request.args.get("group") or DEFAULT_GROUP).strip()
    if not group.replace("_", "").isalnum():
        return jsonify({"error": "group 不合法"}), 400
    run, name = _read_run(group)
    if run is None:
        return jsonify({"error": "没有 %s 组的产物（先跑 experiments.py）" % group}), 404
    for row in run.get("rows") or []:
        if row.get("id") == qid:
            refs = [_public_ref(d) for d in row.get("refs") or []]
            gate = row.get("gate") or {}
            bet = gate.get("pignistic") or {}
            return jsonify({
                "group": group,
                "file": name,
                "id": row.get("id"),
                "type": row.get("type"),
                "split": row.get("split"),
                "question": row.get("question"),
                "answer": row.get("answer"),
                "gold_answer": row.get("gold_answer"),
                "gold_docs": row.get("gold_docs") or [],
                "refs": refs,
                "gate": {"decision": gate.get("decision"), "K": gate.get("K"),
                         "OK": bet.get("OK"), "SUSPECT": bet.get("SUSPECT")},
                "bn_prob": row.get("bn_prob"),
                "term_coverage": row.get("term_coverage"),
                "injection": row.get("injection"),
                "flags": {k: bool(row.get(k)) for k in
                          ("refused", "revised", "is_halluc", "residual",
                           "detected", "detected_final")},
            })
    return jsonify({"error": "在 %s 里没找到 %s" % (name, qid)}), 404


def main(argv=None):
    parser = argparse.ArgumentParser(description="第 7 步页面（Flask）")
    parser.add_argument("--live", action="store_true",
                        help="用真实模型回答；缺配置直接报错退出，不退回 mock")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    _state["live"] = bool(args.live)
    if args.live:
        get_context()                 # 启动即验证配置，失败在此刻就退出
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
