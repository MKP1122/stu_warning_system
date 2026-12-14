# -*- coding: utf-8 -*-
"""JSON 数据接口：页面异步取，服务端只做筛选与序列化。"""
import time
from collections import Counter

import pipeline
from data.warnings import LEVEL_COLORS, WARNING_LEVELS
from flask import Blueprint, jsonify, request

from web import store
from web.context import LOCK, STATE, get_context

bp = Blueprint("api", __name__)


@bp.route("/api/health")
def health():
    return jsonify({
        "ok": True,
        "context_ready": STATE["ctx"] is not None,
        "source": "live" if STATE["live"] else "mock",
        "modes": [m["value"] for m in store.modes()],
    })


@bp.route("/api/stats")
def api_stats():
    return jsonify(store.meta(request.args.get("ds", "").strip() or None))


# ------------------------------------------------------------------ 工作台
@bp.route("/api/desk")
def api_desk():
    """名单接口：按等级 / 专业 / 关键词筛，返回计数与分页条目。"""
    try:
        limit = max(1, min(int(request.args.get("limit", 60)), 300))
        offset = max(0, int(request.args.get("offset", 0)))
    except ValueError:
        limit, offset = 60, 0
    rows = store.desk_filter(store.desk(request.args.get("ds", "").strip() or None)["rows"],
                             request.args.get("level", "").strip(),
                             request.args.get("major", "").strip(),
                             request.args.get("q", "").strip())
    return jsonify({
        "total": len(rows),
        "counts": dict(Counter(r["level"] for r in rows)),
        "rows": rows[offset:offset + limit],
    })


@bp.route("/api/desk/<sid>")
def api_desk_case(sid):
    """个案接口：画像 + 逐条规则命中情况 + 处置建议 + 数据集标注对照。"""
    cache = store.desk(request.args.get("ds", "").strip() or None)
    s = cache["by_sid"].get(sid) or cache["by_sid"].get(sid.upper())
    if s is None:
        return jsonify({"error": "学号不存在：%s" % sid}), 404

    level = store.level_of(s)
    basis, rules = store.desk_rules(s)
    meta = store.LEVEL_META.get(level) or store.LEVEL_META["UNKNOWN"]
    missing = store.missing_of(s)
    dataset_level = s.get("dataset_level")
    return jsonify({
        "sid": s.get("sid"),
        "level": level,
        "level_label": meta["label"],
        "color": meta["color"],
        "basis": basis,
        "rules": rules,
        "missing": missing,
        "advice": store.advice_map().get(level, "判级字段不全，先补齐数据再按等级处置。"
                                         if level == "UNKNOWN" else ""),
        "major": s.get("major"),
        "study_mode": s.get("study_mode"),
        "age": s.get("age"),
        "fees_paid": s.get("fees_paid"),
        "gpa": None if s.get("gpa") in (None, "") else round(float(s["gpa"]), 2),
        "failed_courses": s.get("failed_courses"),
        "failed_credits": s.get("failed_credits"),
        "failed_courses_total": s.get("failed_courses_total"),
        "absence": None if s.get("absence_rate") in (None, "")
        else round(100.0 * float(s["absence_rate"]), 1),
        "trend": s.get("trend"),
        "sem1_avg": s.get("sem1_avg"),
        "sem2_avg": s.get("sem2_avg"),
        "sem1_pass_rate": (round(100.0 * float(s["sem1_pass_rate"]), 1)
                           if s.get("sem1_pass_rate") is not None else None),
        "sem2_pass_rate": (round(100.0 * float(s["sem2_pass_rate"]), 1)
                           if s.get("sem2_pass_rate") is not None else None),
        "courses": s.get("courses") or {},
        "dataset": {
            "level": dataset_level,
            "label": WARNING_LEVELS.get(dataset_level, ""),
            "reason": s.get("dataset_reason"),
            "outcome": s.get("outcome"),
        },
        "agrees": level == dataset_level,
    })


# -------------------------------------------------------------------- 语料
@bp.route("/api/corpus")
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
    for d in store.docs(request.args.get("ds", "").strip() or None):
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
        "rows": [store.doc_brief(d) for d in rows[offset:offset + limit]],
        "offset": offset,
        "limit": limit,
    })


@bp.route("/api/corpus/<doc_id>")
def api_corpus_doc(doc_id):
    ds = request.args.get("ds", "").strip() or None
    doc = next((d for d in store.docs(ds) if d.get("doc_id") == doc_id), None)
    if doc is None:
        return jsonify({"error": "没有这个片段：%s" % doc_id}), 404
    out = dict(doc)
    out["noise"] = bool(doc.get("noise"))
    out["referenced_by"] = store.doc_ref_counts(ds).get(doc_id, 0)
    return jsonify(out)


# -------------------------------------------------------------------- 题库
@bp.route("/api/qa")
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
    for it in store.items(request.args.get("ds", "").strip() or None):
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


@bp.route("/api/qa/<qid>")
def api_qa_item(qid):
    it = next((x for x in store.items(request.args.get("ds", "").strip() or None)
               if x.get("id") == qid), None)
    if it is None:
        return jsonify({"error": "没有这道题：%s" % qid}), 404
    out = dict(it)
    out["type_label"] = store.TYPE_LABEL.get(it.get("type"), "")
    return jsonify(out)


# -------------------------------------------------------------------- 问答
@bp.route("/api/ask", methods=["POST"])
def api_ask():
    payload = request.get_json(silent=True) or {}
    question = (payload.get("question") or "").strip()
    mode = (payload.get("mode") or store.DEFAULT_MODE).strip()
    if not question:
        return jsonify({"error": "question 不能为空"}), 400
    if mode not in pipeline.MODE_SPEC:
        return jsonify({"error": "未知 mode：%s" % mode}), 400

    try:
        ctx = get_context()
    except Exception as exc:
        return jsonify({"error": "上下文初始化失败：%s" % exc}), 503

    started = time.perf_counter()
    with LOCK:                                    # mock 生成器带状态，串行化提问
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
    refs = [store.public_ref(d, scores.get(d.get("doc_id"))) for d in out.get("refs") or []]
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


# ------------------------------------------------------------ 评测与逐题
@bp.route("/api/metrics")
def api_metrics():
    data = store.read_metrics()
    data["mode_labels"] = {m["value"]: m["label"] for m in store.modes()}
    return jsonify(data)


@bp.route("/api/case/<qid>")
def api_case(qid):
    group = (request.args.get("group") or store.DEFAULT_GROUP).strip()
    if not group.replace("_", "").isalnum():
        return jsonify({"error": "group 不合法"}), 400
    run, name = store.read_run(group)
    if run is None:
        return jsonify({"error": "没有 %s 组的产物（先跑 experiments.py）" % group}), 404
    for row in run.get("rows") or []:
        if row.get("id") == qid:
            refs = [store.public_ref(d) for d in row.get("refs") or []]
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
