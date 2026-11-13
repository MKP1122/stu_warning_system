# -*- coding: utf-8 -*-
"""
学业预警系统 - Flask Web UI
三种推理方法：
  ① 归结演绎推理（确定性）—— 一阶谓词逻辑 + 归结原理
  ② D-S 证据理论（不确定性）—— 多源证据融合
  ③ 贝叶斯网络（不确定性）—— 朴素贝叶斯后验推断
数据：4424 名真实学生（data/students_real.json，来源与字段口径见 /dataset 页）。

性能约定（4424 人规模下必须遵守）：
  • 启动时只预计算「等级」：规则档位 + D-S 判决 + BN 判决，各一次（约 1~2 秒）；
  • 归结证明 / D-S 证据明细 / BN 似然贡献只在学生详情页按需计算，LRU 缓存；
  • 列表页分页（默认 50/页）+ 等级 / 专业 / 关键字筛选，绝不全量渲染。
"""
import functools
import math
import os
import threading
from collections import Counter

from flask import (Flask, abort, render_template, jsonify,
                   send_from_directory, request)

from eval import deliverables as D
from data.students import DATASET_META, STUDENTS
from data.warnings import (LEVEL_CN, LEVEL_COLORS, LEVEL_ORDER,
                           LEVEL_SEVERITY, WARNING_LEVELS)
import bayesian_network as BN
import resolution_engine as RES
import uncertainty_reasoning as DS

app = Flask(__name__)

PER_PAGE = 50

# --------------------------------------------------------------------------
# 启动时一次性预计算（只算等级，不算证明 / 证据明细）
# --------------------------------------------------------------------------
RULE_LEVELS = {sid: RES.classify_profile(s) for sid, s in STUDENTS.items()}
DS_LEVELS = {sid: DS.infer_one(s, sid)["level"] for sid, s in STUDENTS.items()}
BN_PRIOR, BN_LIKELIHOOD, BN_N = BN.learn_parameters(BN.BAYESIAN_TRAINING_RECORDS)
BN_LEVELS = {sid: BN.infer_one(s, BN_PRIOR, BN_LIKELIHOOD, n=BN_N, sid=sid)["level"]
             for sid, s in STUDENTS.items()}

TOTAL = len(STUDENTS)
MAJOR_NAMES = sorted({s["major"] for s in STUDENTS.values()})

# 稳定排序：先按最严重等级、再按绩点、最后按学号
_SORTED_SIDS = sorted(
    STUDENTS,
    key=lambda sid: (-LEVEL_SEVERITY[RULE_LEVELS[sid]], STUDENTS[sid]["gpa"], sid))

_DIVERGENT = [sid for sid in _SORTED_SIDS
              if not (RULE_LEVELS[sid] == DS_LEVELS[sid] == BN_LEVELS[sid])]
_CONSISTENT3 = TOTAL - len(_DIVERGENT)


def _crosstab():
    """本项目规则 × 数据集自带标注 的 5×5 混淆矩阵。"""
    table = {a: {b: 0 for b in LEVEL_ORDER} for a in LEVEL_ORDER}
    for sid, s in STUDENTS.items():
        table[RULE_LEVELS[sid]][s["dataset_level"]] += 1
    return table


CROSSTAB = _crosstab()
CROSSTAB_AGREEMENT = round(
    sum(CROSSTAB[lvl][lvl] for lvl in LEVEL_ORDER) / TOTAL * 100, 1)


def _outcome_by_rule():
    """本项目红色预警 vs 真实结局：校验「预警越高、辍学率越高」。"""
    out = {}
    for lvl in LEVEL_ORDER:
        sids = [sid for sid in STUDENTS if RULE_LEVELS[sid] == lvl]
        dropout = sum(1 for sid in sids if STUDENTS[sid]["outcome"] == "辍学")
        out[lvl] = {"n": len(sids), "dropout": dropout,
                    "rate": round(dropout / len(sids) * 100, 1) if sids else 0.0}
    return out


OUTCOME_BY_RULE = _outcome_by_rule()


def _level_counts(mapping):
    c = Counter(mapping.values())
    return {lvl: c.get(lvl, 0) for lvl in LEVEL_ORDER}


# --------------------------------------------------------------------------
# 分页与行组装
# --------------------------------------------------------------------------
def _paginate(sids, page, per=PER_PAGE):
    pages = max(1, math.ceil(len(sids) / per))
    page = min(max(1, page), pages)
    start = (page - 1) * per
    return sids[start:start + per], page, pages, len(sids)


def _filter_sids(level="", major="", q=""):
    sids = _SORTED_SIDS
    if level:
        sids = [sid for sid in sids if RULE_LEVELS[sid] == level]
    if major:
        sids = [sid for sid in sids if STUDENTS[sid]["major"] == major]
    if q:
        ql = q.strip().lower()
        sids = [sid for sid in sids
                if ql in sid.lower()
                or ql in STUDENTS[sid]["name"].lower()
                or ql in STUDENTS[sid]["major"].lower()]
    return sids


def _row(sid):
    s = STUDENTS[sid]
    return {
        "sid": sid,
        "name": s["name"],
        "major": s["major"],
        "gpa": s["gpa"],
        "absence_rate": s["absence_rate"],
        "failed_courses": s["failed_courses"],
        "res_level": RULE_LEVELS[sid],
        "ds_level": DS_LEVELS[sid],
        "bn_level": BN_LEVELS[sid],
        "dataset_level": s["dataset_level"],
        "dataset_level_raw": s["dataset_level_raw"],
        "outcome": s["outcome"],
        "res_color": LEVEL_COLORS[RULE_LEVELS[sid]],
        "ds_color": LEVEL_COLORS[DS_LEVELS[sid]],
        "bn_color": LEVEL_COLORS[BN_LEVELS[sid]],
    }


# --------------------------------------------------------------------------
# 总览
# --------------------------------------------------------------------------
@app.route("/")
def dashboard():
    page = request.args.get("page", 1, type=int)
    level = request.args.get("level", "")
    major = request.args.get("major", "")
    q = request.args.get("q", "")

    sids = _filter_sids(level, major, q)
    page_sids, page, pages, matched = _paginate(sids, page)
    students = [_row(sid) for sid in page_sids]
    divergences = [_row(sid) for sid in _DIVERGENT[:12]]

    return render_template(
        "dashboard.html",
        count=_level_counts(RULE_LEVELS), total=TOTAL,
        consistent3=_CONSISTENT3,
        consistency3=round(_CONSISTENT3 / TOTAL * 100, 1) if TOTAL else 0,
        divergences=divergences, divergence_n=len(_DIVERGENT),
        students=students,
        page=page, pages=pages, matched=matched,
        level=level, major=major, q=q, major_names=MAJOR_NAMES,
        dataset_meta=DATASET_META,
        level_colors=LEVEL_COLORS, warning_levels=WARNING_LEVELS,
        level_order=LEVEL_ORDER, level_cn=LEVEL_CN)


@app.route("/student/<sid>")
def student_detail(sid):
    if sid not in STUDENTS:
        return "学生不存在", 404
    s = STUDENTS[sid]
    res, ds, bn = _detail(sid)
    return render_template("student_detail.html",
                           sid=sid, student=s,
                           res=res, ds=ds, bn=bn,
                           rule_level=RULE_LEVELS[sid],
                           ds_level=DS_LEVELS[sid],
                           bn_level=BN_LEVELS[sid],
                           res_color=LEVEL_COLORS[RULE_LEVELS[sid]],
                           ds_color=LEVEL_COLORS[DS_LEVELS[sid]],
                           bn_color=LEVEL_COLORS[BN_LEVELS[sid]],
                           level_colors=LEVEL_COLORS,
                           warning_levels=WARNING_LEVELS,
                           level_order=LEVEL_ORDER, level_cn=LEVEL_CN)


@functools.lru_cache(maxsize=256)
def _detail(sid):
    """详情页按需计算：归结证明（含基础版对比）+ D-S 证据明细 + BN 贡献。"""
    s = STUDENTS[sid]
    res = RES.infer_student(sid)
    ds = DS.infer_one(s, sid)
    bn = BN.infer_one(s, BN_PRIOR, BN_LIKELIHOOD, n=BN_N, sid=sid)
    return res, ds, bn


@app.route("/compare")
def compare():
    page = request.args.get("page", 1, type=int)
    page_sids, page, pages, matched = _paginate(_SORTED_SIDS, page)
    rows = []
    for sid in page_sids:
        r = _row(sid)
        r["match"] = r["res_level"] == r["ds_level"] == r["bn_level"]
        rows.append(r)
    return render_template("compare.html",
                           rows=rows, total=TOTAL,
                           consistent3=_CONSISTENT3,
                           consistency3=round(_CONSISTENT3 / TOTAL * 100, 1),
                           page=page, pages=pages, matched=matched,
                           level_colors=LEVEL_COLORS,
                           warning_levels=WARNING_LEVELS,
                           level_order=LEVEL_ORDER, level_cn=LEVEL_CN)


# --------------------------------------------------------------------------
# 数据集页：来源、字段口径、两套口径的分布与交叉表
# --------------------------------------------------------------------------
@app.route("/dataset")
def dataset_page():
    return render_template(
        "dataset.html",
        meta=DATASET_META,
        dataset_counts=_level_counts({sid: s["dataset_level"] for sid, s in STUDENTS.items()}),
        rule_counts=_level_counts(RULE_LEVELS),
        ds_counts=_level_counts(DS_LEVELS),
        bn_counts=_level_counts(BN_LEVELS),
        crosstab=CROSSTAB,
        crosstab_agreement=CROSSTAB_AGREEMENT,
        outcome_by_rule=OUTCOME_BY_RULE,
        total=TOTAL,
        level_colors=LEVEL_COLORS, warning_levels=WARNING_LEVELS,
        level_order=LEVEL_ORDER, level_cn=LEVEL_CN)


@app.route("/api/proof/<sid>")
def api_proof(sid):
    """返回某学生归结证明树的节点+边，供前端 SVG 渲染"""
    if sid not in STUDENTS:
        return jsonify({"error": "not found"}), 404
    res, _ds, _bn = _detail(sid)
    tree = res.get("tree")
    if not tree:
        return jsonify({"nodes": [], "edges": []})
    return jsonify(RES.proof_to_graph(tree))


# --------------------------------------------------------------------------
# 知识图谱多跳推理搜索演示页
# 数据由 eval/deliverables.build_dashboard() 汇总，与 run_r6.collect_silent() 同源，
# 进程内缓存一次；本文件只加路由与模板，不改动任何推理 / 评价代码。
# --------------------------------------------------------------------------
_KG_LOCK = threading.Lock()


@app.route("/kg")
def kg_page():
    with _KG_LOCK:
        dashboard_data = D.build_dashboard()
    return render_template("kg.html", d=dashboard_data)


@app.route("/kg/case/<name>")
def kg_case(name):
    """返回 run_r7.py 生成的搜索树 SVG；文件名走白名单，杜绝路径穿越。"""
    allowed = {item[0] for item in D.SVG_CASES}
    if name not in allowed:
        abort(404)
    case_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "viz", "cases")
    return send_from_directory(case_dir, name, mimetype="image/svg+xml")


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
