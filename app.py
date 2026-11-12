# -*- coding: utf-8 -*-
"""
学业预警系统 - Flask Web UI
复用现有推理模块（resolution_engine / uncertainty_reasoning / bayesian_network），只读展示。
三种推理方法：
  ① 归结演绎推理（确定性）—— 一阶谓词逻辑 + 归结原理
  ② D-S 证据理论（不确定性）—— 多源证据融合
  ③ 贝叶斯网络（不确定性）—— 朴素贝叶斯后验推断
本文件不改动任何核心算法，仅做聚合展示。
"""
import io
import os
import contextlib
import threading
from flask import (Flask, abort, render_template, jsonify,
                   send_from_directory)

from eval import deliverables as D
from data.students import STUDENTS
from data.warnings import (LEVEL_CN, LEVEL_COLORS, LEVEL_ORDER,
                           WARNING_LEVELS)
from resolution_engine import run_resolution_inference, proof_to_graph
from uncertainty_reasoning import run_ds_inference
from bayesian_network import run_bn_inference

app = Flask(__name__)

# 预警等级配色直接复用 data/warnings.py 的唯一定义（5 级：红/橙/黄/蓝/正常）

# 应用启动时预计算一次推理结果（静默执行，避免控制台刷屏）
with contextlib.redirect_stdout(io.StringIO()):
    RES_RESULTS = run_resolution_inference()      # sid -> {name, level, level_name, proof, tree, optimized, baseline, proved}
    DS_RESULTS = run_ds_inference()               # sid -> {name, level, level_name, sources, combined, belief, plausibility, pignistic}
    BN_RESULTS = run_bn_inference()               # sid -> {name, level, level_name, sample_size, prior, posterior, evidence, contributions}


def compute_overview():
    """统计各预警等级人数 + 三方法一致性"""
    count = {lvl: 0 for lvl in LEVEL_ORDER}
    consistent3 = 0
    total = len(STUDENTS)
    for sid in STUDENTS:
        rl = RES_RESULTS[sid]["level"]
        dl = DS_RESULTS[sid]["level"]
        bl = BN_RESULTS[sid]["level"]
        count[rl] = count.get(rl, 0) + 1
        if rl == dl == bl:
            consistent3 += 1
    consistency3 = (consistent3 / total * 100) if total else 0
    return count, total, consistent3, consistency3


@app.route("/")
def dashboard():
    count, total, consistent3, consistency3 = compute_overview()
    students = []
    divergences = []   # 三种方法结论不完全一致的学生
    for sid in STUDENTS:
        s = STUDENTS[sid]
        rl = RES_RESULTS[sid]["level"]
        dl = DS_RESULTS[sid]["level"]
        bl = BN_RESULTS[sid]["level"]
        if rl == dl == bl:
            pass
        else:
            divergences.append({
                "name": s["name"],
                "res": WARNING_LEVELS[rl],
                "ds": WARNING_LEVELS[dl],
                "bn": WARNING_LEVELS[bl],
            })
        students.append({
            "sid": sid,
            "name": s["name"],
            "gpa": s["gpa"],
            "absence_rate": s["absence_rate"],
            "res_level": rl,
            "ds_level": dl,
            "bn_level": bl,
            "res_color": LEVEL_COLORS[rl],
            "ds_color": LEVEL_COLORS[dl],
            "bn_color": LEVEL_COLORS[bl],
        })
    return render_template("dashboard.html",
                           count=count, total=total,
                           consistent3=consistent3, consistency3=consistency3,
                           divergences=divergences,
                           students=students,
                           level_colors=LEVEL_COLORS,
                           warning_levels=WARNING_LEVELS,
                           level_order=LEVEL_ORDER, level_cn=LEVEL_CN)


@app.route("/student/<sid>")
def student_detail(sid):
    if sid not in STUDENTS:
        return "学生不存在", 404
    s = STUDENTS[sid]
    res = RES_RESULTS[sid]
    ds = DS_RESULTS[sid]
    bn = BN_RESULTS[sid]
    return render_template("student_detail.html",
                           sid=sid, student=s,
                           res=res, ds=ds, bn=bn,
                           res_color=LEVEL_COLORS[res["level"]],
                           ds_color=LEVEL_COLORS[ds["level"]],
                           bn_color=LEVEL_COLORS[bn["level"]],
                           level_colors=LEVEL_COLORS,
                           warning_levels=WARNING_LEVELS,
                           level_order=LEVEL_ORDER, level_cn=LEVEL_CN)


@app.route("/compare")
def compare():
    rows = []
    consistent3 = 0
    for sid in STUDENTS:
        rl = RES_RESULTS[sid]["level"]
        dl = DS_RESULTS[sid]["level"]
        bl = BN_RESULTS[sid]["level"]
        if rl == dl == bl:
            consistent3 += 1
        rows.append({
            "name": STUDENTS[sid]["name"],
            "sid": sid,
            "res_level": rl,
            "ds_level": dl,
            "bn_level": bl,
            "res_color": LEVEL_COLORS[rl],
            "ds_color": LEVEL_COLORS[dl],
            "bn_color": LEVEL_COLORS[bl],
            "match": rl == dl == bl,
        })
    total = len(STUDENTS)
    consistency3 = (consistent3 / total * 100) if total else 0
    return render_template("compare.html",
                           rows=rows, total=total,
                           consistent3=consistent3, consistency3=consistency3,
                           level_colors=LEVEL_COLORS,
                           warning_levels=WARNING_LEVELS,
                           level_order=LEVEL_ORDER, level_cn=LEVEL_CN)


@app.route("/api/proof/<sid>")
def api_proof(sid):
    """返回某学生归结证明树的节点+边，供前端 SVG 渲染"""
    if sid not in STUDENTS:
        return jsonify({"error": "not found"}), 404
    tree = RES_RESULTS[sid].get("tree")
    if not tree:
        return jsonify({"nodes": [], "edges": []})
    return jsonify(proof_to_graph(tree))


# --------------------------------------------------------------------------
# 新作业（R1–R7）：知识图谱多跳推理搜索演示页
# 数据由 eval/deliverables.build_dashboard() 汇总，与 run_r6.collect_silent() 同源，
# 进程内缓存一次；本文件只加路由与模板，不改动任何推理 / 评价代码。
# --------------------------------------------------------------------------
_KG_LOCK = threading.Lock()


@app.route("/kg")
def kg_page():
    with _KG_LOCK:
        dashboard = D.build_dashboard()
    return render_template("kg.html", d=dashboard)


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
    app.run(debug=True, host="127.0.0.1", port=5000)
