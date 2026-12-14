# -*- coding: utf-8 -*-
"""页面路由（服务端只注入计数与下拉项，明细由页面异步取接口）。"""
import csv
import io

from flask import (Blueprint, current_app, render_template, request,
                   send_from_directory)

from data.warnings import LEVEL_COLORS, WARNING_LEVELS

from web import store
from web.context import STATE, base

bp = Blueprint("pages", __name__)


@bp.route("/")
def overview():
    return render_template("overview.html", **base("overview", stats=store.meta()))


@bp.route("/ask")
def ask_page():
    return render_template("ask.html", **base(
        "ask",
        modes=store.modes(),
        default_mode=store.DEFAULT_MODE,
        # 只有 mock 才自动跑首屏示例：live 下自动提问会直接烧真实 token
        auto_demo=not STATE["live"],
        examples=[
            "《学生手册》规定的黄色预警判定条件是什么？",
            "学生 P-8fd4cdbc6a 为什么被判为黄色预警？",
            "What are the prerequisites of Machine Learning?",
            "其他条件相同（绩点 2.80、挂科学分 0、缺勤率 4%）时，挂科门数为 0 与 3 分别判什么等级？",
        ],
    ))


@bp.route("/corpus")
def corpus_page():
    cur = store.dataset(request.args.get("ds", "").strip() or None)
    return render_template("corpus.html", **base(
        "corpus", stats=store.meta(cur["id"]), datasets=store.dataset_options(),
        cur_ds=cur["id"]))


@bp.route("/qa")
def qa_page():
    cur = store.dataset(request.args.get("ds", "").strip() or None)
    return render_template("qa.html", **base(
        "qa", stats=store.meta(cur["id"]), datasets=store.dataset_options(),
        cur_ds=cur["id"], is_base=cur["id"] == store.default_dataset_id()))


@bp.route("/runs")
def runs_page():
    return render_template("runs.html", **base(
        "runs", modes=store.modes(),
        default_mode=store.DEFAULT_GROUP, figures=store.figures()))


# ------------------------------------------------------------ 预警工作台
@bp.route("/desk")
def desk_page():
    """名单 + 个案 + 处置建议，判级口径走 resolution_engine；?ds= 切换数据集。"""
    ds_id = request.args.get("ds", "").strip() or None
    cur = store.dataset(ds_id)
    return render_template("desk.html", **base(
        "desk", desk=store.desk(cur["id"])["info"], rules=store.rule_rows(),
        advice=store.advice_map(), level_labels=WARNING_LEVELS,
        level_colors=LEVEL_COLORS, datasets=store.datasets(), cur_ds=cur["id"],
        imported=request.args.get("imported", "").strip()))


@bp.route("/desk/export.csv")
def desk_export():
    """把当前筛选出的名单导成 CSV（Excel 直接开，带 BOM）。"""
    cache = store.desk(request.args.get("ds", "").strip() or None)
    rows = store.desk_filter(cache["rows"], request.args.get("level", "").strip(),
                             request.args.get("major", "").strip(),
                             request.args.get("q", "").strip())
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["学号", "规则等级", "等级说明", "绩点", "挂科门数", "挂科学分",
                     "缺勤率(%)", "均分趋势", "专业", "数据集标注", "事后结果"])
    for r in rows:
        s = cache["by_sid"][r["sid"]]
        writer.writerow([r["sid"], r["level"],
                         (store.LEVEL_META.get(r["level"]) or {}).get("label", ""),
                         r["gpa"], r["failed_courses"], r["failed_credits"],
                         r["absence"], r["trend"], r["major"],
                         s.get("dataset_level"), s.get("outcome")])
    return current_app.response_class(
        buf.getvalue().encode("utf-8-sig"), mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=warning_desk.csv"})


@bp.route("/figures/<name>")
def figure(name):
    """评测图直接由 eval/figures.py 写进 results/figures/live，不复制进 static。"""
    return send_from_directory(store.FIGURES_DIR, name)
