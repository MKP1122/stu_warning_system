# -*- coding: utf-8 -*-
"""`/import` 上传页：上传 → 对齐列映射 → 试跑判级 → 入库。

三步都走服务端表单，上传的临时文件只用来在步骤间传递表格内容，
提交成功后删除，没走完的（中途放弃、被校验拦下）按 mtime 过期清理，
不会在 data/uploads 里一直堆；解析、映射、校验、落盘全部复用 ingest / batches
的同一套函数，不在这里另写一份导入口径。
"""
import json
import os
import re
import time
import uuid

from flask import Blueprint, redirect, render_template, request, url_for

from ingest.mapping import apply_mapping, guess_mapping
from ingest.reader import read_table
from ingest.schema import ALIASES, FIELD_SPEC
from ingest.validate import summary, validate
from ingest.writer import write_dataset

from web import batches, store
from web.context import base

bp = Blueprint("imports", __name__)

UPLOAD_DIR = os.path.join(store.ROOT, "data", "uploads")
ALLOWED_EXT = (".csv", ".tsv", ".txt", ".xlsx", ".xlsm", ".json")
MAX_PREVIEW_ROWS = 20
DATASET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,40}$")

#: 临时表格的保留时长。上传后一直没走完入库的（放弃、校验拦下、关掉页面）
#: 没人来删，超过这个时长就在下一次上传时顺手清掉。
UPLOAD_TTL_HOURS = 12

#: 映射表里列出的字段（顺序即页面顺序）；判级五件套在前
FIELD_ROWS = [
    ("sid", "学号（唯一键，必填）", "必需，作为学生主键"),
    ("gpa", "绩点", "4.0 制；若原表是百分制均分，transform 写 div:5"),
    ("failed_courses", "挂科门数", "整数"),
    ("failed_credits", "挂科学分", "整数"),
    ("absence_rate", "缺勤率", "0~1；若原表是百分数，transform 写 div:100"),
    ("trend", "均分趋势", "declining / stable，中文「下滑 / 平稳」会自动归一"),
    ("major", "专业", "用于名单筛选"),
    ("name", "姓名", "页面不展示，仅留档"),
    ("age", "年龄", ""),
    ("dataset_level", "数据集自带等级", "RED / ORANGE / YELLOW / BLUE / NORMAL，仅作对照"),
    ("outcome", "事后结果", "仅作校验，不参与推理"),
]

TRANSFORM_HINT = ("transform 可留空，也可写：div:5 / mul:100 / int / float / "
                  "expr:0.6*(1-a)+0.4*b / declining_if:lt:-0.5 / map:是=1;否=0")


def _render(step, **extra):
    fields = [{"field": f, "label": (FIELD_SPEC.get(f) or {}).get("label") or label,
               "hint": hint, "required": f == "sid"} for f, label, hint in FIELD_ROWS]
    return render_template("import.html", **base(
        "import", step=step, fields=fields, transform_hint=TRANSFORM_HINT,
        datasets=store.datasets(), **extra))


def _upload_path(token):
    """按 token 前缀找回本步骤上传的临时文件（扩展名保持原样，读取时才分派）。"""
    try:
        names = os.listdir(UPLOAD_DIR)
    except OSError:
        return None
    for name in names:
        if name.startswith(token + "__"):
            return os.path.join(UPLOAD_DIR, name)
    return None


def _safe_name(name):
    base_name = os.path.basename(name or "")
    return re.sub(r"[^A-Za-z0-9._-]", "_", base_name)[-80:] or "upload"


def _purge_uploads(now=None):
    """删掉超过 UPLOAD_TTL_HOURS 的临时上传文件，返回删掉的个数。

    只在「新上传」入口调用：这一次要用的文件才刚刚写盘，不会被自己删到；
    想留档的走入库（写进 data/datasets/<id>/），这里清的都是没跑完后半程的残留。
    """
    try:
        names = os.listdir(UPLOAD_DIR)
    except OSError:
        return 0
    cutoff = (now if now is not None else time.time()) - UPLOAD_TTL_HOURS * 3600
    removed = 0
    for name in names:
        path = os.path.join(UPLOAD_DIR, name)
        try:
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
                removed += 1
        except OSError:                      # 正被别人占着/权限不够就跳过，下次再说
            continue
    return removed


def _mapping_from_form(headers):
    """按 col_<字段> / tf_<字段> 收一份映射；没选列的字段不出现。"""
    mapping = {}
    for field, _, _ in FIELD_ROWS:
        col = (request.form.get("col_%s" % field) or "").strip()
        if not col or col not in headers:
            continue
        spec = {"from": col}
        tf = (request.form.get("tf_%s" % field) or "").strip()
        if tf:
            spec["transform"] = tf
        mapping[field] = spec
    return mapping


def _fmt_gpa(v):
    return "%.2f" % float(v) if isinstance(v, (int, float)) else "—"


def _fmt_absence(v):
    return "%.1f%%" % (100.0 * float(v)) if isinstance(v, (int, float)) else "—"


def _fmt_int(v):
    return str(v) if isinstance(v, (int, float)) else "—"


def _judge(records):
    """试跑前 N 人的判级结果，口径与工作台完全一致（store.level_of）。"""
    out = []
    for rec in records[:MAX_PREVIEW_ROWS]:
        level = store.level_of(rec)
        meta = store.LEVEL_META.get(level) or store.LEVEL_META["UNKNOWN"]
        _, rules = store.desk_rules(rec)
        out.append({
            "sid": rec.get("sid"),
            "level": level,
            "cn": meta["cn"],
            "color": meta["color"],
            "gpa": _fmt_gpa(rec.get("gpa")),
            "failed_courses": _fmt_int(rec.get("failed_courses")),
            "failed_credits": _fmt_int(rec.get("failed_credits")),
            "absence": _fmt_absence(rec.get("absence_rate")),
            "trend": {"declining": "下滑", "stable": "平稳"}.get(rec.get("trend"),
                                                                 rec.get("trend") or "—"),
            "hits": [r["key"] for r in rules if r["state"] == "hit"],
            "unknown": [r["key"] for r in rules if r["state"] == "unknown"],
        })
    return out


def _dataset_context():
    return {
        "token": (request.form.get("token") or "").strip(),
        "dataset": (request.form.get("dataset") or "").strip(),
        "name": (request.form.get("name") or "").strip(),
        "source": (request.form.get("source") or "").strip(),
        "filename": (request.form.get("filename") or "").strip(),
    }


@bp.route("/import")
def import_page():
    return _render("upload")


@bp.route("/import/upload", methods=["POST"])
def upload():
    ctx = _dataset_context()
    file = request.files.get("file")
    if file is None or not (file.filename or "").strip():
        return _render("upload", error="没有选择文件。", form=ctx)

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        return _render("upload", form=ctx,
                       error="不支持的文件类型 %s，只接受 %s。"
                             % (ext or "（无扩展名）", " / ".join(ALLOWED_EXT)))
    if not DATASET_ID_RE.match(ctx["dataset"]):
        return _render("upload", form=ctx,
                       error="数据集 id 只能由字母、数字、下划线和短横线组成（1~40 位）。")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    _purge_uploads()                         # 顺手清掉上一轮没走完的残留
    token = uuid.uuid4().hex[:16]
    path = os.path.join(UPLOAD_DIR, "%s__%s" % (token, _safe_name(file.filename)))
    file.save(path)

    try:
        headers, rows = read_table(path)
    except Exception as exc:
        os.remove(path)
        return _render("upload", form=ctx, error="读取失败：%s" % exc)
    if not headers:
        os.remove(path)
        return _render("upload", form=ctx, error="表格为空或没有表头。")

    guessed = guess_mapping(headers, ALIASES)
    preview = [{h: r.get(h) for h in headers} for r in rows[:5]]
    return _render("map", token=token, filename=file.filename, headers=headers,
                   rows=len(rows), preview=preview, mapping=guessed,
                   dataset=ctx["dataset"], name=ctx["name"] or ctx["dataset"],
                   source=ctx["source"] or file.filename)


@bp.route("/import/preview", methods=["POST"])
def preview():
    ctx = _dataset_context()
    path = _upload_path(ctx["token"])
    if path is None:
        return _render("upload", form=ctx, error="上传的临时文件已失效，请重新上传。")

    headers, rows = read_table(path)
    mapping = _mapping_from_form(headers)
    if not any(spec.get("from") for spec in mapping.values()):
        return _render("map", token=ctx["token"], filename=ctx["filename"], headers=headers,
                       rows=len(rows), preview=[{h: r.get(h) for h in headers} for r in rows[:5]],
                       mapping={}, dataset=ctx["dataset"], name=ctx["name"],
                       source=ctx["source"], error="没有任何列被指定，至少要为学号选一列。")

    records, errors = apply_mapping(rows, mapping)
    report = validate(records)
    blocking = len(report["out_of_range"]) + len(report["bad_enums"])
    return _render("preview", token=ctx["token"], filename=ctx["filename"],
                   headers=headers, mapping=mapping,
                   mapping_json=json.dumps(mapping, ensure_ascii=False),
                   dataset=ctx["dataset"], name=ctx["name"] or ctx["dataset"],
                   source=ctx["source"] or ctx["filename"],
                   records=len(records), row_errors=errors[:10],
                   row_error_total=len(errors), report=report, blocking=blocking,
                   report_text=summary(report), sample=_judge(records),
                   preview_limit=MAX_PREVIEW_ROWS)


@bp.route("/import/commit", methods=["POST"])
def commit():
    ctx = _dataset_context()
    path = _upload_path(ctx["token"])
    if path is None:
        return _render("upload", form=ctx, error="上传的临时文件已失效，请重新上传。")
    if not DATASET_ID_RE.match(ctx["dataset"]):
        return _render("upload", form=ctx, error="数据集 id 不合法。")

    try:
        mapping = json.loads(request.form.get("mapping_json") or "{}")
    except ValueError:
        mapping = {}
    if not mapping:
        return _render("upload", form=ctx, error="缺少映射信息，请重新上传。")

    headers, rows = read_table(path)
    records, errors = apply_mapping(rows, mapping)
    report = validate(records)
    if not records:
        return _render("upload", form=ctx, error="没有可导入的记录（学号全为空？）。")

    blocking = len(report["out_of_range"]) + len(report["bad_enums"])
    force = request.form.get("force") == "1"
    if blocking and not force:
        return _render("preview", token=ctx["token"], filename=ctx["filename"],
                       headers=headers, mapping=mapping,
                       mapping_json=json.dumps(mapping, ensure_ascii=False),
                       dataset=ctx["dataset"], name=ctx["name"], source=ctx["source"],
                       records=len(records), row_errors=errors[:10],
                       row_error_total=len(errors), report=report, blocking=blocking,
                       report_text=summary(report), sample=_judge(records),
                       preview_limit=MAX_PREVIEW_ROWS,
                       error="有越界值 / 无法识别的枚举，导入已拦下；确认要按原值入库请勾选「强制入库」。")

    exists = any(d.get("id") == ctx["dataset"] for d in store.datasets())
    if exists and request.form.get("overwrite") != "1":
        return _render("preview", token=ctx["token"], filename=ctx["filename"],
                       headers=headers, mapping=mapping,
                       mapping_json=json.dumps(mapping, ensure_ascii=False),
                       dataset=ctx["dataset"], name=ctx["name"], source=ctx["source"],
                       records=len(records), row_errors=errors[:10],
                       row_error_total=len(errors), report=report, blocking=blocking,
                       report_text=summary(report), sample=_judge(records),
                       preview_limit=MAX_PREVIEW_ROWS,
                       error="数据集 %s 已存在；改名，或勾选「覆盖同名数据集」。" % ctx["dataset"])

    write_dataset(ctx["dataset"], records, name=ctx["name"] or ctx["dataset"],
                  source=ctx["source"] or ctx["filename"],
                  source_file=ctx["filename"], headers=headers,
                  mapping=mapping, report=report)
    batches.save_snapshot(ctx["dataset"], trigger="import")
    try:
        os.remove(path)
    except OSError:
        pass
    return redirect(url_for("pages.desk_page", ds=ctx["dataset"], imported=ctx["dataset"]))
