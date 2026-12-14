# -*- coding: utf-8 -*-
"""
导入前校验：缺失、越界、重复学号、判级字段缺失。
==========================================================================
结论只有两种用途：CLI 打印报告 + 写进 meta.json；
`missing_level_fields` 会被工作台读出来，在页面上显式提示「该数据集缺某字段」。
"""
from collections import Counter

from ingest.schema import FIELD_SPEC, LEVEL_FIELDS


def _blank(v):
    return v is None or (isinstance(v, str) and v.strip() == "")


def validate(records):
    total = len(records)
    report = {
        "rows": total,
        "duplicate_sids": [],
        "missing_sid": 0,
        "out_of_range": [],
        "bad_enums": [],
        "fill_rate": {},
        "missing_level_fields": [],
        "warnings": [],
    }
    if not total:
        report["warnings"].append("没有任何有效行（学号为空的行已跳过）")
        return report

    sids = Counter(r.get("sid") for r in records if not _blank(r.get("sid")))
    report["missing_sid"] = sum(1 for r in records if _blank(r.get("sid")))
    report["duplicate_sids"] = [s for s, n in sids.items() if n > 1]

    for field, spec in FIELD_SPEC.items():
        filled = sum(1 for r in records if not _blank(r.get(field)))
        report["fill_rate"][field] = round(100.0 * filled / total, 1)
        if spec.get("required") and filled < total:
            report["warnings"].append("必填字段 %s 有 %d 行为空" % (field, total - filled))
        if spec["type"] not in ("str", "enum"):
            lo, hi = spec.get("min"), spec.get("max")
            for r in records:
                v = r.get(field)
                if _blank(v) or not isinstance(v, (int, float)):
                    continue
                if (lo is not None and v < lo) or (hi is not None and v > hi):
                    report["out_of_range"].append(
                        {"sid": r.get("sid"), "field": field, "value": v, "range": [lo, hi]})
        elif spec["type"] == "enum":
            allowed = tuple(spec.get("values") or ())
            for r in records:
                v = r.get(field)
                if _blank(v) or v in allowed:
                    continue
                report["bad_enums"].append(
                    {"sid": r.get("sid"), "field": field, "value": v, "allowed": list(allowed)})
        if field in LEVEL_FIELDS and filled == 0:
            report["missing_level_fields"].append(field)

    if report["out_of_range"]:
        sample = "、".join("%s=%s" % (o["field"], o["value"]) for o in report["out_of_range"][:3])
        report["warnings"].append(
            "越界值 %d 处（%s…）：口径可能不对（例如缺勤率填了百分数），导入会中断；"
            "确认无误可加 --force" % (len(report["out_of_range"]), sample))
    if report["bad_enums"]:
        sample = "、".join("%s=%s" % (o["field"], o["value"]) for o in report["bad_enums"][:3])
        report["warnings"].append(
            "枚举取值无法识别 %d 处（%s…）：只接受 %s，导入会中断；"
            "请改映射或在 ENUM_ALIASES 里补别名"
            % (len(report["bad_enums"]), sample,
               " / ".join(sorted({v for o in report["bad_enums"] for v in o["allowed"]}))))
    if report["duplicate_sids"]:
        report["warnings"].append("学号重复 %d 个：%s" % (
            len(report["duplicate_sids"]), ", ".join(report["duplicate_sids"][:8])))
    if report["missing_level_fields"]:
        report["warnings"].append(
            "判级字段缺失：%s —— 工作台会按 0 兜底判级，并在页面标注「仅供参考」"
            % ", ".join(report["missing_level_fields"]))
    return report


def summary(report):
    """CLI 用的多行文本。"""
    lines = ["行数 %d · 学号重复 %d · 必填为空 %d · 越界 %d · 枚举异常 %d" % (
        report["rows"], len(report["duplicate_sids"]), report["missing_sid"],
        len(report["out_of_range"]), len(report["bad_enums"]))]
    for f, p in report["fill_rate"].items():
        lines.append("  %-16s 填充率 %5.1f%%" % (f, p))
    for w in report["warnings"]:
        lines.append("  ! " + w)
    return "\n".join(lines)
