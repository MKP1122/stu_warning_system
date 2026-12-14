# -*- coding: utf-8 -*-
"""
映射与转换：把外部表的列名/口径翻译成内部标准字段。
==========================================================================
映射文件形如：

    {
      "sid":            {"from": "学号"},
      "gpa":            {"from": "两学期平均分", "transform": "div:5"},
      "absence_rate":   {"from": ["二学期通过率", "未参加考核占比"],
                         "transform": "expr:0.6*(1-a)+0.4*b"},
      "failed_courses": {"from": "二学期未通过门数", "transform": "int"},
      "trend":          {"from": "两学期均分差", "transform": "declining_if:lt:-0.5"}
    }

`from` 为列表时，transform 里的 a / b / c 依次对应列表里的列。
"""
import re

from ingest.schema import ENUM_ALIASES, FIELD_SPEC

# ------------------------------------------------------------------ 转换器
def _num(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return v
    s = str(v).strip().replace(",", "")
    if s == "":
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def _div(v, arg):
    x, d = _num(v), _num(arg)
    return None if x is None or not d else round(x / d, 4)


def _mul(v, arg):
    x, d = _num(v), _num(arg)
    return None if x is None or d is None else round(x * d, 4)


def _int(v, arg=None):
    x = _num(v)
    return None if x is None else int(round(x))


def _float(v, arg=None):
    return _num(v)


def _expr(vals, expr):
    """0.6*(1-a)+0.4*b 这类公式；只放行算术与括号，没有内置函数可用。"""
    vals = [_num(v) for v in (vals if isinstance(vals, (list, tuple)) else [vals])]
    if any(v is None for v in vals):
        return None
    env = {name: vals[i] for i, name in enumerate("abcdef") if i < len(vals)}
    try:
        return round(float(eval(expr, {"__builtins__": {}}, env)), 4)
    except Exception:
        return None


def _declining_if(v, arg):
    """declining_if:lt:-0.5 → 数值 < -0.5 记 declining，否则 stable。"""
    x = _num(v)
    if x is None:
        return None
    op, _, target = (arg or "lt:-0.5").partition(":")
    target = _num(target) or 0.0
    ok = {"lt": x < target, "le": x <= target, "gt": x > target, "ge": x >= target}.get(op, x < target)
    return "declining" if ok else "stable"


def _enum(v, arg):
    """map:是=1;否=0 这样的取值替换，未列出的原样保留。"""
    pairs = dict(p.split("=", 1) for p in (arg or "").split(";") if "=" in p)
    s = str(v).strip() if v is not None else ""
    return pairs.get(s, s)


TRANSFORMS = {
    "div": _div, "mul": _mul, "int": _int, "float": _float,
    "expr": _expr, "declining_if": _declining_if, "map": _enum,
}


def normalize_enum(field, value):
    """把枚举字段的写法收敛到 schema 里的规范值。

    判级函数只认 `declining` / `stable`，而外部表常写「下滑 / 平稳」。
    这里按 ENUM_ALIASES 归一；认不出的原样返回，由 validate 报 bad_enums 并阻断导入，
    避免「中文值静默当成 stable」把黄/蓝档漏成正常。
    """
    spec = FIELD_SPEC.get(field) or {}
    if not spec.get("values"):
        return value
    raw = "" if value is None else str(value).strip()
    if not raw:
        return None
    low = raw.lower()
    for canon, names in (ENUM_ALIASES.get(field) or {}).items():
        if low == canon.lower():
            return canon
        if any(low == str(n).strip().lower() for n in names):
            return canon
    return raw


def coerce(field, value):
    """按 schema 声明把 CSV 读出来的字符串转成内部类型（判级函数要的是数字）。"""
    spec = FIELD_SPEC.get(field)
    if value is None or not spec:
        return value
    kind = spec["type"]
    if kind == "int":
        x = _num(value)
        return None if x is None else int(round(x))
    if kind == "float":
        return _num(value)
    if kind == "str":
        return str(value).strip()
    if kind == "enum":
        return normalize_enum(field, value)
    return value


def apply_transform(value, spec):
    """spec 形如 "div:5" / "expr:0.6*(1-a)+0.4*b"，无 transform 时原样返回。"""
    raw = spec.get("transform")
    if not raw:
        return value
    name, _, arg = raw.partition(":")
    fn = TRANSFORMS.get(name)
    if fn is None:
        raise ValueError("未知 transform：%s（可用：%s）" % (name, ", ".join(sorted(TRANSFORMS))))
    return fn(value, arg)


# ------------------------------------------------------------------ 映射应用
def apply_mapping(rows, mapping):
    """按映射把原始行转成标准记录；返回 (records, 逐行错误列表)。"""
    records, errors = [], []
    for idx, row in enumerate(rows, start=2):          # 第 1 行是表头
        rec, bad = {}, []
        for field, spec in mapping.items():
            cols = spec.get("from")
            try:
                if isinstance(cols, (list, tuple)):
                    value = [row.get(c) for c in cols]
                else:
                    value = row.get(cols)
                rec[field] = coerce(field, apply_transform(value, spec))
            except Exception as exc:
                bad.append("%s: %s" % (field, exc))
                rec[field] = None
            if rec[field] in ("", None):
                rec[field] = spec.get("default", None)
        if not rec.get("sid"):
            bad.append("sid 为空")
        if bad:
            errors.append({"line": idx, "sid": rec.get("sid"), "problems": bad})
            if not rec.get("sid"):
                continue
        records.append(rec)
    return records, errors


def guess_mapping(headers, aliases):
    """按别名表猜一份映射，作为 --map 的初稿；猜不中的字段不出现。"""
    lower = {str(h).strip().lower(): h for h in headers}
    out = {}
    for field, names in aliases.items():
        for cand in names:
            hit = lower.get(cand.lower())
            if hit is not None:
                out[field] = {"from": hit}
                break
    return out
