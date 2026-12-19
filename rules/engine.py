# -*- coding: utf-8 -*-
"""
规则集：把判级阈值与规则结构从代码里挪到 JSON，代码只负责解释执行。

`classify_profile` 调本模块；`resolution_engine` 的属性谓词也从这里取真值，
因此阈值只写在 `rules/default.rules.json` 的 `params` 里一处。

安全性：条件表达式用 `ast` 白名单校验，只允许比较、布尔运算、常量与字段名，
没有函数调用、属性访问、下标，也没有任何内置函数可用。
"""
import ast
import json
import os
import sys
from functools import lru_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "default.rules.json")

#: 环境变量可指定别的规则集（换学校口径时不用改代码）
ENV_PATH = "WARN_RULES"

_ALLOWED = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub,
    ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Name, ast.Load, ast.Constant,
    ast.List, ast.Tuple, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
)

_cache = {"key": None, "value": None}


def ruleset_path(path=None):
    return path or os.environ.get(ENV_PATH) or DEFAULT_PATH


def ruleset(path=None):
    """读规则集（按 mtime 缓存）；文件坏了直接抛错，不静默退化成空规则。"""
    p = ruleset_path(path)
    try:
        st = os.stat(p)
        key = (p, st.st_mtime, st.st_size)
    except OSError:
        key = (p, 0, 0)
    if _cache["key"] == key and _cache["value"] is not None:
        return _cache["value"]
    with open(p, encoding="utf-8") as f:
        rs = json.load(f)
    rs["path"] = p
    validate(rs)
    _cache["key"], _cache["value"] = key, rs
    return rs


@lru_cache(maxsize=512)
def _compile(text):
    tree = ast.parse(text, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError("规则表达式不允许 %s：%s" % (type(node).__name__, text))
    return compile(tree, "<rule>", "eval")


def _truth(text, env):
    return bool(eval(_compile(text), {"__builtins__": {}}, env))


@lru_cache(maxsize=512)
def _names(text):
    tree = ast.parse(text, mode="eval")
    return frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))


def _field_deps(rs):
    """每条属性 / 规则真正依赖的原始字段（params 与属性名不算字段）。

    `requires` 只是显式声明；这里按表达式把依赖补全，所以就算某条规则漏写
    `requires`，缺字段也照样能被识别成「不可判」，不会被当成条件不成立。
    """
    if "_fields" in rs:
        return rs["_fields"], rs["_rule_fields"]
    params = set((rs.get("params") or {}).keys())
    attrs = rs.get("attributes") or {}

    def resolve(name, seen=()):
        expr = attrs.get(name)
        if expr is None or name in seen:          # 不是属性名 → 当作原始字段
            return set() if name in params else {name}
        out = set()
        for n in _names(expr):
            if n not in params:
                out |= resolve(n, seen + (name,))
        return out

    fields = dict((name, frozenset(resolve(name))) for name in attrs)
    rule_fields = {}
    for rule in rs.get("rules") or []:
        need = set(rule.get("requires") or [])
        for n in _names(rule.get("when", "False")):
            need |= resolve(n)
        rule_fields[rule["id"]] = frozenset(need)
    rs["_fields"], rs["_rule_fields"] = fields, rule_fields
    return fields, rule_fields


def validate(rs):
    """加载时就把所有条件编译一遍：非法表达式当场报错，不留到判级时静默跳过。"""
    for name, expr in (rs.get("attributes") or {}).items():
        try:
            _compile(expr)
        except (SyntaxError, ValueError) as exc:
            raise ValueError("规则集 %s 的属性 %s 非法：%s" % (rs.get("id", "?"), name, exc))
    for rule in rs.get("rules") or []:
        for key in ("id", "level", "when"):
            if not rule.get(key):
                raise ValueError("规则集 %s 缺字段 %s：%r" % (rs.get("id", "?"), key, rule))
        try:
            _compile(rule["when"])
        except (SyntaxError, ValueError) as exc:
            raise ValueError("规则 %s 的条件非法：%s" % (rule["id"], exc))
    levels = rs.get("levels") or []
    for rule in rs.get("rules") or []:
        if levels and rule["level"] not in levels:
            raise ValueError("规则 %s 的等级 %s 不在 levels 里" % (rule["id"], rule["level"]))
    _field_deps(rs)          # 顺带把字段依赖compile一遍，表达式有问题当场暴露
    return rs


def _env(sdata, rs):
    """学生字段 + 阈值参数；缺字段时让 NameError 冒出来，由调用方判「不可判」。"""
    env = dict(rs.get("params") or {})
    env.update(sdata or {})
    return env


def _lacks(rule, sdata, rs):
    """这条规则需要的字段里，学生缺了哪些（含表达式隐式依赖，不只是 requires）。"""
    _, rule_fields = _field_deps(rs)
    return [f for f in sorted(rule_fields.get(rule["id"], ()))
            if (sdata or {}).get(f) in (None, "")]


def evaluate(sdata, rs=None):
    """按规则集判级，返回等级与逐条命中情况。

    缺字段时不做 0 兜底：该条记为 undecidable；若「判不了的那条」比「已判出的等级」
    更严重，等级返回 None（不可判），交给页面标「待补」，避免把缺数据当成正常或重灾。
    """
    rs = rs or ruleset()
    validate(rs)
    env = _env(sdata, rs)
    attrs = {}
    for name, expr in (rs.get("attributes") or {}).items():
        try:
            attrs[name] = _truth(expr, env)
        except (NameError, TypeError, KeyError, ValueError):
            attrs[name] = None
    env.update({k: v for k, v in attrs.items() if v is not None})

    levels = rs.get("levels") or ["NORMAL"]
    severity = {lv: i for i, lv in enumerate(levels)}
    rules = rs.get("rules") or []
    rule_level = {r["id"]: r["level"] for r in rules}

    hits, undecidable, missing = {}, [], set()
    level, basis = None, None
    for rule in rules:
        lacks = _lacks(rule, sdata, rs)
        if lacks:
            hits[rule["id"]] = False
            undecidable.append(rule["id"])
            missing.update(lacks)
            continue
        try:
            ok = _truth(rule.get("when", "False"), env)
        except (NameError, TypeError, KeyError, ValueError):
            hits[rule["id"]] = False
            undecidable.append(rule["id"])
            missing.update(_field_deps(rs)[1].get(rule["id"], ()))
            continue
        if rule.get("fallback"):
            # 兜底条：只有真的一条都没命中、最终落到它头上时才算命中
            hits[rule["id"]] = False
            if level is None:
                level, basis = rule["level"], rule["id"]
                hits[rule["id"]] = True
            continue
        hits[rule["id"]] = ok
        if ok and level is None:
            level, basis = rule["level"], rule["id"]

    if level is not None:
        # 有更严重的条款因缺字段判不了 → 不能给出这个较「轻」的结论
        blocked = [rid for rid in undecidable
                   if severity.get(rule_level.get(rid), 99) < severity.get(level, -1)]
        if blocked:
            level, basis = None, None
            hits = {rid: False for rid in hits}      # 结论作废，逐条命中也不成立

    return {
        "level": level or (None if undecidable else levels[-1]),
        "basis": basis,
        "hits": hits,
        "undecidable": undecidable,
        "missing": sorted(missing),
        "attrs": attrs,
    }


def rule_spec(rs=None):
    """页面用的规则清单：[{id, level, text, requires}]。"""
    rs = rs or ruleset()
    return [{"id": r["id"], "level": r["level"], "text": r.get("text", ""),
             "requires": r.get("requires") or []} for r in rs.get("rules") or []]


def advice(rs=None):
    """分级处置建议：{level: 动作}。"""
    return dict((rs or ruleset()).get("advice") or {})


def threshold(name, default=None, rs=None):
    return ((rs or ruleset()).get("params") or {}).get(name, default)


def check(rs=None):
    """规则集的 JSON 级校验：表达式之外再查结构与一致性，返回错误清单。

    `validate` 只保证每条表达式能编译、等级在 levels 里；这里补上
    「id 不重复、每个等级都有处置建议、阈值都是数值」三条，供自检入口调用。
    """
    rs = rs if isinstance(rs, dict) else ruleset(rs)
    validate(rs)
    errors = []
    levels = rs.get("levels") or []
    if not levels:
        errors.append("规则集缺 levels")
    if not rs.get("rules"):
        errors.append("规则集缺 rules")
    ids = [r.get("id") for r in rs.get("rules") or []]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        errors.append("规则 id 重复：%s" % ", ".join(dup))
    advice = rs.get("advice") or {}
    lack = [lv for lv in levels if not (advice.get(lv) or "").strip()]
    if lack:
        errors.append("缺少处置建议的等级：%s" % ", ".join(lack))
    extra = [lv for lv in advice if lv not in levels]
    if extra:
        errors.append("处置建议里有 levels 之外的等级：%s" % ", ".join(extra))
    bad = [k for k, v in (rs.get("params") or {}).items()
           if isinstance(v, bool) or not isinstance(v, (int, float))]
    if bad:
        errors.append("阈值参数不是数值：%s" % ", ".join(sorted(bad)))
    return errors


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print("用法：python -m rules.engine --check [规则集.json]")
        return 0
    if args and args[0] != "--check":
        print("未知参数：%s（用法：python -m rules.engine --check [规则集.json]）" % args[0])
        return 2
    if len(args) > 2:
        print("用法：python -m rules.engine --check [规则集.json]")
        return 2
    path = args[1] if len(args) > 1 else None
    try:
        rs = ruleset(path)
        errors = check(rs)
    except (OSError, ValueError) as exc:
        print("规则集校验失败：%s" % exc)
        return 1
    if errors:
        print("规则集校验失败：%d 处" % len(errors))
        for err in errors:
            print("  - %s" % err)
        return 1
    print("规则集校验通过：%s（%d 条规则 / %d 个等级 / %d 个阈值）"
          % (rs.get("id", "?"), len(rs.get("rules") or []),
             len(rs.get("levels") or []), len(rs.get("params") or {})))
    return 0


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    raise SystemExit(main())
