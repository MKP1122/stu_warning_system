# -*- coding: utf-8 -*-
"""主线 B 分类框架的加载、校验与查询。

数据只有一份 taxonomy/taxonomy.json；这里不写死任何组名或语料类型，
口径以 JSON 为准，再用 validate() 对照仓库实际文件、语料类型和
pipeline.MODE_SPEC 做一致性检查。
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAXONOMY_PATH = os.path.join(ROOT, "taxonomy", "taxonomy.json")
SCHEMA = "mainline-b-taxonomy/1"

REQUIRED_PARADIGM_FIELDS = (
    "id", "era", "assumption", "coverage", "modules", "corpus_types",
    "experiment_groups", "verifiability", "limits",
)


_cache = {"key": None, "data": None}


def _stat_key(path):
    """缓存键：路径 + mtime + size，改过 JSON 自动失效。"""
    try:
        st = os.stat(path)
        return (path, st.st_mtime, st.st_size)
    except OSError:
        return (path, 0, 0)


def load(path=None):
    """读取 taxonomy.json；只做 JSON 解析，结构检查交给 validate()。

    按 mtime + size 缓存，运行中改 JSON 不必重启；返回的对象是共享的，
    只读使用，不要原地修改（要改就 deepcopy）。
    """
    target = os.path.abspath(path or TAXONOMY_PATH)
    key = _stat_key(target)
    if _cache["key"] == key and _cache["data"] is not None:
        return _cache["data"]
    with open(target, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("taxonomy 顶层必须是 JSON 对象")
    _cache.update(key=key, data=data)
    return data


def _is_text(value):
    return isinstance(value, str) and bool(value.strip())


def _check_text_list(value, field, errors, allow_empty=True):
    """校验字符串数组；非法时记一条错误并返回 None，避免后续继续误判。"""
    if not isinstance(value, list) or not all(_is_text(x) for x in value):
        errors.append("%s: 必须是字符串数组" % field)
        return None
    if len(set(value)) != len(value):
        errors.append("%s: 存在重复项" % field)
    if not allow_empty and not value:
        errors.append("%s: 不能为空" % field)
    return value


def _check_modules(modules, label, root_norm, errors):
    """检查模块相对路径：必须是仓库内存在的文件。"""
    for j, rel in enumerate(modules):
        mf = "%s.modules[%d]" % (label, j)
        if os.path.isabs(rel):
            errors.append("%s: 必须是仓库内相对路径：%s" % (mf, rel))
            continue
        target = os.path.normpath(os.path.join(root_norm, rel))
        if not (target == root_norm or target.startswith(root_norm + os.sep)):
            errors.append("%s: 路径越出仓库：%s" % (mf, rel))
        elif not os.path.exists(target):
            errors.append("%s: 文件不存在 %s" % (mf, rel))


def _actual_corpus_types(root):
    """从全局语料读实际出现的片段类型；读不到就返回错误文本。"""
    path = os.path.join(root, "data", "corpus.json")
    try:
        with open(path, encoding="utf-8") as fh:
            docs = json.load(fh).get("docs")
        if not isinstance(docs, list):
            return None, "缺少 docs 数组"
        return {d.get("type") for d in docs if isinstance(d, dict)}, None
    except Exception as exc:
        return None, "%s: %s" % (exc.__class__.__name__, exc)


def _validate_axes(data, errors):
    axes = data.get("axes")
    if not isinstance(axes, list) or not axes:
        errors.append("axes: 必须是非空数组")
        return
    seen = set()
    for i, ax in enumerate(axes):
        field = "axes[%d]" % i
        if not isinstance(ax, dict):
            errors.append("%s: 必须是对象" % field)
            continue
        for key in ("id", "name"):
            if not _is_text(ax.get(key)):
                errors.append("%s.%s: 必须是非空字符串" % (field, key))
        aid = ax.get("id")
        if _is_text(aid):
            if aid in seen:
                errors.append("%s.id: 重复的轴 id %s" % (field, aid))
            seen.add(aid)
        _check_text_list(ax.get("values"), field + ".values", errors,
                         allow_empty=False)


def _validate_paradigms(data, root, errors):
    """校验四个范式的字段、模块路径、语料类型，返回跨表检查所需条目。"""
    paradigms = data.get("paradigms")
    entries = []
    paradigm_ids = []
    # 有字段类型错误时无法判断归属，跨表检查要跳过，避免连带误报
    incomplete = False
    if not isinstance(paradigms, list) or not paradigms:
        errors.append("paradigms: 必须是非空数组")
        return entries, paradigm_ids, True

    actual_types, corpus_err = _actual_corpus_types(root)
    if corpus_err:
        errors.append("data/corpus.json: 读取失败，无法校验 corpus_types（%s）"
                      % corpus_err)
    seen_types = set()
    root_norm = os.path.normpath(root)

    for i, p in enumerate(paradigms):
        field = "paradigms[%d]" % i
        if not isinstance(p, dict):
            errors.append("%s: 必须是对象" % field)
            continue
        pid = p.get("id")
        label = field
        if not _is_text(pid):
            errors.append("%s.id: 必须是非空字符串" % field)
            incomplete = True
        else:
            label = "%s(%s)" % (field, pid)
            if pid in paradigm_ids:
                errors.append("%s.id: 重复的范式 id %s" % (field, pid))
            else:
                paradigm_ids.append(pid)

        for key in REQUIRED_PARADIGM_FIELDS:
            if key not in p:
                errors.append("%s.%s: 缺少字段" % (label, key))
            elif key not in ("id", "modules", "corpus_types", "experiment_groups") \
                    and not _is_text(p.get(key)):
                errors.append("%s.%s: 必须是非空字符串" % (label, key))

        modules = _check_text_list(p.get("modules"), label + ".modules",
                                   errors, allow_empty=False)
        if modules is None:
            incomplete = True
        elif modules:
            _check_modules(modules, label, root_norm, errors)

        ctypes = _check_text_list(p.get("corpus_types"),
                                  label + ".corpus_types", errors,
                                  allow_empty=True)
        if ctypes is not None:
            seen_types.update(ctypes)
            if actual_types is not None:
                unknown = [t for t in ctypes if t not in actual_types]
                if unknown:
                    errors.append("%s.corpus_types: 语料中不存在这些类型 %s"
                                  % (label, ", ".join(unknown)))
        else:
            incomplete = True

        primary = _check_text_list(p.get("experiment_groups"),
                                   label + ".experiment_groups", errors,
                                   allow_empty=True)
        if primary is None:
            incomplete = True
        borrowed = []
        if "borrowed_groups" in p:
            borrowed = _check_text_list(p.get("borrowed_groups"),
                                        label + ".borrowed_groups", errors,
                                        allow_empty=True)
            if borrowed is None:
                incomplete = True
        planned = []
        if "groups_planned" in p:
            planned = _check_text_list(p.get("groups_planned"),
                                       label + ".groups_planned", errors,
                                       allow_empty=True)
            if planned is None:
                incomplete = True
        entries.append((label, pid if _is_text(pid) else None,
                        primary or [], borrowed or [], planned or []))

    if incomplete:
        errors.append("paradigms[*]: 有字段非法，已跳过归类完整性检查"
                      "（先修上面的类型错误）")
    if actual_types is not None and not incomplete:
        missing_types = sorted(t for t in actual_types if t and t not in seen_types)
        if missing_types:
            errors.append("paradigms[*].corpus_types: 有语料类型未归入任何范式 %s"
                          % ", ".join(missing_types))
    return entries, paradigm_ids, incomplete


def _validate_groups(data, paradigm_ids, errors):
    groups = data.get("experiment_groups")
    if not isinstance(groups, dict) or not groups:
        errors.append("experiment_groups: 必须是非空对象")
        return set()
    for gid, spec in groups.items():
        field = "experiment_groups.%s" % gid
        if not _is_text(gid):
            errors.append("experiment_groups: 组名必须是非空字符串")
        if not isinstance(spec, dict):
            errors.append("%s: 必须是对象" % field)
            continue
        if not _is_text(spec.get("name")):
            errors.append("%s.name: 必须是非空字符串" % field)
        par = spec.get("paradigm")
        if not _is_text(par):
            errors.append("%s.paradigm: 必须是非空字符串" % field)
        elif par not in paradigm_ids:
            errors.append("%s.paradigm: 未知范式 %s" % (field, par))
    return set(groups)


def _validate_lineage_groups(data, paradigm_ids, root, errors):
    """校验谱系基线组（S / N）：字段、范式归属、模块路径。"""
    groups = data.get("lineage_groups")
    if not isinstance(groups, dict) or not groups:
        errors.append("lineage_groups: 必须是非空对象")
        return {}
    root_norm = os.path.normpath(root)
    for gid, spec in groups.items():
        field = "lineage_groups.%s" % gid
        if not _is_text(gid):
            errors.append("lineage_groups: 组名必须是非空字符串")
        if not isinstance(spec, dict):
            errors.append("%s: 必须是对象" % field)
            continue
        for key in ("name", "source"):
            if not _is_text(spec.get(key)):
                errors.append("%s.%s: 必须是非空字符串" % (field, key))
        par = spec.get("paradigm")
        if not _is_text(par):
            errors.append("%s.paradigm: 必须是非空字符串" % field)
        elif par not in paradigm_ids:
            errors.append("%s.paradigm: 未知范式 %s" % (field, par))
        modules = _check_text_list(spec.get("modules"), field + ".modules",
                                   errors, allow_empty=False)
        if modules:
            _check_modules(modules, field, root_norm, errors)
    return groups


def _check_assignments(entries, groups, errors, incomplete=False, lineage=None):
    primary_owner = {}
    borrowed_owner = {}
    for label, pid, primary, borrowed, planned in entries:
        owner = pid or label
        for g in primary:
            if g not in groups:
                errors.append("%s.experiment_groups: 未知实验组 %s" % (label, g))
                continue
            if g in primary_owner:
                errors.append("%s.experiment_groups: 组 %s 已归入 %s"
                              % (label, g, primary_owner[g]))
            else:
                primary_owner[g] = owner
            spec = groups.get(g)
            if isinstance(spec, dict) and _is_text(spec.get("paradigm")) \
                    and pid is not None and spec["paradigm"] != pid:
                errors.append("%s.experiment_groups: 组 %s 的 paradigm 是 %s，"
                              "与 %s 不一致" % (label, g, spec["paradigm"], pid))
        for g in borrowed:
            if g not in groups:
                errors.append("%s.borrowed_groups: 未知实验组 %s" % (label, g))
                continue
            if g in primary:
                errors.append("%s.borrowed_groups: 组 %s 不能同时是本范式的"
                              "主实验组" % (label, g))
                continue
            spec = groups.get(g)
            if isinstance(spec, dict) and _is_text(spec.get("paradigm")) \
                    and pid is not None and spec["paradigm"] == pid:
                errors.append("%s.borrowed_groups: 组 %s 的主范式就是 %s，"
                              "无需借用" % (label, g, pid))
            if g in borrowed_owner:
                errors.append("%s.borrowed_groups: 组 %s 已被 %s 借用"
                              % (label, g, borrowed_owner[g]))
            else:
                borrowed_owner[g] = owner
    if incomplete:
        return
    for g in sorted(groups):
        if g not in primary_owner:
            errors.append("experiment_groups.%s: 未归入任何范式的主实验组" % g)
    if lineage is not None:
        _check_lineage_planned(entries, lineage, errors)


def _check_lineage_planned(entries, lineage, errors):
    """lineage_groups 与 paradigms[*].groups_planned 双向一致。"""
    planned_owner = {}
    for label, pid, _primary, _borrowed, planned in entries:
        owner = pid or label
        for g in planned:
            if g not in lineage:
                errors.append("%s.groups_planned: 未知谱系基线组 %s"
                              % (label, g))
                continue
            if g in planned_owner:
                errors.append("%s.groups_planned: 组 %s 已被 %s 列出"
                              % (label, g, planned_owner[g][0]))
            else:
                planned_owner[g] = (owner, pid)
            spec = lineage.get(g)
            if isinstance(spec, dict) and _is_text(spec.get("paradigm")) \
                    and pid is not None and spec["paradigm"] != pid:
                errors.append("%s.groups_planned: 组 %s 的 paradigm 是 %s，"
                              "与 %s 不一致"
                              % (label, g, spec["paradigm"], pid))
    for g in sorted(lineage):
        spec = lineage.get(g)
        if not isinstance(spec, dict):
            continue
        par = spec.get("paradigm")
        if g not in planned_owner:
            errors.append("lineage_groups.%s: 范式 %s 的 groups_planned 未列出"
                          "该组" % (g, par))
        elif _is_text(par) and planned_owner[g][1] is not None \
                and planned_owner[g][1] != par:
            errors.append("lineage_groups.%s: paradigm 是 %s，但 groups_planned"
                          " 把它列在 %s 下" % (g, par, planned_owner[g][0]))


def _check_code_groups(groups, errors):
    """对照 pipeline.MODE_SPEC：代码里已落地的组必须与 JSON 完全一致。"""
    try:
        from pipeline import MODE_SPEC
    except Exception as exc:
        errors.append("pipeline.MODE_SPEC: 无法导入（%s: %s）"
                      % (exc.__class__.__name__, exc))
        return
    spec_keys = set(MODE_SPEC)
    missing = sorted(spec_keys - groups)
    extra = sorted(groups - spec_keys)
    if missing:
        errors.append("experiment_groups: 缺少代码里已落地的组 %s"
                      % ", ".join(missing))
    if extra:
        errors.append("experiment_groups: 多出代码里不存在的组 %s"
                      % ", ".join(extra))


def _check_code_lineage(lineage_groups, errors):
    """对照 review.lineage.LINEAGE_INFO：代码里能跑的谱系组必须与 JSON 一致。"""
    try:
        from review.lineage import LINEAGE_INFO
    except Exception as exc:
        errors.append("review.lineage.LINEAGE_INFO: 无法导入（%s: %s）"
                      % (exc.__class__.__name__, exc))
        return
    code_keys = set(LINEAGE_INFO)
    json_keys = set(lineage_groups)
    missing = sorted(code_keys - json_keys)
    extra = sorted(json_keys - code_keys)
    if missing:
        errors.append("lineage_groups: 缺少代码里已实现的谱系组 %s"
                      % ", ".join(missing))
    if extra:
        errors.append("lineage_groups: 多出代码里不存在的谱系组 %s"
                      % ", ".join(extra))
    for gid in sorted(code_keys & json_keys):
        spec = lineage_groups.get(gid)
        if not isinstance(spec, dict):
            continue
        name, source = LINEAGE_INFO[gid]
        if name != spec.get("name"):
            errors.append("lineage_groups.%s.name: 与 review.lineage."
                          "LINEAGE_INFO 不一致（代码 %r / JSON %r）"
                          % (gid, name, spec.get("name")))
        if source != spec.get("source"):
            errors.append("lineage_groups.%s.source: 与 review.lineage."
                          "LINEAGE_INFO 不一致（代码 %r / JSON %r）"
                          % (gid, source, spec.get("source")))


def validate(data, root=ROOT):
    """检查 taxonomy 数据与仓库现状是否一致，返回错误列表（空列表 = 通过）。"""
    errors = []
    if not isinstance(data, dict):
        return ["顶层: 必须是 JSON 对象"]
    if data.get("schema") != SCHEMA:
        errors.append("schema: 期望 %s，实际 %r" % (SCHEMA, data.get("schema")))
    for key in ("scope", "evidence_source"):
        if not _is_text(data.get(key)):
            errors.append("%s: 必须是非空字符串" % key)

    _validate_axes(data, errors)
    entries, paradigm_ids, incomplete = _validate_paradigms(data, root, errors)
    groups = _validate_groups(data, paradigm_ids, errors)
    lineage = _validate_lineage_groups(data, paradigm_ids, root, errors)
    if groups:
        _check_assignments(entries, data.get("experiment_groups") or {}, errors,
                           incomplete, lineage=lineage or None)
        _check_code_groups(groups, errors)
    if lineage:
        _check_code_lineage(lineage, errors)
    return errors


def paradigm_of_group(group, data=None):
    """实验组的主归属范式 id；借用组（borrowed_groups）仍返回主归属。"""
    doc = load() if data is None else data
    spec = (doc.get("experiment_groups") or {}).get(group)
    if not isinstance(spec, dict) or not _is_text(spec.get("paradigm")):
        raise KeyError("未知实验组：%s" % group)
    return spec["paradigm"]


def lineage_of_group(group, data=None):
    """谱系基线组（S / N）的规格：name / paradigm / source / modules。"""
    doc = load() if data is None else data
    spec = (doc.get("lineage_groups") or {}).get(group)
    if not isinstance(spec, dict):
        raise KeyError("未知谱系组：%s" % group)
    return spec


def paradigm_of_corpus_type(corpus_type, data=None):
    """覆盖该语料类型的范式 id 列表（按 paradigms 顺序）。

    同一种语料类型可被多个范式共享（如 profile 同时属于神经推理与 RAG），
    所以返回列表而不是单个 id。
    """
    doc = load() if data is None else data
    return [p.get("id") for p in (doc.get("paradigms") or [])
            if isinstance(p, dict)
            and corpus_type in (p.get("corpus_types") or [])]
