# -*- coding: utf-8 -*-
"""
同义条款等价类（eval/equivalence.py）

语料里每个预警等级都有三条条款：`rule_lvl_red_1/2/3`，阈值、措辞逐字相同，
只有出处不同（校级条例 / 学院实施细则 / 学生手册）。问答集给 C/D/F 类题的
gold 只指向其中一条（通常是 `_2`），而题目本身不点明出处——这种题按「必须命中
那一条」计分，任何检索器都只能靠猜，命中率被锁在 1/3。

所以检索类指标按「等价类」计分：同一等级的任一条款都算命中。这不是放宽标准，
而是让「同一条规定被三份文件重复收录」不再被当成三份不同的证据。

做法（`classify_rows`）
----------------------
把每个等价类压成一个代表 id（类内 doc_id 排序取最小，确定性），`gold_docs` 与
`retrieved` 都换成代表 id，`retrieved` 按首次出现去重。于是：

* 命中任一同义条款 = 命中该类；
* 类内多条同时进前 k 只算一个相关单元，不会抬高 nDCG 的 DCG，也不会把
  IDCG 撑大——回收表与金标表在同一粒度上，口径自洽。

注意事项
--------
1. 只归并 `type=rule` 且 `role=level_definition` 的条款；申诉、学籍等普通条款
   按 doc_id 各自成类，不做任何合并（噪声卡也就不会被并掉）；
2. 只作用于**评分用的行**，索引与候选仍是全库，不删除任何文档；
3. 原值保留在 `gold_docs_strict` / `retrieved_strict`，随时可切回严格口径。
"""

LEVEL_ROLE = "level_definition"


def _level_of(doc):
    """等级条款返回其 level，其余返回 None。"""
    fields = doc.get("fields") or {}
    if doc.get("type") == "rule" and fields.get("role") == LEVEL_ROLE and fields.get("level"):
        return str(fields["level"])
    return None


def gold_classes(docs):
    """返回 ({doc_id: 同类 doc_id 集合}, {doc_id: doc})，未归并的文档自成一类。"""
    groups = {}
    for doc in docs:
        level = _level_of(doc)
        key = level if level else ("doc", doc["doc_id"])
        groups.setdefault(key, set()).add(doc["doc_id"])

    mapping = {}
    for doc in docs:
        level = _level_of(doc)
        key = level if level else ("doc", doc["doc_id"])
        mapping[doc["doc_id"]] = set(groups[key])
    return mapping, {d["doc_id"]: d for d in docs}


def class_reps(mapping):
    """每个 doc_id 映射到其等价类代表 id（类内排序取最小）。"""
    reps = {}
    for doc_id, members in mapping.items():
        reps[doc_id] = min(members)
    return reps


def classify_rows(rows, mapping):
    """
    把 gold 与 retrieved 都换成等价类代表 id，retrieved 按首次出现去重。

    未命中任何类的 retrieved id 保持原样（正常情况不会出现）。
    """
    reps = class_reps(mapping)

    def rep(doc_id):
        return reps.get(doc_id, doc_id)

    fixed = []
    for row in rows:
        item = dict(row)
        item["gold_docs_strict"] = list(row.get("gold_docs") or [])
        item["retrieved_strict"] = list(row.get("retrieved") or [])

        golds, seen = [], set()
        for doc_id in row.get("gold_docs") or []:
            r = rep(doc_id)
            if r not in seen:
                seen.add(r)
                golds.append(r)
        item["gold_docs"] = golds

        hits, seen = [], set()
        for doc_id in row.get("retrieved") or []:
            r = rep(doc_id)
            if r not in seen:
                seen.add(r)
                hits.append(r)
        item["retrieved"] = hits
        fixed.append(item)
    return fixed


def expand_gold(golds, mapping):
    """把一个 gold 列表扩成其等价类并集（仅查看用，评分请走 classify_rows）。"""
    out = set()
    for doc_id in golds or []:
        out.update(mapping.get(doc_id, {doc_id}))
    return out
