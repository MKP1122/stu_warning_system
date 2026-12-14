# -*- coding: utf-8 -*-
"""导入留档：把某次导入后的全量判级结论存一份。
==========================================================================
存档 = sid → level → 生效条款 / 命中条款，落在
results/batches/<dataset_id>/<时间戳>.json，只写不读，页面里没有入口。

用途只有一个：将来要回看「这一版导入时，谁是红的、按哪条判的」，
直接读目录即可（读法见 readme 第三节）。刻意不做浏览界面，也不参与判级：
存档里的结论永远是存档那一刻的结果，要看当前等级请走 store.level_of。
"""
import json
import os
import time
from collections import Counter

from web import store

BATCH_DIR = os.path.join(store.ROOT, "results", "batches")

#: 存档里出现的等级及其严重度次序（0 最严重），与工作台口径一致
ORDER = ("RED", "ORANGE", "YELLOW", "BLUE", "NORMAL", "UNKNOWN")


def dir_of(dataset_id):
    return os.path.join(BATCH_DIR, dataset_id)


def snapshot_paths(dataset_id):
    """按文件名（时间戳）升序返回存档路径；文件名即先后。"""
    try:
        names = sorted(n for n in os.listdir(dir_of(dataset_id)) if n.endswith(".json"))
    except OSError:
        return []
    return [os.path.join(dir_of(dataset_id), n) for n in names]


def _load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _collect(dataset_id):
    """当前复算结果 → (info, students, counts)；存的就这一份结构。"""
    cache = store.desk(dataset_id)
    students, counts = {}, Counter()
    for sid, s in cache["by_sid"].items():
        basis, rules = store.desk_rules(s)
        level = store.level_of(s)
        students[sid] = {
            "level": level,
            "basis": basis,
            "hits": [r["key"] for r in rules if r["state"] == "hit"],
        }
        counts[level] += 1
    return cache["info"], students, counts


def save_snapshot(dataset_id=None, trigger="import"):
    """把当前判级结果落成一份存档，返回 (存档信息, 是否新建)。

    与最新一份内容完全相同时不重复写，返回 False——同一份数据反复导入
    不该把目录堆满一模一样的文件。同一秒内多次保存加 `-2` 后缀，不覆盖。
    """
    info, students, counts = _collect(dataset_id)
    ds_id = info["id"]
    paths = snapshot_paths(ds_id)
    if paths:
        latest = _load(paths[-1])
        if (latest.get("students") or {}) == students:
            return {"file": os.path.basename(paths[-1]),
                    "created_at": latest.get("created_at") or "",
                    "trigger": latest.get("trigger") or "",
                    "total": len(students),
                    "counts": dict(counts)}, False

    created_at = time.strftime("%Y-%m-%d %H:%M:%S")
    stamp = time.strftime("%Y%m%dT%H%M%S")
    os.makedirs(dir_of(ds_id), exist_ok=True)
    path = os.path.join(dir_of(ds_id), "%s.json" % stamp)
    n = 2
    while os.path.exists(path):
        path = os.path.join(dir_of(ds_id), "%s-%d.json" % (stamp, n))
        n += 1
    payload = {
        "dataset": ds_id,
        "dataset_name": info.get("name") or ds_id,
        "created_at": created_at,
        "trigger": trigger,
        "levels": list(ORDER),
        "counts": dict(counts),
        "students": students,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    return {"file": os.path.basename(path), "created_at": created_at,
            "trigger": trigger, "total": len(students), "counts": dict(counts)}, True
