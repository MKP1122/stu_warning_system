# -*- coding: utf-8 -*-
"""数据集落盘：写 students.json 并维护 data/datasets/index.json。
==========================================================================
CLI（`python -m ingest`）与 `/import` 上传页共用这一份逻辑，
避免两条导入路径对 meta 结构、索引写法各写一套。
"""
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(ROOT, "data", "datasets")
INDEX_PATH = os.path.join(DATASETS_DIR, "index.json")


def load_index():
    try:
        with open(INDEX_PATH, encoding="utf-8") as f:
            idx = json.load(f)
    except (OSError, ValueError):
        idx = {"default": None, "datasets": []}
    idx.setdefault("datasets", [])
    return idx


def save_index(idx):
    os.makedirs(DATASETS_DIR, exist_ok=True)
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(idx, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_dataset(dataset_id, records, name="", source="", source_file="",
                  headers=None, mapping=None, report=None):
    """把标准记录写成 data/datasets/<id>/students.json，并登记进索引。

    返回 (索引条目, meta)。同名数据集是原地覆盖，索引里始终只有一条。
    """
    ds_dir = os.path.join(DATASETS_DIR, dataset_id)
    os.makedirs(ds_dir, exist_ok=True)
    imported_at = time.strftime("%Y-%m-%d %H:%M:%S")

    payload = {
        "meta": {
            "dataset": dataset_id,
            "name": name or dataset_id,
            "source": source or source_file,
            "rows": 0,                      # 写完后按实际入库人数回填
            "imported_at": imported_at,
            "source_file": source_file,
            "source_headers": list(headers or []),
            "mapping": mapping or {},
            "missing_level_fields": (report or {}).get("missing_level_fields", []),
            "report": report or {},
        },
        "students": {},
    }
    for rec in records:
        # str(None) 会得到字面量 "None"，既不是学号也不该变成主键：空的直接跳过
        sid = str(rec.get("sid") or "").strip()
        if not sid:
            continue
        rec["sid"] = sid
        payload["students"][sid] = rec
    payload["meta"]["rows"] = len(payload["students"])

    with open(os.path.join(ds_dir, "students.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    entry = {
        "id": dataset_id,
        "name": name or dataset_id,
        "path": "data/datasets/%s/students.json" % dataset_id,
        "source": source or source_file,
        "rows": len(payload["students"]),
        "imported_at": imported_at,
        "missing_level_fields": payload["meta"]["missing_level_fields"],
    }
    idx = load_index()
    idx["datasets"] = [d for d in idx["datasets"] if d.get("id") != dataset_id] + [entry]
    if not idx.get("default"):
        idx["default"] = dataset_id
    save_index(idx)
    return entry, payload["meta"]
