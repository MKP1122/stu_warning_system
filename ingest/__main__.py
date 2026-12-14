# -*- coding: utf-8 -*-
"""导入入口：`python -m ingest --file x.csv --dataset ds_2026 --name "2026 级"`。"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(ROOT, "data", "datasets")
INDEX_PATH = os.path.join(DATASETS_DIR, "index.json")

sys.path.insert(0, ROOT)

from ingest.mapping import apply_mapping, guess_mapping            # noqa: E402
from ingest.reader import read_table                               # noqa: E402
from ingest.schema import ALIASES, LEVEL_FIELDS                    # noqa: E402
from ingest.validate import summary, validate                      # noqa: E402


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


def main(argv=None):
    ap = argparse.ArgumentParser("ingest", description="把外部学生表导入成工作台可用的数据集")
    ap.add_argument("--file", required=True, help="csv / xlsx / json")
    ap.add_argument("--dataset", required=True, help="数据集 id，例如 ds_2026")
    ap.add_argument("--name", default="", help="数据集显示名")
    ap.add_argument("--source", default="", help="数据来源说明")
    ap.add_argument("--map", dest="mapfile", help="映射 JSON；不给则按列名猜")
    ap.add_argument("--auto", action="store_true", help="按猜到的映射直接导入，不再确认")
    ap.add_argument("--dry-run", action="store_true", help="只打印报告，不落盘")
    ap.add_argument("--force", action="store_true",
                    help="越界值 / 无法识别的枚举取值也照原样写入（默认中断）")
    args = ap.parse_args(argv)

    headers, rows = read_table(args.file)
    if not headers:
        print("表格为空或没有表头：%s" % args.file)
        return 2

    if args.mapfile:
        with open(args.mapfile, encoding="utf-8") as f:
            mapping = json.load(f)
    else:
        mapping = guess_mapping(headers, ALIASES)
        print("按列名猜到的映射（%d 个字段）：" % len(mapping))
        print(json.dumps(mapping, ensure_ascii=False, indent=2))
        if not args.auto:
            print("\n确认无误后重跑并加 --auto，或写一份映射文件用 --map 指定。")
            return 3 if not mapping else 0

    if not any(spec.get("from") for spec in mapping.values()):
        print("映射为空：没有任何列名能对上标准字段，请用 --map 手工指定。")
        return 2

    records, errors = apply_mapping(rows, mapping)
    report = validate(records)
    print("\n" + summary(report))
    for e in errors[:10]:
        print("  第 %s 行（%s）：%s" % (e["line"], e["sid"], "; ".join(e["problems"])))
    if len(errors) > 10:
        print("  …另有 %d 行有问题" % (len(errors) - 10))
    if not records:
        print("没有可导入的记录。")
        return 2

    if args.dry_run:
        print("\n--dry-run：未写入任何文件。")
        return 0

    blocking = len(report["out_of_range"]) + len(report["bad_enums"])
    if blocking and not args.force:
        print("\n导入已中断：越界 %d 处、枚举异常 %d 处（明细见上）。"
              % (len(report["out_of_range"]), len(report["bad_enums"])))
        print("先改数据或映射；确认就是要按原值入库，再加 --force 重跑。")
        return 4

    ds_dir = os.path.join(DATASETS_DIR, args.dataset)
    os.makedirs(ds_dir, exist_ok=True)
    payload = {
        "meta": {
            "dataset": args.dataset,
            "name": args.name or args.dataset,
            "source": args.source or os.path.basename(args.file),
            "rows": len(records),
            "imported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source_file": os.path.basename(args.file),
            "source_headers": headers,
            "mapping": mapping,
            "missing_level_fields": report["missing_level_fields"],
            "report": report,
        },
        "students": {},
    }
    for rec in records:
        sid = str(rec["sid"]).strip()
        rec["sid"] = sid
        payload["students"][sid] = rec
    with open(os.path.join(ds_dir, "students.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    idx = load_index()
    entry = {
        "id": args.dataset,
        "name": args.name or args.dataset,
        "path": "data/datasets/%s/students.json" % args.dataset,
        "source": args.source or os.path.basename(args.file),
        "rows": len(records),
        "imported_at": payload["meta"]["imported_at"],
        "missing_level_fields": report["missing_level_fields"],
    }
    idx["datasets"] = [d for d in idx["datasets"] if d.get("id") != args.dataset] + [entry]
    if not idx.get("default"):
        idx["default"] = args.dataset
    save_index(idx)

    print("\n写入 data/datasets/%s/students.json（%d 人）" % (args.dataset, len(records)))
    print("索引已更新，工作台地址：/desk?ds=%s" % args.dataset)
    if report["missing_level_fields"]:
        print("注意：该数据集缺 %s，判级为兜底口径，页面会标注。"
              % ", ".join(report["missing_level_fields"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
