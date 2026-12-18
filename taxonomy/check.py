# -*- coding: utf-8 -*-
"""校验 taxonomy/taxonomy.json 与仓库现状是否一致。

用法：
    python -m taxonomy.check [taxonomy.json]

退出码：0 通过；1 有错误（逐条打印出错的字段路径）。
"""
import sys

from taxonomy.load import TAXONOMY_PATH, load, validate


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ("-h", "--help"):
        print("用法：python -m taxonomy.check [taxonomy.json]")
        return 0
    if len(args) > 1:
        print("用法：python -m taxonomy.check [taxonomy.json]")
        return 2
    path = args[0] if args else TAXONOMY_PATH
    try:
        data = load(path)
    except (OSError, ValueError) as exc:
        print("taxonomy 读取失败：%s" % exc)
        return 1
    errors = validate(data)
    if errors:
        print("taxonomy 校验失败：%d 处" % len(errors))
        for err in errors:
            print("  - %s" % err)
        return 1
    print("taxonomy 校验通过：%d 个范式 / %d 条轴 / %d 个实验组 / %d 个谱系基线组"
          % (len(data.get("paradigms") or []), len(data.get("axes") or []),
             len(data.get("experiment_groups") or {}),
             len(data.get("lineage_groups") or {})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
