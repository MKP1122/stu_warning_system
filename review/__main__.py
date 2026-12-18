# -*- coding: utf-8 -*-
"""
`python -m review` 入口：按子命令分发。

    python -m review lineage [参数]     # 跑 S / N 两个谱系基线组
    python -m review matrix             # 七组 + S/N 并表（口径 v1）
    python -m review figure             # taxonomy.json → results/review/framework.svg
"""

import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("用法：python -m review {lineage,matrix,figure} [参数]")
        print("  lineage   跑 S（符号）/ N（神经）两个谱系基线组")
        print("  matrix    七组与谱系组并表 → results/review/matrix.{csv,json}")
        print("  figure    分类框架图 → results/review/framework.svg")
        return 0
    command, rest = argv[0], argv[1:]
    if command == "lineage":
        from review import lineage
        return lineage.main(rest)
    if command == "matrix":
        from review import matrix
        return matrix.main(rest)
    if command == "figure":
        from review import figure
        return figure.main(rest)
    print("未知子命令：%s（可用：lineage, matrix, figure）" % command)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
