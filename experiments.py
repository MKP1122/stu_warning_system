# -*- coding: utf-8 -*-
"""
==========================================================================
旧对比实验入口（已下线，保留导入壳）
==========================================================================
本文件原来的内容是「BFS / A*(h=0) / A*(固定 h) / A*(GA-h) / MCTS(5 seeds)」
三算法对比 + 四指标主表 + 三段式分析，约 330 行。按《实现方案_对比式语义约束
RAG》步骤一，这套对比主体随 MCTS 一起删除：

  • `search/mcts.py` 整文件删除 —— 分支价值由双塔打分直接给出，
    随机模拟在 30ms 预算下更噪、不可复现；
  • 依赖它的对比分支（E1 的 mcts 行、E5 的 mcts_policy、断言里的
    "MCTS 同种子可复现"）随之删除；
  • 旧的四指标主表与三段式分析属于「判等级 / 寻路」时代的实验口径，
    新口径是 A/B/C 九组 RAG 实验，入口在步骤六重写的 experiments.py。

为什么还留这个文件
------------------
`eval/deliverables.py`（/kg 页面的数据层，按方案冻结不改）在模块顶层
`from experiments import collect_silent`，`eval/*.py`、`viz/` 又通过它串在
`import app` 的导入链上。若直接删文件，`python -c "import app"` 会以
ModuleNotFoundError 失败，旧页面连启动都做不到。因此这里只保留一个导入壳：
函数签名与旧版一致，被调用时抛出带明确指引的异常，绝不静默返回假数据。

    python -c "import app"        # 正常（只导入，不跑实验）
    python experiments.py         # 明确报「已下线」并给出新入口
"""
import sys

#: 新入口（步骤六落地）
NEW_ENTRY = "python experiments.py --groups all（步骤六：pipeline.py + 九组实验）"

_MESSAGE = (
    "旧对比实验入口已下线：MCTS 内核与三算法主表已按方案步骤一删除。\n"
    "  • 语料层：python -m data.corpus --check\n"
    "  • 问答集：python -m data.qa_rag --check\n"
    "  • 新实验入口：%s\n"
    "旧 /kg 页面依赖此处返回的旧口径数字，因此页面数据在新入口落地前不可用；\n"
    "app.py 与 eval/report.py 仍保持冻结，保证 `import app` 与旧路由可启动。" % NEW_ENTRY
)


def collect_silent(quick=False, live=False):
    """旧 /kg 数据层的唯一数字来源（保留签名，调用即报错，见模块说明）。"""
    raise RuntimeError(_MESSAGE)


def main(quick=None, live=None):
    """旧命令行入口：直接退出，并把新入口打在控制台上。"""
    print(_MESSAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
