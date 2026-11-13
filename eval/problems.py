# -*- coding: utf-8 -*-
"""
==========================================================================
问题建模工具：把多跳问答（data/qa.py）转成状态空间搜索可跑的「问题」。

这是实验与评价共用的轻量模块，被 eval/metrics.py、experiments.py、
generate_deliverables.py 复用，保证「题目 → 搜索问题」的编码口径唯一，
不会因拷贝实现而漂移。

提供：
  build_problems()            把 QA_SET 全部转成问题 dict（含 train/val 划分）
  relations_of(qa)            从标准路径抽「题目关系序列」（typed 动作的约束）
  load_problems()             等价于 build_problems()，供 metrics 调用
  check_qa_against_graph()    QA 的 ground-truth 路径/目标必须都在图里
  check_ground_truth_path()   标准路径必须能被 typed 搜索复现
  pad / rule / title          中英混排的表格对齐与分节打印
==========================================================================
"""

import sys
import unicodedata

from data.qa import QA_SET
from data.kg import KG_TRIPLES
from search.graph import build_knowledge_graph


# ----------------------------- 输出对齐 -----------------------------
def _width(text):
    """按东亚宽字符算显示宽度，保证中英混排的表格对齐。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
               for ch in str(text))


def pad(text, width):
    text = str(text)
    return text + " " * max(width - _width(text), 0)


def rule(char="=", width=100):
    return char * width


def title(text):
    print("\n" + rule())
    print(text)
    print(rule())


# ----------------------------- QA → 搜索问题 -----------------------------
def relations_of(qa):
    """
    从标准路径里抽出「题目的关系序列」（typed 模式的动作约束）。

    只取关系、不取中间实体：实体仍由搜索自己找。
    沿标准路径从头走到第一个目标实体，途经的关系就是这条推理链。
    """
    edges = list(qa["path"])
    goals = set(qa["goal"])
    chain = []
    current = qa["start"]
    guard = 0
    while current not in goals and guard <= len(edges):
        guard += 1
        edge = next((e for e in edges if e[0] == current), None)
        if edge is None:
            return None
        chain.append(edge[1])
        current = edge[2]
    return tuple(chain)


def _split_of(qa):
    """训练/留出划分：Q1~Q7 训练、Q8~Q10 留出；学生起点题 S 按序号奇偶交替。"""
    qid = qa["id"]
    if qid.startswith("Q"):
        return "train" if int(qid[1:]) <= 7 else "val"
    if qid.startswith("S"):
        return "train" if (int(qid[1:]) % 2 == 1) else "val"
    return "train"


def build_problems():
    """把 QA_SET 转成搜索问题：typed 模式的 hops = 关系序列长度。"""
    problems = []
    for qa in QA_SET:
        relations = relations_of(qa)
        problems.append({
            "qa": qa,
            "start": qa["start"],
            "goals": list(qa["goal"]),
            "relations": relations,
            "hops_free": qa["hops"],
            "hops_typed": len(relations) if relations else qa["hops"],
            "split": _split_of(qa),
        })
    return problems


# metrics.py 早期以 load_problems 命名复用，这里直接别名，避免两处实现漂移。
load_problems = build_problems


# ----------------------------- 数据校验 -----------------------------
def check_qa_against_graph(graph):
    """QA 的 ground-truth 路径与目标必须都在图里，否则搜索层无从谈起。"""
    triple_set = {(h, r, t) for h, r, t in KG_TRIPLES}
    bad = []
    for qa in QA_SET:
        for h, r, t in qa["path"]:
            if (h, r, t) not in triple_set:
                bad.append("%s 缺边 %s-%s->%s" % (qa["id"], h, r, t))
        for g in qa["goal"]:
            if g not in graph.entities:
                bad.append("%s 目标 %s 不在图中" % (qa["id"], g))
    if bad:
        print("[FAIL] 数据校验失败：")
        for item in bad:
            print("   -", item)
        sys.exit(1)
    print("[OK] 数据校验通过：%d 条 QA 的标准路径与目标实体全部在图谱中"
          % len(QA_SET))


def check_ground_truth_path(problems):
    """
    标准路径本身必须能被 typed 搜索复现：关系序列逐位对上，
    且每一跳的三元组都真的存在于 QA 的 path 里。
    """
    bad = []
    for p in problems:
        qa = p["qa"]
        rel_seq = [t[1] for t in qa["path"]]
        if p["relations"] is None:
            bad.append("%s 标准路径不是一条从起点到目标的链" % qa["id"])
            continue
        # typed 序列应是标准路径关系串的前缀（分叉题只走其中一支）
        if tuple(rel_seq[:len(p["relations"])]) != p["relations"]:
            bad.append("%s 关系序列与标准路径不一致" % qa["id"])
    if bad:
        print("[FAIL] 标准路径校验失败：")
        for item in bad:
            print("   -", item)
        sys.exit(1)
