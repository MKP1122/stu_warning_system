# -*- coding: utf-8 -*-
"""
多跳问答集 QA_SET（2~4 跳）

每条记录字段：
  id        问答编号
  question  自然语言问题
  start     起始实体（图谱中存在的实体名，可为学号/课程/教师/专业/知识点）
  goal      目标实体集合（搜索到达其中任一即算成功）
  hops      参考路径的边数（最长分支）
  path      标准推理路径（三元组列表，作为 ground-truth / 评估对照）
  answer    标准答案（自然语言）

设计覆盖：
  - 跳数：2 跳 / 3 跳 / 4 跳
  - 关系：选修、先修、授课/授课教师、开设/所属专业、包含知识点/属于课程
  - 实体：学生、课程、教师、专业、知识点

题目构成：
  - Q1~Q10 为人工设计题（覆盖课程/教师/专业/知识点起点与 2/3/4 跳）。
  - S01~S12 为自动生成的学生起点题：从接入图谱的 35 名真实学生中
    （排除 2 名 QA 锚点）按标注档均衡抽 12 名，各出 1 题，路径用该生
    图谱口径选课明细里的真实课程，保证 ground-truth 与图谱三元组逐位吻合
    （生成逻辑见文件末尾 build_student_qa，训练/留出划分见 eval/problems._split_of）。

学生起点题（Q1/Q4/Q6/Q8/Q10 与 S01~S12）的学号与姓名来自真实数据集分层抽样
接入图谱的学生（data/students.py 的 KG_QA_STAR / KG_QA_FAIL / KG_STUDENTS），
不写死在题面里。
"""

from .students import (KG_QA_STAR, KG_QA_FAIL,
                       KG_QA_STAR_NAME, KG_QA_FAIL_NAME,
                       KG_STUDENTS, KG_BASE_COURSES)

QA_SET = [
    # ---------- 2 跳 ----------
    {
        "id": "Q1",
        "question": f"{KG_QA_STAR_NAME}选修的线性代数，其先修课是什么？",
        "start": KG_QA_STAR,
        "goal": ["高等数学"],
        "hops": 2,
        "path": [
            (KG_QA_STAR, "选修", "线性代数"),
            ("线性代数", "先修", "高等数学"),
        ],
        "answer": "线性代数的先修课是高等数学",
    },
    {
        "id": "Q2",
        "question": "张老师授课的程序设计，属于哪个专业？",
        "start": "张老师",
        "goal": ["计算机科学与技术"],
        "hops": 2,
        "path": [
            ("张老师", "授课", "程序设计"),
            ("程序设计", "所属专业", "计算机科学与技术"),
        ],
        "answer": "计算机科学与技术",
    },
    {
        "id": "Q3",
        "question": "梯度下降属于哪门课？该课的先修课是什么？",
        "start": "梯度下降",
        "goal": ["人工智能"],
        "hops": 2,
        "path": [
            ("梯度下降", "属于课程", "机器学习"),
            ("机器学习", "先修", "人工智能"),
        ],
        "answer": "梯度下降属于机器学习；机器学习的先修课是人工智能",
    },

    # ---------- 3 跳 ----------
    {
        "id": "Q4",
        "question": f"{KG_QA_FAIL_NAME}选修的编译原理，其完整先修链是什么？",
        "start": KG_QA_FAIL,
        "goal": ["程序设计"],
        "hops": 3,
        "path": [
            (KG_QA_FAIL, "选修", "编译原理"),
            ("编译原理", "先修", "数据结构"),
            ("数据结构", "先修", "程序设计"),
        ],
        "answer": "编译原理→数据结构→程序设计",
    },
    {
        "id": "Q5",
        "question": "机器学习 的先修链（到数据结构）是什么？",
        "start": "机器学习",
        "goal": ["数据结构"],
        "hops": 3,
        "path": [
            ("机器学习", "先修", "人工智能"),
            ("人工智能", "先修", "算法分析"),
            ("算法分析", "先修", "数据结构"),
        ],
        "answer": "机器学习→人工智能→算法分析→数据结构",
    },
    {
        "id": "Q6",
        "question": f"{KG_QA_STAR_NAME}选修的人工智能，其授课老师还授哪些课？",
        "start": KG_QA_STAR,
        "goal": ["算法分析", "机器学习"],
        "hops": 3,
        "path": [
            (KG_QA_STAR, "选修", "人工智能"),
            ("人工智能", "授课教师", "王老师"),
            ("王老师", "授课", "算法分析"),
        ],
        "answer": "王老师还授算法分析、机器学习",
    },
    {
        "id": "Q7",
        "question": "计算机科学与技术开设的算法分析，包含哪些知识点？",
        "start": "计算机科学与技术",
        "goal": ["时间复杂度", "动态规划"],
        "hops": 3,
        "path": [
            ("计算机科学与技术", "开设", "算法分析"),
            ("算法分析", "包含知识点", "时间复杂度"),
            ("算法分析", "包含知识点", "动态规划"),
        ],
        "answer": "时间复杂度、动态规划",
    },

    # ---------- 4 跳 ----------
    {
        "id": "Q8",
        "question": f"{KG_QA_STAR_NAME}选修的机器学习，其先修链前4层（到数据结构）是什么？",
        "start": KG_QA_STAR,
        "goal": ["数据结构"],
        "hops": 4,
        "path": [
            (KG_QA_STAR, "选修", "机器学习"),
            ("机器学习", "先修", "人工智能"),
            ("人工智能", "先修", "算法分析"),
            ("算法分析", "先修", "数据结构"),
        ],
        "answer": "机器学习→人工智能→算法分析→数据结构",
    },
    {
        "id": "Q9",
        "question": "深度学习 的先修链（到数据结构）是什么？",
        "start": "深度学习",
        "goal": ["数据结构"],
        "hops": 4,
        "path": [
            ("深度学习", "先修", "机器学习"),
            ("机器学习", "先修", "人工智能"),
            ("人工智能", "先修", "算法分析"),
            ("算法分析", "先修", "数据结构"),
        ],
        "answer": "深度学习→机器学习→人工智能→算法分析→数据结构",
    },
    {
        "id": "Q10",
        "question": f"{KG_QA_STAR_NAME}选修的人工智能的授课教师，所授的算法分析的先修课是什么？",
        "start": KG_QA_STAR,
        "goal": ["数据结构"],
        "hops": 4,
        "path": [
            (KG_QA_STAR, "选修", "人工智能"),
            ("人工智能", "授课教师", "王老师"),
            ("王老师", "授课", "算法分析"),
            ("算法分析", "先修", "数据结构"),
        ],
        "answer": "数据结构",
    },
]

# --------------------------------------------------------------------------
# 自动生成的学生起点题：让更多真实学生成为多跳问答起点
# --------------------------------------------------------------------------
def _sample_kg_students_for_qa(n=12):
    """从 KG_STUDENTS 中（排除两名锚点）按档均衡抽 n 名，确定性。"""
    from collections import defaultdict
    others = [(sid, p) for sid, p in KG_STUDENTS.items()
              if sid not in (KG_QA_STAR, KG_QA_FAIL)]
    by_level = defaultdict(list)
    for sid, p in others:
        by_level[p["dataset_level"]].append(sid)
    levels = ("NORMAL", "BLUE", "YELLOW", "ORANGE", "RED")
    chosen, per = [], n // len(levels)
    extra = n - per * len(levels)
    for i, lv in enumerate(levels):
        rows = sorted(by_level.get(lv, []))
        take = per + (1 if i < extra else 0)
        m = len(rows)
        if not m:
            continue
        idxs = sorted({min(int(round(k * (m - 1) / max(take - 1, 1))), m - 1)
                       for k in range(take)})
        for pos in idxs:
            chosen.append(rows[pos])
    return chosen[:n]


def _mk_student_qa(idx, sid, name, path, goal, hops, question, answer):
    return {
        "id": "S%02d" % idx,
        "question": question,
        "start": sid,
        "goal": list(goal),
        "hops": hops,
        "path": path,
        "answer": answer,
    }


def build_student_qa():
    """为一批真实学生生成「以学生为起点」的多跳题（2/3/4 跳）。

    覆盖更多图谱学生作为问答起点：除 2 名 QA 锚点外，再抽取约 12 名真实
    学生各出 1 题。题目路径全部用该生图谱口径选课明细里的真实课程，保证
    标准路径与图谱三元组逐位吻合；关系序列由路径自动抽取（见 eval/problems）。

    生成规则（按学生实际选课，保证 ground-truth 一定在图里）：
      • NORMAL 档（修过机器学习）→ 4 跳：机器学习→人工智能→算法分析→数据结构
      • 其余档优先 2 跳（单先修课，如 线性代数→高等数学 / 离散数学→程序设计）
        或 3 跳（某门课的授课老师还授的另一门课），按序号奇偶交替
    """
    from data.kg import COURSE_PREREQUISITES, TEACHERS
    course2teacher = {c: t for t, cs in TEACHERS.items() for c in cs}
    sids = _sample_kg_students_for_qa(12)
    out = []
    for i, sid in enumerate(sids):
        p = KG_STUDENTS[sid]
        name = p["name"]
        courses = list(p["courses"].keys())
        # 4 跳：机器学习先修链（仅 NORMAL 档学生修过机器学习）
        if "机器学习" in courses:
            out.append(_mk_student_qa(
                len(out) + 1, sid, name,
                [(sid, "选修", "机器学习"),
                 ("机器学习", "先修", "人工智能"),
                 ("人工智能", "先修", "算法分析"),
                 ("算法分析", "先修", "数据结构")],
                ["数据结构"], 4,
                f"{name}选修的机器学习，其先修链前3层（到数据结构）是什么？",
                "机器学习→人工智能→算法分析→数据结构"))
            continue
        # 2 跳：单先修课优先（如 线性代数→高等数学 / 离散数学→程序设计）
        single = [c for c in courses if len(COURSE_PREREQUISITES.get(c, [])) == 1]
        c2 = (single[0] if single
              else next((c for c in courses if COURSE_PREREQUISITES.get(c)), None))
        if c2 is not None and i % 2 == 0:
            pre = COURSE_PREREQUISITES[c2][0]
            out.append(_mk_student_qa(
                len(out) + 1, sid, name,
                [(sid, "选修", c2), (c2, "先修", pre)], [pre], 2,
                f"{name}选修的{c2}，其先修课是什么？",
                f"{c2}的先修课是{pre}"))
            continue
        # 3 跳：某门课的授课老师还授的其他课
        c3 = next((c for c in courses if c not in KG_BASE_COURSES), courses[0])
        t = course2teacher.get(c3)
        others = [c for c in TEACHERS.get(t, []) if c != c3]
        if t and others:
            out.append(_mk_student_qa(
                len(out) + 1, sid, name,
                [(sid, "选修", c3), (c3, "授课教师", t), (t, "授课", others[0])],
                [others[0]], 3,
                f"{name}选修的{c3}，其授课老师{t}还授哪些课？",
                f"{t}还授{others[0]}"))
            continue
        # 兜底 2 跳
        if c2 is not None:
            pre = COURSE_PREREQUISITES[c2][0]
            out.append(_mk_student_qa(
                len(out) + 1, sid, name,
                [(sid, "选修", c2), (c2, "先修", pre)], [pre], 2,
                f"{name}选修的{c2}，其先修课是什么？",
                f"{c2}的先修课是{pre}"))
    return out


QA_SET = QA_SET + build_student_qa()
