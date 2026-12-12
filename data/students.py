# -*- coding: utf-8 -*-
"""
学生学业数据（唯一数据源）
=========================

本模块有三种消费者，各自需要的学生集合不同，因此这里分成两份数据：

1. ``STUDENTS`` —— 真实学业预警数据集（4424 名，来自 UCI #697 的学生辍学
   与学业成功预测数据集，见 ``data/students_real.json`` 与 ``DATASET_META``）。
   预警推理（归结 / D-S / 贝叶斯网络）与 Web 页面全部基于它。
   字段口径（映射与补齐规则）见 ``DATASET_META["mapping"]``，原始 Excel →
   JSON 的转换在 ``tools/import_students_xlsx.py``。

2. ``KG_STUDENTS`` —— 从上述 4424 名真实学生里分层抽样接入知识图谱的一小批
   学生（学号、姓名、GPA、挂科门数、专业、标注档位全部来自真实数据）。
   多跳问答（``qa_rag.json`` 的学号题）以其中两名为起点，图谱（``data/kg.py``）只把这
   批学生编进三元组：4424 人若全部入图会产生 5 万余条「学生-课程」边，把课程
   节点的出度抬到数千，2~4 跳搜索的动作空间会被噪声边淹没。故按规模适中原则
   只接入约 35 名（分层抽样、五档均衡）；预警推理仍用全量 4424 人，两者互不干扰。

   真实数据集不含本项目课程体系的选课记录（其 ``courses`` 是各专业自己的
   课程目录），因此这里按「公共基础层 + 按数据集标注分轨」把真实学生还原到
   图谱课程体系：真实课程目录里同名的课程直接采用真实分数，缺失的课程按
   培养方案补齐、成绩按真实 GPA 折算，挂科门数把末尾几门压到不及格。
   该映射只用于构造多跳问答的搜索空间，不代表学生的真实修课记录。

学生字典的字段：
    name / major / gender / age / study_mode / fees_paid /
    admission_grade / gpa / failed_courses / failed_credits / absence_rate /
    trend / courses /
    sem1_avg / sem2_avg / sem1_pass_rate / sem2_pass_rate /
    failed_courses_total /
    dataset_level / dataset_level_raw / dataset_reason / outcome

其中 ``gpa / failed_courses / failed_credits / absence_rate / trend`` 是三种
预警推理方法使用的输入；``courses`` 是各专业真实课程目录，只在给 35 名 KG
学生回填真实分数时被读取（``_restore_kg_courses``），其余学生的目录仅存档备查。

``sem*``、``dataset_*``、``outcome`` 留在原始数据文件里备查，不参与推理，
也不在任何页面或接口展示（``outcome`` 是事后标签，泄露会构成作弊）；
其中 ``dataset_level`` 另被 KG 分层抽样用作分档依据（``_select_kg_students``），
``dataset_level_raw`` 与 ``dataset_reason`` 只存档。仅有 ``sem1_avg / sem2_avg``
会随画像进语料（``trend`` 的定义依据），``sem*_pass_rate`` 与其余字段无消费方。

``KG_STUDENTS`` 另带两个字段：``source_courses`` 存档上面的真实课程目录，
``courses`` 是图谱口径的选课明细（供 ``data/kg.py`` 生成三元组）。两者含义
不同，不要混用。

导入时的 ``total_avg`` / ``no_eval_rate`` 只是推导 gpa / absence_rate 的中间量，
不写入学生字典；原表的奖学金 / 欠款两列全项目无消费方，同样不写入（见
``tools/import_students_xlsx.py``）。
"""
import json
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_PATH = os.path.join(_HERE, "students_real.json")

if not os.path.exists(_DATA_PATH):
    raise RuntimeError(
        "缺少数据文件 data/students_real.json。\n"
        "请先运行：python tools/import_students_xlsx.py --xlsx <数据集.xlsx>")

with open(_DATA_PATH, encoding="utf-8") as _f:
    _PAYLOAD = json.load(_f)

#: 数据集元信息（来源、许可、等级分布、字段映射、补齐口径）
DATASET_META = _PAYLOAD["meta"]

#: 学号 -> 学生档案（4424 名真实学生）
STUDENTS = _PAYLOAD["students"]

# --------------------------------------------------------------------------
# 接入知识图谱的真实学生（多跳问答锚点，不参与 4424 人批量推理）
# --------------------------------------------------------------------------
#: 图谱课程体系的公共基础层（对应 COURSE_PREREQUISITES 的先导课）
KG_BASE_COURSES = ("高等数学", "大学英语", "程序设计", "线性代数")

#: 按数据集自带标注（dataset_level）分轨，避免样本全挤在先修 DAG 的同一分支
KG_TRACKS = {
    "NORMAL": ("数据结构", "算法分析", "人工智能", "机器学习"),
    "BLUE":   ("数据结构", "算法分析", "数据库原理", "操作系统"),
    "YELLOW": ("离散数学", "数据结构", "数据库原理", "编译原理"),
    "ORANGE": ("离散数学", "数据结构", "操作系统", "编译原理"),
    "RED":    ("离散数学", "数据结构", "编译原理"),
}

#: 优先接入的专业：其真实课程目录与图谱课程体系重合最多（4 门同名课程）
KG_SOURCE_MAJOR = "信息工程"

# 两名 QA 锚点的选课清单按题目覆盖固定：10 道多跳题里有 5 道以学生为起点，
# 它们的标准答案路径依赖「线性代数 / 人工智能 / 机器学习 / 编译原理」等边。
# 固定清单可保证换真实学生后 path、goal、关系序列与实验口径逐位不变；
# 姓名、学号、GPA、挂科等属性仍全部来自真实数据，成绩也由真实数据折算。
_QA_STAR_COURSES = ("高等数学", "大学英语", "程序设计", "线性代数",
                    "数据结构", "算法分析", "人工智能", "机器学习")
_QA_FAIL_COURSES = ("高等数学", "大学英语", "程序设计", "线性代数", "编译原理")

_KG_PROFILE_FIELDS = ("sid", "name", "major", "gpa", "failed_courses",
                      "failed_credits", "absence_rate", "trend", "dataset_level")


def _restore_kg_courses(profile, course_names):
    """把一名真实学生还原到图谱课程体系：真实分数优先，缺失按 GPA 折算。"""
    real = profile.get("courses") or {}
    base = round(40 + 15 * profile["gpa"])     # 0~4 制 → 百分制（2.0≈70 及格线）
    out = {}
    for i, name in enumerate(course_names):
        out[name] = (int(real[name]) if name in real
                     else max(0, min(100, base - (i % 3) * 3)))
    # 真实挂科门数 → 把分数最低的几门压到不及格，保留学业层次差异
    n_fail = min(int(profile.get("failed_courses", 0)), max(len(out) - 1, 0))
    for i, name in enumerate(sorted(out, key=lambda c: (out[c], c))[:n_fail]):
        out[name] = min(out[name], 55 - 3 * i)
    return out


def _select_kg_students():
    """确定性分层抽样：2 名 QA 锚点 + 5 个标注档各取 6~7 名，共 35 名。

    只从「信息工程」专业里挑：该专业的真实课程目录与图谱课程体系同名课程
    最多，补齐其余课程的口径最自然。全部按 sid / gpa 排序，无随机性，
    任何机器上重跑都得到同一批学生。

    抽样方式：每档按 gpa 排序后**等距**取点（含档内最好与最差分位），
    保证图谱里同时有该档的较好与较差样本；若某档样本不足导致总数不到
    目标值，再从同专业剩余样本顺序补齐，最后截断到 TARGET。
    """
    TARGET = 35
    pool = sorted((sid, p) for sid, p in STUDENTS.items()
                  if p["major"] == KG_SOURCE_MAJOR)
    levels = ("NORMAL", "BLUE", "YELLOW", "ORANGE", "RED")

    # 锚点 A：无挂科、成绩最好的优等生（承接 Q1/Q6/Q8/Q10）
    cand_a = [(sid, p) for sid, p in pool
              if p["failed_courses"] == 0 and p["gpa"] >= 3.0
              and p["trend"] == "stable" and p["dataset_level"] in ("NORMAL", "BLUE")]
    star = min(cand_a, key=lambda x: (-x[1]["gpa"], x[0]))[0] if cand_a else pool[0][0]

    # 锚点 B：有挂科且成绩下滑的学生（承接 Q4）
    cand_b = [(sid, p) for sid, p in pool
              if p["failed_courses"] >= 2 and p["trend"] == "declining"]
    fail = (min(cand_b, key=lambda x: (abs(x[1]["failed_courses"] - 2), x[0]))[0]
            if cand_b else pool[-1][0])

    chosen = [star, fail]
    per = (TARGET - 2) // len(levels)            # 6
    extra = (TARGET - 2) - per * len(levels)     # 3 → 前 3 档各多 1 名
    for i, level in enumerate(levels):
        rows = sorted(((sid, p) for sid, p in pool
                       if p["dataset_level"] == level),
                      key=lambda x: (x[1]["gpa"], x[0]))
        if not rows:
            continue
        take = per + (1 if i < extra else 0)      # 7,7,7,6,6
        n = len(rows)
        idxs = sorted({min(int(round(k * (n - 1) / max(take - 1, 1))), n - 1)
                       for k in range(take)})
        for pos in idxs:
            sid = rows[pos][0]
            if sid not in chosen:
                chosen.append(sid)
    # 兜底补齐：若某档样本不足，从同专业剩余样本顺序补到 TARGET
    for sid, p in pool:
        if len(chosen) >= TARGET:
            break
        if sid not in chosen and p["dataset_level"] in levels:
            chosen.append(sid)
    return star, fail, chosen[:TARGET]


KG_QA_STAR, KG_QA_FAIL, _KG_IDS = _select_kg_students()

#: 学号 -> 图谱学生档案（真实属性 + 图谱口径的选课明细）
KG_STUDENTS = {}
for _sid in _KG_IDS:
    _p = STUDENTS[_sid]
    _names = (_QA_STAR_COURSES if _sid == KG_QA_STAR else
              _QA_FAIL_COURSES if _sid == KG_QA_FAIL else
              KG_BASE_COURSES + KG_TRACKS.get(_p["dataset_level"], ()))
    _row = {k: _p[k] for k in _KG_PROFILE_FIELDS}
    _row["source_courses"] = dict(_p.get("courses") or {})  # 真实课程目录，仅存档
    _row["courses"] = _restore_kg_courses(_p, _names)       # 图谱口径选课
    _row["kg_role"] = ("QA 锚点·优等生" if _sid == KG_QA_STAR else
                       "QA 锚点·挂科生" if _sid == KG_QA_FAIL else "分层样本")
    KG_STUDENTS[_sid] = _row

#: 图谱学生学号（供 search/graph.py 登记实体类型）
KG_STUDENT_IDS = tuple(KG_STUDENTS)

#: 锚点姓名（供 QA 题面，随数据自动变化）
KG_QA_STAR_NAME = KG_STUDENTS[KG_QA_STAR]["name"]
KG_QA_FAIL_NAME = KG_STUDENTS[KG_QA_FAIL]["name"]
