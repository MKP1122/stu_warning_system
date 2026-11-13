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

2. ``DEMO_STUDENTS`` —— 5 名知识图谱示例学生（2023001~2023005）。
   多跳问答（``data/qa.py``）以他们为起点，图谱（``data/kg.py``）也只把他们
   编进三元组：4424 名学生若全部入图会产生 5 万余条「学生-课程」边，把课程
   节点的出度抬到数千，2~4 跳搜索的动作空间会被噪声边淹没。故图谱保留这 5
   个锚点学生，预警推理则用真实数据，两者互不干扰。

学生字典的字段：
    name / major / gender / age / study_mode / scholarship / fees_paid / debt /
    admission_grade / gpa / failed_courses / failed_credits / absence_rate /
    trend / courses /
    sem1_avg / sem2_avg / sem1_pass_rate / sem2_pass_rate / total_avg /
    failed_courses_total / no_eval_rate /
    dataset_level / dataset_level_raw / dataset_reason / outcome

其中 ``gpa / failed_courses / failed_credits / absence_rate / trend / courses``
是三种推理方法使用的输入；``sem*``、``dataset_*``、``outcome`` 只作展示与口径对照，
不参与推理（``outcome`` 是事后标签，泄露会构成作弊）。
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
# 知识图谱示例学生（多跳问答的锚点，不参与 4424 人批量推理）
# 保留原字段结构，供 data/kg.py、data/qa.py、search/ 系列使用。
# --------------------------------------------------------------------------
DEMO_STUDENTS = {
    "2023001": {
        "name": "张三",
        "courses": {"高等数学": 85, "大学英语": 78, "程序设计": 92, "线性代数": 88,
                    "数据结构": 88, "算法分析": 85},
        "failed_courses": 0,
        "failed_credits": 0,
        "absence_rate": 0.05,   # 5%
        "gpa": 3.5,
        "trend": "stable"       # stable / declining
    },
    "2023002": {
        "name": "李四",
        "courses": {"高等数学": 55, "大学英语": 62, "程序设计": 48, "线性代数": 70,
                    "编译原理": 48},
        "failed_courses": 2,
        "failed_credits": 6,
        "absence_rate": 0.25,   # 25%
        "gpa": 1.8,
        "trend": "declining"
    },
    "2023003": {
        "name": "王五",
        "courses": {"高等数学": 40, "大学英语": 35, "程序设计": 42, "线性代数": 48,
                    "操作系统": 40},
        "failed_courses": 4,
        "failed_credits": 14,
        "absence_rate": 0.45,   # 45%
        "gpa": 0.9,
        "trend": "declining"
    },
    "2023004": {
        "name": "赵六",
        "courses": {"高等数学": 68, "大学英语": 72, "程序设计": 58, "线性代数": 65,
                    "数据库原理": 65},
        "failed_courses": 1,
        "failed_credits": 3,
        "absence_rate": 0.12,   # 12%
        "gpa": 2.3,
        "trend": "stable"
    },
    "2023005": {
        "name": "钱七",
        "courses": {"高等数学": 90, "大学英语": 88, "程序设计": 95, "线性代数": 92,
                    "数据结构": 95, "算法分析": 93, "人工智能": 90, "机器学习": 92},
        "failed_courses": 0,
        "failed_credits": 0,
        "absence_rate": 0.02,   # 2%
        "gpa": 3.8,
        "trend": "stable"
    },
}
