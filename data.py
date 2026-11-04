# -*- coding: utf-8 -*-
"""
学生学业预警推理系统 - 数据模块
包含示例学生数据：成绩、挂科、缺勤记录
"""

# 学生数据：学号 -> {姓名, 各科成绩, 挂科门数, 挂科学分, 缺勤率, 绩点}
STUDENTS = {
    "2023001": {
        "name": "张三",
        "courses": {"高等数学": 85, "大学英语": 78, "程序设计": 92, "线性代数": 88},
        "failed_courses": 0,
        "failed_credits": 0,
        "absence_rate": 0.05,   # 5%
        "gpa": 3.5,
        "trend": "stable"       # stable / declining
    },
    "2023002": {
        "name": "李四",
        "courses": {"高等数学": 55, "大学英语": 62, "程序设计": 48, "线性代数": 70},
        "failed_courses": 2,
        "failed_credits": 6,
        "absence_rate": 0.25,   # 25%
        "gpa": 1.8,
        "trend": "declining"
    },
    "2023003": {
        "name": "王五",
        "courses": {"高等数学": 40, "大学英语": 35, "程序设计": 42, "线性代数": 48},
        "failed_courses": 4,
        "failed_credits": 14,
        "absence_rate": 0.45,   # 45%
        "gpa": 0.9,
        "trend": "declining"
    },
    "2023004": {
        "name": "赵六",
        "courses": {"高等数学": 68, "大学英语": 72, "程序设计": 58, "线性代数": 65},
        "failed_courses": 1,
        "failed_credits": 3,
        "absence_rate": 0.12,   # 12%
        "gpa": 2.3,
        "trend": "stable"
    },
    "2023005": {
        "name": "钱七",
        "courses": {"高等数学": 90, "大学英语": 88, "程序设计": 95, "线性代数": 92},
        "failed_courses": 0,
        "failed_credits": 0,
        "absence_rate": 0.02,   # 2%
        "gpa": 3.8,
        "trend": "stable"
    },
}

# 课程-先修关系（用于知识图谱）
COURSE_PREREQUISITES = {
    "程序设计": [],
    "高等数学": [],
    "线性代数": ["高等数学"],
    "大学英语": [],
}

# 预警等级定义
WARNING_LEVELS = {
    "BLUE": "蓝色预警（一般风险）",
    "YELLOW": "黄色预警（中度风险）",
    "RED": "红色预警（重度风险）",
    "NORMAL": "正常",
}

# ======================================================================
# 贝叶斯网络训练数据（用于不确定性推理第二种方法：贝叶斯网络）
# ----------------------------------------------------------------------
# 为了让贝叶斯网络有可学习的参数（条件概率表 CPT），这里额外加入一份
# 历史样本数据（模拟某高校学业预警系统中积累的历史记录）。
# 每条记录是「学生风险特征 → 最终预警等级」的离散化样本。
#
# 离散化阈值（与 STUDENTS 中的原始连续值对应）：
#   gpa_band    : low(<=1.8) / mid(1.8~3.0) / high(>3.0)
#   absence_band: low(<0.10) / mid(0.10~0.25) / high(>0.25)
#   failed_band : f0(0门) / f1(1门) / f2plus(>=2门)
#   trend       : stable(平稳) / declining(下滑)
#   level       : RED / YELLOW / BLUE / NORMAL
# 贝叶斯网络（朴素贝叶斯结构）从这份数据中统计出：
#   先验 P(等级) 与 各证据在给定等级下的似然 P(特征|等级)，
#   再对 5 名在读学生做后验推断 P(等级|证据)。
# ======================================================================
BAYESIAN_TRAINING_RECORDS = [
    {"gpa_band": "low", "absence_band": "mid", "failed_band": "f2plus", "trend": "declining", "level": "RED"},
    {"gpa_band": "low", "absence_band": "high", "failed_band": "f2plus", "trend": "stable", "level": "RED"},
    {"gpa_band": "mid", "absence_band": "mid", "failed_band": "f0", "trend": "stable", "level": "BLUE"},
    {"gpa_band": "high", "absence_band": "mid", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "low", "absence_band": "high", "failed_band": "f1", "trend": "declining", "level": "RED"},
    {"gpa_band": "low", "absence_band": "high", "failed_band": "f2plus", "trend": "declining", "level": "RED"},
    {"gpa_band": "low", "absence_band": "mid", "failed_band": "f2plus", "trend": "declining", "level": "RED"},
    {"gpa_band": "high", "absence_band": "high", "failed_band": "f2plus", "trend": "declining", "level": "BLUE"},
    {"gpa_band": "mid", "absence_band": "high", "failed_band": "f0", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f0", "trend": "declining", "level": "NORMAL"},
    {"gpa_band": "low", "absence_band": "high", "failed_band": "f2plus", "trend": "declining", "level": "RED"},
    {"gpa_band": "high", "absence_band": "high", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "declining", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "mid", "failed_band": "f0", "trend": "stable", "level": "BLUE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "declining", "level": "BLUE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f0", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "mid", "absence_band": "mid", "failed_band": "f2plus", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "low", "absence_band": "high", "failed_band": "f1", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "low", "absence_band": "low", "failed_band": "f1", "trend": "declining", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "mid", "failed_band": "f0", "trend": "declining", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "mid", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "mid", "absence_band": "mid", "failed_band": "f2plus", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "mid", "absence_band": "mid", "failed_band": "f2plus", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "low", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f2plus", "trend": "stable", "level": "BLUE"},
    {"gpa_band": "mid", "absence_band": "mid", "failed_band": "f0", "trend": "stable", "level": "BLUE"},
    {"gpa_band": "mid", "absence_band": "high", "failed_band": "f0", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "declining", "level": "BLUE"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "declining", "level": "BLUE"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "declining", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "high", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "low", "absence_band": "mid", "failed_band": "f0", "trend": "stable", "level": "YELLOW"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "declining", "level": "NORMAL"},
    {"gpa_band": "low", "absence_band": "high", "failed_band": "f2plus", "trend": "declining", "level": "RED"},
    {"gpa_band": "high", "absence_band": "mid", "failed_band": "f0", "trend": "declining", "level": "NORMAL"},
    {"gpa_band": "mid", "absence_band": "mid", "failed_band": "f1", "trend": "stable", "level": "YELLOW"},
    {"gpa_band": "low", "absence_band": "high", "failed_band": "f2plus", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "low", "absence_band": "high", "failed_band": "f2plus", "trend": "declining", "level": "RED"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f2plus", "trend": "declining", "level": "RED"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "BLUE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "YELLOW"},
    {"gpa_band": "high", "absence_band": "mid", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "low", "absence_band": "mid", "failed_band": "f1", "trend": "declining", "level": "YELLOW"},
    {"gpa_band": "high", "absence_band": "mid", "failed_band": "f2plus", "trend": "declining", "level": "BLUE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "mid", "failed_band": "f1", "trend": "stable", "level": "BLUE"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f0", "trend": "stable", "level": "NORMAL"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f2plus", "trend": "stable", "level": "NORMAL"},
]

# 贝叶斯网络使用的特征离散化阈值（用于将 STUDENTS 的连续值映射到上述 band）
BN_DISCRETIZE = {
    "gpa": {"low": 1.8, "mid": 3.0},        # <=1.8 low; (1.8,3.0] mid; >3.0 high
    "absence": {"low": 0.10, "mid": 0.25},  # <0.10 low; [0.10,0.25] mid; >0.25 high
    "failed": {"f0": 0, "f1": 1},           # 0门 f0; 1门 f1; >=2门 f2plus
}

