# -*- coding: utf-8 -*-
"""
学生学业原始数据

学号 -> {姓名, 各科成绩(courses), 挂科门数, 挂科学分, 缺勤率, 绩点, 趋势}
供确定性归结推理、D-S 证据理论、贝叶斯网络三种方法共用。
"""

STUDENTS = {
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
