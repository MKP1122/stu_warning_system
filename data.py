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
