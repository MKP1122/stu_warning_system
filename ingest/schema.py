# -*- coding: utf-8 -*-
"""
内部标准字段定义：导入时所有数据都要归一化成这一套字段。
==========================================================================
只有 `sid` 是硬性必填；其余字段缺失时保留 None，由 validate 报告、
由页面显式标注「该数据集缺某字段、判级按兜底口径」，绝不静默当 0 处理。
"""

IDENTITY = ("sid",)

#: 判级需要的五个字段（缺哪个都会影响 classify_profile）
LEVEL_FIELDS = ("gpa", "failed_courses", "failed_credits", "absence_rate", "trend")

#: 有则更好、用于个案展示与对照的字段
OPTIONAL_FIELDS = ("name", "major", "trend", "study_mode", "gender", "age",
                   "sem1_avg", "sem2_avg", "failed_courses_total",
                   "dataset_level", "dataset_reason", "outcome", "courses")

FIELD_SPEC = {
    "sid":             {"type": "str", "required": True, "label": "学号"},
    "gpa":             {"type": "float", "min": 0, "max": 5,     "label": "绩点（4.0 制）"},
    "failed_courses":  {"type": "int",   "min": 0, "max": 60,    "label": "挂科门数"},
    "failed_credits":  {"type": "int",   "min": 0, "max": 300,   "label": "挂科学分"},
    "absence_rate":    {"type": "float", "min": 0, "max": 1,     "label": "缺勤率（0~1）"},
    "trend":           {"type": "enum",  "values": ("declining", "stable"), "label": "均分趋势"},
    "sem1_avg":        {"type": "float", "min": 0, "max": 100,   "label": "一学期均分"},
    "sem2_avg":        {"type": "float", "min": 0, "max": 100,   "label": "二学期均分"},
    "age":             {"type": "int",   "min": 10, "max": 100,  "label": "年龄"},
}

#: 枚举字段的取值收敛表：外来表里的中文 / 英文 / 同义写法都归到规范值
#: 认不出的值不猜、原样保留，由 validate 报 bad_enums 并阻断导入
ENUM_ALIASES = {
    "trend": {
        "declining": ("下滑", "下降", "变差", "退步", "走低", "降低", "负增长",
                      "down", "worse", "decreasing", "decrease", "drop", "dropping"),
        "stable": ("平稳", "稳定", "持平", "不变", "正常", "无变化", "上升", "提高", "改善",
                   "steady", "flat", "same", "unchanged", "up", "improve", "improving"),
    },
}

#: 枚举取值归一：外部表常写中文（「下滑」「平稳」），这里映射到内部取值
ENUM_ALIASES = {
    "trend": {
        "下滑": "declining", "下降": "declining", "走低": "declining", "declining": "declining",
        "平稳": "stable", "稳定": "stable", "持平": "stable", "stable": "stable",
    },
}

#: 列名模糊匹配用的别名（越小写，越好猜）
ALIASES = {
    "sid": ("学号", "学生编号", "sid", "studentid", "student_id", "id", "编号"),
    "gpa": ("绩点", "gpa", "平均绩点", "grade_point_average"),
    "failed_courses": ("挂科门数", "未通过门数", "failed_courses", "failed", "挂科数"),
    "failed_credits": ("挂科学分", "未通过学分", "failed_credits", "学分"),
    "absence_rate": ("缺勤率", "缺勤", "absence", "absence_rate", "attendance"),
    "trend": ("趋势", "均分趋势", "trend"),
    "major": ("专业", "major", "专业名称"),
    "name": ("姓名", "name", "学生姓名"),
    "age": ("年龄", "age"),
    "dataset_level": ("预警等级", "等级", "level", "dataset_level"),
    "outcome": ("学业结果", "结果", "outcome"),
}
