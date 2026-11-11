# -*- coding: utf-8 -*-
"""
贝叶斯网络训练数据（用于不确定性推理第二种方法：贝叶斯网络）

为了让贝叶斯网络有可学习的参数（条件概率表 CPT），这里额外加入一份
历史样本数据（模拟某高校学业预警系统中积累的历史记录）。
每条记录是「学生风险特征 -> 最终预警等级」的离散化样本。

离散化阈值（与 STUDENTS 中的原始连续值对应）：
  gpa_band    : low(<=1.8) / mid(1.8~3.0) / high(>3.0)
  absence_band: low(<0.10) / mid(0.10~0.25) / high(>0.25)
  failed_band : f0(0门) / f1(1门) / f2plus(>=2门)
  trend       : stable(平稳) / declining(下滑)
  level       : RED / ORANGE / YELLOW / BLUE / NORMAL（5 级）
贝叶斯网络（朴素贝叶斯结构）从这份数据中统计出：
  先验 P(等级) 与 各证据在给定等级下的似然 P(特征|等级)，
  再对 5 名在读学生做后验推断 P(等级|证据)。
"""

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
    # ---- 橙级样本（10 条，2026-11-11 加橙级时新增）----
    # 对应真实数据集 5 级分档里的「橙」：其它指标尚可、但挂了 1 门高学分核心课。
    # 特征刻意集中在 mid/low/f1/stable，避开赵六的 mid/mid/f1/stable 与
    # 李四/王五的 f2plus，保证原来 5 名学生的后验结论不变。
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "ORANGE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "ORANGE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "ORANGE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "ORANGE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "ORANGE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "ORANGE"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "ORANGE"},
    {"gpa_band": "high", "absence_band": "low", "failed_band": "f1", "trend": "stable", "level": "ORANGE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "declining", "level": "ORANGE"},
    {"gpa_band": "mid", "absence_band": "low", "failed_band": "f1", "trend": "declining", "level": "ORANGE"},
]

# 贝叶斯网络使用的特征离散化阈值（用于将 STUDENTS 的连续值映射到上述 band）
BN_DISCRETIZE = {
    "gpa": {"low": 1.8, "mid": 3.0},        # <=1.8 low; (1.8,3.0] mid; >3.0 high
    "absence": {"low": 0.10, "mid": 0.25},  # <0.10 low; [0.10,0.25] mid; >0.25 high
    "failed": {"f0": 0, "f1": 1},           # 0门 f0; 1门 f1; >=2门 f2plus
}
