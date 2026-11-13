# -*- coding: utf-8 -*-
"""
贝叶斯网络的特征离散化口径（不确定性推理第二种方法：贝叶斯网络）

原先这里还放着一份手工编造的 100 条「特征 → 等级」训练样本；接入真实数据集
之后，训练样本改为从 4424 名真实学生中现算（见 ``bayesian_network.py`` 的
``build_training_records()``），本文件只保留离散化阈值这一份口径，避免两处漂移。

离散化阈值（作用于 STUDENTS 的连续指标）：
  gpa_band    : low(<=1.8) / mid(1.8~3.0) / high(>3.0)
  absence_band: low(<0.10) / mid(0.10~0.25) / high(>0.25)
  failed_band : f0(0门) / f1(1门) / f2plus(>=2门)
  trend       : stable(平稳) / declining(下滑)
  level       : RED / ORANGE / YELLOW / BLUE / NORMAL（5 级）
"""

# 贝叶斯网络使用的特征离散化阈值（用于将 STUDENTS 的连续值映射到 band）
BN_DISCRETIZE = {
    "gpa": {"low": 1.8, "mid": 3.0},        # <=1.8 low; (1.8,3.0] mid; >3.0 high
    "absence": {"low": 0.10, "mid": 0.25},  # <0.10 low; [0.10,0.25] mid; >0.25 high
    "failed": {"f0": 0, "f1": 1},           # 0门 f0; 1门 f1; >=2门 f2plus
}
