# -*- coding: utf-8 -*-
"""
预警等级定义（全项目唯一口径，5 级）

严重度递减：RED 红 > ORANGE 橙 > YELLOW 黄 > BLUE 蓝 > NORMAL 正常
橙级来自真实数据集（UCI 4424 人学业预警表）的 5 级分档：红 1308 / 橙 527 /
黄 894 / 蓝 1223 / 正常 472。项目现已接入这 4424 名真实学生（data/students.py
的 STUDENTS，来源与字段口径见 /dataset 页）；知识图谱从这批真实学生里分层抽样接入 12 名
（KG_STUDENTS）作为多跳问答的锚点。橙级通过「反事实样例」ORANGE_EXAMPLE
验证三法都可达，不需要额外造数据。

所有等级字典 / 顺序 / 简称 / 配色都从这里导，避免 6 处各写一份造成漂移：
  data/warnings.py       ← 唯一定义
  resolution_engine.py   归结结论谓词与最严重优先
  uncertainty_reasoning.py  D-S 识别框架 Θ 与焦元排序
  bayesian_network.py    朴素贝叶斯标签与平局规则
  expert/rules.py        R5 专家风险表
  app.py / templates/    Web 配色与等级列表
  eval/ · experiments.py  报告里的中文标签

橙级判定（与真实数据集「橙」等价的分档语义）
    挂 1 门高学分课程（failed_credits >= 6）且未达红色阈值。
    它比「挂 1 门普通课」严重，但没到「挂 ≥2 门」的红色，因此单独成级。
    数据集中橙级规则是「二学期通过率<70% / 平均分<10 / 一学期<50%」，
    本项目缺通过率与多学期时序，用「挂科学分」作为等价代理，口径写在方案里。
"""

WARNING_LEVELS = {
    "RED": "红色预警（重度风险）",
    "ORANGE": "橙色预警（较高风险）",
    "YELLOW": "黄色预警（中度风险）",
    "BLUE": "蓝色预警（一般风险）",
    "NORMAL": "正常",
}

# 严重度递减顺序（同时是 D-S / BN 的识别框架顺序）
LEVEL_ORDER = ["RED", "ORANGE", "YELLOW", "BLUE", "NORMAL"]

# 严重度数值（平局时偏向更严重等级）；自动按 LEVEL_ORDER 生成，避免手抄错
LEVEL_SEVERITY = {code: len(LEVEL_ORDER) - 1 - i
                  for i, code in enumerate(LEVEL_ORDER)}

LEVEL_CN = {"RED": "红", "ORANGE": "橙", "YELLOW": "黄",
            "BLUE": "蓝", "NORMAL": "正常"}

LEVEL_COLORS = {
    "RED": "#e94560",
    "ORANGE": "#ff8c42",
    "YELLOW": "#f5a623",
    "BLUE": "#3aa0ff",
    "NORMAL": "#3ddc97",
}

# 橙级阈值：挂 1 门且挂科学分达到该值
ORANGE_CREDIT_THRESHOLD = 6


def orange_risk(sdata):
    """是否满足橙级条件：挂 1 门高学分课程（红色条件之外）。"""
    return (sdata.get("failed_courses") == 1
            and sdata.get("failed_credits", 0) >= ORANGE_CREDIT_THRESHOLD)


# 反事实样例：不写进 STUDENTS，只用于验证「5 级框架真的能判出橙级」。
# 其它四项指标都不差（GPA 2.6 / 缺勤 8% / 趋势平稳），只有 1 门 6 学分核心课挂科。
ORANGE_EXAMPLE = {
    "name": "橙级样例（反事实，不属于真实数据集）",
    "courses": {},
    "failed_courses": 1,
    "failed_credits": 6,
    "absence_rate": 0.08,
    "gpa": 2.6,
    "trend": "stable",
}
