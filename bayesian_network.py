# -*- coding: utf-8 -*-
"""
不确定性推理（第二种）：贝叶斯网络（Bayesian Network, BN）

为什么需要第二种不确定性推理方法：
- 第一种（uncertainty_reasoning.py）是 D-S 证据理论，把各指标当作“独立证据源”做 mass 融合；
- 本模块用经典的“朴素贝叶斯网络”从另一视角做概率化预警：
    * 结构：预警等级（根节点）→ 4 个证据节点（绩点 / 缺勤率 / 挂科 / 成绩趋势）
    * 参数：从 data.BAYESIAN_TRAINING_RECORDS 这份历史样本中学出
            先验 P(等级) 与 似然 P(特征=某取值 | 等级)（条件概率表 CPT）
    * 推断：给定某学生的离散化证据，用贝叶斯公式算后验 P(等级 | 证据)
- 两种方法都输出“概率化风险”，但建模思路不同（D-S 融合多源 mass，BN 用 CPT 链式推理），
  正好形成课程作业要求的“两种不确定性推理方法”对照。
- 预警标签为 5 级（红/橙/黄/蓝/正常），与归结、D-S 共用 data/warnings.py 的
  LEVEL_ORDER；橙级样本见 data/bayesian.py 末尾，来自「挂 1 门高学分课」这一分档。

注：本模块为“只读复用”，不改动任何确定性推理的核心算法。
"""

from data.students import STUDENTS
from data.warnings import (LEVEL_CN as SHORT,
                           LEVEL_ORDER as THETA,
                           LEVEL_SEVERITY as LEVEL_ORDER,
                           WARNING_LEVELS)
from data.bayesian import BAYESIAN_TRAINING_RECORDS, BN_DISCRETIZE

# 识别框架（与 D-S 一致）：5 级，顺序/严重度统一来自 data/warnings.py

# 证据特征及其离散取值集合（用于拉普拉斯平滑的分母 V）
FEATURES = ["gpa_band", "absence_band", "failed_band", "trend"]
VALUE_SETS = {
    "gpa_band": ["low", "mid", "high"],
    "absence_band": ["low", "mid", "high"],
    "failed_band": ["f0", "f1", "f2plus"],
    "trend": ["stable", "declining"],
}

BAND_CN = {
    "low": "低", "mid": "中", "high": "高",
    "f0": "0门", "f1": "1门", "f2plus": "≥2门",
    "stable": "平稳", "declining": "下滑",
}


def discretize(sdata):
    """把一名学生的连续指标离散化为贝叶斯网络使用的 band。"""
    gpa = sdata["gpa"]
    g = BN_DISCRETIZE["gpa"]
    gpa_band = "low" if gpa <= g["low"] else ("mid" if gpa <= g["mid"] else "high")

    r = sdata["absence_rate"]
    a = BN_DISCRETIZE["absence"]
    absence_band = "low" if r < a["low"] else ("mid" if r <= a["mid"] else "high")

    fc = sdata["failed_courses"]
    f = BN_DISCRETIZE["failed"]
    failed_band = "f0" if fc <= f["f0"] else ("f1" if fc <= f["f1"] else "f2plus")

    trend = "declining" if sdata["trend"] == "declining" else "stable"
    return {"gpa_band": gpa_band, "absence_band": absence_band,
            "failed_band": failed_band, "trend": trend}


def learn_parameters(records):
    """从历史样本中学出 先验 P(等级) 与 似然 P(band | 等级)（拉普拉斯平滑）。"""
    n = len(records)
    # 先验
    level_count = {lvl: 0 for lvl in THETA}
    for rec in records:
        level_count[rec["level"]] += 1
    prior = {lvl: (level_count[lvl] + 1) / (n + len(THETA)) for lvl in THETA}

    # 似然：count[feature][level][band]
    count = {feat: {lvl: {b: 0 for b in VALUE_SETS[feat]} for lvl in THETA}
             for feat in FEATURES}
    for rec in records:
        lvl = rec["level"]
        for feat in FEATURES:
            count[feat][lvl][rec[feat]] += 1

    likelihood = {}
    for feat in FEATURES:
        V = len(VALUE_SETS[feat])
        likelihood[feat] = {}
        for lvl in THETA:
            denom = level_count[lvl] + V
            likelihood[feat][lvl] = {
                b: (count[feat][lvl][b] + 1) / denom for b in VALUE_SETS[feat]
            }
    return prior, likelihood, n


def infer(prior, likelihood, evidence):
    """对给定证据做朴素贝叶斯推断，返回 未归一化、后验、各特征似然贡献。"""
    # 未归一化乘积
    unnorm = {}
    contributions = []  # 便于展示：每个特征在该 band 下对各等级的似然
    for lvl in THETA:
        p = prior[lvl]
        contrib_row = {}
        for feat in FEATURES:
            band = evidence[feat]
            lp = likelihood[feat][lvl][band]
            p *= lp
            contrib_row[lvl] = lp
        unnorm[lvl] = p
        contributions.append({"feature": feat, "band": evidence[feat],
                              "probs": dict(contrib_row)})

    total = sum(unnorm.values())
    posterior = {lvl: (unnorm[lvl] / total if total > 0 else 1.0 / len(THETA))
                 for lvl in THETA}

    # 决策：后验最高；平局偏向更严重等级
    best, best_val = None, -1.0
    for lvl in THETA:
        val = posterior[lvl]
        if val > best_val + 1e-9 or (abs(val - best_val) <= 1e-9 and best is not None
                                     and LEVEL_ORDER[lvl] > LEVEL_ORDER[best]):
            best, best_val = lvl, val
    return unnorm, posterior, contributions, best


def run_bn_inference():
    """运行贝叶斯网络不确定性推理，返回所有学生的推断结果。"""
    prior, likelihood, n = learn_parameters(BAYESIAN_TRAINING_RECORDS)

    print("=" * 60)
    print("【方法四：不确定性推理 —— 贝叶斯网络（朴素贝叶斯）】")
    print("=" * 60)
    print(f"训练数据（历史样本）规模：{n} 条；结构：预警等级 → 绩点/缺勤率/挂科/成绩趋势")
    print("先验 P(等级)：",
          "  ".join(f"{SHORT[l]}={prior[l]:.3f}" for l in THETA))
    print("=" * 60)

    results = {}
    for sid, sdata in STUDENTS.items():
        evidence = discretize(sdata)
        unnorm, posterior, contributions, level = infer(prior, likelihood, evidence)

        results[sid] = {
            "name": sdata["name"],
            "level": level,
            "level_name": WARNING_LEVELS[level],
            "sample_size": n,
            "prior": {lvl: round(prior[lvl], 4) for lvl in THETA},
            "posterior": {lvl: round(posterior[lvl], 4) for lvl in THETA},
            "evidence": evidence,
            "contributions": contributions,
        }

        print(f"\n学生：{sdata['name']}（学号：{sid}）")
        print(f"  离散化证据："
              + "，".join(f"{f.split('_')[0]}={BAND_CN[evidence[f]]}" for f in FEATURES))
        print(f"  后验 P(等级|证据)："
              + "  ".join(f"{SHORT[l]}={posterior[l]:.3f}" for l in THETA))
        print(f"  → 贝叶斯网络推理结果：{WARNING_LEVELS[level]}")

    return results


if __name__ == "__main__":
    run_bn_inference()
