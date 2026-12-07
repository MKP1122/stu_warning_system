# -*- coding: utf-8 -*-
"""
不确定性推理（第二种）：贝叶斯网络（Bayesian Network, BN）

为什么需要第二种不确定性推理方法：
- 第一种（uncertainty_reasoning.py）是 D-S 证据理论，把各指标当作“独立证据源”做 mass 融合；
- 本模块用经典的“朴素贝叶斯网络”从另一视角做概率化预警：
    * 结构：预警等级（根节点）→ 4 个证据节点（绩点 / 缺勤率 / 挂科 / 成绩趋势）
    * 参数：从 4424 名真实学生中学出（见 ``build_training_records``）——特征是离散化后的
            绩点/缺勤率/挂科/趋势，标签是本项目规则在真实学生上判出的档位（把规则口径
            蒸馏成概率模型）；按学号 4/5 训练、1/5 留出，避免全量自评。
            先验 P(等级) 与 似然 P(特征=某取值 | 等级) 全部由样本统计 + 拉普拉斯平滑得到。
    * 推断：给定某学生的离散化证据，用贝叶斯公式算后验 P(等级 | 证据)
- 两种方法都输出“概率化风险”，但建模思路不同（D-S 融合多源 mass，BN 用 CPT 链式推理），
  正好形成课程作业要求的“两种不确定性推理方法”对照。
- 预警标签为 5 级（红/橙/黄/蓝/正常），与归结、D-S 共用 data/warnings.py 的
  LEVEL_ORDER；橙级由「挂 1 门高学分课」这一分档产生（见 data/warnings.py）。

注：本模块为“只读复用”，不改动任何确定性推理的核心算法。
"""

from data.students import STUDENTS
from data.warnings import (LEVEL_CN as SHORT,
                           LEVEL_ORDER as THETA,
                           LEVEL_SEVERITY as LEVEL_ORDER,
                           WARNING_LEVELS)
from data.bayesian import BN_DISCRETIZE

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


def build_training_records():
    """从 4424 名真实学生里抽训练样本：离散特征 + 本项目规则判出的档位作为标签。

    按学号末位 4/5 训练、1/5 留出：留出样本不参与 CPT 估计，避免「用自己
    的标签训练、再自己评自己」。标签用规则档位而不是数据集自带标注，是为了
    让 BN 学的是本项目统一口径，三种方法（规则 / D-S / BN）才能横向对比。
    """
    from resolution_engine import classify_profile

    records = []
    for sid, sdata in STUDENTS.items():
        if int(sid[1:]) % 5 == 0:      # 留出集
            continue
        rec = discretize(sdata)
        rec["level"] = classify_profile(sdata)
        records.append(rec)
    return records


#: 训练样本（模块加载时一次性算好，4424 人的离散化 + 规则判定约 0.1 秒）
BAYESIAN_TRAINING_RECORDS = build_training_records()


def infer_one(sdata, prior, likelihood, n=len(BAYESIAN_TRAINING_RECORDS), sid=None):
    """对单个学生做贝叶斯后验推断，返回可序列化结果（Web 详情页与批量共用）。"""
    evidence = discretize(sdata)
    unnorm, posterior, contributions, level = infer(prior, likelihood, evidence)
    return {
        "sid": sid,
        "name": sdata.get("name", sid),
        "level": level,
        "level_name": WARNING_LEVELS[level],
        "sample_size": n,
        "prior": {lvl: round(prior[lvl], 4) for lvl in THETA},
        "posterior": {lvl: round(posterior[lvl], 4) for lvl in THETA},
        "evidence": evidence,
        "contributions": contributions,
    }


def run_bn_inference(sids=None, verbose=True):
    """运行贝叶斯网络不确定性推理，返回 sid -> 推断结果（默认全部学生）。"""
    prior, likelihood, n = learn_parameters(BAYESIAN_TRAINING_RECORDS)
    if sids is None:
        sids = list(STUDENTS.keys())

    if verbose:
        print("=" * 60)
        print("【方法四：不确定性推理 —— 贝叶斯网络（朴素贝叶斯）】")
        print("=" * 60)
        print(f"训练样本：{n} 条（留出 1/5）；结构：预警等级 → 绩点/缺勤率/挂科/成绩趋势")
        print("先验 P(等级)：",
              "  ".join(f"{SHORT[l]}={prior[l]:.3f}" for l in THETA))
        print("=" * 60)

    results = {}
    for sid in sids:
        sdata = STUDENTS[sid]
        r = infer_one(sdata, prior, likelihood, n=n, sid=sid)
        results[sid] = r

        if verbose:
            print(f"\n学生：{sdata['name']}（学号：{sid}）")
            print(f"  离散化证据："
                  + "，".join(f"{f.split('_')[0]}={BAND_CN[r['evidence'][f]]}" for f in FEATURES))
            print(f"  后验 P(等级|证据)："
                  + "  ".join(f"{SHORT[l]}={r['posterior'][l]:.3f}" for l in THETA))
            print(f"  → 贝叶斯网络推理结果：{r['level_name']}")

    return results


# ==========================================================================
# 第 5 步：幻觉概率贝叶斯网络（检索质量 → P(幻觉)）
# ==========================================================================
HALLUC_FEATURES = ("top1_band", "pass_band", "cross_lang", "hops", "ds_verdict")
HALLUC_VALUE_SETS = {
    "top1_band": ["low", "mid", "high"],
    "pass_band": ["low", "mid", "high"],
    "cross_lang": ["no", "yes"],
    "hops": ["1", "2", "3"],
    "ds_verdict": ["ok", "suspect", "bad"],
}
HALLUC_LABELS = ("clean", "halluc")


def band_top1(score):
    if score >= 0.55:
        return "high"
    if score >= 0.30:
        return "mid"
    return "low"


def band_pass(rate):
    if rate >= 0.60:
        return "high"
    if rate >= 0.30:
        return "mid"
    return "low"


def default_hallucination_model():
    """默认 CPT：检索质量高 / 证据链连通 → 幻觉概率低。

    这是先验模型；`fit_hallucination()` 可用带注入标签的训练行覆盖它。
    第 5 步验收只要求门能按检索质量分级，不要求从 0 学参数。
    """
    prior = {"clean": 0.82, "halluc": 0.18}
    raw = {
        "top1_band": {"clean": {"low": 0.08, "mid": 0.27, "high": 0.65},
                      "halluc": {"low": 0.45, "mid": 0.35, "high": 0.20}},
        "pass_band": {"clean": {"low": 0.10, "mid": 0.25, "high": 0.65},
                      "halluc": {"low": 0.40, "mid": 0.35, "high": 0.25}},
        "cross_lang": {"clean": {"no": 0.80, "yes": 0.20},
                       "halluc": {"no": 0.45, "yes": 0.55}},
        "hops": {"clean": {"1": 0.45, "2": 0.40, "3": 0.15},
                 "halluc": {"1": 0.20, "2": 0.35, "3": 0.45}},
        "ds_verdict": {"clean": {"ok": 0.80, "suspect": 0.15, "bad": 0.05},
                       "halluc": {"ok": 0.10, "suspect": 0.30, "bad": 0.60}},
    }
    likelihood = {}
    for feat in HALLUC_FEATURES:
        likelihood[feat] = {}
        for label in HALLUC_LABELS:
            row = {b: float(raw[feat][label].get(b, 1e-6))
                   for b in HALLUC_VALUE_SETS[feat]}
            total = sum(row.values())
            likelihood[feat][label] = {b: v / total for b, v in row.items()}
    return {"prior": dict(prior), "likelihood": likelihood,
            "source": "default_cpt"}


def hallucination_prob(model, evidence):
    """朴素贝叶斯后验 P(幻觉 | 检索质量特征)。"""
    prior = model["prior"]
    likelihood = model["likelihood"]
    p_clean = float(prior.get("clean", 0.82))
    p_hall = float(prior.get("halluc", 0.18))
    for feat in HALLUC_FEATURES:
        band = str(evidence.get(feat, ""))
        table = likelihood[feat]
        p_clean *= table["clean"].get(band, 1e-6)
        p_hall *= table["halluc"].get(band, 1e-6)
    total = p_clean + p_hall
    return float(p_hall / total) if total > 0 else 0.5


def fit_hallucination(records):
    """从带 clean / halluc 标签的训练行学 CPT（拉普拉斯平滑）。"""
    n = len(records)
    counts = {lab: 0 for lab in HALLUC_LABELS}
    for rec in records:
        counts[rec["label"]] += 1
    prior = {lab: (counts[lab] + 1) / float(n + len(HALLUC_LABELS))
             for lab in HALLUC_LABELS}

    likelihood = {}
    for feat in HALLUC_FEATURES:
        likelihood[feat] = {}
        for lab in HALLUC_LABELS:
            V = len(HALLUC_VALUE_SETS[feat])
            row = {b: 1.0 for b in HALLUC_VALUE_SETS[feat]}
            for rec in records:
                if rec["label"] == lab:
                    row[rec[feat]] += 1.0
            denom = counts[lab] + V
            likelihood[feat][lab] = {b: v / denom for b, v in row.items()}
    return {"prior": prior, "likelihood": likelihood, "source": "fitted",
            "n": n}


def load_hallucination_model(path=None):
    import json
    import os
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results", "rag", "halluc_bn.json")
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default_hallucination_model()


def save_hallucination_model(model, path=None):
    import json
    import os
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "results", "rag", "halluc_bn.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=1, sort_keys=True)
    return path


if __name__ == "__main__":
    # 4424 人逐个打印太长，命令行自测只取前 5 名；Web 端也只按需算单生
    run_bn_inference(sids=list(STUDENTS)[:5])
