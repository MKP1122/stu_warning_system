# -*- coding: utf-8 -*-
"""
第 5 步：幻觉概率贝叶斯网络（检索质量 → P(幻觉)）

把检索质量特征折算成 P(幻觉)，供门控与第 7 步复检触发使用：
    * 特征：top1 档位 / 门通过档位 / 跨语言 / 跳数 / D-S 判决
    * 参数：默认取 `default_hallucination_model()` 的内置 CPT；若存在
      `results/rag/halluc_bn.json` 则优先加载，`fit_hallucination()` 可用
      带标签数据重估 CPT（当前未启用）
    * 推断：朴素贝叶斯后验，超过 `config.params.BN_REVISE` 即强制复检

学生风险 BN（预警等级的 5 级概率化推断）不在此处，见 `reasoning/bn.py`。
"""

import json
import os

from config.params import (BAND_PASS_HIGH, BAND_PASS_MID, BAND_TOP1_HIGH,
                           BAND_TOP1_MID)

#: 项目根目录（本文件在 verify/ 下一层）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: 拟合后的 CPT 落盘位置
MODEL_PATH = os.path.join(_ROOT, "results", "rag", "halluc_bn.json")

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
    if score >= BAND_TOP1_HIGH:
        return "high"
    if score >= BAND_TOP1_MID:
        return "mid"
    return "low"


def band_pass(rate):
    if rate >= BAND_PASS_HIGH:
        return "high"
    if rate >= BAND_PASS_MID:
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
    if path is None:
        path = MODEL_PATH
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default_hallucination_model()


def save_hallucination_model(model, path=None):
    if path is None:
        path = MODEL_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=1, sort_keys=True)
    return path
