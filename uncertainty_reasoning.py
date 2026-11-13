# -*- coding: utf-8 -*-
"""
不确定性推理：Dempster-Shafer 证据理论（D-S 证据理论）
用于学生学业风险预警的多源证据融合。

为什么需要它：
- 现有 rule_based_engine（产生式规则）与 knowledge_graph（知识图谱）均为“确定性推理”，
  条件非真即假、阈值硬边界，无法刻画“60% 概率挂科”这类概率化风险。
- 本模块引入不确定性推理：将 GPA、缺勤率、挂科、成绩趋势作为多个“独立证据源”，
  每个源给出对不同预警等级（焦元）的基本信度分配 mass，
  再用 Dempster 组合规则融合，得到对每个等级的信度 Bel、似真度 Pl、pignistic 概率。

识别框架 Θ = {RED, ORANGE, YELLOW, BLUE, NORMAL}（红/橙/黄/蓝/正常，5 级）
橙级按真实数据集的 5 级分档设计：第 5 个证据源「挂科学分」专门识别「挂 1 门
高学分课」，其余四源保持原标定；当学生不满足橙级条件时该源返回 Θ
（Dempster 组合的单位元），等于本源弃权，不会稀释其它四源的证据。
"""

from data.students import STUDENTS
from data.warnings import (LEVEL_CN as SHORT,
                           LEVEL_ORDER as LEVEL_CODES,
                           LEVEL_SEVERITY as LEVEL_ORDER,
                           ORANGE_CREDIT_THRESHOLD, WARNING_LEVELS)

# 识别框架（frame of discernment）：顺序与严重度集中定义在 data/warnings.py
THETA = list(LEVEL_CODES)
THETA_SET = frozenset(THETA)


def _fs(*elems):
    """构造焦元（frozenset），用于作为字典键。"""
    return frozenset(elems)


def _normalize(m):
    """保证 mass 和为 1；为空则退化为全框架（无知）。"""
    total = sum(m.values())
    if total <= 0:
        return {THETA_SET: 1.0}
    return {k: v / total for k, v in m.items()}


def _focal_label(fs):
    """把焦元转成可读标签，如 {RED,YELLOW} -> '红∨黄'，全框架 -> 'Θ(未知)'。"""
    if fs == THETA_SET:
        return "Θ(未知)"
    ordered = sorted(fs, key=lambda x: LEVEL_ORDER[x], reverse=True)
    return "∨".join(SHORT[e] for e in ordered)


# ========== 五个证据源的基本信度分配（mass functions）==========

def gpa_mass(gpa):
    """证据源 1：绩点（GPA）。"""
    m = {}
    if gpa <= 1.0:
        m = {_fs("RED"): 0.70, _fs("RED", "YELLOW"): 0.20, THETA_SET: 0.10}
    elif gpa <= 1.8:
        m = {_fs("RED", "YELLOW"): 0.60, _fs("YELLOW"): 0.20, THETA_SET: 0.20}
    elif gpa <= 2.3:
        m = {_fs("YELLOW"): 0.55, _fs("YELLOW", "BLUE"): 0.25, THETA_SET: 0.20}
    elif gpa <= 3.0:
        m = {_fs("BLUE"): 0.50, _fs("BLUE", "NORMAL"): 0.30, THETA_SET: 0.20}
    else:
        m = {_fs("NORMAL"): 0.65, _fs("BLUE", "NORMAL"): 0.20, THETA_SET: 0.15}
    return _normalize(m), f"绩点={gpa}（越低风险越高）"


def absence_mass(absence_rate):
    """证据源 2：缺勤率。"""
    r = absence_rate
    m = {}
    if r >= 0.4:
        m = {_fs("RED"): 0.65, _fs("RED", "YELLOW"): 0.25, THETA_SET: 0.10}
    elif r >= 0.2:
        m = {_fs("RED", "YELLOW"): 0.50, _fs("YELLOW"): 0.30, THETA_SET: 0.20}
    elif r >= 0.1:
        m = {_fs("BLUE"): 0.45, _fs("BLUE", "NORMAL"): 0.30, THETA_SET: 0.25}
    else:
        m = {_fs("NORMAL"): 0.60, _fs("BLUE", "NORMAL"): 0.20, THETA_SET: 0.20}
    return _normalize(m), f"缺勤率={r*100:.0f}%（越高风险越高）"


def failed_mass(failed_courses, failed_credits):
    """证据源 3：挂科情况。挂 1 门高学分课单列为橙级焦元。"""
    m = {}
    if failed_credits >= 10:
        m = {_fs("RED"): 0.70, _fs("RED", "YELLOW"): 0.20, THETA_SET: 0.10}
    elif failed_courses >= 2:
        m = {_fs("RED", "YELLOW"): 0.55, _fs("YELLOW"): 0.25, THETA_SET: 0.20}
    elif failed_courses == 1 and failed_credits >= ORANGE_CREDIT_THRESHOLD:
        m = {_fs("ORANGE"): 0.60, _fs("ORANGE", "YELLOW"): 0.25, THETA_SET: 0.15}
    elif failed_courses >= 1:
        m = {_fs("YELLOW"): 0.50, _fs("YELLOW", "BLUE"): 0.20, THETA_SET: 0.30}
    else:
        m = {_fs("NORMAL"): 0.60, _fs("BLUE", "NORMAL"): 0.20, THETA_SET: 0.20}
    return _normalize(m), f"挂科门数={failed_courses}，挂科学分={failed_credits}"


def trend_mass(trend, failed_courses):
    """证据源 4：成绩趋势。"""
    m = {}
    if trend == "declining" and failed_courses >= 1:
        m = {_fs("RED", "YELLOW"): 0.50, _fs("YELLOW"): 0.30, THETA_SET: 0.20}
    elif trend == "declining":
        m = {_fs("YELLOW", "BLUE"): 0.45, _fs("YELLOW"): 0.20, THETA_SET: 0.35}
    else:
        m = {_fs("BLUE", "NORMAL"): 0.40, _fs("NORMAL"): 0.30, THETA_SET: 0.30}
    return _normalize(m), f"成绩趋势={'下滑' if trend == 'declining' else '平稳'}"


def credit_mass(failed_courses, failed_credits):
    """证据源 5：挂科学分（橙级专用，对应真实数据集的 5 级分档）。

    挂 1 门且学分 ≥ ORANGE_CREDIT_THRESHOLD ⇒ 明确支持 ORANGE；
    其余情况返回全框架 Θ —— 它是 Dempster 组合的单位元，等于「本源弃权」，
    因此不影响其余四源对非橙级学生的融合结果。
    """
    if failed_courses == 1 and failed_credits >= ORANGE_CREDIT_THRESHOLD:
        m = {_fs("ORANGE"): 0.80, _fs("ORANGE", "YELLOW"): 0.15, THETA_SET: 0.05}
        desc = "挂科学分=%d ≥ %d（橙级证据）" % (failed_credits, ORANGE_CREDIT_THRESHOLD)
    else:
        m = {THETA_SET: 1.0}
        desc = "挂科学分=%d（未触发橙级，本源弃权）" % failed_credits
    return _normalize(m), desc


# ========== Dempster 组合规则 ==========

def combine_two(m1, m2):
    """Dempster 组合规则：融合两个 mass 函数。"""
    res = {}
    conflict = 0.0
    for A, a in m1.items():
        for B, b in m2.items():
            inter = A & B
            p = a * b
            if not inter:
                conflict += p            # 焦元交集为空 → 冲突质量
            else:
                res[inter] = res.get(inter, 0.0) + p
    K = 1.0 - conflict                   # 归一化常数
    if K <= 1e-12:
        # 证据完全冲突，无法融合，退化为无知
        return {THETA_SET: 1.0}
    return {A: v / K for A, v in res.items()}


def combine_all(masses):
    """依次融合多个证据源；以全框架（无知）作为单位元。"""
    cur = {THETA_SET: 1.0}
    for m in masses:
        cur = combine_two(cur, m)
    return cur


# ========== 信度度量 ==========

def belief(m, target):
    """信度 Bel(A) = Σ_{B⊆A} m(B)。"""
    return sum(v for B, v in m.items() if B and B.issubset(target))


def plausibility(m, target):
    """似真度 Pl(A) = Σ_{B∩A≠∅} m(B)。"""
    return sum(v for B, v in m.items() if B and (B & target))


def pignistic(m):
    """pignistic 概率 BetP(x) = Σ_{x∈B} m(B)/|B|，用于最终决策。"""
    bet = {x: 0.0 for x in THETA}
    for B, v in m.items():
        if not B:
            continue
        w = v / len(B)
        for x in B:
            bet[x] += w
    return bet


def decide_level(betp):
    """取 pignistic 概率最高的等级；平局时偏向更严重的预警。"""
    best = None
    best_val = -1.0
    for lvl in THETA:
        val = betp[lvl]
        # 概率相同则严重度更高者优先
        if val > best_val + 1e-9 or (abs(val - best_val) <= 1e-9 and best is not None
                                     and LEVEL_ORDER[lvl] > LEVEL_ORDER[best]):
            best = lvl
            best_val = val
    return best


def infer_one(sdata, sid=None):
    """对单个学生做 D-S 融合，返回可序列化结果（Web 详情页与批量推理共用）。

    不打印任何东西；调用方决定是否展示。
    """
    # 1) 构造五个证据源的 mass
    m_gpa, d_gpa = gpa_mass(sdata["gpa"])
    m_abs, d_abs = absence_mass(sdata["absence_rate"])
    m_fail, d_fail = failed_mass(sdata["failed_courses"], sdata["failed_credits"])
    m_trend, d_trend = trend_mass(sdata["trend"], sdata["failed_courses"])
    m_credit, d_credit = credit_mass(sdata["failed_courses"], sdata["failed_credits"])

    sources = [
        ("GPA 证据", m_gpa, d_gpa),
        ("缺勤率证据", m_abs, d_abs),
        ("挂科证据", m_fail, d_fail),
        ("成绩趋势证据", m_trend, d_trend),
        ("挂科学分证据（橙级）", m_credit, d_credit),
    ]

    # 2) Dempster 组合
    combined = combine_all([m_gpa, m_abs, m_fail, m_trend, m_credit])

    # 3) 信度度量
    bel = {lvl: belief(combined, _fs(lvl)) for lvl in THETA}
    pl = {lvl: plausibility(combined, _fs(lvl)) for lvl in THETA}
    betp = pignistic(combined)

    # 4) 决策
    level = decide_level(betp)

    # 5) 组装可序列化结果（焦元转为可读标签）
    sources_out = []
    for name, mm, desc in sources:
        sources_out.append({
            "name": name,
            "desc": desc,
            "mass": {_focal_label(k): round(v, 3) for k, v in mm.items()},
        })
    combined_out = {_focal_label(k): round(v, 3)
                    for k, v in combined.items() if v > 1e-6}

    return {
        "sid": sid,
        "name": sdata.get("name", sid),
        "level": level,
        "level_name": WARNING_LEVELS[level],
        "sources": sources_out,
        "combined": combined_out,
        "belief": {lvl: round(bel[lvl], 3) for lvl in THETA},
        "plausibility": {lvl: round(pl[lvl], 3) for lvl in THETA},
        "pignistic": {lvl: round(betp[lvl], 3) for lvl in THETA},
    }


def run_ds_inference(sids=None, verbose=True):
    """运行 D-S 不确定性推理，返回 sid -> 融合结果（默认全部学生）。"""
    if sids is None:
        sids = list(STUDENTS.keys())
    results = {}

    if verbose:
        print("=" * 60)
        print("【方法三：不确定性推理 —— D-S 证据理论】")
        print("=" * 60)
        print("识别框架 Θ = {红, 橙, 黄, 蓝, 正常}；证据源：绩点 / 缺勤率 / 挂科 / 成绩趋势 / 挂科学分（橙级）")
        print("=" * 60)

    for sid in sids:
        sdata = STUDENTS[sid]
        r = infer_one(sdata, sid)
        results[sid] = r

        if verbose:
            print(f"\n学生：{sdata['name']}（学号：{sid}）")
            print(f"  融合后 pignistic：",
                  "  ".join(f"{SHORT[l]}={r['pignistic'][l]:.2f}" for l in THETA))
            print(f"  → D-S 推理结果：{r['level_name']}")

    return results


if __name__ == "__main__":
    # 4424 人逐个打印太长，命令行自测只取前 5 名；Web 端也只按需算单生
    run_ds_inference(sids=list(STUDENTS)[:5])
