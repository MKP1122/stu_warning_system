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


# ==========================================================================
# 第 5 步：检索证据的四源 D-S 可信度门
# ==========================================================================
#: 门的识别框架：可信 / 可疑 / 不可用
GATE_THETA = ("OK", "SUSPECT", "BAD")
_GATE_SET = frozenset(GATE_THETA)

#: 门的判定阈值（`python -m eval.gate_calib` 标定，见 results/rag/gate_calib.json）
#: 阈值本体已集中到 config/params.py，此处按名导入，数值与原先一致。
#: 标定方法：dev 造「可答 / 屏蔽 gold」两集，扫 (K, OK) 网格，取误拒 ≤2% 的工作点。
#: 判据本体只有一处：`gate_refuse()`（pipeline 用默认阈值，gate_calib 扫网格时
#: 传阈值覆盖）。`refuse = K > GATE_REFUSE_K and OK < GATE_REFUSE_OK`——**OK 越小才越容易拒**，
#: 别把「阈值下调」当成「更容易拒」。dev 人造集上 OK<0.75 拒 37.5%、OK<0.60 拒 29.2%，
#: 两者误拒预算分别是 2.1% 和 0%（见 results/rag/gate_calib.json 的 scan）。
#: 真实 test 集（180 题）实测：OK<0.75 触发 2 题、OK<0.60 触发 0 题、OK<0.85 触发 114 题
#: （F 类 100 题全中）——真实题集几乎没有「该拒」的样本，门只拦得住 F 类的证据冲突。
#: 2026-12 语料补两学期均分后 OK 信号尾部抬高，test 拒答一度掉到 0；但下调阈值是反方向，
#: 试过 0.60 后拒答归零，已回滚。
from config.params import (GATE_REFUSE_K, GATE_REFUSE_OK, GATE_SUSPECT_K,
                           GATE_SUSPECT_MASS, GATE_SUSPECT_OK)


def _gate_fs(*elems):
    return frozenset(elems)


def _gate_norm(m):
    total = sum(m.values())
    if total <= 0:
        return {_GATE_SET: 1.0}
    return {k: v / total for k, v in m.items()}


def _band_mass(score, high=0.62, mid=0.32, strong=0.72):
    """把 [0,1] 质量分折成三档 mass；分数越低越支持 BAD。"""
    score = float(max(0.0, min(1.0, score)))
    if score >= high:
        return _gate_norm({_gate_fs("OK"): strong,
                           _gate_fs("OK", "SUSPECT"): 0.20,
                           _GATE_SET: 0.10})
    if score >= mid:
        return _gate_norm({_gate_fs("SUSPECT"): 0.45,
                           _gate_fs("OK", "SUSPECT"): 0.30,
                           _GATE_SET: 0.25})
    return _gate_norm({_gate_fs("BAD"): 0.55,
                       _gate_fs("SUSPECT", "BAD"): 0.25,
                       _GATE_SET: 0.20})


def _combine_pair(m1, m2):
    """Dempster 组合并保留冲突质量 K（不归一化前的冲突部分）。"""
    res, conflict = {}, 0.0
    for A, a in m1.items():
        for B, b in m2.items():
            inter = A & B
            p = a * b
            if not inter:
                conflict += p
            else:
                res[inter] = res.get(inter, 0.0) + p
    k = 1.0 - conflict
    if k <= 1e-12:
        return {_GATE_SET: 1.0}, 1.0
    return {A: v / k for A, v in res.items()}, conflict


def _gate_belief(m, target):
    return sum(v for B, v in m.items() if B and B.issubset(target))


def gate_refuse(K, ok, k_th=GATE_REFUSE_K, ok_th=GATE_REFUSE_OK):
    """拒答判据的唯一实现：冲突质量高 **且** 可信质量低。

    pipeline 用默认阈值；`eval/gate_calib.py` 在网格上重算时传 k_th / ok_th
    覆盖，两边读同一条规则，判据改动不会只有一边跟着动。
    """
    return bool(K > k_th and ok < ok_th)


def retrieval_gate(evidence):
    """
    四源证据融合：双塔分档 / 重排分档 / 术语覆盖率 / 证据链连通性。

    evidence 字段
      dense_top1      双塔 top1 余弦（0~1）
      rerank_top1     重排 top1 概率（0~1）
      term_coverage   问题术语被 top 片段覆盖的比例（0~1）
      connectivity    证据链连通性（0~1；意图定向扩展收集到目标类型记 1，弱连通 0.4）

    返回 decision（可信 / 可疑 / 不可用）、冲突质量 K、逐源 mass 与 pignistic。
    `K > 0.4` 表示需要强制校验；`K > 0.6` 直接拒答（由 pipeline 执行）。
    """
    sources = [
        ("双塔分档", _band_mass(evidence.get("dense_top1", 0.0), 0.55, 0.30)),
        ("重排分档", _band_mass(evidence.get("rerank_top1", 0.0), 0.62, 0.35)),
        ("术语覆盖率", _band_mass(evidence.get("term_coverage", 0.0), 0.55, 0.25)),
        ("证据链连通性", _band_mass(evidence.get("connectivity", 0.0), 0.60, 0.35)),
    ]

    combined = {_GATE_SET: 1.0}
    conflicts = []
    for _name, mass in sources:
        combined, conflict = _combine_pair(combined, mass)
        conflicts.append(conflict)
    K = max(conflicts) if conflicts else 0.0

    bet = {x: 0.0 for x in GATE_THETA}
    for B, v in combined.items():
        if not B:
            continue
        for x in B:
            bet[x] += v / len(B)

    # 拒答要同时满足「冲突高」与「可信质量低」；只看 K 会把 top1 已经正确、
    # 但术语覆盖偏低的题（B/E 类）误杀。
    refuse = gate_refuse(K, bet["OK"])
    if refuse:
        decision = "unusable"
    elif (K > GATE_SUSPECT_K or bet["SUSPECT"] >= GATE_SUSPECT_MASS
          or bet["OK"] < GATE_SUSPECT_OK):
        decision = "suspect"
    else:
        decision = "trustworthy"

    return {
        "decision": decision,
        "K": round(K, 4),
        "force_check": bool(K > GATE_SUSPECT_K),
        "refuse": refuse,
        "pignistic": {k: round(v, 4) for k, v in bet.items()},
        "sources": [{"name": name,
                     "mass": {"/".join(sorted(k)) if k != _GATE_SET else "Θ":
                              round(v, 4) for k, v in mass.items()}}
                    for name, mass in sources],
        "combined": {"/".join(sorted(k)) if k != _GATE_SET else "Θ": round(v, 4)
                     for k, v in combined.items()},
    }


if __name__ == "__main__":
    # 4424 人逐个打印太长，命令行自测只取前 5 名；Web 端也只按需算单生
    run_ds_inference(sids=list(STUDENTS)[:5])
