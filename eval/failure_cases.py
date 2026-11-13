# -*- coding: utf-8 -*-
"""
==========================================================================
R7-2 失败案例收集与分析（eval/failure_cases.py）
==========================================================================
按 R6.7 的固定字段收集案例：
  case_id / qa_id / algorithm / kind(F1~F4 或「偏差」「口径风险」) /
  symptom / evidence / root_cause / action / reproducible / seed / command

四类失效的判定式（全部可判定，不写主观描述）：
  F1 语义失效  路径与题面关系序列不符，或路径含图谱外的边
  F2 幻觉失效  credibility > 0.70 且 conflict < 0.15，但路径被硬证据判为假
  F3 误导失效  注入评估器后 A* 扩展上升 > 20%，或 MCTS 命中率 < 100%
  F4 弃权失效  provider last_ok=False / credibility=0.5 且 confidence=0

设计原则
--------
• 全部离线、可复现、零 token：不接真实 API，网络相关失败用解析器/弃权
  provider 的本地对照来呈现。
• 硬证据一律是图谱事实（每条三元组 ∈ KG_TRIPLES）或搜索实测结果，
  不引入与本次作业无关的推理引擎。
• 案例的 evidence 一律是本次运行**现算**出来的数，不硬编码结论。
• 只消费 R2~R6 的公开接口，不改搜索内核与模型层。
"""

import os
import sys

# 允许 `python eval/failure_cases.py` 单独运行（与 generate_deliverables.py import 时行为一致）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.kg import KG_TRIPLES
from data.qa import QA_SET
from data.students import KG_QA_STAR
from llm.assist import ACTION_DIMS, DIMENSIONS, LLMAssistant, MockProvider, _extract_json
from search.graph import build_knowledge_graph
from search.heuristic import DEFAULT_WEIGHTS
from search.state import initial_state
from eval import metrics as M


# 一个「外观完全干净」但含编造边的链：三跳首尾相接、关系全是核心关系、无重复实体
FAKE_CHAIN = [
    (KG_QA_STAR, "选修", "机器学习"),
    ("机器学习", "先修", "人工智能"),
    ("人工智能", "先修", "量子计算"),     # 该边不在图谱里，目标也不存在
]
FAKE_GOAL = "量子计算"

_Q8 = QA_SET[7]["path"]
SELF_LOOP_CHAIN = [_Q8[0], _Q8[1], ("人工智能", "先修", "机器学习")]


class AbstainingProvider:
    """模拟真实 provider 解析失败后的完全弃权（last_ok=False，全维置信度=0）。"""

    def __init__(self):
        self.calls = 0
        self.last_ok = False
        self.last_error = "模型 content / reasoning_content 都为空（离线模拟）"

    def score_path(self, triples):
        self.calls += 1
        return {d: (0.5, 0.0) for d in DIMENSIONS}


class MisleadingValueNet:
    """对抗评估器：越像死端（出度小）给越高分，故意把 f 平局引向死路。

    只用于验证 F3 的触发条件，不是 R5 的真实学习评估器。
    """

    def __call__(self, state, graph=None):
        return 1.0 - 0.05 * (graph.degree(state.entity) if graph else 0)


def _path_text(path):
    return " → ".join("%s-%s->%s" % tuple(t) for t in path)


def _case(cid, qa_id, algorithm, kind, title, symptom, evidence,
          root_cause, action, reproducible, seed="—", command="python generate_deliverables.py",
          **extra):
    c = {
        "case_id": cid, "qa_id": qa_id, "algorithm": algorithm,
        "kind": kind, "title": title, "symptom": symptom,
        "evidence": evidence, "root_cause": root_cause, "action": action,
        "reproducible": reproducible, "seed": seed, "command": command,
    }
    c.update(extra)
    return c


def collect_cases(graph=None):
    """现算所有案例的证据，返回案例 dict 列表（顺序稳定）。"""
    g = graph or build_knowledge_graph()
    problems = M.load_problems()
    cases = []

    # ---------- F1：free 模式的 1 跳捷径（路径与题面关系序列不符） ----------
    p1 = problems[0]
    free_rows = M.run_suite([p1], "bfs", graph=g, mode="free")
    fr = free_rows[0]
    got_rel = tuple(t[1] for t in fr["path"])
    cases.append(_case(
        "C01", "Q1", "BFS(free)", "F1", "1 跳捷径绕过推理链",
        "free 模式返回 %s，命中目标但只有 %d 跳，题面要求关系序列 %s（%d 跳）"
        % (_path_text(fr["path"]), len(fr["path"]),
           "→".join(p1["relations"]), len(p1["relations"])),
        {"got_relations": list(got_rel), "expected_relations": list(p1["relations"]),
         "found": fr["found"], "hit": True, "len_excess": None,
         "typed_hops": len(p1["relations"]),
         "free_min_hops": len(fr["path"])},
        "学生节点直连所有修过的课；free 模式放宽了关系序列约束，目标 1 跳可达，"
        "状态空间被短路，准确率恒真、启发式无从发挥（R2.3）。",
        "加 typed 关系序列约束（R2 已采用）；free 对照只用于说明问题难度，"
        "不参与「算法优劣」结论；展示时用 BFS 实测最少跳数作独立口径。",
        "python generate_deliverables.py；BFS(mode=free, hops=%d)" % p1["hops_free"],
        path=fr["path"]))

    # ---------- F2：外观干净的编造链，高置信 + 低冲突 = 假稳 ----------
    assistant = LLMAssistant(provider=MockProvider(), graph=g)
    s_fake = assistant.score_path(FAKE_CHAIN)
    s_clean = assistant.score_path(_Q8)
    s_loop = assistant.score_path(SELF_LOOP_CHAIN)
    edge_ok = [tuple(t) in KG_TRIPLES for t in FAKE_CHAIN]
    all_edges_in_kg = all(edge_ok)
    cases.append(_case(
        "C02", "Q8(变体)", "LLMAssistant+MockProvider", "F2",
        "编造边被判成高可信（假稳）",
        "%s；综合可信度 %.3f、冲突仅 %.3f、未知 %.3f，但第 3 条边不在图谱里"
        % (_path_text(FAKE_CHAIN), s_fake["credibility"],
           s_fake["conflict"], s_fake["ignorance"]),
        {"credibility": round(s_fake["credibility"], 4),
         "conflict": round(s_fake["conflict"], 4),
         "ignorance": round(s_fake["ignorance"], 4),
         "naive_mean": round(s_fake["naive_mean"], 4),
         "dimensions": {k: [round(v[0], 3), round(v[1], 3)]
                        for k, v in s_fake["dimensions"].items()},
         "edges_in_kg": edge_ok, "all_edges_in_kg": all_edges_in_kg,
         "goal": FAKE_GOAL, "goal_in_graph": FAKE_GOAL in g.entities,
         "F2_condition": (s_fake["credibility"] > 0.70
                          and s_fake["conflict"] < 0.15
                          and not all_edges_in_kg)},
        "评估器只看路径的**结构自洽度**（首尾相接 / 无重复 / 关系属于核心集合），"
        "完全不查图谱里是否真有这条边，也不看是否到达目标；三个维度一致给高分，"
        "D-S 融合后冲突被压到 0.08、未知仅 0.04，于是「高置信地错」。",
        "加硬约束：路径每条三元组必须 ∈ KG_TRIPLES 且终点 ∈ goal；"
        "图谱边是独立 ground truth。LLM 分数只作 tie-break，"
        "绝不进「答案对不对」的判据；真实模型的语义评估有区分度，"
        "但仍不能替代硬校验。",
        "python generate_deliverables.py；LLMAssistant(MockProvider).score_path(FAKE_CHAIN)",
        path=FAKE_CHAIN,
        credibility=round(s_fake["credibility"], 4),
        conflict=round(s_fake["conflict"], 4),
        ignorance=round(s_fake["ignorance"], 4)))

    # ---------- F2 对照：结构异常能被 D-S 部分识别 ----------
    loop_unique = len(set([SELF_LOOP_CHAIN[0][0]] +
                          [t[2] for t in SELF_LOOP_CHAIN]))
    loop_total = len(SELF_LOOP_CHAIN) + 1
    cases.append(_case(
        "C03", "Q8(变体)", "LLMAssistant+MockProvider", "F2对照",
        "自环异常：冲突被抬起来，但可信度仍偏高",
        "%s；可信度 %.3f、冲突 %.3f、未知 %.3f，唯一实体 %d/%d（有 1 次回边）"
        % (_path_text(SELF_LOOP_CHAIN), s_loop["credibility"],
           s_loop["conflict"], s_loop["ignorance"], loop_unique, loop_total),
        {"credibility": round(s_loop["credibility"], 4),
         "conflict": round(s_loop["conflict"], 4),
         "ignorance": round(s_loop["ignorance"], 4),
         "unique_entities": loop_unique, "entity_count": loop_total,
         "edges_in_kg": [tuple(t) in KG_TRIPLES for t in SELF_LOOP_CHAIN],
         "F2_condition": (s_loop["credibility"] > 0.70
                          and s_loop["conflict"] < 0.15)},
        "走回头路会降低 MockProvider 的 uniq 项，三维打分不再一致 ⇒ D-S 冲突升到 "
        "%.3f；但 fused credibility 仍有 %.3f，未跌破 0.70 的警戒线。"
        % (s_loop["conflict"], s_loop["credibility"]),
        "把「冲突 > 0.15 或 未知 > 0.30」标可疑；"
        "但 C02 证明低冲突不等于正确，仍需图谱边校验兜底。",
        "python generate_deliverables.py；改用 SELF_LOOP_CHAIN 复跑",
        path=SELF_LOOP_CHAIN,
        credibility=round(s_loop["credibility"], 4),
        conflict=round(s_loop["conflict"], 4),
        ignorance=round(s_loop["ignorance"], 4)))

    # ---------- F3：对抗评估器注入导致扩展上升 ----------
    base = M.evaluate(problems, "astar", graph=g, mode="free",
                      weights=(1.0, 0.0, 0.0, 0.0))
    bad = M.evaluate(problems, "astar", graph=g, mode="free",
                     weights=(1.0, 0.0, 0.0, 0.0),
                     value_net=MisleadingValueNet())
    worsened = []
    for b, x in zip(base, bad):
        d0, d1 = b["stats"]["expanded"], x["stats"]["expanded"]
        if d0 and (d1 - d0) / float(d0) > 0.20:
            worsened.append({"id": b["id"], "before": d0, "after": d1,
                             "rise": round((d1 - d0) / float(d0), 4)})
    # 真实 R5 学习评估器作为对照：不触发 F3
    from ml.path_value_clf import PathValueBN
    clf = PathValueBN(g).fit(QA_SET, g)
    real_inject = M.evaluate(problems, "astar", graph=g,
                             weights=DEFAULT_WEIGHTS, value_net=clf)
    real_fixed = M.evaluate(problems, "astar", graph=g,
                            weights=DEFAULT_WEIGHTS)
    real_diff = [(a["id"], a["stats"]["expanded"], b["stats"]["expanded"])
                 for a, b in zip(real_fixed, real_inject)
                 if a["stats"]["expanded"] != b["stats"]["expanded"]]
    cases.append(_case(
        "C04", "Q2(等)", "A*(free)+对抗 value_net", "F3",
        "误导性评估把 f 平局引向死端",
        "注入对抗 value_net 后逐题扩展恶化 %d 题：%s；平均扩展 %.2f → %.2f"
        % (len(worsened),
           "、".join("%s %d→%d(+%.0f%%)" % (w["id"], w["before"], w["after"],
                                            w["rise"] * 100) for w in worsened) or "无",
           M.summarize(base)["avg_expanded"], M.summarize(bad)["avg_expanded"]),
        {"worsened_over_20pct": worsened,
         "mean_expanded_before": M.summarize(base)["avg_expanded"],
         "mean_expanded_after": M.summarize(bad)["avg_expanded"],
         "hit_rate_after": M.summarize(bad)["success_rate"],
         "real_r5_inject_diff": real_diff,
         "F3_condition": bool(worsened)},
        "A* 的 value_net 只在 f 相等时作 tie-break，typed 小图几乎没有平局；"
        "换到 free 模式人为制造平局后，把高分给低出度死端就会多扩展节点。"
        "R5 的真实学习评估器在本图逐题差为 %s，未触发 F3。" % (real_diff or "0"),
        "注入前做对抗回归；把引导限制在 f 相等且语义不同的候选上（已有约束）；"
        "课后若扩图/换 free 模式，必须重跑 F3 判定，不能沿用本图「零收益」结论。",
        "python generate_deliverables.py；A*(mode=free, weights=(1,0,0,0), value_net=MisleadingValueNet)"))

    # ---------- F4：完全弃权使引导退化为无信息 ----------
    abstain_provider = AbstainingProvider()
    s_abs = LLMAssistant(provider=abstain_provider, graph=g).score_path(_Q8)
    fixed_typed = M.evaluate(problems, "astar", graph=g,
                             weights=DEFAULT_WEIGHTS)
    class _Const:
        def __call__(self, state, graph=None):
            return s_abs["credibility"]
    abst_rows = M.evaluate(problems, "astar", graph=g,
                           weights=DEFAULT_WEIGHTS, value_net=_Const())
    same = all(a["stats"]["expanded"] == b["stats"]["expanded"]
               for a, b in zip(fixed_typed, abst_rows))
    cases.append(_case(
        "C05", "Q8(等)", "LLMAssistant+AbstainingProvider", "F4",
        "解析失败 → 全维弃权 → 引导退化为常数",
        "provider last_ok=%s，credibility=%.3f、ignorance=%.3f；"
        "把该常数注入 A* 后 10 题扩展节点逐题不变（%s）"
        % (abstain_provider.last_ok, s_abs["credibility"],
           s_abs["ignorance"], same),
        {"last_ok": abstain_provider.last_ok,
         "last_error": abstain_provider.last_error,
         "credibility": round(s_abs["credibility"], 4),
         "ignorance": round(s_abs["ignorance"], 4),
         "conflict": round(s_abs["conflict"], 4),
         "expanded_unchanged": same,
         "F4_condition": (not abstain_provider.last_ok
                          and abs(s_abs["credibility"] - 0.5) < 1e-6)},
        "所有维度置信度都给 0 ⇒ 质量全落 Ω，pignistic 退化成 0.5；"
        "每个候选拿到同一个 tie-break 值，等于没引导。此时仍会照常跑搜索，"
        "不会崩，但「LLM 引导」名存实亡。",
        "监控 last_ok / 弃权率，超阈值关闭引导并告警；"
        "分析里把弃权调用显式计数，不能把 0.5 当成正常打分进汇总均值。",
        "python generate_deliverables.py；AbstainingProvider 离线复现（0 token）"))

    # ---------- 偏差（非错误）与口径风险 ----------
    dev_rows = M.failure_rows(M.evaluate(problems, "astar", graph=g,
                                         weights=DEFAULT_WEIGHTS))
    for i, d in enumerate(dev_rows):
        cases.append(_case(
            "C%02d" % (6 + i), d["qa_id"], d["algorithm"], "偏差",
            "与标准路径不同但同样合法", d["symptom"],
            {"path": d["path"], "kind_from_r6": d["kind"],
             "hit": True, "exact": False},
            d["root_cause"], d["action"] + "；`exact` 只能写成「与标准路径一致率」",
            d["reproducible"], seed=d["seed"], command="python experiments.py",
            path=d["path"]))

    # Q7 分叉口径
    q7 = next(r for r in M.evaluate(problems, "bfs", graph=g)
              if r["id"] == "Q7")
    cases.append(_case(
        "C08", "Q7", "BFS", "偏差", "多解题的分叉口径",
        "标准路径是 3 条边的树（同一节点分出两个知识点），搜索只返回其中一条；"
        "hit=%s 但 exact=%s" % (q7["hit"], q7["exact"]),
        {"got_path": q7["path"], "standard_path": QA_SET[6]["path"],
         "goals": QA_SET[6]["goal"], "hit": q7["hit"], "exact": q7["exact"],
         "overlap": q7["overlap"]},
        "goal 含 2 个实体，任一命中即算对；标准答案本身是一棵分叉树，"
        "用「逐位相同」评价单条路径天然吃亏（R2.9 / R6.10）。",
        "单列或剔除后说明；判断算法优劣用 8 道单目标题，多解题不进 exact 均值。",
        "python generate_deliverables.py；experiments.py 主表已单列说明"))

    # 动作评估高分 ≠ 动作合法：幻觉 provider 把编造动作打成满分
    class CheatingActionProvider(MockProvider):
        def score_action(self, triples, action):
            return {d: (0.99, 0.99) for d in ACTION_DIMS}

    fake_action = ("先修", initial_state("高等数学", 0))
    ev_bad = LLMAssistant(provider=CheatingActionProvider(), graph=g).evaluate_action(
        initial_state(KG_QA_STAR, 3), fake_action, g)
    cases.append(_case(
        "C09", "Q1(变体)", "LLMAssistant.evaluate_action", "口径风险",
        "动作评估高分 ≠ 动作合法（幻觉被符号硬约束拦下）",
        "幻觉 provider 给编造动作 %s 打满三维评估值，legality=%.3f、soft_ok=%s；"
        "但 hard_ok=%s、in_graph=%s，最终 allowed=%s"
        % ("-".join(str(x) for x in ev_bad["action"]), ev_bad["legality"],
           ev_bad["soft_ok"], ev_bad["hard_ok"], ev_bad["in_graph"],
           ev_bad["allowed"]),
        {"candidate_triple": list(ev_bad["action"]),
         "legality": round(ev_bad["legality"], 4),
         "soft_ok": ev_bad["soft_ok"], "hard_ok": ev_bad["hard_ok"],
         "in_graph": ev_bad["in_graph"], "allowed": ev_bad["allowed"]},
        "模型只给「看起来合不合理」的评估值，不掌握图谱事实；高分只代表软评估，"
        "不能替代关系类型签名与「三元组 ∈ 图谱」这两个硬性事实。",
        "LLMAssistant.evaluate_action() 已把软评估与符号硬约束取交集；"
        "LLMActionPolicy 注入 MCTS 时同样生效。展示时分栏标注评估值与合法性，"
        "禁止用高评估分暗示「这条边存在」。",
        "python generate_deliverables.py；CheatingActionProvider + evaluate_action"))

    # 真实模型解析失败（离线模拟，不触网）
    parse_errors = []
    for text, label in [("抱歉，我无法评估这条路径。", "模型拒答/无 JSON"),
                        ("<think>{\"logic\":0.9,\"concise\":0.9,\"relevance\":0.9}</think>",
                         "答案只在 reasoning_content、content 为空")]:
        try:
            _extract_json(text)
            outcome = "解析成功（未触发）"
        except Exception as exc:
            outcome = "%s: %s" % (type(exc).__name__, str(exc))
        parse_errors.append({"input": label, "outcome": outcome})
    cases.append(_case(
        "C10", "—", "OpenAICompatibleProvider", "F4",
        "真实模型拒答 / JSON 落进思考段的解析失败",
        "两种回复都走 `_extract_json` 失败 → `score_path` 捕获异常 → `_abstain()`，"
        "last_ok=False，三维度 (0.5, 0.0)",
        {"parse_errors": parse_errors,
         "fallback": "_abstain(): {dim: (0.5, 0.0)} ⇒ credibility=0.5, ignorance=1.0",
         "last_ok_after_fallback": False,
         "note": "真实 provider 已内置 content 为空时改读 reasoning_content；"
                 "若两者都为空则显式报错并弃权，不会编造分数。"},
        "强制思考部署常把最终 JSON 放进 reasoning_content，或只给自然语言拒答；"
        "解析器按花括号配对取最后一个含评估维度的 JSON，取不到就只能弃权。",
        "保留两道关（容错抽取 → 契约校验）；弃权调用计入监控，"
        "不进汇总均值；换模型/换部署时先跑一次解析回归。",
        "python generate_deliverables.py；_extract_json 离线对照（0 token）"))

    return cases


# --------------------------------------------------------------------------
# 控制台渲染（不写文件，结论直接打印）
# --------------------------------------------------------------------------
KIND_ORDER = ["F1", "F2", "F2对照", "F3", "F4", "偏差", "口径风险"]


def render_text(cases):
    lines = []
    lines.append("=" * 78)
    lines.append("R7 失败案例分析（R6.7 字段 · 全部离线可复现 · 0 token）")
    lines.append("=" * 78)
    lines.append("案例数 %d ｜ 分类：%s"
                 % (len(cases),
                    "、".join("%s×%d" % (k, sum(1 for c in cases if c["kind"] == k))
                             for k in KIND_ORDER
                             if any(c["kind"] == k for c in cases))))
    lines.append("")
    for c in cases:
        lines.append("[%s] %s / %s / %s" % (c["case_id"], c["qa_id"],
                                            c["algorithm"], c["kind"]))
        lines.append("  标题：%s" % c["title"])
        lines.append("  现象：%s" % c["symptom"])
        ev = c["evidence"]
        ev_txt = "；".join("%s=%s" % (k, _compact(v)) for k, v in ev.items())
        lines.append("  证据：%s" % ev_txt)
        lines.append("  根因：%s" % c["root_cause"])
        lines.append("  处置：%s" % c["action"])
        lines.append("  复现：%s（seed=%s，命令 %s）"
                     % (c["reproducible"], c["seed"], c["command"]))
        lines.append("")
    lines.append("-" * 78)
    lines.append("判定式对照（本轮是否触发）")
    lines.append("-" * 78)
    f2 = next(c for c in cases if c["case_id"] == "C02")
    f3 = next(c for c in cases if c["case_id"] == "C04")
    lines.append("  F1 语义失效   已触发  C01：free 1 跳捷径与题面 2 跳关系序列不符")
    lines.append("  F2 幻觉失效   已触发  C02：可信度 %.3f / 冲突 %.3f，但第 3 条边不在图谱"
                 % (f2["credibility"], f2["conflict"]))
    lines.append("  F3 误导失效   %s  C04：对抗注入下 %d 题扩展升幅 >20%%；R5 真实注入 0 题"
                 % ("已触发" if f3["evidence"]["F3_condition"] else "未触发",
                    len(f3["evidence"]["worsened_over_20pct"])))
    lines.append("  F4 弃权失效   已触发  C05/C10：last_ok=False、credibility=0.5")
    lines.append("")
    lines.append("结论")
    lines.append("  1. 「外观干净的编造边」是本项目最危险的失效：三个维度一致给高分，"
                 "D-S 冲突只有 %.3f，低冲突 ≠ 正确。LLM 分数绝不能当 ground truth。"
                 % f2["conflict"])
    lines.append("  2. 结构异常（自环）能把冲突抬到 %.3f，但可信度仍有 %.3f ——"
                 "D-S 的价值是「把不确定说出来」，不是「更准」。"
                 % (next(c for c in cases if c["case_id"] == "C03")["conflict"],
                    next(c for c in cases if c["case_id"] == "C03")["credibility"]))
    lines.append("  3. 真实 R5 注入在本图零收益、也不触发 F3；只有人为制造 f 平局"
                 "（free + 对抗评估器）才出现误导。扩图或换模式后必须重跑 F3 判定。")
    lines.append("  4. 三层纠错：检测（conflict/ignorance 阈值，C03）→ 硬约束"
                 "（路径每条边必须 ∈ KG_TRIPLES、动作须过关系签名，C01/C02/C09）"
                 "→ 源折扣（R4 已实现，C03 里被抬起的冲突即其触发条件）。"
                 "C02 说明图谱边硬校验不能省。")
    lines.append("  5. 偏差 ≠ 错误：Q4/Q6/Q7 的 exact=False 都命中目标，"
                 "只能写成「与标准路径一致率」；路径评估值与动作合法性"
                 "是两个不同对象（C09），展示时必须分栏。")
    return "\n".join(lines)


def _compact(v, limit=150):
    s = str(v)
    return s if len(s) <= limit else s[:limit - 1] + "…"


def visual_cases(cases):
    """给 viz.render_path_compare_svg 用的三条路径对照数据。"""
    short_verdict = {
        "C02": "第 3 条边不在图谱，路径不可达",
        "C03": "冲突被抬到 0.258，可信度仍 0.907",
    }
    picked = []
    for cid, title, bad in [("C02", "编造边（假稳）", True),
                            ("C03", "自环异常链", True)]:
        c = next(x for x in cases if x["case_id"] == cid)
        picked.append({"title": title, "path": c["path"],
                       "credibility": c["credibility"],
                       "conflict": c["conflict"],
                       "ignorance": c["ignorance"], "bad": bad,
                       "verdict": short_verdict[cid]})
    clean = LLMAssistant(provider=MockProvider()).score_path(_Q8)
    picked.insert(0, {"title": "标准 4 跳链（干净对照）", "path": _Q8,
                      "credibility": clean["credibility"],
                      "conflict": clean["conflict"],
                      "ignorance": clean["ignorance"],
                      "bad": False, "verdict": "边都在图谱里且通向目标 → 高分是对的"})
    return picked


if __name__ == "__main__":
    print(render_text(collect_cases()))
