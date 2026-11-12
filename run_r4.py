# -*- coding: utf-8 -*-
"""
==========================================================================
R4 自检与融合演示（不依赖 Flask，直接命令行跑）
==========================================================================
验证作业要求 3 的 LLM 三项职责，以及它们接入搜索层后的行为：
  1. provider 契约：三个方法都只回数值评估值，越界字段（答案 / 实体 /
     自由文本）一律被净化器拦下，且输入里不含 goal；
  2. ① 动作合法性校验：evaluate_action 的 LLM 软评估与符号硬约束取交集，
     幻觉 provider 把编造边打高分也过不了硬校验；LLMActionPolicy 可注入 MCTS；
  3. ② 路径 reward 打分：score_path / score_node 给节点评估值，D-S 数学性质成立；
  4. ③ 推理自然语言解释：provider 只给三维数值，本地模板渲染文本，
     explain_detail 给出 no_answer_leak 判定；
  5. 抗幻觉对照：干净打分 vs 幻觉打分，比较「简单平均 / 标准 Dempster /
     冲突归未知」三种融合方式；
  6. 解耦注入 A* 的 value_net、MCTS 的 policy / reward_fn，
     10 条 typed QA 仍 100% 命中，且可与 R5 专家规则叠加。

复用 run_r2_r3.py 里已验证的 QA→问题转换与排版函数，避免重复实现。

用法：cd student_warning_system && python run_r4.py [--live]
"""

import sys

from data.qa import QA_SET
from run_r2_r3 import build_problems, pad, rule, title
from search.graph import build_knowledge_graph
from search.state import initial_state
from search.astar import search as astar_search
from search.mcts import search as mcts_search
from search.heuristic import DEFAULT_WEIGHTS, make_h
from expert.rules import build_policy
from llm.assist import (ACTION_DIMS, DIMENSIONS, DIM_CN, EXPLAIN_DIMS,
                        CompositePolicy, HallucinatingProvider, LLMActionPolicy,
                        LLMAssistant, MockProvider, build_provider_from_env, mass_of)


def overlap(path, qa):
    """解路径与标准路径的边重合度（与 run_r2_r3.py 口径一致）。"""
    got = {tuple(t) for t in path}
    gt = {tuple(t) for t in qa["path"]}
    return len(got & gt) / max(len(gt), 1)


def main():
    graph = build_knowledge_graph()
    problems = build_problems()
    typed = [p for p in problems if p["relations"]]

    assistant = LLMAssistant(graph=graph)          # 默认 MockProvider + 冲突归未知
    expert_policy = build_policy(graph)             # R5 专家规则
    qa = QA_SET[7]                                  # Q8，4 跳，代表难题

    # ================= 1. 组件自检 =================
    title("【R4】组件自检：三项职责 / provider 契约 / D-S 数学性质")

    class BadProvider(MockProvider):
        """故意违反契约：额外回传一个答案实体。"""

        def score_path(self, triples):
            out = dict(super(BadProvider, self).score_path(triples))
            out["answer"] = "高等数学"
            return out

    try:
        LLMAssistant(provider=BadProvider(), graph=graph).score_path(qa["path"])
        print("[FAIL] provider 输出答案实体未被拦截")
        sys.exit(1)
    except ValueError as exc:
        print("[OK] 模型不给答案：越界字段被拦截 →", str(exc)[:46])

    class SpyProvider(MockProvider):
        """记录 provider 实际收到的输入，确认没有偷偷传入 goal。"""

        def __init__(self):
            self.seen = None

        def score_path(self, triples):
            self.seen = [tuple(x) for x in triples]
            return super(SpyProvider, self).score_path(triples)

    spy = SpyProvider()
    LLMAssistant(provider=spy, graph=graph).score_path(qa["path"])
    assert spy.seen == [tuple(x) for x in qa["path"]]
    print("[OK] provider 输入仅为 %d 条三元组，未传入 goal 参数" % len(spy.seen))

    s = assistant.score_path(qa["path"])
    print("score_path：可信度 %.3f | Bel %.3f | Pl %.3f | 未知 %.3f | 冲突 %.3f | %s"
          % (s["credibility"], s["belief"], s["plausibility"],
             s["ignorance"], s["conflict"], s["mode"]))
    assert 0.0 <= s["belief"] <= s["credibility"] <= s["plausibility"] <= 1.0 + 1e-9
    assert abs(sum(s["mass"].values()) - 1.0) < 1e-3, "融合后 mass 必须归一"
    assert s["hops"] == len(qa["path"])

    st = initial_state("2023005", 4)
    legal_action = st.expand(graph, None)[0]
    ok_legal, why_legal = assistant.validate_action_detail(st, legal_action, graph)
    fake = ("先修", type("S", (), {"entity": "高等数学"})())
    ok_bad, why_bad = assistant.validate_action_detail(st, fake, graph)
    print("validate_action（硬判定）：合法动作 %s（%s）| 非法动作 %s（%s）"
          % (ok_legal, why_legal, ok_bad, why_bad))
    assert ok_legal is True and ok_bad is False

    # ---- 三项职责逐一验证：provider 只给评估值 ----
    class BadActionProvider(MockProvider):
        """① 越界：动作评估里夹带答案实体。"""

        def score_action(self, triples, action):
            out = dict(super(BadActionProvider, self).score_action(triples, action))
            out["answer"] = "数据结构"
            return out

    class BadExplainProvider(MockProvider):
        """③ 越界：解释评估里夹带自由文本。"""

        def score_explanation(self, triples):
            out = dict(super(BadExplainProvider, self).score_explanation(triples))
            out["explanation"] = "答案是数据结构"
            return out

    for label, prov, call in (
            ("① 动作校验", BadActionProvider(),
             lambda a: a.evaluate_action(st, legal_action, graph)),
            ("② 路径打分", BadProvider(),
             lambda a: a.score_path(qa["path"])),
            ("③ 解释评估", BadExplainProvider(),
             lambda a: a.explain_detail(qa["path"], s))):
        try:
            call(LLMAssistant(provider=prov, graph=graph))
            print("[FAIL] %s 的越界字段未被拦截" % label)
            sys.exit(1)
        except ValueError as exc:
            print("[OK] %s：越界字段被拦 → %s" % (label, str(exc)[:40]))

    # ① 动作合法性：LLM 软评估 + 符号硬约束（编造边打高分也过不了）
    a_ok = assistant.evaluate_action(st, legal_action, graph)
    a_bad = assistant.evaluate_action(st, fake, graph)
    print("① 动作合法性：合法动作 legality=%.3f 允许=%s | 编造边 "
          "hard_ok=%s in_graph=%s 允许=%s"
          % (a_ok["legality"], a_ok["allowed"],
             a_bad["hard_ok"], a_bad["in_graph"], a_bad["allowed"]))
    assert a_ok["allowed"] and a_ok["legality"] > 0.5
    assert not a_bad["allowed"] and not a_bad["in_graph"]
    assert 0.0 <= a_ok["belief"] <= a_ok["legality"] <= a_ok["plausibility"] <= 1.0

    class CheatingProvider(MockProvider):
        """对抗 provider：把编造边的三维动作评估全打成高分高置信。"""

        def score_action(self, triples, action):
            return {d: (0.99, 0.99) for d in ACTION_DIMS}

    cheated = LLMAssistant(provider=CheatingProvider(), graph=graph)
    c_bad = cheated.evaluate_action(st, fake, graph)
    assert c_bad["legality"] > 0.9 and c_bad["soft_ok"] and not c_bad["allowed"]
    print("   幻觉 provider 把编造动作打 0.99：soft_ok=%s，仍被硬约束拦下=%s"
          % (c_bad["soft_ok"], not c_bad["allowed"]))

    # ② 节点评估值：score_node 与 score_path 同源
    s_node = assistant.score_node(type("N", (), {"path": list(qa["path"])})())
    assert abs(s_node["credibility"] - s["credibility"]) < 1e-9
    print("② 路径 reward：score_path=%.3f = score_node=%.3f（节点评估值同源）"
          % (s["credibility"], s_node["credibility"]))

    # ③ 解释：provider 只给数值，文本里没有 path 之外的实体
    ex = assistant.explain_detail(qa["path"], s)
    assert ex["no_answer_leak"] and not ex["outside_entities"]
    assert all(0.0 <= ex[d] <= 1.0 for d in EXPLAIN_DIMS)
    assert ex["text"] == assistant.explain(qa["path"], s)
    print("③ 自然语言解释：清晰度 %.3f / 依据 %.3f / 充分性 %.3f | "
          "解释质量 %.3f | 无答案泄漏=%s"
          % (ex["clarity"], ex["grounding"], ex["sufficiency"],
             ex["explanation_quality"], ex["no_answer_leak"]))
    print("   ", assistant.explain(qa["path"], s)[:78] + "…")

    # ================= 2. D-S 多视角融合 =================
    title("【R4】D-S 多视角融合：三个评分维度各作一条 mass 证据")
    print(pad("维度", 16) + pad("评分", 10) + pad("置信", 10)
          + pad("m(可信)", 12) + pad("m(不可信)", 14) + pad("m(未知)", 12))
    print(rule("-", 96))
    for d in DIMENSIONS:
        sc, cf = s["dimensions"][d]
        m = mass_of(sc, cf)
        print(pad(DIM_CN[d], 16) + pad("%.3f" % sc, 10) + pad("%.3f" % cf, 10)
              + pad("%.3f" % m[frozenset(("GOOD",))], 12)
              + pad("%.3f" % m[frozenset(("BAD",))], 14)
              + pad("%.3f" % m[frozenset(("GOOD", "BAD"))], 12))
    print(rule("-", 96))
    print("融合后 mass：", s["mass"])
    print("Bel(可信)=%.3f  ≤  BetP(可信)=%.3f  ≤  Pl(可信)=%.3f"
          % (s["belief"], s["credibility"], s["plausibility"]))
    print("说明：置信度不足的质量落到 Ω(未知)；多源互相矛盾时冲突质量也归入 Ω，")
    print("      结论退向「不确定」而不是被最极端的那条证据绑架。")

    # ================= 3. 抗幻觉对照 =================
    title("【R4】抗幻觉对照：一个维度幻觉（relevance 给 0.02 且自信 0.95）")
    clean_y = assistant.score_path(qa["path"])                       # Yager + 源折扣（默认）
    clean_n = LLMAssistant(graph=graph, source_discount=False).score_path(qa["path"])
    clean_d = LLMAssistant(graph=graph, conflict_to_ignorance=False).score_path(qa["path"])
    noisy_y = LLMAssistant(provider=HallucinatingProvider(), graph=graph).score_path(qa["path"])
    noisy_n = LLMAssistant(provider=HallucinatingProvider(), graph=graph,
                           source_discount=False).score_path(qa["path"])
    noisy_d = LLMAssistant(provider=HallucinatingProvider(), graph=graph,
                           conflict_to_ignorance=False).score_path(qa["path"])

    print(pad("融合方式", 28) + pad("干净", 12) + pad("幻觉", 12)
          + pad("跌幅", 12) + pad("幻觉下未知", 14))
    print(rule("-", 96))
    rows = [
        ("简单平均（无 D-S）", clean_y["naive_mean"], noisy_y["naive_mean"], None),
        ("标准 Dempster", clean_d["credibility"], noisy_d["credibility"],
         noisy_d["ignorance"]),
        ("冲突归未知（无折扣）", clean_n["credibility"], noisy_n["credibility"],
         noisy_n["ignorance"]),
        ("冲突归未知 + 源折扣（默认）", clean_y["credibility"],
         noisy_y["credibility"], noisy_y["ignorance"]),
    ]
    for name, a, b, ign in rows:
        print(pad(name, 28) + pad("%.3f" % a, 12) + pad("%.3f" % b, 12)
              + pad("%.3f" % (a - b), 12)
              + pad("%.3f" % ign if ign is not None else "—", 14))
    print(rule("-", 96))
    print("疑似幻觉源：干净 %s → 幻觉 %s；冲突 %.3f → %.3f；未知 %.3f → %.3f"
          % (clean_y["discounted"], noisy_y["discounted"],
             clean_y["conflict"], noisy_y["conflict"],
             clean_y["ignorance"], noisy_y["ignorance"]))
    print("注：标准 Dempster 幻觉下仍有 %.3f，但未知仅 %.3f —— 它把冲突" % (
        noisy_d["credibility"], noisy_d["ignorance"]))
    print("    归一化掉了，是「虚高置信」（Zadeh 悖论风险）；冲突归未知把冲突")
    print("    诚实表达为未知（%.3f），再由源折扣抑制离群源，可信度回到 %.3f。" % (
        noisy_n["ignorance"], noisy_y["credibility"]))
    assert clean_y["discounted"] is None, "干净路径不应误判幻觉源"
    assert noisy_y["discounted"] == "relevance", "应识别出幻觉维度"
    assert noisy_y["conflict"] > clean_y["conflict"], "应检出多源冲突"
    assert noisy_y["ignorance"] > clean_y["ignorance"], "冲突应转化为未知"
    assert noisy_n["ignorance"] > noisy_d["ignorance"], "冲突归未知应显式表达不确定"
    assert noisy_y["credibility"] > noisy_n["credibility"], "源折扣应进一步抗幻觉"
    assert noisy_y["credibility"] > noisy_d["credibility"], "默认配置应优于标准 Dempster"
    assert (clean_y["credibility"] - noisy_y["credibility"]) < (
        clean_y["naive_mean"] - noisy_y["naive_mean"]), "默认配置跌幅应小于简单平均"

    # ================= 4. 注入 A* =================
    title("【R4 → A*】LLM+D-S 可信度作 value_net（仅 f 相等时 tie-break）")
    print(pad("题号", 6) + pad("跳数", 6) + pad("A*原 长/扩", 14)
          + pad("A*-R4 长/扩", 16) + pad("可信度", 12))
    print(rule("-", 96))
    base_exp, r4_exp = [], []
    for p in typed:
        h = make_h(graph, p["goals"], DEFAULT_WEIGHTS)
        f1, path1, st1 = astar_search(
            p["start"], p["goals"], graph, h=h, hops=p["hops_typed"],
            relations=p["relations"])
        f2, path2, st2 = astar_search(
            p["start"], p["goals"], graph, h=h, hops=p["hops_typed"],
            relations=p["relations"], value_net=assistant)
        base_exp.append(st1["expanded"])
        r4_exp.append(st2["expanded"])
        print(pad(p["qa"]["id"], 6) + pad(p["hops_typed"], 6)
              + pad("%d/%d" % (len(path1), st1["expanded"]), 14)
              + pad("%d/%d" % (len(path2), st2["expanded"]), 16)
              + pad("%.3f" % assistant.score_path(path2)["credibility"], 12))
        assert f1 and f2 and len(path2) <= p["hops_typed"]
    print(rule("-", 96))
    print("平均扩展：A* 原 %.2f  |  A*-R4 %.2f（tie-break 不改变可采纳性）"
          % (sum(base_exp) / len(base_exp), sum(r4_exp) / len(r4_exp)))

    # ================= 5. 注入 MCTS =================
    title("【R4 → MCTS】语义校验 policy，可与 R5 专家规则叠加")
    combo = CompositePolicy(assistant, expert_policy)
    print(pad("题号", 6) + pad("MCTS原 模拟", 16) + pad("MCTS-R4 模拟", 18)
          + pad("MCTS-R4+R5 模拟", 20))
    print(rule("-", 96))
    sim_base, sim_r4, sim_combo = [], [], []
    for p in typed:
        m1 = mcts_search(p["start"], p["goals"], graph, hops=p["hops_typed"],
                         relations=p["relations"], budget=200, seed=42)
        m2 = mcts_search(p["start"], p["goals"], graph, hops=p["hops_typed"],
                         relations=p["relations"], budget=200, seed=42,
                         policy=assistant)
        m3 = mcts_search(p["start"], p["goals"], graph, hops=p["hops_typed"],
                         relations=p["relations"], budget=200, seed=42,
                         policy=combo)
        sim_base.append(m1[2]["simulations"])
        sim_r4.append(m2[2]["simulations"])
        sim_combo.append(m3[2]["simulations"])
        print(pad(p["qa"]["id"], 6) + pad("%d" % m1[2]["simulations"], 16)
              + pad("%d" % m2[2]["simulations"], 18)
              + pad("%d" % m3[2]["simulations"], 20))
        assert m1[0] and m2[0] and m3[0], "%s 注入后未命中" % p["qa"]["id"]
    print(rule("-", 96))
    print("平均模拟：原 %.2f  |  R4 %.2f  |  R4+R5 %.2f"
          % (sum(sim_base) / len(sim_base), sum(sim_r4) / len(sim_r4),
             sum(sim_combo) / len(sim_combo)))

    # 把职责 ① 的「LLM 软评估 + 符号硬约束」真正注入 MCTS policy
    llm_policy = LLMActionPolicy(assistant)
    hits = []
    for p in (typed[0], typed[5], typed[7]):
        m = mcts_search(p["start"], p["goals"], graph, hops=p["hops_typed"],
                        relations=p["relations"], budget=200, seed=42,
                        policy=llm_policy)
        hits.append((p["qa"]["id"], m[0], m[2]["simulations"]))
    print("LLMActionPolicy 注入：%s"
          % "、".join("%s 命中=%s(模拟 %d)" % h for h in hits))
    assert all(h[1] for h in hits), "LLM 动作校验注入后仍有未命中"

    # ================= 6. reward 塑形 =================
    title("【R4 → MCTS】reward 塑形（关闭早停、跑满预算，选 3 道代表题）")
    print("注：stop_on_success=True 时首次命中立即返回，reward 来不及回传；")
    print("    只有关闭早停、跑满 budget，塑形才会影响 UCB 选择与最终 best。")
    print(pad("题号", 6) + pad("原 重合度/可信度", 22)
          + pad("R4塑形 重合度/可信度", 24) + pad("累计奖励 原→R4", 20))
    print(rule("-", 96))
    for p in (typed[0], typed[5], typed[7]):
        kw = dict(hops=p["hops_typed"], relations=p["relations"],
                  budget=120, seed=42, stop_on_success=False)
        b = mcts_search(p["start"], p["goals"], graph, **kw)
        r = mcts_search(p["start"], p["goals"], graph,
                        reward_fn=assistant.reward, **kw)
        sb = assistant.score_path(b[1])
        sr = assistant.score_path(r[1])
        print(pad(p["qa"]["id"], 6)
              + pad("%.2f / %.3f" % (overlap(b[1], p["qa"]), sb["credibility"]), 22)
              + pad("%.2f / %.3f" % (overlap(r[1], p["qa"]), sr["credibility"]), 24)
              + pad("%.1f → %.1f" % (b[2]["reward_sum"], r[2]["reward_sum"]), 20))
        assert b[0] and r[0] and r[2]["reward_shaping"] is True
        assert r[2]["reward_sum"] > 0.0, "reward 塑形应真实参与回传"
        assert len(r[1]) == r[2]["depth"] and len(b[1]) == b[2]["depth"], \
            "返回路径应与 best 记录的深度一致"
    print(rule("-", 96))
    print("命中链的奖励由二值 1.0 变为连续可信度、未命中恒为 0，证明塑形已进入 UCB")
    print("且不污染失败分支；但本图所有合法命中链的结构评分相同，best 未改变")
    print("⇒ 小图强约束下收益有限（与 R3/R5 同因）。")

    # ---- 审查修复回归：未命中奖励必须为 0，且不触发 LLM 评估 ----
    std = typed[7]["qa"]["path"]
    assert assistant.reward(std, False) == 0.0, "未命中链不得产生奖励"
    assert 0.5 <= assistant.reward(std, True) <= 1.0, "命中链应给连续可信度奖励"

    # MCTS 层兜底：即便外部 reward_fn 对失败链返回 999，也不得污染累计奖励
    def _bad_reward(path, won):
        return 999.0 if not won else 1.0

    guard = mcts_search(typed[0]["start"], typed[0]["goals"], graph,
                        hops=typed[0]["hops_typed"],
                        relations=typed[0]["relations"],
                        budget=120, seed=42, stop_on_success=False,
                        reward_fn=_bad_reward)
    assert guard[2]["reward_sum"] <= guard[2]["simulations"] + 1e-9, \
        "未命中奖励应被 MCTS 强制归零，不得污染 UCB"

    # ================= 断言汇总 =================
    title("【断言】R4 接入后不破坏 R2/R3/R5")
    failures = []
    a = mcts_search("2023005", ["数据结构"], graph, hops=4,
                    relations=("选修", "先修", "先修", "先修"),
                    budget=200, seed=7, policy=assistant,
                    reward_fn=assistant.reward)
    b = mcts_search("2023005", ["数据结构"], graph, hops=4,
                    relations=("选修", "先修", "先修", "先修"),
                    budget=200, seed=7, policy=assistant,
                    reward_fn=assistant.reward)
    if a[1] != b[1]:
        failures.append("MCTS + R4 同种子结果不一致")
    if not (0.0 <= s["ignorance"] <= 1.0 and 0.0 <= s["conflict"] <= 1.0):
        failures.append("D-S 未知/冲突超出 [0,1]")
    if failures:
        print("[FAIL]")
        for it in failures:
            print("  -", it)
        sys.exit(1)
    print("[OK] LLM 三项职责与 provider 契约生效；D-S 性质成立；幻觉显式表达为未知；"
          "10 条 typed QA 在 A*/MCTS(含 R4+R5 叠加) 下全部命中；reward 塑形可注入且同种子可复现。")


def run_live():
    """
    真实 LLM 调用演示（仅 --live 时执行）。

    默认 main() 全程离线 mock；本函数才真正发 HTTP 请求到 OpenAI 兼容端点。
    配置来自环境变量，API key 不会打印、不会写进任何文件。
    """
    graph = build_knowledge_graph()
    qa = QA_SET[7]
    provider, err = build_provider_from_env()

    title("【R4 --live】真实 LLM 评估器（OpenAI 兼容 /chat/completions）")
    if err:
        print("[FAIL] " + err)
        print("配置：设置 LLM_API_KEY（密钥不写进源码），可选 LLM_ENDPOINT / "
              "LLM_MODEL / LLM_TIMEOUT / LLM_ENABLE_THINKING / LLM_REASONING_EFFORT。")
        print("去掉 --live 即回到纯离线 MockProvider，不消耗任何 token。")
        return 1

    print("端点    : %s" % provider.endpoint)
    if provider.endpoint_completed:
        print("          （由 base URL 自动补全 /chat/completions）")
    print("模型    : %s" % provider.model)
    print("密钥    : %s" % provider.key_hint)
    print("超时    : %.0f 秒 | TLS 证书校验：%s | 思考模式：%s"
          % (provider.timeout,
             "已关闭(LLM_INSECURE)" if provider.insecure else "开启",
             "模型默认(开思考)" if provider.thinking in ("none", "skip", "")
             else ("关闭(False)" if provider.thinking in ("0", "false", "no", "off")
                   else "开启(True)")))
    print("说明    : 三项职责各自只回固定维度的数值，绝不输出答案实体；goal 不进入请求。")
    print("推理力度：%s" % (provider.reasoning_effort or "模型默认(high)"))
    print("")

    assistant = LLMAssistant(provider=provider, graph=graph)
    mock = LLMAssistant(graph=graph)          # 对照组：离线确定性打分

    # 三条待评估路径：标准 4 跳链 / 它的 2 跳前缀 / 人为构造的自环异常链
    first = tuple(qa["path"][0])
    cases = [
        ("标准路径 Q8（4 跳）", [tuple(x) for x in qa["path"]]),
        ("部分路径（2 跳前缀）", [tuple(x) for x in qa["path"][:2]]),
        ("异常链（含自环）", [first, (first[2], first[1], first[2])]),
    ]

    print(pad("路径", 24) + pad("logic", 14) + pad("concise", 14)
          + pad("relevance", 14) + pad("真实可信度", 14) + pad("mock 可信度", 14))
    print(rule("-", 96))
    for name, path in cases:
        s = assistant.score_path(path)
        m = mock.score_path(path)
        if not provider.last_ok:
            break
        cells = ["%.2f/%.2f" % s["dimensions"][d] for d in DIMENSIONS]
        print(pad(name, 24) + "".join(pad(c, 14) for c in cells)
              + pad("%.3f" % s["credibility"], 14)
              + pad("%.3f" % m["credibility"], 14))
    print(rule("-", 96))

    if not provider.last_ok:
        print("")
        print("[FAIL] 真实调用未成功：%s" % provider.last_error)
        print("已配置的密钥：%s" % provider.key_hint)
        if provider.last_api_code:
            print("服务端错误码：%s" % provider.last_api_code)
        if provider.last_api_message:
            print("服务端说明：%s" % provider.last_api_message)
        print("排查顺序：密钥是否完整 / 端点是否为完整 /chat/completions URL / "
              "模型 code 是否可用 / 网络与超时（LLM_TIMEOUT）/ 自签证书（LLM_INSECURE=1）。")
        return 1

    # 真实 provider 也走一遍完整的 D-S 融合与搜索注入
    s = assistant.score_path(qa["path"])
    print("")
    print("Q8 融合结果：可信度 %.3f | Bel %.3f | Pl %.3f | 未知 %.3f | 冲突 %.3f"
          % (s["credibility"], s["belief"], s["plausibility"],
             s["ignorance"], s["conflict"]))
    print("融合 mass：", s["mass"])

    # 三项职责在真实 provider 上各跑一次（都只回数值评估值）
    from search.state import initial_state
    st = initial_state("2023005", 4)
    action = st.expand(graph, None)[0]
    a = assistant.evaluate_action(st, action, graph)
    e = assistant.explain_detail(qa["path"], s)
    print("① 动作合法性：legality=%.3f | hard_ok=%s in_graph=%s → allowed=%s"
          % (a["legality"], a["hard_ok"], a["in_graph"], a["allowed"]))
    print("③ 解释质量  ：清晰度 %.3f / 依据 %.3f / 充分性 %.3f | 无答案泄漏=%s"
          % (e["clarity"], e["grounding"], e["sufficiency"], e["no_answer_leak"]))
    print("自然语言解释：", e["text"][:96] + "…")

    p = [x for x in build_problems() if x["relations"]][0]   # Q1，控制调用次数
    from search.heuristic import DEFAULT_WEIGHTS, make_h
    h = make_h(graph, p["goals"], DEFAULT_WEIGHTS)
    found, path, st = astar_search(
        p["start"], p["goals"], graph, h=h, hops=p["hops_typed"],
        relations=p["relations"], value_net=assistant)
    print("")
    print("注入 A*（%s，真实可信度作 tie-break）：命中=%s 路径长=%d 扩展=%d"
          % (p["qa"]["id"], found, len(path) if path else 0, st["expanded"]))
    print("")
    print("真实 HTTP 调用：%d 次 | 最后一次耗时 %.2f 秒 | 状态 %s"
          % (provider.calls, provider.last_latency or 0.0,
             "成功" if provider.last_ok else "失败"))
    if provider.usage_calls:
        u = provider.usage
        print("Token 用量（服务端 usage，%d 次响应）：输入 %d | 输出 %d | 合计 %d"
              % (provider.usage_calls, u["prompt_tokens"],
                 u["completion_tokens"], u["total_tokens"]))
        if u["reasoning_tokens"]:
            print("  其中思考 token：%d（占输出 %.0f%%）"
                  % (u["reasoning_tokens"],
                     100.0 * u["reasoning_tokens"] / max(u["completion_tokens"], 1)))
        elif provider.thinking not in ("0", "false", "no", "off"):
            print("  注：思考 token 已计入输出；该端点未单列 reasoning_tokens。")
    else:
        print("Token 用量：该端点未返回 usage 字段，请以控制台账单为准。")
    print("[OK] R4 已接真实 LLM；不带 --live 时仍为纯离线 mock，不消耗任何 token。")
    return 0


if __name__ == "__main__":
    if "--live" in sys.argv:
        sys.exit(run_live())
    main()
