# -*- coding: utf-8 -*-
"""
==========================================================================
R4 自检与融合演示（不依赖 Flask，直接命令行跑）
==========================================================================
验证四件事：
  1. LLM provider 契约：只回评估值，绝不输出答案实体（坏 provider 被拦截）；
  2. 三接口 validate_action / score_path / explain 正常，D-S 数学性质成立；
  3. 抗幻觉对照：干净打分 vs 幻觉打分，比较「简单平均 / 标准 Dempster /
     冲突归未知」三种融合方式，体现 D-S 的「未知」如何兜住单源幻觉；
  4. R4 以解耦注入方式接入 R2 搜索层（A* 的 value_net、MCTS 的
     policy / reward_fn），10 条 typed QA 仍 100% 命中，且可与 R5 专家规则叠加。

复用 run_r2_r3.py 里已验证的 QA→问题转换与排版函数，避免重复实现。

用法：cd student_warning_system && python run_r4.py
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
from llm.assist import (DIMENSIONS, DIM_CN, CompositePolicy,
                        HallucinatingProvider, LLMAssistant, MockProvider,
                        build_provider_from_env, mass_of)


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
    title("【R4】组件自检：provider 契约 / 三接口 / D-S 数学性质")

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
    print("validate_action：合法动作 %s（%s）| 非法动作 %s（%s）"
          % (ok_legal, why_legal, ok_bad, why_bad))
    assert ok_legal is True and ok_bad is False
    print("explain：", assistant.explain(qa["path"], s)[:78] + "…")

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
    print("[OK] provider 契约生效；D-S 性质成立；幻觉被显式表达为未知；")
    print("     10 条 typed QA 在 A*/MCTS(含 R4+R5 叠加) 下全部命中；")
    print("     reward 塑形可注入且同种子可复现。")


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
        print("")
        print("当前默认：阿里云百炼 MaaS 专属部署（端点与模型 code 已内置）。")
        print("PowerShell 里只需一条（仅当前终端有效）：")
        print('  $env:LLM_API_KEY = "sk-1234567890abcdef"')
        print("  D:\\anacoda\\python.exe run_r4.py --live")
        print("注意：sk-... 只是示例串，请把双引号里整段换成控制台复制的真实 API Key，")
        print("      不要保留尖括号、中文说明、空格或换行；引号要保留。")
        print("")
        print("可覆盖：$env:LLM_ENDPOINT / $env:LLM_MODEL（base URL 会自动补全）。")
        print("思考模式：默认不传私有参数（deepseek-v4-pro-0813 自身默认开思考）；")
        print("          可设 $env:LLM_ENABLE_THINKING = \"0\" 关闭、\"1\" 显式开启；")
        print("          $env:LLM_REASONING_EFFORT = \"low\" 可降低推理力度、省 token。")
        print("正常公网 API 无需证书/代理设置；超时默认 60 秒，慢时设 $env:LLM_TIMEOUT = \"120\"。")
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
    print("说明    : 模型只回三个维度的数值，绝不输出答案实体；goal 不进入请求。")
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
        diag = provider.last_error or ""
        if provider.last_api_code == "invalid_api_key":
            print("诊断：服务端判定 API Key 无效（invalid_api_key）。百炼 Key 按地域/业务空间绑定，")
            print("      这个 cn-beijing 专属域名必须用同一业务空间、北京地域、按量计费方案下创建的 Key；")
            print("      其次检查是否仍是示例串、是否复制完整、环境变量是否与本命令在同一终端。")
        elif provider.last_api_code == "invalid_parameter_error":
            print("诊断：请求参数被服务端拒绝。当前默认不传任何思考参数；若仍报错，")
            print("      检查模型 code 是否为该业务空间可用模型、temperature / reasoning_effort")
            print("      是否被部署限制，必要时设 $env:LLM_ENABLE_THINKING = \"none\" 复核。")
        elif "No API-key" in provider.last_api_message:
            print("诊断：请求里没带密钥 → 确认 $env:LLM_API_KEY 与运行命令在同一个 PowerShell 窗口。")
        elif "CERTIFICATE" in diag.upper() or "SSL" in diag.upper():
            print("诊断：TLS 证书校验失败（端点可能使用自签证书）→ 设 $env:LLM_INSECURE = \"1\" 后重试。")
        elif "401" in diag or "403" in diag or "Unauthorized" in diag:
            print("诊断：鉴权失败 → 检查 LLM_API_KEY 是否正确、是否需要 Bearer 前缀。")
        elif "404" in diag:
            print("诊断：端点路径不对 → LLM_ENDPOINT 需是完整的 /chat/completions URL。")
        elif "UnicodeEncodeError" in diag:
            print("诊断：密钥含非 ASCII 字符（中文占位符）→ 只贴真实密钥本身。")
        elif "timed out" in diag.lower() or "Timeout" in diag:
            print("诊断：超时 → 增大 $env:LLM_TIMEOUT。")
        else:
            print("诊断：检查网络连通性、端点 URL、模型名与返回格式。")
        return 1

    # 真实 provider 也走一遍完整的 D-S 融合与搜索注入
    s = assistant.score_path(qa["path"])
    print("")
    print("Q8 融合结果：可信度 %.3f | Bel %.3f | Pl %.3f | 未知 %.3f | 冲突 %.3f"
          % (s["credibility"], s["belief"], s["plausibility"],
             s["ignorance"], s["conflict"]))
    print("融合 mass：", s["mass"])
    print("自然语言解释：", assistant.explain(qa["path"], s)[:96] + "…")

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
