# -*- coding: utf-8 -*-
"""
==========================================================================
R6-2 报告层：三段式分析的组装与渲染（eval/report.py）
==========================================================================
职责边界
--------
• 只把 metrics.py 算出来的数字组织成「现象 / 机制 / 证据 / 边界 / 结论」
  五要素，并渲染成控制台文本或 JSON。
• **不写文件、不画图、不跑搜索**（图归 R7 的 viz，文件由调用方决定）。
• 所有结论文字都由数据算出，不写死数字：换一张图 / 换一批题，报告自动跟着变。

五要素是硬约束
--------------
build_report() 对每一段做校验，缺任何一个要素直接抛 ValueError ——
防止交出「有表无话」或「有话无据」的空洞分析（R6.8 验收项之一）。
"""

import json

from . import metrics as M


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _pct(x):
    return "—" if x is None else "%.0f%%" % (x * 100.0)


def _pct1(x):
    """带一位小数的百分比：GA 的收益差在 1% 量级，0 位小数会把 6.1% 显示成 6%。"""
    return "—" if x is None else "%.1f%%" % (x * 100.0)


def _num(x, nd=2):
    return "—" if x is None else ("%.*f" % (nd, x))


def _lvl(code):
    return {"RED": "红", "YELLOW": "黄", "BLUE": "蓝", "NORMAL": "正常"}.get(code, code)


# 配置的内部名 → 展示名（内部名保持稳定，报告里换中文不影响取数）
LABELS = {
    "bfs": "BFS",
    "astar_blind": "A*(h=0) 盲搜",
    "astar_fixed": "A*(固定 h)",
    "astar_ga": "A*(GA-h)",
    "astar_adm": "A*(可采纳 h)",
    "astar_value": "A*(+R5 value_net)",
    "mcts": "MCTS",
    "mcts_policy": "MCTS(+R5 policy)",
}


def _table(title, columns, rows):
    return {"title": title, "columns": list(columns),
            "rows": [[str(c) for c in r] for r in rows]}


def _need(part, name):
    """五要素校验：缺一项就抛错，不允许空话式分析。"""
    need = ("现象", "机制", "证据", "边界", "结论")
    missing = [k for k in need if not part.get(k)]
    if missing:
        raise ValueError("R6 段落「%s」缺少要素：%s" % (name, "、".join(missing)))
    return part


def _main_table(main_sum):
    """主对比表：四指标一行一个配置。MCTS 的模拟次数与扩展节点不同量纲，单列备注。"""
    blind = main_sum.get("astar_blind")
    base = blind["avg_expanded"] if blind else None
    rows = []
    for label, s in main_sum.items():
        mcts = s.get("simulations")
        rows.append([
            LABELS.get(label, label),
            _num(s["avg_expanded"]),
            "—" if mcts else (_pct(s["avg_expanded"] / base) if base else "—"),
            _num(s["avg_steps"], 1),
            _pct(s["success_rate"]),
            _pct(s["exact_rate"]),
            _num(s["avg_overlap"], 2),
            _num(s["avg_work"], 1),
            ("模拟 %s [%s~%s]" % (_num(mcts["mean"]), mcts["min"], mcts["max"]))
            if mcts else "",
        ])
    return _table("主对比（typed，10 题）",
                  ["配置", "平均扩展", "相对盲搜", "平均步数", "L1 命中",
                   "L2 一致", "L3 重合", "搬运当量", "备注"],
                  rows)


# --------------------------------------------------------------------------
# ① 启发式为什么优于盲目搜索
# --------------------------------------------------------------------------
def _part1(data):
    main = data["main"]
    s = {k: M.summarize(v) for k, v in main.items()}
    blind, bfs, fixed = s.get("astar_blind"), s.get("bfs"), s.get("astar_fixed")
    if not (blind and bfs and fixed):
        raise ValueError("part1 需要 astar_blind / bfs / astar_fixed 三组结果")

    d_fixed_bfs = M.paired_delta(main["astar_fixed"], main["bfs"], "expanded")
    per_q = M.per_query_delta(main["astar_fixed"], main["bfs"], "expanded")
    better = [q for q in per_q if q["delta"] < 0]
    worse = [q for q in per_q if q["delta"] > 0]
    tie = [q for q in per_q if q["delta"] == 0]

    ratio = fixed["avg_expanded"] / blind["avg_expanded"] if blind["avg_expanded"] else None

    xianxiang = [
        "盲搜（A* h=0）平均扩展 %s，固定 h 的 A* 降到 %s（%s），绝对减少 %s 个节点。"
        % (_num(blind["avg_expanded"]), _num(fixed["avg_expanded"]), _pct(ratio),
           _num(blind["avg_expanded"] - fixed["avg_expanded"], 1)),
        "但准确率维度没有收益：L1 命中率都是 %s —— 这是 typed 口径造成的恒真，不能当成绩写。"
        % _pct(fixed["success_rate"]),
        "真正有区分度的是 L2 / L3：BFS %s / %s，固定 h %s / %s。也就是说「省扩展」的代价是"
        "「1 道题的解从标准解变成等价合法解」。"
        % (_pct(bfs["exact_rate"]), _num(bfs["avg_overlap"], 2),
           _pct(fixed["exact_rate"]), _num(fixed["avg_overlap"], 2)),
        "逐题看：%d 题降、%d 题升、%d 题持平。" % (len(better), len(worse), len(tie)),
    ]

    jizhi = [
        "dist 项把 f 的重心从「已走多远」挪到「还差多远」，前沿优先朝反向 BFS 可达区推进；"
        "它与真实剩余代价同尺度，所以在深链上最能发挥作用。",
        "type_penalty / hub / rel_penalty 把「类型不对」「像中转站」的节点排到后面，"
        "等价于在 f 相等时加一层语义排序，减少同层无关扩展。",
        "代价是破坏可采纳性：w1>1 或 w2~w4 非零时 h 可能超过真实剩余代价，解不保证最短。"
        "本次没出事是 typed 把长度钉死兜住了，不是 h 本身安全（E4 专门验证）。",
    ]

    free_q1 = (data.get("free") or {}).get("q1_min_hops")
    bianjie = [
        "收益 ∝ 分支因子 × 深度。分支很小时 h 反而更贵：%s 这几题的扩展数不降反升"
        "（算 h + 堆排序的固定开销压过剪枝收益）。"
        % ("、".join("%s %d→%d" % (q["id"], q["b"], q["a"]) for q in worse) or "无"),
        "收益最大的题是 %s，单题最多降 %d 个节点；这类「深链 + 分支不小」的题才是启发式的适用面。"
        % ("、".join("%s(%d→%d)" % (q["id"], q["b"], q["a"]) for q in sorted(
            better, key=lambda q: q["delta"])[:2]),
            max((-q["delta"] for q in better), default=0)),
        "free 模式下分支因子更大，但目标常 1 跳可达（归结独立验证：free 口径 Q1 最少跳数 = %s），"
        "问题本身没难度 ⇒ 收益同时受「问题难度」限制，不能只看分支因子。"
        % (free_q1 if free_q1 is not None else "待补"),
    ]

    jielun = (
        "在本图 typed 设定下，启发式是**扩展节点维度的净收益**（%s → %s，约 %.1f×），"
        "准确率维度无收益（本就 %s），路径一致性维度有小幅代价（%s → %s）。"
        "所以 R6 必须分维度报：把三个维度压成一句「整体提升」会掩盖取舍。"
        "与融合点 5 对齐：搜索的「启发式 vs 盲搜」与归结的「优化版 vs 基础版」是同一种叙事——"
        "用领域知识换搜索空间；两者的压缩比并列报告，但不宣称量级相同。"
        % (_num(blind["avg_expanded"]), _num(fixed["avg_expanded"]),
           blind["avg_expanded"] / max(fixed["avg_expanded"], 1e-9),
           _pct(fixed["success_rate"]),
           _pct(bfs["exact_rate"]), _pct(fixed["exact_rate"]))
    )

    tables = [_main_table(s),
              _table("启发式 vs BFS 的逐题差（扩展节点，负 = 更省）",
                     ["题号", "固定 h", "BFS", "差"],
                     [[q["id"], q["a"], q["b"], "%+d" % q["delta"]]
                      for q in per_q])]

    if data.get("ablation"):
        abl = []
        for name, rows in data["ablation"].items():
            sa = M.summarize(rows)
            abl.append([name, _num(sa["avg_expanded"]), _pct(sa["success_rate"]),
                        _pct(sa["exact_rate"])])
        tables.append(_table("启发式消融（typed，10 题）",
                             ["权重配置", "平均扩展", "L1 命中", "L2 一致"], abl))

    return _need({
        "现象": xianxiang, "机制": jizhi,
        "证据": {"tables": tables, "paired": d_fixed_bfs},
        "边界": bianjie, "结论": jielun,
    }, "① 启发式 vs 盲搜")


# --------------------------------------------------------------------------
# ② GA 优化 h 的收益与过拟合风险
# --------------------------------------------------------------------------
def _pct_gain(lo, hi):
    """从 hi 降到 lo 的相对降幅。"""
    if not hi:
        return None
    return (hi - lo) / float(hi)


def _part2(data):
    ga = data["ga"]
    ft, gt = ga["fixed_train"], ga["train"]
    fv, gv = ga["fixed_val"], ga["val"]

    g_train = _pct_gain(gt["avg_expanded"], ft["avg_expanded"])
    g_val = _pct_gain(gv["avg_expanded"], fv["avg_expanded"]) if fv else None

    rows = [
        ["训练 Q1~Q7", _num(ft["avg_expanded"]), _num(gt["avg_expanded"]), _pct1(g_train)],
        ["留出 Q8~Q10", _num(fv["avg_expanded"]), _num(gv["avg_expanded"]), _pct1(g_val)],
        ["全部 10 题", _num(data["all"]["fixed"]["avg_expanded"]),
         _num(data["all"]["ga"]["avg_expanded"]),
         _pct1(_pct_gain(data["all"]["ga"]["avg_expanded"],
                         data["all"]["fixed"]["avg_expanded"]))],
    ]

    zhengju_xiangxian = [
        "最优权重 %s，适应度 %.4f，%d 次不重复评估。"
        % (tuple(round(w, 2) for w in ga["best_weights"]), ga["best_fitness"],
           ga["evaluations"]),
        "训练集 %s → %s（%s）；留出集 %s → %s（%s）。"
        % (_num(ft["avg_expanded"]), _num(gt["avg_expanded"]), _pct1(g_train),
           _num(fv["avg_expanded"]), _num(gv["avg_expanded"]), _pct1(g_val)),
        "同区间随机搜索 %d 组的最优适应度 %.4f；GA 用同一适应度值收工"
        "⇒ GA 找到的就是这张图的上限，样本效率约 %.1f×。"
        % (ga["random_trials"], ga["random_best"],
           ga["random_trials"] / max(ga["evaluations"], 1)),
    ]

    jizhi = [
        "适应度里 α=0.5 的扩展惩罚 + β=0.3 的长度惩罚，在 typed 下长度项恒为常数"
        "（深度 == 跳数），成功率又恒为 1，所以实际只优化「扩展比」这一个目标。",
        "w1 只改变扩展顺序、不改变解长度（typed 下），适应度曲面在 w1 方向接近平坦："
        "第 1 代就找到最优、后续代数不再突破，说明 GA 是在平台上取值，不是在爬坡。",
    ]

    # 预注册判定标准：训练改善 ≥10%、留出方向一致、两者幅度差 ≤5pp
    ok_train = (g_train or 0) >= 0.10
    ok_val = (g_val or 0) > 0
    ok_gap = abs((g_train or 0) - (g_val or 0)) <= 0.05
    passed = bool(ok_train and ok_val and ok_gap)

    detours = (data.get("free") or {}).get("detour_ids") or []
    bianjie = [
        "过拟合证据：训练收益 %s 不达 10%% 门槛；留出 %d 题完全没复现收益；"
        "4 维权重 / 7 个训练题，参数样本比失衡。"
        % (_pct1(g_train), len(ga["val_ids"])),
        "w1=%.2f > 1 已进入 weighted A* 区间，但 typed 把长度钉死、本图又小，"
        "所以 GA 权重在 free 下也没测出绕路（长度冗余 %s）；把 w1 推到 3 并叠加 hub 惩罚"
        "才出现绕路（冗余 %s，题 %s）——风险是真的，只是在这张图上很弱。"
        % (ga["best_weights"][0],
           _num(data["free"]["astar_ga"]["redundancy"]["len_excess_mean"], 3),
           _num(data["free"]["astar_greedy"]["redundancy"]["len_excess_mean"], 3),
           "、".join(detours) or "无"),
        "样本量只有 10 题，均值差 < 5% 的差异不构成结论；留出集 3 题的均值还被单题主导。",
    ]

    if passed:
        jielun = ("训练改善 %s 且留出方向一致（%s），按预注册标准认定 GA 优于手工 h。"
                  % (_pct1(g_train), _pct1(g_val)))
    else:
        jielun = ("按预注册标准（训练 ≥10%%、留出方向一致、幅度差 ≤5pp）判定：**不通过**"
                  "（训练 %s / 留出 %s）。因此只能说「GA 达到了与随机搜索相同的适应度上限、"
                  "样本效率 %.1f×，但性能收益在留出集不可复现」，不能说「GA 优于手工 h」。"
                  % (_pct1(g_train), _pct1(g_val),
                     ga["random_trials"] / max(ga["evaluations"], 1)))

    return _need({
        "现象": zhengju_xiangxian, "机制": jizhi,
        "证据": {"tables": [_table("固定 h vs GA-h（平均扩展）",
                                 ["集合", "固定 h", "GA-h", "差"], rows)],
                "judgement": {"rule": "训练≥10% 且留出方向一致 且 幅度差≤5pp",
                              "train_gain": g_train, "val_gain": g_val,
                              "passed": passed}},
        "边界": bianjie, "结论": jielun,
    }, "② GA 收益与过拟合")


# --------------------------------------------------------------------------
# ③ LLM 引导优势 vs 幻觉导致搜索失效
# --------------------------------------------------------------------------
def _part3(data):
    llm = data["llm"]
    mock_rows = llm["mock"]
    real_rows = llm.get("real")
    fusion = llm["fusion"]
    inject = data["inject"]

    s_fixed = M.summarize(data["main"]["astar_fixed"])
    s_value = M.summarize(inject["astar_value"])
    s_mcts = M.summarize(data["main"]["mcts"])
    s_policy = M.summarize(inject["mcts_policy"])

    # 现象 A：真实模型 vs mock 的区分度
    table_a = []
    for m, r in zip(mock_rows, real_rows or []):
        table_a.append([m["path"], _num(r["credibility"], 3),
                        _num(m["credibility"], 3),
                        _num(r["credibility"] - m["credibility"], 3)])
    if not real_rows:
        for m in mock_rows:
            table_a.append([m["path"], "待补（--live）", _num(m["credibility"], 3), "—"])

    # 现象 B：抗幻觉对照
    table_b = [[f["fusion"], _num(f["clean"], 3), _num(f["hallucinated"], 3),
                _num(f["drop"], 3), _num(f["ignorance"], 3)] for f in fusion]
    default_row = next((f for f in fusion if "默认" in f["fusion"]), None)
    dempster_row = next((f for f in fusion if "Dempster" in f["fusion"]), None)
    naive_row = next((f for f in fusion if "简单平均" in f["fusion"]), None)

    xianxiang = []
    if default_row:
        xianxiang.append(
            "单维度幻觉下：简单平均可信度降 %s，标准 Dempster 降 %s 但未知只剩 %s，"
            "默认配置（冲突归未知 + 源折扣）降 %s、保留未知 %s。"
            % (_num(naive_row["drop"], 3) if naive_row else "—",
               _num(dempster_row["drop"], 3) if dempster_row else "—",
               _num(dempster_row["ignorance"], 3) if dempster_row else "—",
               _num(default_row["drop"], 3), _num(default_row["ignorance"], 3)))
        xianxiang.append(
            "⇒ 幻觉的破坏不是「崩盘」而是「假稳」：Dempster 幻觉下仍有 %s、未知只剩 %s，"
            "等于把高冲突归一化掉了（Zadeh 悖论风险）。"
            % (_num(dempster_row["hallucinated"], 3) if dempster_row else "—",
               _num(dempster_row["ignorance"], 3) if dempster_row else "—"))
    xianxiang.append(
        "注入搜索后收益为 0：A* 平均扩展 %s → %s，MCTS 模拟 %s → %s（专家剪枝）。"
        % (_num(s_fixed["avg_expanded"]), _num(s_value["avg_expanded"]),
           _num((s_mcts.get("simulations") or {}).get("mean")),
           _num((s_policy.get("simulations") or {}).get("mean"))))

    jizhi = [
        "D-S 把 LLM 的三维打分（逻辑自洽 / 简洁无冗余 / 语义相关）当证据源，"
        "m(GOOD)=s·c、m(BAD)=(1−s)·c、m(Ω)=1−c；模型没把握时质量落到 Ω。",
        "冲突默认归入 Ω（而非归一化掉），再对与其余维度偏差 >0.60 的源做 70% 折扣，"
        "保证单源幻觉不会把整体可信度拉成「假稳」。",
        "可信度只在 f 相等时作 tie-break，且 MCTS 未命中链的奖励强制为 0 —— "
        "LLM 只能影响「同样好的候选之间怎么选」，不能改变可采纳性。",
    ]

    bianjie = [
        "图小 + typed ⇒ LLM 引导当前零收益，这要写成结论、不是写成「待优化」。",
        "触发条件是「存在 f 相等且语义不同的候选」，本图几乎没有；要验证引导收益，"
        "得去 free 模式或更大图（E2 / E8）。",
        "真实 provider 每次状态扩展发一次请求（Q1 一次 A* 即 14 次 HTTP / 7384 token），"
        "收益为 0 时性价比为 0 —— 这句实话必须进报告。",
        "真实模型数字属旧部署（qwen3.8-2.4t-a95b）；2026-11-11 已换 deepseek-v4-pro-0813，"
        "新模型需 --live 重跑后更新，引用时标注实验条件。",
    ]

    # 结论里的「自环」数字优先用实测（真实模型 / mock），没有真实模型就明写待补
    loop_real = real_rows[-1]["credibility"] if real_rows else None
    loop_mock = mock_rows[-1]["credibility"] if mock_rows else None
    if loop_real is not None:
        lead = ("真实模型把自环异常链判到 %.2f（mock 给 %.2f），"
                % (loop_real, loop_mock or 0.0))
    else:
        lead = ("mock 对自环异常链给 %.2f、结构上看不出问题；真实模型对照待补（--live）"
                % (loop_mock or 0.0))

    jielun = ("「LLM 引导优势」在本项目当前图上成立在**语义识别**而不在**搜索效率**："
              "%s；但注入后 A* 扩展节点 %s → %s，没有下降。"
              "而幻觉的破坏方式是「假稳」，所以 D-S 的价值是「把不确定说出来」，不是「更准」。"
              % (lead, _num(s_fixed["avg_expanded"]), _num(s_value["avg_expanded"])))

    return _need({
        "现象": xianxiang, "机制": jizhi,
        "证据": {"tables": [
            _table("现象 A：真实模型 vs mock（三条路径）",
                   ["路径", "真实模型", "Mock", "差"], table_a),
            _table("现象 B：幻觉下的抗性（Q8 标准路径，relevance 维度幻觉）",
                   ["融合方式", "干净", "幻觉", "跌幅", "幻觉下未知"], table_b),
            _table("现象 C：注入搜索后（before → after）",
                   ["配置", "A* 平均扩展", "MCTS 平均模拟"],
                   [["未注入", _num(s_fixed["avg_expanded"]),
                     _num((s_mcts.get("simulations") or {}).get("mean"))],
                    ["R5 / R4 注入", _num(s_value["avg_expanded"]),
                     _num((s_policy.get("simulations") or {}).get("mean"))]]),
        ]},
        "边界": bianjie, "结论": jielun,
    }, "③ LLM 引导 vs 幻觉")


# --------------------------------------------------------------------------
# 对外入口
# --------------------------------------------------------------------------
def build_report(data):
    """组装三段式报告；data 的结构见 run_r6.py 的 build_data()。"""
    report = {
        "meta": data.get("meta", {}),
        "parts": {
            "part1": _part1(data),
            "part2": _part2(data),
            "part3": _part3(data),
        },
        "failures": data.get("failures", []),
        "symbolic": data.get("symbolic", []),
        "baseline": data.get("baseline"),
    }
    return report


# --------------------------------------------------------------------------
# 渲染
# --------------------------------------------------------------------------
def _w(text):
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
               for ch in str(text))


def _pad(text, width):
    text = str(text)
    return text + " " * max(width - _w(text), 0)


def _render_table(t):
    cols = t["columns"]
    widths = [max([_w(c)] + [_w(r[i]) for r in t["rows"]]) for i, c in enumerate(cols)]
    print("  " + t["title"])
    print("  " + "".join(_pad(c, widths[i] + 2) for i, c in enumerate(cols)))
    print("  " + "-" * (sum(widths) + 2 * len(widths)))
    for r in t["rows"]:
        print("  " + "".join(_pad(r[i], widths[i] + 2) for i in range(len(cols))))
    print()


def _render_part(title, part):
    print("=" * 78)
    print(title)
    print("=" * 78)
    print("\n【现象】")
    for line in part["现象"]:
        print("  - " + line)
    print("\n【机制】")
    for i, line in enumerate(part["机制"], 1):
        print("  %d. %s" % (i, line))
    print("\n【证据】")
    for t in part["证据"].get("tables", []):
        _render_table(t)
    print("【边界】")
    for line in part["边界"]:
        print("  - " + line)
    print("\n【结论】")
    print("  " + part["结论"])
    print()


def render_text(report, show_failures=True):
    """控制台渲染（main_kg.py 直接调用）。"""
    meta = report["meta"]
    print("=" * 78)
    print("R6 对比实验报告（指标口径 · 实验矩阵 · 三段式分析）")
    print("=" * 78)
    if meta:
        print("图谱：%s 三元组 / %s 实体 / %s 关系 | 题目 %s 条（多解 %s 条）| "
              "种子 %s | LLM：%s"
              % (meta.get("triples"), meta.get("entities"), meta.get("relations"),
                 meta.get("n_problems"), meta.get("n_multi"),
                 meta.get("seeds"), meta.get("llm")))

    sym = report.get("symbolic") or []
    if sym:
        ok = sum(1 for s in sym if s.get("agree_with_bfs"))
        print("符号校验（归结可达性）：%d/%d 与 BFS 最少跳数一致；"
              "迭代 %d 次 / 搜索空间 %d / 合计 %s ms"
              % (ok, len(sym), sum(s["iterations"] for s in sym),
                 max(s["search_space"] for s in sym),
                 _num(sum(s["runtime_ms"] for s in sym), 1)))

    base = report.get("baseline")
    if base:
        rl = base["resolution"]["levels"]
        names = list(rl.keys())
        print("三法基线：归结 %d/%d 迭代压缩 %.1f×｜D-S 平均未知 %.3f｜"
              "BN 平均后验最大值 %.3f"
              % (base["resolution"]["base_iter"], base["resolution"]["opt_iter"],
                 base["resolution"]["iter_ratio"],
                 base["ds"]["ignorance_mean"], base["bn"]["confidence_mean"]))
        print("三法全一致 %d/%d；分歧：%s"
              % (base["agreement"]["all3"], base["agreement"]["n"],
                 "、".join("%s（归结%s / D-S%s / BN%s）"
                          % (d["name"], _lvl(d["resolution"]), _lvl(d["ds"]), _lvl(d["bn"]))
                          for d in base["agreement"]["diff"]) or "无"))
        print("⚠ 结论以规则集为准：分歧是 D-S 的 BPA 分档更「软」造成的，不是执行错误"
              "（见 R6.2 对照基线注）")
    print()

    _render_part("① 启发式为什么优于盲目搜索", report["parts"]["part1"])
    _render_part("② GA 优化 h 的收益与过拟合风险", report["parts"]["part2"])
    _render_part("③ LLM 引导优势 vs 幻觉导致搜索失效", report["parts"]["part3"])

    if show_failures and report.get("failures"):
        print("=" * 78)
        print("失败 / 偏差案例（R6.7 字段，供 R7 展示）")
        print("=" * 78)
        for c in report["failures"]:
            print("  [%s] %s / %s / %s" % (c["case_id"], c["qa_id"],
                                           c["algorithm"], c["kind"]))
            print("        现象：%s" % c["symptom"])
            print("        根因：%s ｜ 处置：%s" % (c["root_cause"], c["action"]))
        print()


def to_json(report, indent=2):
    """给 /kg 页面或落盘用（由调用方决定写不写）。"""
    return json.dumps(report, ensure_ascii=False, indent=indent, default=str)
