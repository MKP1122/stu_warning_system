"""
把真实 API 跑批（source=live）的数据画成图，输出到 results/figures/live/。

数据来源只有两处，不重算指标：
  results/rag/metrics.csv        组级指标（由 experiments.py 写入）
  results/rag/runs/<run>.json    逐题明细（by_type、检测/修正/拒答计数）

用法：
  python -m eval.figures
"""

import csv
import json
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

from eval import metrics as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "results", "rag", "metrics.csv")
RUNS_DIR = os.path.join(ROOT, "results", "rag", "runs")
OUT_DIR = os.path.join(ROOT, "results", "figures", "live")

#: 组顺序：基线 → 全框架 → 四个消融（与 pipeline.MODE_INFO 一致）
GROUPS = ["B", "C", "C1", "C2", "C3", "C5"]
#: 组名与中文说明，图例与 x 轴都用「编号 + 一句话」
LABELS = {
    "B": "B\nBM25 单语",
    "C": "C\n全框架",
    "C1": "C1\n去重排",
    "C2": "C2\n去校验",
    "C3": "C3\n去编码器",
    "C5": "C5\nBFS 全展开",
}
C_MAIN = "#2f6f9f"
C_ALT = "#c46a4a"
C_GREY = "#8a8f98"
C_GRID = "#d8dbe0"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.edgecolor": "#5a5f66",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": C_GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "font.size": 9.5,
})


def load_metrics():
    """读 metrics.csv，返回 {run: row}；表头带 BOM，用 utf-8-sig。"""
    with open(CSV_PATH, encoding="utf-8-sig") as fh:
        return {row["run"]: row for row in csv.DictReader(fh)}


def load_run(name):
    with open(os.path.join(RUNS_DIR, f"{name}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def num(row, key):
    """CSV 里空串表示「该口径不适用于 live」，返回 None 让调用方跳过。"""
    raw = (row.get(key) or "").strip()
    return float(raw) if raw else None


def _pct_fmt(decimals=0):
    """差值图的轴刻度格式化。

    PercentFormatter(decimals=0) 在窄量程里会把 −0.004 写成「-0%」，又把
    1.5% 和 2.5% 都舍入成「2%」（fig2 的下排两块就同时踩到这两点），所以
    自己格式化并消掉负零。
    """
    def _f(v, _pos):
        s = "%.*f" % (decimals, v * 100)
        if s.startswith("-") and float(s) == 0:
            s = s[1:]
        return s + "%"
    return FuncFormatter(_f)


def _bar_labels(ax, bars, fmt="{:.1%}", dy=0.012, rotation=0, fontsize=8.0, texts=None):
    """逐柱标数值；dy 传列表时按柱错开，避免相邻同高柱的数字叠在一起。

    ``texts`` 非空时逐柱指定文本，空串表示跳过该柱——同一 x 位置两根柱
    数值相同时只标一次，否则两个横排数字会直接叠在一起（见 fig5 左图）。
    """
    dys = dy if isinstance(dy, (list, tuple)) else [dy] * len(bars)
    for idx, (bar, off) in enumerate(zip(bars, dys)):
        h = bar.get_height()
        txt = fmt.format(h) if texts is None else texts[idx]
        if not txt:
            continue
        # 竖排时改成左下角对齐柱顶，文字朝上延伸，不会插进柱体
        ax.text(bar.get_x() + bar.get_width() / 2, h + off, txt,
                ha="center" if rotation == 0 else "left", va="bottom" if rotation == 0 else "center",
                rotation=rotation, fontsize=fontsize, color="#3c4149")


def fig_overview(rows):
    """六个可检索组（A 组无检索，不出图）的 live 主指标 2×2 总览。

    四块指标的量级差一个数量级：检索 / 答案 / 引用都在 0~1，幻觉率只有
    0.6%~10.6%。共用 0~100% 的轴会把幻觉率那 12 根柱压成贴底线的一条、
    标签叠在一起，所以每个面板各自带 (ylim, yticks)；柱顶标签的高度偏移
    按轴跨度折算，量程窄的面板不会被标签撑破。
    """
    panels = [
        ("检索层（越高越好）", [("nDCG@5", "ndcg@5"), ("MRR@10", "mrr@10")],
         (0, 1.22), [0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        ("答案层（越高越好）", [("要点覆盖 L2", "L2"), ("字符 F1 L3", "L3")],
         (0, 1.22), [0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        # 0~16% 而非 0~100%：柱高只占 66%，仍有足够高度，图例（轴内顶部）
        # 落在 15% 以上，压不到 10.6% 的柱顶标签
        ("可信层（越低越好）", [("幻觉率 整答案", "hallucination_rate"),
                             ("幻觉率 仅引用", "hallucination_rate_refs")],
         (0, 0.16), [0, 0.04, 0.08, 0.12]),
        # 单序列面板没有图例，不需要留出轴上方 20% 的空白
        ("引用精确率（越高越好）", [("引用精确率", "cite_precision")],
         (0, 1.06), [0, 0.2, 0.4, 0.6, 0.8, 1.0]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4))
    groups = [f"{g}_live" for g in GROUPS]
    x = range(len(groups))
    width = 0.8 / max(len(keys) for _, keys, _, _ in panels)

    for ax, (title, keys, ylim, yticks) in zip(axes.ravel(), panels):
        span = ylim[1] - ylim[0]
        for i, (label, key) in enumerate(keys):
            vals = [num(rows[f"{g}_live"], key) or 0.0 for g in GROUPS]
            offset = (i - (len(keys) - 1) / 2) * width
            bars = ax.bar([p + offset for p in x], vals, width,
                          label=label, color=[C_MAIN, C_ALT][i])
            # 柱顶数字横排更好读；6.6pt 时「94.9%」约 26px，同组两柱中心相距
            # 约 60px，即使 94.9% / 94.5% 这种贴脸数值也不会粘连，无需再错位
            _bar_labels(ax, bars, dy=span * 0.008, rotation=0, fontsize=6.6)
        ax.set_title(title, fontsize=10.5, color="#20242a", pad=6)
        ax.set_xticks(list(x))
        ax.set_xticklabels([LABELS[g] for g in GROUPS], fontsize=8.2)
        # decimals=0：幻觉层与其余三块的刻度都写成整数百分比，不再出现 0.0%/4.0%
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        # 单序列面板去掉图例：一个色块的图例不承载任何信息，只占地方
        if len(keys) > 1:
            ax.legend(fontsize=7.6, loc="upper center", frameon=False, ncol=2,
                      handlelength=1.2, columnspacing=1.0, borderpad=0.2)

    fig.suptitle("真实 API 跑批：六个可检索组的端到端指标（test 180 题）",
                 fontsize=12.5, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig, "fig1_live_overview.png"


def fig_delta(rows):
    """相对 C 组的差值：消融在真实生成下到底损了什么。

    16 个差值里 C5 的引用精确率是 −0.200，其余全在 ±0.10 内；共用一根
    x 轴会把小差值压成零线旁的短线、只剩数字可读。改为每个指标一个面板、
    各自缩放，C5 那一格不被别的指标拖累。零值（C2 整答案幻觉率恰为 0）
    单独标「0」且不画条，避免 −0.000 与零线重叠。缺口径（C1 的引用精确率
    在 live 下无值）不再当 0 处理，否则会被读成「与 C 组持平」。
    """
    metrics = [("要点覆盖 L2", "L2"), ("引用精确率", "cite_precision"),
               ("幻觉率 整答案", "hallucination_rate"), ("幻觉率 仅引用", "hallucination_rate_refs")]
    base = rows["C_live"]
    others = [g for g in GROUPS if g not in ("B", "C")]

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.8), sharey=True)
    ys = list(range(len(others)))

    for idx, (ax, (label, key)) in enumerate(zip(axes.ravel(), metrics)):
        b = num(base, key)
        deltas = []
        for g in others:
            v = num(rows[f"{g}_live"], key)
            if v is None:
                deltas.append(None)
                continue
            d = v - b
            if "hallucination" in key:       # 负向指标翻成正向「越高越好」
                d = -d
            deltas.append(0.0 if abs(d) < 5e-4 else d)
        title = label + ("（正=幻觉更少）" if "hallucination" in key else "（正=更好）")

        # 颜色只编码方向（提升/下降），不再每个面板一种色，避免颜色被误读成组别
        heights = [0.0 if d is None else d for d in deltas]
        colors = [C_MAIN if (d or 0.0) >= 0 else C_ALT for d in deltas]
        bars = ax.barh(ys, heights, 0.62, color=colors)
        for bar, d in zip(bars, deltas):
            yy = bar.get_y() + bar.get_height() / 2
            if d is None:
                ax.text(0.002, yy, "n/a 无该口径", va="center", ha="left",
                        fontsize=7.8, color="#8a8f98")
                continue
            if d == 0.0:
                ax.text(0.0015, yy, "0", va="center", ha="left",
                        fontsize=7.8, color="#8a8f98")
                continue
            ax.text(d + (0.004 if d > 0 else -0.004), yy, f"{d * 100:+.1f}pp",
                    va="center", ha="left" if d > 0 else "right",
                    fontsize=8.0, color="#3c4149", clip_on=False)

        vals = [d for d in deltas if d is not None]
        lo, hi = min([0.0] + vals), max([0.0] + vals)
        pad = max((hi - lo) * 0.42, 0.012)   # 留出条端「+8.9pp」的位置
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.set_major_formatter(_pct_fmt(1))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.axvline(0, color="#3c4149", linewidth=1.0)
        ax.set_yticks(ys)
        ax.set_yticklabels([LABELS[g].replace("\n", " ") for g in others], fontsize=8)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=9.5, pad=6, color="#20242a")
        ax.grid(axis="y", visible=False)
        if idx % 2 == 1:                     # 右列不重复组标签
            ax.tick_params(labelleft=False)

    fig.suptitle("消融在网络 API 生成下的代价（相对 C 组，正值=更好）", fontsize=11.5, y=0.985)
    fig.text(0.5, 0.015, "相对 C 组的差值（百分点）", ha="center", fontsize=9.5, color="#20242a")
    fig.tight_layout(rect=(0, 0.045, 1, 0.94))
    return fig, "fig2_live_delta_vs_C.png"


def _by_type(run_name, key):
    """按题型取指标。

    summary.by_type 只汇总了 L1 / L1c，没有 L2；L2 要按题型筛出明细再算，
    否则整张热力图会是一排 0。
    """
    detail = load_run(run_name)["rows"]
    types = ["A", "B", "C", "D", "E", "F"]
    if key in ("L2", "L3", "L1"):
        return [M.accuracy_l1_l2_l3([r for r in detail if r["type"] == t])[key]
                for t in types]
    by = load_run(run_name)["summary"].get("by_type") or {}
    return [by.get(t, {}).get(key, 0.0) for t in types]


_BLUES_TRUNC = None


def _blues_trunc():
    """Blues 从 0.12 处截断，0 值不再是纯白，浅格也能和白色背景分开。"""
    global _BLUES_TRUNC
    if _BLUES_TRUNC is None:
        from matplotlib.colors import LinearSegmentedColormap
        base = plt.get_cmap("Blues")
        stops = [base(0.12 + 0.88 * i / 255.0) for i in range(256)]
        _BLUES_TRUNC = LinearSegmentedColormap.from_list("blues_trunc", stops)
    return _BLUES_TRUNC


def _ink_on(rgba):
    """按相对亮度决定格子里的字用白还是深灰。

    阈值取 0.50：Blues 在 0.6 附近已是中蓝，白字对比度只有 2.6:1，深灰字
    反而有 6:1；只有 70% 以上的深蓝格才配白字。
    """
    r, g, b = rgba[0], rgba[1], rgba[2]
    return "#ffffff" if (0.299 * r + 0.587 * g + 0.114 * b) < 0.50 else "#20242a"


def fig_by_type(rows):
    """组 × 题型：要点覆盖与可靠率，同一色阶、同一量程。

    原来右图画幻觉率（Oranges，深 = 差），与左图（Blues，深 = 好）方向相反，
    量程还各自归一（0.8 / 0.4），并排时色深根本不能互比。现改为画
    「可靠率 = 1 − 幻觉率」，两图共用 Blues 与同一 0~1 量程：越深越好，
    色深可以横着比。格子内右图给 1−幻觉率，括号里保留原始幻觉率。
    """
    types = ["A", "B", "C", "D", "E", "F"]
    type_desc = {"A": "A 单跳取值", "B": "B 条款", "C": "C 判级依据",
                 "D": "D 对比", "E": "E 跨语言", "F": "F 反事实"}
    cmap = _blues_trunc()

    l2 = [_by_type(f"{g}_live", "L2") for g in GROUPS]
    hr = [_by_type(f"{g}_live", "hallucination_rate") for g in GROUPS]
    reliable = [[1.0 - v for v in row] for row in hr]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    for ax, (data, title) in zip(
            axes,
            [(l2, "要点覆盖 L2（越高越好）"),
             (reliable, "可靠率 1 − 幻觉率（越高越好）")]):
        im = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels([type_desc[t] for t in types], fontsize=8, rotation=18, ha="right")
        ax.set_yticks(range(len(GROUPS)))
        ax.set_yticklabels([LABELS[g].replace("\n", " ") for g in GROUPS], fontsize=8)
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.grid(False)
        is_rel = data is reliable
        for i, row in enumerate(data):
            for j, v in enumerate(row):
                ax.text(j, i if not is_rel else i - 0.13, "%.0f%%" % (v * 100),
                        ha="center", va="center",
                        fontsize=8.4, color=_ink_on(cmap(im.norm(v))))
                # 右图第二行保留原始幻觉率，字号小一档，与主数字拉开层级
                if is_rel:
                    ax.text(j, i + 0.21, "幻觉 %.0f%%" % ((1.0 - v) * 100),
                            ha="center", va="center", fontsize=6.8,
                            color=_ink_on(cmap(im.norm(v))))

    # 同一量程，一根色条就够；两根各自标注反而暗示量程不同。
    # 色条必须放到画布最右侧的独立 axes 上：用 fig.colorbar(ax=[...]) 会
    # 把色条塞进两块热力图之间的缝里，直接盖住右图的 E / F 两列。
    cax = fig.add_axes([0.905, 0.19, 0.013, 0.63])
    bar = fig.colorbar(im, cax=cax)
    bar.set_label("两图共用 0~100% 色阶，越深越好", fontsize=8.6, labelpad=6)
    bar.ax.tick_params(labelsize=8)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    fig.suptitle("真实 API 跑批：题型 × 组的表现分布", fontsize=12, y=0.975)
    # 共用色阶这层信息属于读图前提，放在标题下的副标题，而不是页脚小字
    fig.text(0.5, 0.912,
             "两图共用 Blues 与 0~1 量程，色深可直接互比；右图小字为原始幻觉率（越低越好）。",
             ha="center", fontsize=8.6, color="#3c4149")
    fig.subplots_adjust(left=0.075, right=0.875, top=0.82, bottom=0.19, wspace=0.30)
    return fig, "fig3_live_by_type.png"


def fig_mock_vs_live(rows):
    """抽取式 mock 与真实生成的差距：说明为什么 live 要看 L2/L3。

    图例移到画布底部：原来放轴内右上角，正好压住 C 组 mock 的 0.92。
    另外 L1 是「与 gold 字符串全等」的口径，真实生成的自然语言不可能逐字
    相同、live 下恒为 0，图底加一句说明，避免被读成「真实模型全错」。
    """
    metrics = [("L1 全等", "L1"), ("L1c 句级全含", "L1c"), ("L2 要点覆盖", "L2"),
               ("L3 字符 F1", "L3"), ("引用精确率", "cite_precision"),
               ("幻觉率（越低越好）", "hallucination_rate")]
    series = [("B", "mock"), ("B", "live"), ("C", "mock"), ("C", "live")]
    # 先按 (组, 来源) 取整行，才能判断「同一指标上有没有两根柱同高」
    table = {}
    for g, src in series:
        run = f"{g}_live" if src == "live" else g
        table[(g, src)] = [(num(rows[run], k) if run in rows else None) or 0.0
                           for _, k in metrics]

    fig, ax = plt.subplots(figsize=(9.4, 4.9))
    x = range(len(metrics))
    width = 0.22

    for i, (g, src) in enumerate(series):
        vals = table[(g, src)]
        offset = (i - 1.5) * width
        color = C_MAIN if g == "B" else C_ALT
        bars = ax.bar([p + offset for p in x], vals, width,
                      color=color, alpha=0.32 if src == "mock" else 0.68,
                      label=f"{g} 组 · {'真实 API（深）' if src == 'live' else 'mock 抽取式（浅）'}")
        # 0 值的标签贴基线画会被 x 轴压住一半，统一抬高；同一指标内与前一根
        # 同高（live 的 L1 / L1c 常常都是同一个两位小数）时再抬一档，避免叠字
        dys = []
        for j, v in enumerate(vals):
            dup = any(abs(v - table[series[q]][j]) < 0.005 for q in range(i))
            dys.append((0.024 if dup else 0.010) + (0.012 if v == 0 else 0.0))
        _bar_labels(ax, bars, fmt="{:.0%}", dy=dys)

    ax.set_xticks(list(x))
    ax.set_xticklabels([label for label, _ in metrics], fontsize=8.4)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.06)
    ax.set_title("mock 抽取式与真实 API 生成的指标差异（B / C 组）",
                 fontsize=11, pad=8)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.10),
               ncol=4, frameon=False, fontsize=8,
               handlelength=1.4, columnspacing=1.8)
    fig.text(0.5, 0.015,
             "L1「全等」要求答案与 gold 字符串逐字相同，真实生成的自然语言不可能全等，"
             "live 下恒为 0；口径差异看 L2 / L3 与引用精确率。",
             ha="center", va="bottom", fontsize=7.6, color="#5a5f66")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.315)
    return fig, "fig4_mock_vs_live.png"


def fig_verify(rows):
    """校验链路：检测 → 修正 → 拒答 → 残留，以及三个幻觉口径。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3),
                             gridspec_kw={"width_ratios": [1.05, 1]})

    # 左：三个口径（live 没有人工标注意味着「残留幻觉率」算不出来，改用拒答率）
    ax = axes[0]
    metrics = [("整答案口径\n（越低越好）", "hallucination_rate"),
               ("仅引用口径\n（越低越好）", "hallucination_rate_refs"),
               ("自主拒答率", "refused_rate")]
    span = 0.128
    series = [("B_live", "B 无校验", C_GREY), ("C_live", "C 全框架", C_MAIN),
              ("C2_live", "C2 去校验", C_ALT)]
    # C 与 C2 的整答案幻觉率都是 10.6%，两根并排柱横向只隔约 34px，两个数字
    # 并排会叠成「10.6%10.6%」。但又不能把后一个抬高——数字会明显离开柱顶。
    # 改为：同值时把那根柱的数字写进柱体内部顶端（白字），仍贴着柱顶。
    table = [[num(rows[run], k) or 0.0 for _, k in metrics] for run, _, _ in series]
    for i, (run, label, color) in enumerate(series):
        vals = table[i]
        bars = ax.bar([p + (i - 1) * 0.26 for p in range(len(metrics))], vals, 0.26,
                      label=label, color=color)
        dups = [any(abs(v - table[q][p]) < 0.004 for q in range(i)) for p, v in enumerate(vals)]
        texts = ["" if d else "{:.1%}".format(v) for d, v in zip(dups, vals)]
        _bar_labels(ax, bars, dy=[0.007 if v == 0 else span * 0.005 for v in vals],
                    fontsize=7.4, texts=texts)
        for bar, v, d in zip(bars, vals, dups):
            if not d:
                continue
            ax.text(bar.get_x() + bar.get_width() / 2, v - span * 0.006,
                    "{:.1%}".format(v), ha="center", va="top",
                    fontsize=7.4, color="#ffffff")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([label for label, _ in metrics], fontsize=8.6)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, span)
    ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12])
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("两个幻觉口径与校验开关的作用", fontsize=10.5, pad=6)

    # 右：C 组校验链路计数（live 无人工标注，用「修正后仍被检出」代替「残留幻觉」）
    ax = axes[1]
    run = load_run("C_live")
    rows_c = run["rows"]
    n = len(rows_c)
    counts = [n,
              sum(1 for r in rows_c if r["detected"]),
              sum(1 for r in rows_c if r["revised"]),
              sum(1 for r in rows_c if r["refused"]),
              sum(1 for r in rows_c if r["detected_final"])]
    names = ["总题数", "检出可疑", "进入修正", "主动拒答", "修正后仍可疑"]
    colors = [C_GREY, "#d9a441", C_MAIN, "#7a5ea8", C_ALT]
    bars = ax.barh(range(len(names)), counts, color=colors, height=0.68)
    for bar, v in zip(bars, counts):
        ax.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v}",
                va="center", fontsize=9, color="#20242a")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    # 上下各留半格：条高 0.68 时条心与刻度标签严格对齐，不再整体上浮
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xlim(0, n * 1.12)
    ax.set_xlabel("题数（共 %d 题）" % n)
    ax.grid(axis="y", visible=False)
    ax.set_title("C 组：事实校验链路实际触发情况", fontsize=10.5, pad=6)

    fig.suptitle("真实 API 跑批：幻觉控制环节的实际效果", fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, "fig5_live_verify.png"


def fig_question_dist(rows):
    """逐题分布：柱状图只给均值，这里给中位数、四分位和长尾。

    左图用箱线图画 L3（连续值）；引用精确率在单题上大量是 0 或 1（要么一个
    gold 片段都没命中、要么全命中），箱体会退化成占满 0~100% 的方块，所以
    右图改成「0 分 / 部分 / 满分」三档的百分比堆叠。单题指标都用 metrics 里
    的函数逐题算，不读 summary，避免和组均值口径不一致。
    """
    detail = {g: load_run(f"{g}_live")["rows"] for g in GROUPS}

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))

    # 左：L3 字符 F1 的逐题箱线 + 散点
    ax = axes[0]
    data = [[M.accuracy_l1_l2_l3([r])["L3"] for r in detail[g]] for g in GROUPS]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="#20242a", linewidth=1.2),
                    whiskerprops=dict(color="#5a5f66", linewidth=0.9),
                    capprops=dict(color="#5a5f66", linewidth=0.9))
    for patch, g in zip(bp["boxes"], GROUPS):
        patch.set_facecolor(C_ALT if g == "C" else C_MAIN)
        patch.set_alpha(0.80 if g == "C" else 0.30)
        patch.set_edgecolor("#5a5f66")
    for i, vals in enumerate(data):
        # 固定的类伪随机抖动：(j * 0.618) mod 1，避开随机数保证可复现
        xs = [i + 1 + ((j * 0.618) % 1 - 0.5) * 0.30 for j in range(len(vals))]
        ax.scatter(xs, vals, s=5, color="#3c4149", alpha=0.28, linewidths=0)
        ax.scatter([i + 1], [sum(vals) / len(vals)], marker="D", s=22,
                   color=C_ALT if GROUPS[i] == "C" else C_MAIN,
                   edgecolors="#20242a", linewidths=0.6, zorder=3)
    ax.set_xticks(range(1, len(GROUPS) + 1))
    ax.set_xticklabels([LABELS[g] for g in GROUPS], fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.02)
    ax.set_title("L3 字符 F1（逐题箱线）", fontsize=10.5, pad=6)
    ax.grid(axis="x", visible=False)

    # 右：引用精确率的逐题三档占比
    ax = axes[1]
    vals = [[M.cite_precision([r]) for r in detail[g]] for g in GROUPS]
    zero = [sum(1 for v in vs if v <= 1e-9) for vs in vals]
    full = [sum(1 for v in vs if v >= 1 - 1e-9) for vs in vals]
    part = [len(vs) - z - f for vs, z, f in zip(vals, zero, full)]
    bottom = [0.0] * len(GROUPS)
    for name, color, counts in (("0 分：一条都没命中", "#c9ccd1", zero),
                                ("部分命中", "#8fb4d0", part),
                                ("满分：全部命中", C_MAIN, full)):
        frac = [c / len(vs) for c, vs in zip(counts, vals)]
        ax.bar(range(1, len(GROUPS) + 1), frac, 0.58, bottom=bottom,
               color=color, label=name, edgecolor="#5a5f66", linewidth=0.5)
        for x, f, c, b in zip(range(1, len(GROUPS) + 1), frac, counts, bottom):
            if f >= 0.07:            # 太窄的格子放不下字，留给图例说明
                ax.text(x, b + f / 2, "%d 题 · %.0f%%" % (c, f * 100),
                        ha="center", va="center", fontsize=7.2,
                        color="#ffffff" if color == C_MAIN else "#20242a")
        bottom = [b + f for b, f in zip(bottom, frac)]
    ax.set_xticks(range(1, len(GROUPS) + 1))
    ax.set_xticklabels([LABELS[g] for g in GROUPS], fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.0)
    ax.set_title("引用精确率（逐题三档占比）", fontsize=10.5, pad=6)
    ax.grid(axis="x", visible=False)

    fig.suptitle("真实 API 跑批：逐题分布（每组 180 题）", fontsize=12, y=0.975)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, 0.075), ncol=3, frameon=False, fontsize=8,
               handlelength=1.3, columnspacing=2.0)
    fig.text(0.5, 0.012,
             "左图箱体为四分位、横线为中位数、菱形为组均值、散点为单题；"
             "右图按每题引用精确率归入三档，条内数字为该档题数与占 180 题的比例。",
             ha="center", fontsize=8.0, color="#3c4149")
    fig.tight_layout(rect=(0, 0.135, 1, 0.93))
    return fig, "fig6_live_question_dist.png"


def _gate_score(row):
    """题目级「可疑质量」：pignistic 分布里 BAD + SUSPECT 的比例，越高越可疑。

    runs 里只落了分档后的证据质量（gate.pignistic），没有每条 rerank 的
    相似度分数，所以这里敏感的不是 TAU_KEEP，而是门控判定阈值。
    """
    pig = (row.get("gate") or {}).get("pignistic") or {}
    return float(pig.get("BAD", 0.0)) + float(pig.get("SUSPECT", 0.0))


def _is_problem(row):
    """客观问题题的代理口径：引用精确率 < 100%（引用了非 gold 片段）。"""
    return M.cite_precision([row]) < 1 - 1e-9


def fig_gate_sensitivity(rows):
    """门控阈值的实际区分度：拦下的题里有多少真有问题。

    runs 里没有逐条 rerank 相似度，只有分档后的 gate.pignistic，而它在 C 组
    只取到 4 个离散值（0.004 / 0.033 / 0.203 / 0.253），扫阈值只会得到阶梯，
    所以按「档位」看：左图给每档题数与真实引用错误率，右图给六个可检索组的分档构成。

    注意：这正是门控的实际分辨率——阈值只能落在 3 个边界上，做不到连续调节。
    """
    detail = {g: [r for r in load_run(f"{g}_live")["rows"] if r.get("gate")]
              for g in GROUPS}

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.5),
                             gridspec_kw={"width_ratios": [1.1, 1]})

    # 左：C 组每个离散档位上的题数与真实引用错误率
    ax = axes[0]
    groups_c = {}
    for r in detail["C"]:
        groups_c.setdefault(round(_gate_score(r), 4), []).append(r)
    taus = sorted(groups_c)
    counts = [len(groups_c[t]) for t in taus]
    err = [sum(1 for r in groups_c[t] if _is_problem(r)) / len(groups_c[t])
           for t in taus]
    ax.bar(range(len(taus)), counts, 0.55, color=C_MAIN, alpha=0.78)
    for i, c in enumerate(counts):
        ax.text(i, c + 2, "%d 题" % c, ha="center", va="bottom", fontsize=8,
                color="#20242a")
    ax.set_xticks(range(len(taus)))
    ax.set_xticklabels(["τ=%.3f" % t for t in taus], fontsize=8)
    ax.set_ylabel("题数（共 %d 题）" % len(detail["C"]))
    ax.set_ylim(0, max(counts) * 1.22)
    ax2 = ax.twinx()
    ax2.plot(range(len(taus)), err, color=C_ALT, marker="o", linewidth=1.8)
    for i, e in enumerate(err):
        ax2.text(i, e + 0.045, "%.0f%%" % (e * 100), ha="center", fontsize=8,
                 color=C_ALT)
    ax2.set_ylim(0, 1.12)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_ylabel("该档引用错误率", color=C_ALT)
    ax2.tick_params(axis="y", colors=C_ALT)
    ax2.grid(False)
    ax.set_title("C 组：可疑质量分档 vs 真实引用错误", fontsize=10.5, pad=6)

    # 右：六个可检索组落在同一组分档里的比例
    ax = axes[1]
    cuts = [0.01, 0.05]      # 没有任何题落在 5%~20%，该档不画，避免图例出现空档
    names = ["<1%", "1~5%", "≥20%"]
    colors = ["#d9d2c7", "#cc7d58", "#9c3f26"]

    def band(s):
        return 0 if s < cuts[0] else 1 if s < cuts[1] else 2

    bottom = [0.0] * len(GROUPS)
    for b, (name, color) in enumerate(zip(names, colors)):
        frac, cnts = [], []
        for g in GROUPS:
            sc = [_gate_score(r) for r in detail[g]]
            c = sum(1 for s in sc if band(s) == b)
            cnts.append(c)
            frac.append(c / len(sc))
        ax.bar(range(1, len(GROUPS) + 1), frac, 0.58, bottom=bottom,
               color=color, label="可疑质量 " + name,
               edgecolor="#5a5f66", linewidth=0.5)
        for x, f, c, bt in zip(range(1, len(GROUPS) + 1), frac, cnts, bottom):
            if f >= 0.08:
                ax.text(x, bt + f / 2, "%d 题" % c, ha="center", va="center",
                        fontsize=7.4,
                        color="#ffffff" if b >= 1 else "#20242a")
        bottom = [bt + f for bt, f in zip(bottom, frac)]
    ax.set_xticks(range(1, len(GROUPS) + 1))
    ax.set_xticklabels([LABELS[g] for g in GROUPS], fontsize=8)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1.0)
    ax.set_title("六个可检索组：可疑质量的档位构成", fontsize=10.5, pad=6)

    fig.suptitle("真实 API 跑批：门控阈值的实际分辨率（无逐条相似度，仅分档质量）",
                 fontsize=12, y=0.98)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(0.5, 0.075), ncol=3, frameon=False, fontsize=7.8,
               handlelength=1.3, columnspacing=2.2)
    fig.text(0.5, 0.012,
             "「引用错误」= 单题引用精确率 < 100%；门控分数为 gate.pignistic 的 BAD+SUSPECT。"
             "C 组只出现 4 个离散档位，阈值实际只能落在 3 个边界上。",
             ha="center", fontsize=8.0, color="#3c4149")
    fig.tight_layout(rect=(0, 0.135, 1, 0.94))
    return fig, "fig7_live_gate_sensitivity.png"


def main():
    rows = load_metrics()
    os.makedirs(OUT_DIR, exist_ok=True)
    for builder in (fig_overview, fig_delta, fig_by_type, fig_mock_vs_live, fig_verify,
                    fig_question_dist, fig_gate_sensitivity):
        fig, name = builder(rows)
        path = os.path.join(OUT_DIR, name)
        fig.savefig(path)
        plt.close(fig)
        print("saved", os.path.relpath(path, ROOT))
    print("目录 %s" % os.path.relpath(OUT_DIR, ROOT))


if __name__ == "__main__":
    main()
