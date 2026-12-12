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
from matplotlib.ticker import PercentFormatter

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


def _bar_labels(ax, bars, fmt="{:.1%}", dy=0.012, rotation=0, fontsize=7.2):
    """逐柱标数值；dy 传列表时按柱错开，避免相邻同高柱的数字叠在一起。"""
    dys = dy if isinstance(dy, (list, tuple)) else [dy] * len(bars)
    for bar, off in zip(bars, dys):
        h = bar.get_height()
        # 竖排时改成左下角对齐柱顶，文字朝上延伸，不会插进柱体
        ax.text(bar.get_x() + bar.get_width() / 2, h + off, fmt.format(h),
                ha="center" if rotation == 0 else "left", va="bottom" if rotation == 0 else "center",
                rotation=rotation, fontsize=fontsize, color="#3c4149")


def fig_overview(rows):
    """七组 live 主指标 2×2 总览。"""
    panels = [
        ("检索层", [("nDCG@5", "ndcg@5"), ("MRR@10", "mrr@10")]),
        ("答案层", [("要点覆盖 L2", "L2"), ("字符 F1 L3", "L3")]),
        ("可信层（越低越好）", [("幻觉率 整答案", "hallucination_rate"),
                             ("幻觉率 仅引用", "hallucination_rate_refs")]),
        ("引用精确率", [("引用精确率", "cite_precision")]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4))
    groups = [f"{g}_live" for g in GROUPS]
    x = range(len(groups))
    width = 0.8 / max(len(keys) for _, keys in panels)

    for ax, (title, keys) in zip(axes.ravel(), panels):
        for i, (label, key) in enumerate(keys):
            vals = [num(rows[f"{g}_live"], key) or 0.0 for g in GROUPS]
            offset = (i - (len(keys) - 1) / 2) * width
            bars = ax.bar([p + offset for p in x], vals, width,
                          label=label, color=[C_MAIN, C_ALT][i])
            _bar_labels(ax, bars, fmt="{:.1%}" if "cite" not in key else "{:.3f}",
                        dy=0.012, rotation=90, fontsize=6.8)
        ax.set_title(title, fontsize=10.5, color="#20242a", pad=6)
        ax.set_xticks(list(x))
        ax.set_xticklabels([LABELS[g] for g in GROUPS], fontsize=8.2)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, 1.22)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.legend(fontsize=7.6, loc="upper center", frameon=False, ncol=2,
                  handlelength=1.2, columnspacing=1.0, borderpad=0.2)

    fig.suptitle("真实 API 跑批：六组端到端指标（test 180 题）",
                 fontsize=12.5, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig, "fig1_live_overview.png"


def fig_delta(rows):
    """相对 C 组的差值：消融在真实生成下到底损了什么。"""
    metrics = [("要点覆盖 L2", "L2"), ("引用精确率", "cite_precision"),
               ("幻觉率 整答案", "hallucination_rate"), ("幻觉率 仅引用", "hallucination_rate_refs")]
    base = rows["C_live"]
    others = [g for g in GROUPS if g not in ("B", "C")]

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    height = 0.8 / len(metrics)
    palette = ["#2f6f9f", "#4f9d8b", "#c46a4a", "#7a5ea8"]

    for i, (label, key) in enumerate(metrics):
        b = num(base, key)
        deltas = [(num(rows[f"{g}_live"], key) - b) if num(rows[f"{g}_live"], key) is not None else 0.0
                  for g in others]
        # 幻觉率是负向指标，统一翻成正向「越高越好」，否则四个指标方向不一
        if "hallucination" in key:
            deltas = [-d for d in deltas]
            label = label + "（正=幻觉更少）"
        ys = [j + (i - (len(metrics) - 1) / 2) * height for j in range(len(others))]
        bars = ax.barh(ys, deltas, height, label=label, color=palette[i])
        for bar, d in zip(bars, deltas):
            ax.text(d + (0.004 if d >= 0 else -0.004), bar.get_y() + bar.get_height() / 2,
                    f"{d:+.3f}", va="center", ha="left" if d >= 0 else "right",
                    fontsize=7.4, color="#3c4149", clip_on=False)

    ax.axvline(0, color="#3c4149", linewidth=1.0)
    ax.set_yticks(range(len(others)))
    ax.set_yticklabels([LABELS[g].replace("\n", " ") for g in others])
    ax.invert_yaxis()
    ax.legend(fontsize=8, frameon=False, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.16), handlelength=1.2, columnspacing=1.2)
    ax.set_xlabel("相对 C 组的差值")
    ax.set_title("消融在网络 API 生成下的代价（相对 C 组，正值=更好）",
                 fontsize=11, pad=8)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    fig.tight_layout()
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


def fig_by_type(rows):
    """组 × 题型的要点覆盖与幻觉率热力图。"""
    types = ["A", "B", "C", "D", "E", "F"]
    type_desc = {"A": "A 单跳取值", "B": "B 条款", "C": "C 判级依据",
                 "D": "D 对比", "E": "E 跨语言", "F": "F 反事实"}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    for ax, (key, title, cmap) in zip(
            axes,
            [("L2", "要点覆盖 L2（越高越好）", "Blues"),
             ("hallucination_rate", "幻觉率（越低越好）", "Oranges")]):
        data = [_by_type(f"{g}_live", key) for g in GROUPS]
        im = ax.imshow(data, cmap=cmap, vmin=0, vmax=max(max(r) for r in data) or 1,
                       aspect="auto")
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels([type_desc[t] for t in types], fontsize=8, rotation=18, ha="right")
        ax.set_yticks(range(len(GROUPS)))
        ax.set_yticklabels([LABELS[g].replace("\n", " ") for g in GROUPS], fontsize=8)
        ax.set_title(title, fontsize=10.5, pad=6)
        ax.grid(False)
        for i, row in enumerate(data):
            for j, v in enumerate(row):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.6,
                        color="#ffffff" if v > 0.55 * (im.norm.vmax or 1) else "#20242a")
        fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

    fig.suptitle("真实 API 跑批：题型 × 组的表现分布", fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, "fig3_live_by_type.png"


def fig_mock_vs_live(rows):
    """抽取式 mock 与真实生成的差距：说明为什么 live 要看 L2/L3。"""
    metrics = [("L1 全等", "L1"), ("L1c 句级全含", "L1c"), ("L2 要点覆盖", "L2"),
               ("L3 字符 F1", "L3"), ("引用精确率", "cite_precision"),
               ("幻觉率", "hallucination_rate")]
    groups = ["B", "C"]
    fig, ax = plt.subplots(figsize=(9.8, 4.5))
    x = range(len(metrics))
    width = 0.2

    for i, g in enumerate(groups):
        for j, (src, shade) in enumerate([("mock", 0.32), ("live", 0.68)]):
            vals = [(num(rows[f"{g}_{src}"], k) if src == "live" else num(rows[g], k)) or 0.0
                    for _, k in metrics]
            offset = (i * 2 + j - 1.5) * width
            color = C_MAIN if g == "B" else C_ALT
            bars = ax.bar([p + offset for p in x], vals, width,
                          color=color, alpha=shade,
                          label=f"{g} 组 · {'真实 API' if src == 'live' else 'mock 抽取式'}")
            _bar_labels(ax, bars, fmt="{:.2f}", dy=0.008)

    ax.set_xticks(list(x))
    ax.set_xticklabels([label for label, _ in metrics], fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylim(0, 1.06)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")
    ax.set_title("mock 抽取式与真实 API 生成的指标差异（B / C 组）",
                 fontsize=11, pad=8)
    fig.tight_layout()
    return fig, "fig4_mock_vs_live.png"


def fig_verify(rows):
    """校验链路：检测 → 修正 → 拒答 → 残留，以及三个幻觉口径。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3),
                             gridspec_kw={"width_ratios": [1.05, 1]})

    # 左：三个口径（live 没有人工标注意味着「残留幻觉率」算不出来，改用拒答率）
    ax = axes[0]
    metrics = [("整答案口径", "hallucination_rate"),
               ("仅引用口径", "hallucination_rate_refs"),
               ("自主拒答率", "refused_rate")]
    legends = ["B 无校验", "C 全框架", "C2 去校验"]
    for i, (run, label, color) in enumerate(
            [("B_live", "B 无校验", C_GREY), ("C_live", "C 全框架", C_MAIN),
             ("C2_live", "C2 去校验", C_ALT)]):
        vals = [num(rows[run], k) or 0.0 for _, k in metrics]
        bars = ax.bar([p + (i - 1) * 0.26 for p in range(len(metrics))], vals, 0.26,
                      label=label, color=color)
        _bar_labels(ax, bars, fmt="{:.1%}", dy=[0.002, 0.018, 0.034], fontsize=6.8)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([label for label, _ in metrics], fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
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
    bars = ax.barh(range(len(names)), counts, color=colors, height=0.6)
    for bar, v in zip(bars, counts):
        ax.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v}",
                va="center", fontsize=9, color="#20242a")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, n * 1.12)
    ax.set_xlabel("题数（共 %d 题）" % n)
    ax.grid(axis="y", visible=False)
    ax.set_title("C 组：事实校验链路实际触发情况", fontsize=10.5, pad=6)

    fig.suptitle("真实 API 跑批：幻觉控制环节的实际效果", fontsize=12, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig, "fig5_live_verify.png"


def main():
    rows = load_metrics()
    os.makedirs(OUT_DIR, exist_ok=True)
    for builder in (fig_overview, fig_delta, fig_by_type, fig_mock_vs_live, fig_verify):
        fig, name = builder(rows)
        path = os.path.join(OUT_DIR, name)
        fig.savefig(path)
        plt.close(fig)
        print("saved", os.path.relpath(path, ROOT))
    print("目录 %s" % os.path.relpath(OUT_DIR, ROOT))


if __name__ == "__main__":
    main()
