# -*- coding: utf-8 -*-
"""
主线 B 框架图（review/figure.py）——从 taxonomy.json 生成 results/review/framework.svg
==========================================================================

四代范式从左到右排成四列（横轴：技术演进），每列写该代的核心假设、知识来源与
覆盖、本项目落点（代码模块 / 语料类型 / 实验组）、可验证性与局限；底部色带把
三条对比轴（知识来源 / 推理机制 / 可验证性）的取值依次列出。

数据只读 taxonomy/taxonomy.json（经 taxonomy.load），不写死任何组名或模块名：
  * 列顺序 = paradigms 的排列，配色按位置取（不绑定范式 id）；
  * 实线胶囊 = 该范式主实验组（paradigms[*].experiment_groups）；
  * 虚线胶囊 = 谱系基线组（groups_planned）或借用组（borrowed_groups，前缀「借用」）；
  * 组名取自 experiment_groups / lineage_groups 的 name 字段。

全部手写 SVG，不依赖 matplotlib / graphviz 等外部库；输出不含时间戳，
同一份 taxonomy.json 重出逐位一致。

    python -m review figure                    # → results/review/framework.svg
    python -m review figure --out other.svg    # 指定输出路径
"""

import argparse
import os
import sys
from xml.sax.saxutils import escape

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from taxonomy.load import load as tax_load, validate as tax_validate   # noqa: E402

OUT_PATH = os.path.join(ROOT, "results", "review", "framework.svg")
SCHEMA = "review-framework/1"

# -- 版式常量 -------------------------------------------------------------
WIDTH = 1480
MARGIN_X = 50
COL_W = 330
COL_GAP = 20
COL_PAD = 18
TOP = 122

FONT = ("'Microsoft YaHei', 'PingFang SC', 'Noto Sans CJK SC', "
        "'Source Han Sans SC', sans-serif")
MONO = "Consolas, 'Cascadia Mono', 'Courier New', monospace"

INK = "#1f2933"
BODY = "#3e4a57"
MUTED = "#6b7683"
MODULE = "#33414f"
LINE = "#d8dbe0"
PANEL = "#f6f7f9"

#: 四代配色按 paradigms 顺序取，第 5 个起用末尾的灰
ACCENTS = ["#2f6f9f", "#3f8f8a", "#7a5ba6", "#c46a4a"]
FALLBACK_ACCENT = "#8a8f98"
AXIS_COLORS = ["#2f6f9f", "#3f8f8a", "#c46a4a"]

_CLOSING = set("，。、；：！？）】》」』”’,.;:!?)]}%")
_NO_LEAD = set("，。、；：！？）】》」』”’")


def _accent(idx):
    return ACCENTS[idx] if idx < len(ACCENTS) else FALLBACK_ACCENT


def _esc(value):
    return escape(str(value if value is not None else ""))


# -- 文字宽度估算与折行 ---------------------------------------------------
def _char_w(ch, size):
    """按字符类别估宽：CJK/全角 1em，拉丁字母数字约 0.55em，空白 0.33em。"""
    code = ord(ch)
    if code >= 0x2E80:
        return size
    if ch == " ":
        return size * 0.33
    if ch in "il.,:;'|!()[]":
        return size * 0.34
    if ch == "·":
        return size * 0.55
    if ch.isdigit() or ch.isupper():
        return size * 0.62
    return size * 0.55


def _text_w(text, size):
    return sum(_char_w(ch, size) for ch in str(text))


def _wrap(text, max_w, size):
    """按估算宽度折行：行首不放闭合标点，拉丁单词尽量整词换行。"""
    lines = []
    for para in str(text if text is not None else "").split("\n"):
        cur, cur_w = "", 0.0
        for ch in para:
            w = _char_w(ch, size)
            if cur and cur_w + w > max_w and ch not in _NO_LEAD:
                if (ch.isascii() and ch.isalnum()
                        and cur[-1:].isascii() and cur[-1:].isalnum()):
                    idx = cur.rfind(" ")
                    if 0 < idx and len(cur) - idx <= 12:
                        carry = cur[idx + 1:]
                        lines.append(cur[:idx].rstrip())
                        cur = carry
                        cur_w = _text_w(carry, size)
                    else:
                        lines.append(cur.rstrip())
                        cur, cur_w = "", 0.0
                else:
                    lines.append(cur.rstrip())
                    cur, cur_w = "", 0.0
                if ch == " " and not cur:
                    continue
            cur += ch
            cur_w += w
        lines.append(cur.rstrip())
    return lines or [""]


# -- 绘制小工具（y 一律是文字基线的 y，返回值是下一行的基线 y）------------
def _text(out, x, y, text, size, fill, weight=400, family=FONT, opacity=None):
    extra = ' fill-opacity="%g"' % opacity if opacity is not None else ""
    out.append('<text x="%g" y="%g" font-size="%g" font-weight="%d" fill="%s" '
               'font-family="%s"%s>%s</text>'
               % (x, y, size, weight, fill, family, extra, _esc(text)))


def _emit_text(out, x, y, text, size, lh, fill, max_w, weight=400, family=FONT):
    lines = _wrap(text, max_w, size)
    for i, line in enumerate(lines):
        _text(out, x, y + i * lh, line, size, fill, weight, family)
    return y + len(lines) * lh


def _section(out, y, title, accent):
    """小节标题：左侧色条 + 加粗字，返回正文首行基线。"""
    out.append('<rect x="%g" y="%g" width="3" height="13" rx="1.5" fill="%s"/>'
               % (COL_PAD, y - 11, accent))
    _text(out, COL_PAD + 9, y, title, 12.5, INK, 700)
    return y + 20


def _micro(out, y, text, x=COL_PAD):
    _text(out, x, y, text, 10.5, MUTED, 700)
    return y + 17


def _chips(items, x0, max_w, y, accent, size=11, lh=24, gap=6, pad_x=8, h=20):
    """排一行或多行胶囊标签；items = [(文字, 是否虚线)]，返回 (片段, 下一行基线)。"""
    out = []
    x = x0
    for text, dashed in items:
        w = _text_w(text, size) + pad_x * 2
        if x > x0 and x + w > x0 + max_w:
            y += lh
            x = x0
        top = y - 14
        if dashed:
            out.append('<rect x="%g" y="%g" width="%g" height="%g" rx="5" '
                       'fill="#ffffff" stroke="%s" stroke-width="1" '
                       'stroke-dasharray="3 2"/>' % (x, top, w, h, accent))
        else:
            out.append('<rect x="%g" y="%g" width="%g" height="%g" rx="5" '
                       'fill="%s" fill-opacity="0.12"/>' % (x, top, w, h, accent))
        _text(out, x + pad_x, y, text, size, accent)
        x += w + gap
    return out, y + lh


# -- 一列（一代范式）------------------------------------------------------
def _group_chips(p, groups, lineage):
    """主实验组（实线）、谱系基线组与借用组（虚线）→ [(文字, 虚线)]。"""
    items = []
    for gid in p.get("experiment_groups") or []:
        name = (groups.get(gid) or {}).get("name") or ""
        items.append((("%s %s" % (gid, name)).strip(), False))
    for gid in p.get("groups_planned") or []:
        name = (lineage.get(gid) or {}).get("name") or ""
        items.append((("%s %s" % (gid, name)).strip(), True))
    for gid in p.get("borrowed_groups") or []:
        name = (groups.get(gid) or {}).get("name") or ""
        items.append((("借用 %s %s" % (gid, name)).strip(), True))
    return items


def _column(p, idx, total, doc):
    """渲染一列内容（局部坐标：x 从 0 到 COL_W，y 从 0 往下）。返回 (片段, 高度)。"""
    accent = _accent(idx)
    groups = doc.get("experiment_groups") or {}
    lineage = doc.get("lineage_groups") or {}
    out = []
    inner = COL_W - 2 * COL_PAD
    band_h = 58
    r = 10
    out.append('<path d="M %g 0 H %g A %g %g 0 0 1 %g %g V %g H 0 V %g A %g %g 0 0 1 %g 0 Z" '
               'fill="%s"/>'
               % (r, COL_W - r, r, r, COL_W, r, band_h, r, r, r, r, accent))
    _text(out, COL_PAD, 28, p.get("era"), 20, "#ffffff", 700)
    _text(out, COL_PAD, 47, "范式 %d/%d · %s" % (idx + 1, total, p.get("id")),
          11, "#ffffff", 400, opacity=0.88)

    y = band_h + 28
    y = _section(out, y, "核心假设", accent)
    y = _emit_text(out, COL_PAD, y, p.get("assumption"), 12.5, 18, BODY, inner)
    y += 10

    y = _section(out, y, "知识来源与覆盖", accent)
    y = _emit_text(out, COL_PAD, y, p.get("coverage"), 12.5, 18, BODY, inner)
    y += 10

    y = _section(out, y, "本项目落点", accent)

    y = _micro(out, y, "代码模块")
    for mod in p.get("modules") or []:
        _text(out, COL_PAD + 8, y, mod, 11, MODULE, 400, family=MONO)
        y += 15
    y += 9

    y = _micro(out, y, "语料类型")
    ctypes = [(str(t), False) for t in (p.get("corpus_types") or [])]
    if ctypes:
        frags, y = _chips(ctypes, COL_PAD + 8, inner - 8, y + 21, accent,
                          size=10.5, pad_x=7)
        out.extend(frags)
    else:
        _text(out, COL_PAD + 8, y + 21, "—（不接检索语料）", 11, MUTED)
        y += 45

    y = _micro(out, y, "实验组（实线主组 · 虚线谱系/借用）")
    chips = _group_chips(p, groups, lineage)
    if chips:
        frags, y = _chips(chips, COL_PAD + 8, inner - 8, y + 21, accent)
        out.extend(frags)
    else:
        _text(out, COL_PAD + 8, y + 21, "—", 11, MUTED)
        y += 45
    y += 4

    y = _section(out, y, "可验证性", accent)
    y = _emit_text(out, COL_PAD, y, p.get("verifiability"), 12.5, 18, BODY, inner)
    y += 10

    y = _section(out, y, "局限", accent)
    y = _emit_text(out, COL_PAD, y, p.get("limits"), 12.5, 18, BODY, inner)
    return out, y + 12


# -- 底部三条对比轴 -------------------------------------------------------
def _axes_band(doc, top):
    """画「三条对比轴」色带，返回 (片段, 高度)。"""
    axes = [ax for ax in (doc.get("axes") or []) if isinstance(ax, dict)]
    inner_left = MARGIN_X + 24
    name_w = 92
    val_x = inner_left + name_w + 14
    max_w = MARGIN_X + WIDTH - 2 * MARGIN_X - 24 - val_x

    rows = []
    y = top + 58
    for ax in axes:
        text = "  →  ".join(str(v) for v in (ax.get("values") or []))
        lines = _wrap(text, max_w, 12)
        rows.append((ax, y, lines))
        y += len(lines) * 20 + 12
    height = (y - 12) - top + 16

    out = ['<rect x="%g" y="%g" width="%g" height="%g" rx="10" fill="%s" stroke="%s"/>'
           % (MARGIN_X, top, WIDTH - 2 * MARGIN_X, height, PANEL, LINE)]
    _text(out, inner_left, top + 30, "三条对比轴", 14, INK, 700)
    for i, (ax, y0, lines) in enumerate(rows):
        color = AXIS_COLORS[i % len(AXIS_COLORS)]
        out.append('<rect x="%g" y="%g" width="3" height="14" rx="1.5" fill="%s"/>'
                   % (inner_left, y0 - 11, color))
        _text(out, inner_left + 10, y0, ax.get("name"), 12.5, INK, 700)
        for k, line in enumerate(lines):
            _text(out, val_x, y0 + k * 20, line, 12, BODY)
    return out, height


# -- 整张图 ---------------------------------------------------------------
def build_svg(doc=None):
    """返回 framework.svg 的完整文本（纯函数：同一份 doc 输出逐位一致）。"""
    doc = tax_load() if doc is None else doc
    paradigms = [p for p in (doc.get("paradigms") or []) if isinstance(p, dict)]

    cols = [_column(p, i, len(paradigms), doc) for i, p in enumerate(paradigms)]
    col_h = max((h for _frags, h in cols), default=200)

    body = []
    body.append('<rect x="0" y="0" width="%d" height="__H__" fill="#ffffff"/>' % WIDTH)

    # 标题区
    _text(body, MARGIN_X, 48,
          "主线 B 统一分类框架：四段技术演进 × 三条对比轴 × 本项目实证映射",
          25, INK, 700)
    _text(body, MARGIN_X, 74,
          "taxonomy/taxonomy.json · %s · %s"
          % (doc.get("schema"), doc.get("date")), 12.5, MUTED)
    _text(body, MARGIN_X, 94, "技术演进（四代范式，左 → 右）", 11.5, MUTED)
    line_y = 103
    body.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="#c9ced6" stroke-width="1.4"/>'
                % (MARGIN_X, line_y, WIDTH - MARGIN_X - 8, line_y))
    body.append('<path d="M %g %g L %g %g L %g %g Z" fill="#c9ced6"/>'
                % (WIDTH - MARGIN_X, line_y, WIDTH - MARGIN_X - 12, line_y - 5,
                   WIDTH - MARGIN_X - 12, line_y + 5))

    # 四列
    for i, ((frags, _h), _p) in enumerate(zip(cols, paradigms)):
        x = MARGIN_X + i * (COL_W + COL_GAP)
        body.append('<g transform="translate(%g,%g)">' % (x, TOP))
        body.append('<rect x="0.5" y="0.5" width="%g" height="%g" rx="10" '
                    'fill="#ffffff" stroke="%s"/>' % (COL_W - 1, col_h - 1, LINE))
        body.extend(frags)
        body.append("</g>")

    # 三条对比轴
    band_top = TOP + col_h + 28
    band, band_h = _axes_band(doc, band_top)
    body.extend(band)

    # 脚注
    fn_y = band_top + band_h + 26
    notes = [
        "读法：实线胶囊为该范式主实验组（experiment_groups），虚线胶囊为谱系基线组"
        "（groups_planned，由 review/lineage.py 补跑）或借用组（borrowed_groups，前缀「借用」）。",
        "本图由 python -m review figure 从 taxonomy/taxonomy.json 生成，不手改；"
        "改映射后先跑 python -m taxonomy.check 再重出图。",
    ]
    if doc.get("evidence_source"):
        notes.append("实证来源：" + str(doc["evidence_source"]))
    for note in notes:
        fn_y = _emit_text(body, MARGIN_X, fn_y, note, 11, 18, MUTED,
                          WIDTH - 2 * MARGIN_X)
        fn_y += 2
    total_h = int(fn_y + 18)

    head = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
        'viewBox="0 0 %d %d" role="img" aria-labelledby="fw-title fw-desc">'
        % (WIDTH, total_h, WIDTH, total_h),
        '<title id="fw-title">主线 B 统一分类框架：四段技术演进 × 三条对比轴 × 本项目实证映射</title>',
        '<desc id="fw-desc">四代范式从左到右排列，每列列出核心假设、知识来源与覆盖、'
        '本项目落点（模块 / 语料 / 实验组）、可验证性与局限；底部三条对比轴给出各轴取值。</desc>',
    ]
    html = "\n".join(head + body + ["</svg>", ""])
    return html.replace("__H__", str(total_h))


def write_svg(path=None, doc=None):
    """生成并写入 SVG，返回 (路径, 字节数)。"""
    doc = tax_load() if doc is None else doc
    target = os.path.abspath(path or OUT_PATH)
    svg = build_svg(doc)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(svg)
    return target, len(svg.encode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description="主线 B 框架图 → results/review/framework.svg")
    parser.add_argument("--out", default=OUT_PATH, help="输出路径（默认 results/review/framework.svg）")
    args = parser.parse_args(argv)

    doc = tax_load()
    errors = tax_validate(doc)
    if errors:
        print("taxonomy 校验失败：%d 处（先修 taxonomy.json 再出图）" % len(errors))
        for err in errors:
            print("  - %s" % err)
        return 1
    path, nbytes = write_svg(args.out, doc=doc)
    print("已写入 %s（%d 字节）" % (path, nbytes))
    print("  范式 %d 代 / 对比轴 %d 条 / 实验组 %d 个 / 谱系基线组 %d 个"
          % (len(doc.get("paradigms") or []), len(doc.get("axes") or []),
             len(doc.get("experiment_groups") or {}),
             len(doc.get("lineage_groups") or {})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
