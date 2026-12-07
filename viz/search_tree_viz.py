# -*- coding: utf-8 -*-
"""
==========================================================================
R7-1 搜索树记录器与 SVG 渲染（viz/search_tree_viz.py）
==========================================================================
职责
----
• TreeRecorder：给 BFS / A* / MCTS 的 `trace=` 埋点用（鸭子类型，搜索层不
  依赖本模块）。它记录**内核真实生成的树**：节点状态、父边关系、扩展顺序、
  A* 的 f=g+h、被剪枝的后继、MCTS 的 N/W/UCB，以及最终解路径。
• render_svg / render_side_by_side / render_path_compare_svg：把记录结果画成
  纯 SVG（无第三方依赖、不联网、不写日志），输出到 viz/cases/ 供查看。

为什么记录器要走鸭子类型
------------------------
search/ 三套内核只判断 `trace is not None` 后调用几个方法，不 import viz；
因此 R2~R6 的所有既有结论、stats 数值、可复现性断言完全不受影响（回归已验证）。
埋点里读启发值走 A* 的 h_raw，不增加 h_calls 计数。

图例（浅色主题，深色文字）
--------------------------
  蓝 根/已扩展   黄 前沿待扩展   灰虚线 被剪枝   红 目标与解路径
  MCTS 用绿=已访问(N>0)、灰=未访问，节点内标 N / W / UCB。
"""

import math

_FONT = "Microsoft YaHei, PingFang SC, Noto Sans CJK SC, sans-serif"
_BG = "#f8fafc"
_INK = "#1f2937"
_MUTED = "#64748b"
_LINE = "#94a3b8"
_SOLUTION = "#e94560"

STATUS_STYLE = {
    "root":      ("#e0e7ff", "#312e81", "#4338ca"),
    "expanded":  ("#dbeafe", "#1e3a8a", "#3b82f6"),
    "frontier":  ("#fef3c7", "#78350f", "#f59e0b"),
    "pruned":    ("#f1f5f9", "#94a3b8", "#cbd5e1"),
    "goal":      ("#fee2e2", "#991b1b", "#e94560"),
    "visited":   ("#dcfce7", "#166534", "#22c55e"),
    "unvisited": ("#f1f5f9", "#94a3b8", "#cbd5e1"),
}


def _esc(text):
    """SVG/XML 文本转义（实体名里可能出现 & < >）。"""
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _short(text, limit=11):
    s = str(text)
    return s if len(s) <= limit else s[:limit - 1] + "…"


def _fmt(x, nd=1):
    return "—" if x is None else ("%.*f" % (nd, x))


# --------------------------------------------------------------------------
# 1. 记录器
# --------------------------------------------------------------------------
class TreeRecorder:
    """把一次真实搜索的展开过程记成树（nodes / edges / meta）。"""

    def __init__(self, title, algorithm, note=""):
        self.title = title
        self.algorithm = algorithm
        self.note = note
        self.nodes = []
        self.edges = []
        self.meta = {}
        self._by_state = {}       # id(state) -> node id；保存 state 引用防 id 复用
        self._states = {}
        self._root_id = None

    # ---- 内核调用的四个接口 ----
    def root(self, state, info=None):
        info = info or {}
        self._root_id = self._new_node(
            state.entity, None, "", "root", 0,
            chain=(state.entity,), g=info.get("g", 0),
            h=info.get("h"), f=info.get("f"))
        self._by_state[id(state)] = self._root_id
        self._states[self._root_id] = state
        return self._root_id

    def expand(self, state, info):
        nid = self._by_state.get(id(state))
        if nid is None:                       # 兜底：内核未先调 root
            nid = self.root(state, info)
        n = self.nodes[nid]
        n["status"] = "goal" if info.get("goal") else "expanded"
        n["order"] = info.get("order")
        for key in ("g", "h", "f"):
            if info.get(key) is not None:
                n[key] = info[key]
        return nid

    def generate(self, parent_state, child_state, relation, info):
        pid = self._by_state.get(id(parent_state))
        if pid is None:
            pid = self.root(parent_state, {})
        if id(child_state) in self._by_state:
            return self._by_state[id(child_state)]
        parent = self.nodes[pid]
        status = ("goal" if info.get("goal")
                  else ("pruned" if info.get("pruned") else "frontier"))
        nid = self._new_node(
            child_state.entity, pid, relation, status, parent["depth"] + 1,
            chain=parent["chain"] + (child_state.entity,),
            g=info.get("g"), h=info.get("h"), f=info.get("f"))
        self._by_state[id(child_state)] = nid
        self._states[nid] = child_state
        return nid

    def finish(self, found, path, stats):
        self.meta = {
            "found": bool(found),
            "expanded": stats.get("expanded"),
            "generated": stats.get("generated"),
            "simulations": stats.get("simulations"),
            "rollout_steps": stats.get("rollout_steps"),
            "h_calls": stats.get("h_calls"),
            "depth": stats.get("depth"),
            "reward_sum": stats.get("reward_sum"),
            "path": [list(t) for t in path],
        }
        if found and path:
            chain = tuple([path[0][0]] + [t[2] for t in path])
            for n in self.nodes:
                c = n["chain"]
                if c and len(c) <= len(chain) and tuple(chain[:len(c)]) == c:
                    n["on_solution"] = True
            for e in self.edges:
                if (self.nodes[e["src"]]["on_solution"]
                        and self.nodes[e["dst"]]["on_solution"]):
                    e["on_solution"] = True
            for n in self.nodes:
                if n["on_solution"] and n["chain"] == chain:
                    n["status"] = "goal"
        return self

    # ---- MCTS 专用：直接把内核里的 _Node 树搬过来 ----
    def mcts_tree(self, root_node, stats, found, path):
        if root_node is None:
            stub = type("S", (), {"entity": "(起点即目标)"})()
            self.root(stub, {"algorithm": "MCTS"})
        else:
            self._walk_mcts(root_node, None, "", 0, ())
        return self.finish(found, path, stats)

    def _walk_mcts(self, node, parent_id, relation, depth, parent_chain):
        chain = parent_chain + (node.state.entity,)
        ucb = None
        if node.parent is not None:
            try:
                ucb = node.ucb(math.sqrt(2))
            except Exception:
                ucb = None
        status = "visited" if node.n > 0 else "unvisited"
        nid = self._new_node(node.state.entity, parent_id, relation, status,
                             depth, chain=chain, n=node.n,
                             w=round(node.w, 3), ucb=ucb,
                             g=node.state.depth)
        if parent_id is None:
            self._root_id = nid
        for ch in node.children:
            rel = ch.action[1] if ch.action else ""
            self._walk_mcts(ch, nid, rel, depth + 1, chain)

    # ---- 内部结构 ----
    def _new_node(self, entity, parent_id, relation, status, depth, **kw):
        nid = len(self.nodes)
        rec = {
            "id": nid, "parent": parent_id, "entity": entity,
            "relation": relation, "status": status, "depth": depth,
            "order": None, "g": None, "h": None, "f": None,
            "n": None, "w": None, "ucb": None,
            "on_solution": False, "chain": kw.pop("chain", None),
        }
        rec.update(kw)
        self.nodes.append(rec)
        if parent_id is not None:
            self.edges.append({"src": parent_id, "dst": nid,
                               "label": relation, "on_solution": False})
        return nid

    def to_dict(self):
        return {"title": self.title, "algorithm": self.algorithm,
                "note": self.note, "nodes": self.nodes,
                "edges": self.edges, "meta": self.meta}

    def summary(self):
        m = self.meta
        if m.get("simulations") is not None:
            detail = "模拟 %s / rollout %s 步" % (m["simulations"],
                                                 m.get("rollout_steps"))
        else:
            detail = "扩展 %s / 生成 %s" % (m.get("expanded"), m.get("generated"))
        return "%s：%s，解深度 %s，节点 %d" % (
            self.algorithm, detail, m.get("depth"), len(self.nodes))


# --------------------------------------------------------------------------
# 2. 树布局与 SVG 渲染
# --------------------------------------------------------------------------
_BOX_W, _BOX_H = 150, 56
_X_GAP, _Y_GAP = 14, 108
_PAD_X, _TOP = 26, 118


def _layout(tree):
    """叶子顺序排 x、父节点取子节点中点、深度排 y（同层不重叠）。"""
    nodes, edges = tree["nodes"], tree["edges"]
    children = {n["id"]: [] for n in nodes}
    for e in edges:
        children[e["src"]].append(e["dst"])
    roots = [n["id"] for n in nodes if n["parent"] is None]
    xs, ys, cursor = {}, {}, [0]

    def place(nid, depth):
        ys[nid] = _TOP + depth * _Y_GAP
        ch = children[nid]
        if not ch:
            xs[nid] = _PAD_X + cursor[0] * (_BOX_W + _X_GAP)
            cursor[0] += 1
        else:
            for c in ch:
                place(c, depth + 1)
            xs[nid] = (xs[ch[0]] + xs[ch[-1]]) / 2.0
        return xs[nid]

    for r in roots:
        place(r, 0)
    max_depth = max((n["depth"] for n in nodes), default=0)
    width = max(xs.values(), default=0) + _BOX_W + _PAD_X
    height = _TOP + (max_depth + 1) * _Y_GAP + 56
    return xs, ys, width, height


def _node_sub(n):
    if n["n"] is not None:
        return "N=%s W=%s UCB=%s" % (n["n"], _fmt(n["w"], 1),
                                     _fmt(n["ucb"], 2))
    if n["h"] is not None:
        return "f=%s g=%s h=%s" % (_fmt(n["f"]), n["g"], _fmt(n["h"]))
    if n["order"] is not None:
        return "g=%s  #%s 展开" % (n["g"], n["order"])
    return "g=%s 待扩展" % n["g"]


def _panel(tree, show_legend=True):
    """返回 (SVG 片段, 宽, 高)；片段内坐标是局部坐标。"""
    xs, ys, width, height = _layout(tree)
    nodes, edges = tree["nodes"], tree["edges"]
    out = [
        '<rect x="0" y="0" width="%d" height="%d" rx="10" fill="%s"/>' % (width, height, _BG),
        '<text x="%d" y="28" font-size="17" font-weight="700" fill="%s" font-family="%s">%s</text>'
        % (_PAD_X, _INK, _FONT, _esc(tree["title"])),
        '<text x="%d" y="50" font-size="12" fill="%s" font-family="%s">%s</text>'
        % (_PAD_X, _MUTED, _FONT, _esc(_summary_line(tree))),
    ]
    if tree.get("note"):
        out.append('<text x="%d" y="70" font-size="12" fill="%s" font-family="%s">%s</text>'
                   % (_PAD_X, _MUTED, _FONT, _esc(tree["note"])))
    if show_legend:
        legend = [("root", "根"), ("expanded", "已扩展"),
                  ("frontier", "前沿"), ("pruned", "剪枝"), ("goal", "目标/解")]
        if any(n["n"] is not None for n in nodes):
            legend = [("visited", "已访问 N>0"), ("unvisited", "未访问"),
                      ("goal", "目标/解")]
        lx = _PAD_X
        for status, label in legend:
            fill, ink, stroke = STATUS_STYLE[status]
            out.append('<rect x="%d" y="82" width="12" height="12" rx="3" fill="%s" stroke="%s"/>'
                       % (lx, fill, stroke))
            out.append('<text x="%d" y="93" font-size="11" fill="%s" font-family="%s">%s</text>'
                       % (lx + 17, _MUTED, _FONT, _esc(label)))
            lx += 26 + len(label) * 12

    # 边（先画线，避免盖住节点）
    for e in edges:
        a, b = nodes[e["src"]], nodes[e["dst"]]
        x1 = xs[a["id"]] + _BOX_W / 2.0
        y1 = ys[a["id"]] + _BOX_H
        x2 = xs[b["id"]] + _BOX_W / 2.0
        y2 = ys[b["id"]]
        mid = (y1 + y2) / 2.0
        color = _SOLUTION if e["on_solution"] else _LINE
        dash = '' if e["on_solution"] else (' stroke-dasharray="4 3"'
                                            if b["status"] == "pruned" else '')
        out.append('<path d="M %.1f %.1f C %.1f %.1f, %.1f %.1f, %.1f %.1f" '
                   'fill="none" stroke="%s" stroke-width="%s"%s/>'
                   % (x1, y1, x1, mid, x2, mid, x2, y2, color,
                      "2.6" if e["on_solution"] else "1.4", dash))
        if e["label"]:
            out.append('<text x="%.1f" y="%.1f" font-size="10" text-anchor="middle" '
                       'fill="%s" font-family="%s">%s</text>'
                       % ((x1 + x2) / 2.0, mid + 4, _MUTED, _FONT,
                          _esc(e["label"])))

    # 节点
    for n in nodes:
        x, y = xs[n["id"]], ys[n["id"]]
        fill, ink, stroke = STATUS_STYLE.get(n["status"], STATUS_STYLE["frontier"])
        bw = 2.6 if n["status"] == "goal" else 1.4
        if n["status"] == "pruned":
            out.append('<rect x="%.1f" y="%.1f" width="%d" height="%d" rx="8" '
                       'fill="%s" stroke="%s" stroke-width="1.2" stroke-dasharray="4 3"/>'
                       % (x, y, _BOX_W, _BOX_H, fill, stroke))
        else:
            out.append('<rect x="%.1f" y="%.1f" width="%d" height="%d" rx="8" '
                       'fill="%s" stroke="%s" stroke-width="%s"/>'
                       % (x, y, _BOX_W, _BOX_H, fill, stroke, bw))
        out.append('<text x="%.1f" y="%.1f" font-size="13" font-weight="600" '
                   'fill="%s" font-family="%s">%s</text>'
                   % (x + 8, y + 22, ink, _FONT, _esc(_short(n["entity"]))))
        out.append('<text x="%.1f" y="%.1f" font-size="10.5" fill="%s" '
                   'font-family="%s">%s</text>'
                   % (x + 8, y + 42, ink, _FONT, _esc(_node_sub(n))))

    if any(n["n"] is not None for n in nodes):
        footer = ("红色边 = 命中链在树内的前缀（rollout 尾段是模拟路径、不进树）；"
                  "N=访问次数 W=累计奖励 UCB=选择分")
    else:
        footer = ("红色边 = 最终解路径；虚线框 = 被去重/剪枝的后继；"
                  "节点内 #n 为出堆/扩展顺序")
    out.append('<text x="%d" y="%d" font-size="11" fill="%s" font-family="%s">'
               '%s</text>' % (_PAD_X, height - 18, _MUTED, _FONT, _esc(footer)))
    return "".join(out), width, height


def _summary_line(tree):
    m = tree.get("meta", {})
    if m.get("simulations") is not None:
        return ("%s｜模拟 %s 次 / 树节点 %s / rollout %s 步 / 命中=%s"
                % (tree["algorithm"], m["simulations"], m.get("expanded"),
                   m.get("rollout_steps"), m.get("found")))
    return ("%s｜扩展 %s / 生成 %s / 解深度 %s / 命中=%s"
            % (tree["algorithm"], m.get("expanded"), m.get("generated"),
               m.get("depth"), m.get("found")))


def _svg_wrap(inner, width, height):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d" font-family="%s">%s</svg>'
            % (width, height, width, height, _FONT, inner))


def render_svg(tree):
    """单棵树 → 完整 SVG 字符串。tree 可为 TreeRecorder 或 to_dict() 的 dict。"""
    tree = tree.to_dict() if isinstance(tree, TreeRecorder) else tree
    inner, w, h = _panel(tree)
    return _svg_wrap(inner, w, h)


def render_side_by_side(trees, gap=18):
    """并排多棵树（用于「盲搜 vs 启发式」对照案例）。"""
    panels = []
    for t in trees:
        t = t.to_dict() if isinstance(t, TreeRecorder) else t
        panels.append(_panel(t))
    total_w = sum(p[1] for p in panels) + gap * (len(panels) - 1)
    total_h = max(p[2] for p in panels)
    out = ['<rect x="0" y="0" width="%d" height="%d" fill="#eef2f7"/>'
           % (total_w, total_h)]
    x = 0
    for frag, w, _h in panels:
        out.append('<g transform="translate(%d,0)">%s</g>' % (x, frag))
        x += w + gap
    return _svg_wrap("".join(out), total_w, total_h)


def render_stacked(trees, gap=44):
    """上下叠放多棵树（用于「盲搜 vs 启发式」对照，避免横向过宽压成一条）。"""
    panels = []
    for t in trees:
        t = t.to_dict() if isinstance(t, TreeRecorder) else t
        panels.append(_panel(t))
    total_w = max(p[1] for p in panels)
    total_h = sum(p[2] for p in panels) + gap * (len(panels) - 1)
    out = ['<rect x="0" y="0" width="%d" height="%d" fill="#eef2f7"/>'
           % (total_w, total_h)]
    y = 0
    for _frag, _w, h in panels:
        out.append('<g transform="translate(0,%d)">%s</g>' % (y, _frag))
        y += h + gap
    return _svg_wrap("".join(out), total_w, total_h)


def write_svg(path, svg):
    """把 SVG 写成 UTF-8 文件（不生成日志/报告/编译产物）。"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        fh.write(svg)
    return path


# --------------------------------------------------------------------------
# 3. 失败案例对照图（路径级，不是搜索树）
# --------------------------------------------------------------------------
def render_path_compare_svg(cases, title="失败案例：同一评估器对干净链与异常链的对照"):
    """cases = [{title, path, credibility, conflict, ignorance, verdict, bad}]。"""
    row_h, width = 132, 1000
    height = 88 + row_h * len(cases) + 30
    out = ['<rect width="%d" height="%d" rx="10" fill="%s"/>' % (width, height, _BG),
           '<text x="26" y="34" font-size="17" font-weight="700" fill="%s" '
           'font-family="%s">%s</text>' % (_INK, _FONT, _esc(title)),
           '<text x="26" y="56" font-size="12" fill="%s" font-family="%s">'
           '可信度 = D-S 融合后 BetP(GOOD)；绿框=判对，红框=高置信误判（假稳）</text>'
           % (_MUTED, _FONT)]
    for i, c in enumerate(cases):
        y = 76 + i * row_h
        color = "#e94560" if c.get("bad") else "#22c55e"
        out.append('<rect x="20" y="%d" width="%d" height="%d" rx="9" '
                   'fill="#ffffff" stroke="%s" stroke-width="1.6"/>'
                   % (y, width - 40, row_h - 12, color))
        out.append('<text x="34" y="%d" font-size="13" font-weight="700" fill="%s" '
                   'font-family="%s">%s</text>'
                   % (y + 22, color, _FONT, _esc(c["title"])))
        # 链
        chain = [c["path"][0][0]] + [t[2] for t in c["path"]]
        x = 34
        for j, ent in enumerate(chain):
            out.append('<rect x="%d" y="%d" width="88" height="30" rx="6" '
                       'fill="#eef2ff" stroke="#c7d2fe"/>' % (x, y + 34))
            out.append('<text x="%d" y="%d" font-size="11" fill="#312e81" '
                       'font-family="%s" text-anchor="middle">%s</text>'
                       % (x + 44, y + 54, _FONT, _esc(_short(ent, 8))))
            if j < len(chain) - 1:
                rel = c["path"][j][1]
                out.append('<text x="%d" y="%d" font-size="10" fill="%s" '
                           'font-family="%s" text-anchor="middle">%s→</text>'
                           % (x + 100, y + 54, _MUTED, _FONT, _esc(rel)))
            x += 112
        # 分数条
        cred = float(c.get("credibility", 0))
        bx = 640
        out.append('<text x="%d" y="%d" font-size="11" fill="%s" font-family="%s">'
                   '可信度 %.3f</text>' % (bx, y + 40, _INK, _FONT, cred))
        out.append('<rect x="%d" y="%d" width="260" height="12" rx="6" fill="#e2e8f0"/>'
                   % (bx, y + 48))
        out.append('<rect x="%d" y="%d" width="%.1f" height="12" rx="6" fill="%s"/>'
                   % (bx, y + 48, 260 * cred, color))
        out.append('<text x="%d" y="%d" font-size="11" fill="%s" font-family="%s">'
                   '冲突 %.3f ｜ 未知 %.3f</text>'
                   % (bx, y + 80, _MUTED, _FONT,
                      float(c.get("conflict", 0)), float(c.get("ignorance", 0))))
        out.append('<text x="%d" y="%d" font-size="11.5" fill="%s" font-family="%s">'
                   '%s</text>' % (bx, y + 100, _INK, _FONT, _esc(c.get("verdict", ""))))
    return _svg_wrap("".join(out), width, height)
