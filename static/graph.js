// 渲染归结证明树（SVG）：拉取 /api/proof/<sid> 返回的节点+边（坐标已布局好）
(function () {
  var sid = window.__SID__;
  if (!sid) return;
  var box = document.getElementById("graph");
  if (!box) return;

  fetch("/api/proof/" + sid)
    .then(function (r) { return r.json(); })
    .then(function (data) { render(data); })
    .catch(function (e) { box.textContent = "证明树加载失败：" + e; });

  function nodeById(nodes, id) {
    for (var i = 0; i < nodes.length; i++) if (nodes[i].id === id) return nodes[i];
    return null;
  }

  function render(data) {
    var W = data.width || 780, H = data.height || 480;
    var NS = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", H);
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");

    // 边（父节点 → 子节点）
    (data.edges || []).forEach(function (e) {
      var a = nodeById(data.nodes, e.from);
      var b = nodeById(data.nodes, e.to);
      if (!a || !b) return;
      var line = document.createElementNS(NS, "line");
      line.setAttribute("x1", a.x); line.setAttribute("y1", a.y);
      line.setAttribute("x2", b.x); line.setAttribute("y2", b.y);
      line.setAttribute("stroke", "#5a6b86");
      line.setAttribute("stroke-width", "1.5");
      svg.appendChild(line);
    });

    // 节点（默认圆角矩形；空子句 □ 用红色边框突出）
    (data.nodes || []).forEach(function (n) {
      var isEmpty = n.is_empty;
      var g = document.createElementNS(NS, "g");
      var rect = document.createElementNS(NS, "rect");
      var label = n.label || n.name || "";
      var w = Math.max(120, label.length * 8 + 24);
      var h = 34;
      rect.setAttribute("x", n.x - w / 2);
      rect.setAttribute("y", n.y - h / 2);
      rect.setAttribute("width", w);
      rect.setAttribute("height", h);
      rect.setAttribute("rx", "10");
      rect.setAttribute("fill", isEmpty ? "#e94560" : "rgba(255,255,255,0.10)");
      rect.setAttribute("stroke", isEmpty ? "#fff" : "rgba(255,255,255,0.25)");
      rect.setAttribute("stroke-width", isEmpty ? "2.5" : "1");
      g.appendChild(rect);

      var t = document.createElementNS(NS, "text");
      t.setAttribute("x", n.x); t.setAttribute("y", n.y + 4);
      t.setAttribute("fill", isEmpty ? "#fff" : "#e8ecf5");
      t.setAttribute("font-size", "12");
      t.setAttribute("font-weight", isEmpty ? "700" : "500");
      t.setAttribute("text-anchor", "middle");
      t.textContent = label.length > 22 ? label.slice(0, 21) + "…" : label;
      g.appendChild(t);

      svg.appendChild(g);
    });

    box.appendChild(svg);
  }
})();
