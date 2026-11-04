// 渲染知识图谱子图（SVG）：拉取 /api/graph/<sid> 返回的节点+边
(function () {
  var sid = window.__SID__;
  if (!sid) return;
  var box = document.getElementById("graph");
  if (!box) return;

  fetch("/api/graph/" + sid)
    .then(function (r) { return r.json(); })
    .then(function (data) { render(data); })
    .catch(function (e) { box.textContent = "图谱加载失败：" + e; });

  function nodeById(nodes, id) {
    for (var i = 0; i < nodes.length; i++) if (nodes[i].id === id) return nodes[i];
    return null;
  }

  function render(data) {
    var W = 760, H = 480;
    var NS = "http://www.w3.org/2000/svg";
    var svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 " + W + " " + H);
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", H);
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");

    // 边 + 关系标签
    data.edges.forEach(function (e) {
      var a = nodeById(data.nodes, e.from);
      var b = nodeById(data.nodes, e.to);
      if (!a || !b) return;
      var line = document.createElementNS(NS, "line");
      line.setAttribute("x1", a.x); line.setAttribute("y1", a.y);
      line.setAttribute("x2", b.x); line.setAttribute("y2", b.y);
      line.setAttribute("stroke", e.color);
      line.setAttribute("stroke-width", "1.5");
      if (e.dashed) line.setAttribute("stroke-dasharray", "5,4");
      svg.appendChild(line);

      var mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      var txt = document.createElementNS(NS, "text");
      txt.setAttribute("x", mx); txt.setAttribute("y", my - 4);
      txt.setAttribute("fill", "#9aa7bd");
      txt.setAttribute("font-size", "10");
      txt.setAttribute("text-anchor", "middle");
      txt.textContent = e.label;
      svg.appendChild(txt);
    });

    // 节点
    data.nodes.forEach(function (n) {
      var isStudent = n.id.indexOf("学生_") === 0;
      var g = document.createElementNS(NS, "g");
      var rect = document.createElementNS(NS, "rect");
      var w = isStudent ? 96 : 116;
      var h = 34;
      rect.setAttribute("x", n.x - w / 2);
      rect.setAttribute("y", n.y - h / 2);
      rect.setAttribute("width", w);
      rect.setAttribute("height", h);
      rect.setAttribute("rx", "10");
      rect.setAttribute("fill", n.color);
      rect.setAttribute("opacity", isStudent ? "0.95" : "0.82");
      g.appendChild(rect);

      var t = document.createElementNS(NS, "text");
      t.setAttribute("x", n.x); t.setAttribute("y", n.y + 4);
      t.setAttribute("fill", "#fff");
      t.setAttribute("font-size", isStudent ? "14" : "12");
      t.setAttribute("font-weight", isStudent ? "700" : "400");
      t.setAttribute("text-anchor", "middle");
      t.textContent = n.label;
      g.appendChild(t);

      svg.appendChild(g);
    });

    box.appendChild(svg);
  }
})();
