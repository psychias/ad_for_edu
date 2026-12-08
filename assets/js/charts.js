/* Charts drawn from the tables that follow them, so a chart can never disagree with its table.
   They are decoration for sighted readers (aria-hidden); the table is the content. Shapes and
   labels carry the meaning, never colour alone, and all colours come from the theme. */
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";

  function svg(tag, attrs, text) {
    var node = document.createElementNS(NS, tag);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function rows(id) {
    var table = document.getElementById(id);
    if (!table) return [];
    return Array.prototype.map.call(table.tBodies[0].rows, function (tr) {
      return Array.prototype.map.call(tr.cells, function (cell) { return cell.textContent.trim(); });
    });
  }
  function canvas(host, width, height) {
    host.textContent = "";
    var root = svg("svg", { viewBox: "0 0 " + width + " " + height, role: "presentation", focusable: "false" });
    host.appendChild(root);
    return root;
  }
  function scale(d0, d1, r0, r1) { return function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); }; }

  /* 1. Coverage against accuracy, one labelled point per scorer. */
  function validity() {
    var host = document.getElementById("chart-validity"), data = rows("t-validity");
    if (!host || !data.length) return;
    var W = 880, H = 430, root = canvas(host, W, H);
    var x = scale(20, 100, 90, W - 150), y = scale(55, 95, H - 60, 40);
    [60, 70, 80, 90].forEach(function (v) {
      root.appendChild(svg("line", { class: "grid", x1: x(20), x2: x(100), y1: y(v), y2: y(v) }));
      root.appendChild(svg("text", { class: "muted", x: x(20) - 12, y: y(v) + 5, "text-anchor": "end", "font-size": 15 }, v + "%"));
    });
    [20, 40, 60, 80, 100].forEach(function (v) {
      root.appendChild(svg("text", { class: "muted", x: x(v), y: H - 34, "text-anchor": "middle", "font-size": 15 }, v + "%"));
    });
    root.appendChild(svg("path", { class: "axis", d: "M" + x(20) + " " + y(95) + "V" + y(55) + "H" + x(100) }));
    root.appendChild(svg("text", { x: x(60), y: H - 8, "text-anchor": "middle", "font-size": 16 }, "Pairs decided"));
    root.appendChild(svg("text", { x: x(20), y: 18, "font-size": 16 }, "Correct on decided pairs"));
    var cascade = [];
    data.forEach(function (row) {
      var cx = x(parseFloat(row[1])), cy = y(parseFloat(row[2])), rubric = /rubric/i.test(row[0]);
      if (rubric) cascade.push([cx, cy]);
      root.appendChild(rubric
        ? svg("circle", { class: "solid", cx: cx, cy: cy, r: 9 })
        : svg("rect", { class: "hollow", x: cx - 8, y: cy - 8, width: 16, height: 16 }));
      var short = row[0].replace("AD4Edu-Eval, ", "").replace("AD4Edu-Eval rubric, alone", "Rubric alone").replace("Rubric, plus category scores as tie-break", "plus tie-break").replace("Rubric, full cascade", "full cascade").replace("chrF against the references", "chrF");
      var place = /alone/.test(short) ? [-14, -14, "end"] : /tie-break/.test(short) ? [0, -18, "middle"]
        : /cascade/.test(short) ? [16, 6, "start"] : /chrF/.test(short) ? [-16, 26, "end"] : [16, 6, "start"];
      root.appendChild(svg("text", { x: cx + place[0], y: cy + place[1], "text-anchor": place[2], "font-size": 15, "font-weight": rubric ? 700 : 400 }, short + " " + row[2]));
    });
    if (cascade.length > 1) {
      root.insertBefore(svg("path", { class: "link", d: "M" + cascade.map(function (p) { return p.join(" "); }).join("L") }), root.querySelector("circle"));
    }
    var lx = x(22), ly = y(66);
    root.appendChild(svg("circle", { class: "solid", cx: lx + 8, cy: ly, r: 8 }));
    root.appendChild(svg("text", { x: lx + 26, y: ly + 5, "font-size": 15 }, "rubric judge, three stages"));
    root.appendChild(svg("rect", { class: "hollow", x: lx, y: ly + 20, width: 16, height: 16 }));
    root.appendChild(svg("text", { x: lx + 26, y: ly + 33, "font-size": 15 }, "other scorers"));
  }

  /* 2. One row per model: compliance after fine-tuning (solid) and after post-training (hollow). */
  function systems() {
    var host = document.getElementById("chart-systems");
    var data = rows("t-systems").filter(function (row) { return /^\d/.test(row[2]); });
    if (!host || !data.length) return;
    var W = 880, step = 34, top = 56, H = top + data.length * step + 40, root = canvas(host, W, H);
    var x = scale(0.6, 0.9, 300, W - 40);
    [0.6, 0.7, 0.8, 0.9].forEach(function (v) {
      root.appendChild(svg("line", { class: "grid", x1: x(v), x2: x(v), y1: top - 12, y2: H - 34 }));
      root.appendChild(svg("text", { class: "muted", x: x(v), y: H - 10, "text-anchor": "middle", "font-size": 15 }, v.toFixed(1)));
    });
    root.appendChild(svg("circle", { class: "solid", cx: 300, cy: 20, r: 8 }));
    root.appendChild(svg("text", { x: 316, y: 25, "font-size": 15 }, "after fine-tuning"));
    root.appendChild(svg("circle", { class: "hollow", cx: 480, cy: 20, r: 7 }));
    root.appendChild(svg("text", { x: 496, y: 25, "font-size": 15 }, "after preference post-training"));
    data.forEach(function (row, i) {
      var y = top + i * step, a = x(parseFloat(row[1])), b = x(parseFloat(row[2]));
      root.appendChild(svg("text", { x: 0, y: y + 5, "font-size": 15 }, row[0]));
      root.appendChild(svg("line", { class: "link", x1: a, x2: b, y1: y, y2: y }));
      root.appendChild(svg("circle", { class: "solid", cx: a, cy: y, r: 8 }));
      root.appendChild(svg("circle", { class: "hollow", cx: b, cy: y, r: 7 }));
    });
  }

  /* 3. Per category, how often each of the four raters chose the compliant description. */
  function raters() {
    var host = document.getElementById("chart-raters");
    var data = rows("t-per-rater").filter(function (row) { return !/^all/i.test(row[0]); });
    if (!host || !data.length) return;
    var W = 880, step = 46, top = 50, H = top + data.length * step + 40, root = canvas(host, W, H);
    var x = scale(0, 100, 190, W - 40);
    [0, 25, 50, 75, 100].forEach(function (v) {
      root.appendChild(svg("line", { class: v === 50 ? "ref" : "grid", x1: x(v), x2: x(v), y1: top - 16, y2: H - 34 }));
      root.appendChild(svg("text", { class: "muted", x: x(v), y: H - 10, "text-anchor": "middle", "font-size": 15 }, v + "%"));
    });
    root.appendChild(svg("text", { x: x(50) - 8, y: 20, "text-anchor": "end", "font-size": 15 }, "no preference: 50%"));
    root.appendChild(svg("text", { x: x(100), y: 20, "text-anchor": "end", "font-size": 15 }, "chose the compliant one →"));
    data.forEach(function (row, i) {
      var y = top + i * step, values = row.slice(1).map(parseFloat);
      var low = Math.min.apply(null, values), high = Math.max.apply(null, values);
      root.appendChild(svg("text", { x: 0, y: y + 5, "font-size": 16, "font-weight": 700 }, row[0]));
      root.appendChild(svg("line", { class: "link", x1: x(low), x2: x(high), y1: y, y2: y }));
      values.forEach(function (v, r) {
        // Raters with the same value would hide each other, so they are set side by side.
        var same = values.filter(function (o) { return Math.abs(o - v) < 1.6; }).length;
        var before = values.slice(0, r).filter(function (o) { return Math.abs(o - v) < 1.6; }).length;
        var cx = x(v) + (before - (same - 1) / 2) * 20;
        root.appendChild(svg("circle", { class: "hollow", cx: cx, cy: y, r: 11 }));
        root.appendChild(svg("text", { x: cx, y: y + 5, "text-anchor": "middle", "font-size": 13, "font-weight": 700 }, String(r + 1)));
      });
    });
  }

  function draw() { validity(); systems(); raters(); }
  draw();
})();
