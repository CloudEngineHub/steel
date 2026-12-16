// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/* Closure types and their rows: which relative motions of the two anchor frames a BALL, REVOLUTE or FIXED closure
   removes. Schematic: arrows along the anchor frame's axes; Steel builds each row group in its eigenbasis, which
   spans the same directions. */
SteelViz.register("looprows", (root, lib) => {
  const { css, el, text } = lib;
  const f = lib.frame(root, `
    <div class="vizbar"><span class="seg" data-role="type"><button type="button" class="on" data-v="BALL">BALL</button><button type="button" data-v="REVOLUTE">REVOLUTE</button><button type="button" data-v="FIXED">FIXED (weld)</button></span></div>
    <svg class="vizsvg" viewBox="0 0 640 250" role="img"></svg>
    <p class="readout" aria-live="polite"></p>`);
  const svg = f.querySelector("svg"), out = f.querySelector(".readout");
  const TYPES = {
    BALL: { rot: [false, false, false], rows: [["3 point rows", ["pin the two anchors together"]]], free: "all three relative rotations", t: "A BALL closure pins two points together. The bodies keep every relative rotation, as at a spherical joint." },
    REVOLUTE: { rot: [true, true, false], hinge: true, rows: [["3 point rows", ["pin the two anchors together"]], ["2 hinge-axis rows", ["keep the child's hinge axis", "on the parent's hinge line"]]], free: "rotation about the hinge axis", t: "A REVOLUTE closure adds two rows that stop the child's hinge axis from tilting off the parent's. Rotation about the axis stays free. Its limits, drives, damping and armature are ignored: a closure has no coordinate." },
    FIXED: { rot: [true, true, true], rows: [["3 point rows", ["pin the two anchors together"]], ["3 rotation rows", ["hold the frames' relative", "rotation at zero"]]], free: "nothing", t: "A FIXED closure (a weld) adds three rotation rows, so the two frames move as one body. Releasing it at run time is a write to joint_enabled." },
  };
  let type = "BALL";
  // Oblique projection of the anchor frame: x to the lower right, y to the lower left, z up.
  const O = [196, 128], s = 92;
  const P = (v) => [O[0] + s * (v[0] - v[1]) * 0.866, O[1] + s * (v[0] + v[1]) * 0.5 - s * v[2]];
  const AX = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], NAMES = ["x", "y", "z"];

  function arrow(p, q, color, width, dash) {
    const a = P(p), b = P(q), ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    const g = el("g", {});
    g.appendChild(el("line", Object.assign({ x1: a[0], y1: a[1], x2: b[0] - 6 * Math.cos(ang), y2: b[1] - 6 * Math.sin(ang), stroke: color, "stroke-width": width }, dash ? { "stroke-dasharray": dash } : {})));
    g.appendChild(el("path", { d: `M${b[0]},${b[1]} L${b[0] - 9 * Math.cos(ang - 0.4)},${b[1] - 9 * Math.sin(ang - 0.4)} L${b[0] - 9 * Math.cos(ang + 0.4)},${b[1] - 9 * Math.sin(ang + 0.4)} Z`, fill: color }));
    svg.appendChild(g);
  }
  // A rotation arc about axis k, drawn around a point along it.
  function spin(k, color, dash) {
    const u = AX[(k + 1) % 3], v = AX[(k + 2) % 3], c = AX[k].map((x) => x * 0.55), r = 0.17;
    const pts = [];
    for (let i = 0; i <= 28; i++) { const t = -0.4 + (i / 28) * 1.6 * Math.PI; pts.push(P(c.map((x, j) => x + r * (Math.cos(t) * u[j] + Math.sin(t) * v[j])))); }
    svg.appendChild(el("path", Object.assign({ d: "M" + pts.map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join("L"), fill: "none", stroke: color, "stroke-width": 2 }, dash ? { "stroke-dasharray": dash } : {})));
    const a = pts[pts.length - 2], b = pts[pts.length - 1], ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    svg.appendChild(el("path", { d: `M${b[0] + 4 * Math.cos(ang)},${b[1] + 4 * Math.sin(ang)} L${b[0] - 6 * Math.cos(ang - 0.5)},${b[1] - 6 * Math.sin(ang - 0.5)} L${b[0] - 6 * Math.cos(ang + 0.5)},${b[1] - 6 * Math.sin(ang + 0.5)} Z`, fill: color }));
  }

  function draw() {
    svg.innerHTML = "";
    const T = TYPES[type], fg = css("--fg"), muted = css("--muted"), hot = css("--hot"), free = css("--static");
    svg.setAttribute("aria-label", `${type} closure: ${T.rows.map((r) => r[0]).join(" and ")}; free: ${T.free}.`);
    // Parent and child bodies meeting at the anchor.
    const pa = P([-1.15, 0, -0.62]), ch = P([0, -1.15, -0.62]), o = P([0, 0, 0]);
    svg.appendChild(el("line", { x1: pa[0], y1: pa[1], x2: o[0], y2: o[1], stroke: css("--series-1"), "stroke-width": 12, "stroke-linecap": "round", opacity: 0.55 }));
    svg.appendChild(el("line", { x1: ch[0], y1: ch[1], x2: o[0], y2: o[1], stroke: css("--series-4"), "stroke-width": 12, "stroke-linecap": "round", opacity: 0.55 }));
    text(svg, pa[0], pa[1] - 14, "parent", { "text-anchor": "middle" });
    text(svg, ch[0], ch[1] - 14, "child", { "text-anchor": "middle" });
    if (T.hinge) {
      const h0 = P([0, 0, -0.9]), h1 = P([0, 0, 1.25]);
      svg.appendChild(el("line", { x1: h0[0], y1: h0[1], x2: h1[0], y2: h1[1], stroke: fg, "stroke-width": 1.2, "stroke-dasharray": "6 4" }));
      text(svg, h1[0] + 8, h1[1] + 4, "hinge axis", { fill: fg });
    }
    // Point rows: every closure type pins the anchors together.
    AX.forEach((ax, k) => {
      arrow([0, 0, 0], ax.map((x) => x * 0.95), hot, 2.6);
      const lp = P(ax.map((x) => x * 0.95));
      text(svg, lp[0] + [-4, -12, 10][k], lp[1] + [16, 16, 4][k], NAMES[k], { fill: hot });
    });
    T.rot.forEach((on, k) => spin(k, on ? hot : free, on ? null : "4 3"));
    svg.appendChild(el("circle", { cx: o[0], cy: o[1], r: 5.5, fill: css("--hot-soft"), stroke: hot, "stroke-width": 2 }));

    // The rows, on the right.
    const x0 = 372;
    text(svg, x0, 30, `${type} CLOSURE`, { fill: muted, "letter-spacing": ".07em" });
    const n = T.rows.reduce((acc, r) => acc + +r[0][0], 0);
    text(svg, x0, 52, `${n} rows`, { fill: fg, "font-family": css("--body"), "font-size": 15, "font-weight": 600 });
    let y = 82;
    T.rows.forEach(([name, what]) => {
      svg.appendChild(el("rect", { x: x0, y: y - 12, width: 10, height: 10, rx: 2, fill: hot }));
      text(svg, x0 + 18, y - 3, name, { fill: fg });
      what.forEach((line, i) => text(svg, x0 + 18, y + 12 + 13 * i, line, { "font-size": 10.5 }));
      y += 26 + 13 * what.length;
    });
    svg.appendChild(el("rect", { x: x0, y: y - 12, width: 10, height: 10, rx: 2, fill: "none", stroke: free, "stroke-dasharray": "3 2" }));
    text(svg, x0 + 18, y - 3, "free", { fill: fg });
    text(svg, x0 + 18, y + 12, T.free, { "font-size": 10.5 });
    text(svg, 14, 240, "solid: a relative motion the closure removes · dashed: a motion it leaves free", { "font-size": 10.5 });
    out.textContent = T.t;
  }
  lib.tabs(f.querySelector("[data-role=type]"), (v) => { type = v; draw(); });
  lib.onTheme(draw);
  draw();
});
