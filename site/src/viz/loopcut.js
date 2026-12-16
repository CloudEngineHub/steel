// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/* What you declare: a four-bar as a spanning tree plus a loop closure, cut at a hinge or through a link. Static. */
SteelViz.register("loopcut", (root, lib) => {
  const { css, el, text } = lib;
  const f = lib.frame(root, `<svg class="vizsvg" viewBox="0 0 640 292" role="img" aria-label="Three views of one four-bar: intact; cut at a hinge into a spanning tree plus a REVOLUTE closure; and cut through the coupler into a primary and a shadow link welded by a FIXED closure."></svg>`);
  const svg = f.querySelector("svg");
  const a = 1.0, b = 2.6, c = 2.1, d = 2.8, S = 40;
  const th = (70 * Math.PI) / 180;
  const B = [a * Math.cos(th), a * Math.sin(th)];
  const C = (() => {
    const dx = d - B[0], dy = -B[1], L = Math.hypot(dx, dy), x = (b * b - c * c + L * L) / (2 * L), h = Math.sqrt(b * b - x * x);
    return [B[0] + (x * dx - h * dy) / L, B[1] + (x * dy + h * dx) / L];
  })();

  function draw() {
    svg.innerHTML = "";
    const fg = css("--fg"), muted = css("--muted"), tree = css("--series-1"), shadow = css("--series-4"), hot = css("--hot"), ghost = css("--static");
    const body = { "font-family": css("--body"), "font-size": 12, fill: fg };
    const bar = (to, p, q, color, w) => svg.appendChild(el("line", { x1: to(p)[0], y1: to(p)[1], x2: to(q)[0], y2: to(q)[1], stroke: color, "stroke-width": w || 6, "stroke-linecap": "round" }));
    const pin = (to, p, stroke, r) => svg.appendChild(el("circle", { cx: to(p)[0], cy: to(p)[1], r: r || 4.5, fill: css("--bg"), stroke: stroke || fg, "stroke-width": 1.8 }));
    const ground = (to) => {
      const [x0, y0] = to([-0.4, 0]), [x1] = to([d + 0.4, 0]), y = y0 + 9;
      svg.appendChild(el("line", { x1: x0, x2: x1, y1: y, y2: y, stroke: ghost, "stroke-width": 1.4 }));
      for (let x = x0 + 8; x < x1; x += 10) svg.appendChild(el("line", { x1: x, x2: x - 6, y1: y, y2: y + 6, stroke: ghost }));
      [[0, 0], [d, 0]].forEach((q) => { const [px, py] = to(q); svg.appendChild(el("path", { d: `M${px - 6} ${y} L${px} ${py} L${px + 6} ${y}`, fill: "none", stroke: ghost, "stroke-width": 1.4 })); });
    };
    const head = (x, k, sub1, sub2) => { text(svg, x, 20, k, { fill: muted, "letter-spacing": ".07em" }); text(svg, x, 38, sub1, body); text(svg, x, 53, sub2, body); };
    const foot = (x, l1, l2, color) => { text(svg, x, 246, l1, { fill: color || muted, "font-size": 10.5 }); if (l2) text(svg, x, 260, l2, { fill: color || muted, "font-size": 10.5 }); };
    const at = (ox, oy) => (q) => [ox + q[0] * S, oy - q[1] * S];

    // 1. Intact: four hinges and the ground as the fourth link.
    const P1 = at(40, 212);
    head(14, "INTACT", "four hinges,", "one degree of freedom");
    ground(P1);
    bar(P1, [0, 0], B, tree); bar(P1, B, C, tree); bar(P1, [d, 0], C, tree);
    [[0, 0], B, C, [d, 0]].forEach((q) => pin(P1, q));
    foot(14, "ground: the fourth link");

    // 2. Cut at a hinge: the tree is the crank and coupler from one pivot and the rocker from the other.
    //    The closing hinge is a REVOLUTE joint left out of add_articulation. Its two halves are drawn pulled apart.
    const P2 = at(254, 212);
    head(228, "CUT AT A HINGE", "a spanning tree,", "plus a REVOLUTE closure");
    ground(P2);
    const phi = Math.atan2(C[1], C[0] - d) - 0.26, C2 = [d + c * Math.cos(phi), c * Math.sin(phi)];
    bar(P2, [0, 0], B, tree); bar(P2, B, C, tree); bar(P2, [d, 0], C2, tree);
    pin(P2, [0, 0]); pin(P2, B); pin(P2, [d, 0]);
    const q1 = P2(C), q2 = P2(C2);
    svg.appendChild(el("line", { x1: q1[0], y1: q1[1], x2: q2[0], y2: q2[1], stroke: hot, "stroke-width": 2, "stroke-dasharray": "3 3" }));
    pin(P2, C, hot, 4); pin(P2, C2, hot, 4);
    foot(228, "closure: its rows pull", "the two frames together", hot);

    // 3. Cut through a link: the coupler becomes a primary (crank side) and a shadow (rocker side) that share its mass.
    //    Every hinge is a tree joint; a FIXED closure welds the shadow to the primary.
    const P3 = at(468, 212);
    head(442, "CUT THROUGH A LINK", "every hinge a tree joint,", "plus a FIXED closure");
    ground(P3);
    const pb = P3(B), pc = P3(C), ux = (pc[0] - pb[0]) / Math.hypot(pc[0] - pb[0], pc[1] - pb[1]), uy = (pc[1] - pb[1]) / Math.hypot(pc[0] - pb[0], pc[1] - pb[1]);
    const nx = uy, ny = -ux, o = 4.5;
    svg.appendChild(el("line", { x1: pb[0], y1: pb[1], x2: pc[0], y2: pc[1], stroke: css("--hot-fill"), "stroke-width": 24, "stroke-linecap": "round", opacity: 0.18 }));
    bar(P3, [0, 0], B, tree); bar(P3, [d, 0], C, tree);
    svg.appendChild(el("line", { x1: pb[0] + nx * o, y1: pb[1] + ny * o, x2: pc[0] + nx * o, y2: pc[1] + ny * o, stroke: tree, "stroke-width": 5, "stroke-linecap": "round" }));
    svg.appendChild(el("line", { x1: pb[0] - nx * o, y1: pb[1] - ny * o, x2: pc[0] - nx * o, y2: pc[1] - ny * o, stroke: shadow, "stroke-width": 5, "stroke-linecap": "round" }));
    [[0, 0], B, C, [d, 0]].forEach((q) => pin(P3, q));
    foot(442, "weld: the coupler's two", "halves move as one body", hot);

    [214, 428].forEach((x) => svg.appendChild(el("line", { x1: x, x2: x, y1: 10, y2: 262, stroke: css("--rule") })));
    // Legend.
    const ly2 = 286;
    svg.appendChild(el("line", { x1: 14, x2: 36, y1: ly2 - 4, y2: ly2 - 4, stroke: tree, "stroke-width": 5, "stroke-linecap": "round" }));
    text(svg, 42, ly2, "tree link");
    svg.appendChild(el("line", { x1: 120, x2: 142, y1: ly2 - 4, y2: ly2 - 4, stroke: shadow, "stroke-width": 5, "stroke-linecap": "round" }));
    text(svg, 148, ly2, "shadow half");
    svg.appendChild(el("circle", { cx: 250, cy: ly2 - 4, r: 4.5, fill: css("--bg"), stroke: fg, "stroke-width": 1.8 }));
    text(svg, 260, ly2, "tree joint");
    svg.appendChild(el("line", { x1: 350, x2: 372, y1: ly2 - 4, y2: ly2 - 4, stroke: hot, "stroke-width": 2, "stroke-dasharray": "3 3" }));
    text(svg, 378, ly2, "closure");
    svg.appendChild(el("line", { x1: 450, x2: 470, y1: ly2 - 4, y2: ly2 - 4, stroke: css("--hot-fill"), "stroke-width": 14, "stroke-linecap": "round", opacity: 0.18 }));
    text(svg, 480, ly2, "FIXED closure (weld)");
  }
  lib.onTheme(draw);
  draw();
});
