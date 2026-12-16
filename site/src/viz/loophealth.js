// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/* Measuring closure health: four ways a loop can be wrong, each on the same four-bar, with what to measure.
   Schematic: defects exaggerated; the travel inset is a sketch, not data. */
SteelViz.register("loophealth", (root, lib) => {
  const { css, el, text } = lib;
  const f = lib.frame(root, `<svg class="vizsvg" viewBox="0 0 640 404" role="img" aria-label="Four panels on one four-bar: an open closure gap, a hinge-axis misalignment, the reaction wrench at a tree joint, and a mechanism stuck near a dead centre whose travel falls short of a reference."></svg>`);
  const svg = f.querySelector("svg");
  const a = 1.0, b = 2.6, c = 2.1, d = 2.8, S = 30;
  function pose(th) {
    const B = [a * Math.cos(th), a * Math.sin(th)], dx = d - B[0], dy = -B[1], L = Math.hypot(dx, dy);
    const x = (b * b - c * c + L * L) / (2 * L), h = Math.sqrt(Math.max(b * b - x * x, 0));
    return { B, C: [B[0] + (x * dx - h * dy) / L, B[1] + (x * dy + h * dx) / L] };
  }
  // The crank angle where crank and coupler line up: the rocker's dead centre, a near-singular pose.
  let thDead = 0, best = 1;
  for (let k = 0; k < 720; k++) {
    const th = (k / 720) * 2 * Math.PI, p = pose(th), u = [p.B[0], p.B[1]], v = [p.C[0] - p.B[0], p.C[1] - p.B[1]];
    const s = Math.abs(u[0] * v[1] - u[1] * v[0]) / Math.hypot(...v);
    if (u[0] * v[0] + u[1] * v[1] > 0 && s < best) { best = s; thDead = th; }
  }

  function draw() {
    svg.innerHTML = "";
    const fg = css("--fg"), muted = css("--muted"), link = css("--series-1"), hot = css("--hot"), warn = css("--series-3"), ghost = css("--static");
    const bar = (to, p, q, color, w) => svg.appendChild(el("line", { x1: to(p)[0], y1: to(p)[1], x2: to(q)[0], y2: to(q)[1], stroke: color || link, "stroke-width": w || 5, "stroke-linecap": "round" }));
    const pin = (to, p, stroke, r) => svg.appendChild(el("circle", { cx: to(p)[0], cy: to(p)[1], r: r || 4, fill: css("--bg"), stroke: stroke || fg, "stroke-width": 1.6 }));
    const ground = (to) => { const [x0, y0] = to([-0.4, 0]), [x1] = to([d + 0.4, 0]); svg.appendChild(el("line", { x1: x0, x2: x1, y1: y0 + 7, y2: y0 + 7, stroke: ghost, "stroke-width": 1.4 })); };
    const arrowTo = (x1, y1, x2, y2, color, w) => {
      const ang = Math.atan2(y2 - y1, x2 - x1);
      svg.appendChild(el("line", { x1, y1, x2: x2 - 5 * Math.cos(ang), y2: y2 - 5 * Math.sin(ang), stroke: color, "stroke-width": w || 2 }));
      svg.appendChild(el("path", { d: `M${x2},${y2} l${-9 * Math.cos(ang - 0.4)},${-9 * Math.sin(ang - 0.4)} l${9 * Math.cos(ang - 0.4) - 9 * Math.cos(ang + 0.4)},${9 * Math.sin(ang - 0.4) - 9 * Math.sin(ang + 0.4)} Z`, fill: color }));
    };
    const panelText = (x, y, k, title, lines, pass) => {
      text(svg, x, y, k, { fill: muted, "letter-spacing": ".07em", "font-size": 10.5 });
      text(svg, x, y + 18, title, { fill: fg, "font-family": css("--body"), "font-size": 12.5, "font-weight": 600 });
      lines.forEach((l, i) => text(svg, x, y + 38 + 14 * i, l, { fill: fg, "font-size": 10.5 }));
      pass.forEach((l, i) => text(svg, x, y + 46 + 14 * lines.length + 13 * i, l, { "font-family": css("--body"), "font-size": 11 }));
    };
    const P = pose((70 * Math.PI) / 180);
    const at = (ox, oy) => (q) => [ox + q[0] * S, oy - q[1] * S];

    // 1. Gap: the two halves of the closing hinge apart.
    const A1 = at(24, 150);
    ground(A1);
    const C1 = [P.C[0] + 0.22, P.C[1] - 0.12];
    bar(A1, [0, 0], P.B); bar(A1, P.B, P.C); bar(A1, [d, 0], C1);
    pin(A1, [0, 0]); pin(A1, P.B); pin(A1, [d, 0]); pin(A1, P.C, warn, 3.5); pin(A1, C1, warn, 3.5);
    const g0 = A1(P.C), g1 = A1(C1);
    svg.appendChild(el("line", { x1: g0[0], y1: g0[1] - 12, x2: g1[0], y2: g1[1] - 12, stroke: warn, "stroke-width": 1.2 }));
    text(svg, (g0[0] + g1[0]) / 2, g0[1] - 18, "gap", { fill: warn, "text-anchor": "middle" });
    panelText(140, 34, "CLOSED?", "Point gap", ["closure_residuals(): gap", "shelf trial: loop_gap_max_m"], ["peak and mean over every", "closure, world and frame"]);

    // 2. Hinge-axis error: the child's hinge axis tilted off the parent's hinge line (drawn in an oblique view).
    const ox2 = 392, oy2 = 124;
    svg.appendChild(el("line", { x1: ox2 - 50, y1: oy2 + 26, x2: ox2, y2: oy2, stroke: link, "stroke-width": 8, "stroke-linecap": "round" }));
    svg.appendChild(el("line", { x1: ox2 + 50, y1: oy2 + 26, x2: ox2, y2: oy2, stroke: css("--series-4"), "stroke-width": 8, "stroke-linecap": "round" }));
    svg.appendChild(el("line", { x1: ox2, y1: oy2 + 48, x2: ox2, y2: oy2 - 62, stroke: fg, "stroke-width": 1.4, "stroke-dasharray": "5 3" }));
    svg.appendChild(el("line", { x1: ox2 - 11, y1: oy2 + 46, x2: ox2 + 15, y2: oy2 - 60, stroke: warn, "stroke-width": 1.6 }));
    svg.appendChild(el("path", { d: `M${ox2},${oy2 - 40} A40 40 0 0 1 ${ox2 + 9.5},${oy2 - 39}`, fill: "none", stroke: warn, "stroke-width": 1.4 }));
    text(svg, ox2 + 8, oy2 + 60, "parent axis", { "font-size": 10 });
    text(svg, ox2 + 14, oy2 - 28, "child axis", { fill: warn, "font-size": 10 });
    svg.appendChild(el("circle", { cx: ox2, cy: oy2, r: 4, fill: css("--bg"), stroke: fg, "stroke-width": 1.6 }));
    panelText(462, 34, "ALIGNED?", "Hinge-axis error", ["axis_error [rad], hinge", "rotation_error, weld"], ["axes meant to be parallel", "should be exact copies"]);

    svg.appendChild(el("line", { x1: 20, x2: 620, y1: 196, y2: 196, stroke: css("--rule") }));
    svg.appendChild(el("line", { x1: 320, x2: 320, y1: 18, y2: 374, stroke: css("--rule") }));

    // 3. Joint reaction forces: body_parent_f is the wrench through each body's inbound tree joint, here the
    //    coupler's joint at B. Closure impulses enter that wrench; the closing hinge has no reading of its own.
    const A3 = at(24, 340);
    ground(A3);
    bar(A3, [0, 0], P.B); bar(A3, P.B, P.C); bar(A3, [d, 0], P.C);
    pin(A3, [0, 0]); pin(A3, [d, 0]); pin(A3, P.C); pin(A3, P.B, hot, 5);
    const q3 = A3(P.B);
    arrowTo(q3[0] - 3, q3[1] - 5, q3[0] - 15, q3[1] - 30, hot, 2.2);
    text(svg, q3[0] - 16, q3[1] - 38, "joint wrench", { fill: hot, "font-size": 10 });
    panelText(140, 224, "RIGHT FORCES?", "Joint reaction forces", ["body_parent_f: wrench at", "each body's inbound joint"], ["closure impulses included;", "no per-closure reaction"]);

    // 4. Stuck: near the dead centre the loop holds its gap but stops moving. Inset: travel against a reference.
    const A4 = at(334, 340), D4 = pose(thDead + 0.05);
    ground(A4);
    bar(A4, [0, 0], D4.B); bar(A4, D4.B, D4.C); bar(A4, [d, 0], D4.C);
    pin(A4, [0, 0]); pin(A4, D4.B); pin(A4, [d, 0]); pin(A4, D4.C);
    const ix = 448, iy = 248, iw = 160, ih = 60;
    svg.appendChild(el("line", { x1: ix, x2: ix + iw, y1: iy + ih, y2: iy + ih, stroke: ghost }));
    svg.appendChild(el("line", { x1: ix, x2: ix, y1: iy, y2: iy + ih, stroke: ghost }));
    svg.appendChild(el("path", { d: `M${ix},${iy + ih} L${ix + iw},${iy + 4}`, fill: "none", stroke: hot, "stroke-width": 2 }));
    svg.appendChild(el("path", { d: `M${ix},${iy + ih} C${ix + 30},${iy + ih - 14} ${ix + 50},${iy + ih - 16} ${ix + iw},${iy + ih - 17}`, fill: "none", stroke: warn, "stroke-width": 2 }));
    text(svg, ix + iw, iy - 2, "reference", { fill: hot, "text-anchor": "end", "font-size": 10 });
    text(svg, ix + iw, iy + ih - 22, "run", { fill: warn, "text-anchor": "end", "font-size": 10 });
    text(svg, ix + 4, iy + ih + 12, "output travel (sketch)", { "font-size": 9.5 });
    text(svg, 334, 224, "STILL MOVING?", { fill: muted, "letter-spacing": ".07em", "font-size": 10.5 });
    text(svg, 334, 242, "Jam check", { fill: fg, "font-family": css("--body"), "font-size": 12.5, "font-weight": 600 });
    text(svg, 334, 360, "a small gap can hide a jam: compare the", { "font-family": css("--body"), "font-size": 11 });
    text(svg, 334, 374, "travel with a run at more substeps", { "font-family": css("--body"), "font-size": 11 });

    text(svg, 20, 398, "Not drawn: momentum drift (floating, zero gravity, no contacts or drives).", { "font-size": 10.5 });
  }
  lib.onTheme(draw);
  draw();
});
