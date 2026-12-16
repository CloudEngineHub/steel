// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/* Open chain against closed loop: the same three links with the last hinge open, then closed into a four-bar. */
SteelViz.register("loopchain", (root, lib) => {
  const { css, el, text } = lib;
  const f = lib.frame(root, `
    <div class="vizbar"><label>crank angle <output></output><input type="range" min="0" max="355" step="5" value="70"></label></div>
    <svg class="vizsvg" viewBox="0 0 640 300" role="img" aria-label="Left: crank, coupler and rocker with the last hinge open; each joint angle moves on its own. Right: the same links with the last hinge closed into a four-bar, where the crank angle sets every other link."></svg>
    <p class="readout" aria-live="polite"></p>`);
  const svg = f.querySelector("svg"), input = f.querySelector("input"), out = f.querySelector(".readout");
  // A Grashof crank-rocker: crank a, coupler b, rocker c, ground d. The crank turns all the way round.
  // S and the panel origins keep every pose inside its panel: over a full crank turn the open chain spans
  // x -1 to 3.8, y -1.75 to 2.1 and the four-bar x -1 to 3.3, y -1 to 2.1 (link lengths in units of the crank).
  const a = 1.0, b = 2.6, c = 2.1, d = 2.8, S = 50, Y0 = 186;

  function closed(th) {
    const B = [a * Math.cos(th), a * Math.sin(th)], D = [d, 0];
    const dx = D[0] - B[0], dy = D[1] - B[1], L = Math.hypot(dx, dy);
    const x = (b * b - c * c + L * L) / (2 * L), h = Math.sqrt(Math.max(b * b - x * x, 0));
    return { A: [0, 0], B, C: [B[0] + (x * dx - h * dy) / L, B[1] + (x * dy + h * dx) / L], D };
  }

  function draw() {
    svg.innerHTML = "";
    const th = (+input.value * Math.PI) / 180;
    input.previousElementSibling.textContent = `${input.value}°`;
    const fg = css("--fg"), link = css("--series-1"), hot = css("--hot"), open = css("--series-3"), ghost = css("--static");
    const P = closed(th), P0 = closed((70 * Math.PI) / 180);
    const panel = (ox, oy) => (q) => [ox + q[0] * S, oy - q[1] * S];
    const bar = (to, p, q, color, w, op) => svg.appendChild(el("line", { x1: to(p)[0], y1: to(p)[1], x2: to(q)[0], y2: to(q)[1], stroke: color, "stroke-width": w || 6, "stroke-linecap": "round", opacity: op || 1 }));
    const pin = (to, p, stroke, fill, r) => svg.appendChild(el("circle", { cx: to(p)[0], cy: to(p)[1], r: r || 5, fill: fill || css("--bg"), stroke: stroke || fg, "stroke-width": 1.8 }));
    const ground = (to) => {
      const [x0, y0] = to([-0.5, 0]), [x1] = to([d + 0.5, 0]);
      svg.appendChild(el("line", { x1: x0, x2: x1, y1: y0 + 9, y2: y0 + 9, stroke: ghost, "stroke-width": 1.4 }));
      for (let x = x0 + 8; x < x1; x += 11) svg.appendChild(el("line", { x1: x, x2: x - 7, y1: y0 + 9, y2: y0 + 16, stroke: ghost }));
      [[0, 0], [d, 0]].forEach((q) => { const [px, py] = to(q); svg.appendChild(el("path", { d: `M${px - 7} ${y0 + 9} L${px} ${py} L${px + 7} ${y0 + 9}`, fill: "none", stroke: ghost, "stroke-width": 1.4 })); });
    };

    // Left: the last hinge is open. Crank, coupler and rocker angles are three independent coordinates.
    const L = panel(92, Y0);
    text(svg, 20, 22, "LAST HINGE OPEN", { fill: css("--muted"), "letter-spacing": ".07em" });
    text(svg, 20, 40, "three joint angles, three degrees of freedom", { fill: fg, "font-family": css("--body"), "font-size": 12.5 });
    ground(L);
    // Nothing ties the coupler's free end to the rocker: each sits wherever its own joint angle puts it.
    const phi = Math.atan2(P0.C[1] - P0.B[1], P0.C[0] - P0.B[0]) - 0.5;
    const rk = Math.atan2(P0.C[1], P0.C[0] - d) - 0.3;
    const Bc = P.B, Cc = [Bc[0] + b * Math.cos(phi), Bc[1] + b * Math.sin(phi)], Cr = [d + c * Math.cos(rk), c * Math.sin(rk)];
    [[0.3, -0.25], [-0.25, 0.2]].forEach(([dc, dr]) => {
      bar(L, Bc, [Bc[0] + b * Math.cos(phi + dc), Bc[1] + b * Math.sin(phi + dc)], ghost, 5, 0.35);
      bar(L, [d, 0], [d + c * Math.cos(rk + dr), c * Math.sin(rk + dr)], ghost, 5, 0.35);
    });
    bar(L, [0, 0], Bc, link); bar(L, Bc, Cc, link); bar(L, [d, 0], Cr, link);
    pin(L, [0, 0]); pin(L, Bc); pin(L, [d, 0]);
    pin(L, Cc, open, css("--bg"), 4.5); pin(L, Cr, open, css("--bg"), 4.5);
    const gl = L([(Cc[0] + Cr[0]) / 2, (Cc[1] + Cr[1]) / 2]);
    text(svg, Math.min(gl[0] + 14, 284), gl[1] - 6, "open", { fill: open });

    // Right: the same links with the last hinge closed. One coordinate, the crank angle, sets the rest.
    const R = panel(424, Y0);
    text(svg, 340, 22, "LAST HINGE CLOSED: A FOUR-BAR", { fill: hot, "letter-spacing": ".07em" });
    text(svg, 340, 40, "the crank angle sets every other link", { fill: fg, "font-family": css("--body"), "font-size": 12.5 });
    ground(R);
    // The coupler point traces a closed curve as the crank turns.
    let path = "";
    for (let k = 0; k <= 72; k++) { const q = closed((k * 5 * Math.PI) / 180), m = R([(q.B[0] + q.C[0]) / 2, (q.B[1] + q.C[1]) / 2]); path += (k ? "L" : "M") + m[0].toFixed(1) + "," + m[1].toFixed(1); }
    svg.appendChild(el("path", { d: path, fill: "none", stroke: ghost, "stroke-dasharray": "3 4" }));
    bar(R, P.A, P.B, link); bar(R, P.B, P.C, link); bar(R, P.D, P.C, link);
    pin(R, P.A); pin(R, P.B); pin(R, P.D); pin(R, P.C, hot, css("--hot-soft"), 6.5);
    const m = R([(P.B[0] + P.C[0]) / 2, (P.B[1] + P.C[1]) / 2]);
    svg.appendChild(el("circle", { cx: m[0], cy: m[1], r: 3, fill: css("--series-1") }));
    const cl = R(P.C);
    // The label sits right of the hinge, or left of it once the hinge nears the frame's right edge.
    const right = cl[0] < 520;
    text(svg, right ? cl[0] + 10 : cl[0] - 10, cl[1] - 10, "closing hinge", { fill: hot, "text-anchor": right ? "start" : "end" });
    text(svg, 340, 290, "dashed: coupler midpoint over one crank turn", { "font-size": 10.5 });
    svg.appendChild(el("line", { x1: 322, x2: 322, y1: 14, y2: 286, stroke: css("--rule") }));
    out.innerHTML = `Crank at <b>${input.value}°</b>. Left: the crank carries the coupler along, and the coupler and rocker angles stay whatever their own joints make them (faint: other poses at the same crank angle). Right: the closing hinge ties the chain to the ground at both ends, so the coupler and rocker angles follow from the crank's.`;
  }
  input.addEventListener("input", draw);
  lib.onTheme(draw);
  draw();
});
