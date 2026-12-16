// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/* Two equivalent systems for a set of closures, drawn for a Strandbeest walking linkage: 55 DOFs, 24 REVOLUTE
   closures (120 rows). The factor pattern is the one Steel's direct solver plans for this mechanism
   (closure_direct_dense.factor_pattern, columns in the solver's elimination order), read from a model built on
   skild-ai/newton main in December 2026. Static. */
SteelViz.register("loopsparse", (root, lib) => {
  const { css, el, text } = lib;
  const f = lib.frame(root, `<svg class="vizsvg" viewBox="0 0 640 366" role="img" aria-label="Left: the equivalent constraint-space system, a dense 120 by 120 matrix that the iterative sweep applies without forming it. Right: the direct solver's factor of K, 55 by 55 with 460 nonzero entries."></svg>`);
  const svg = f.querySelector("svg");
  const D = 55, ROWS = 120, CLOSURES = 24;
  const COLS = [[0,18,44,45,46,47,48,49,50],[1,19,44,45,46,47,48,49,50],[2,22,44,45,46,47,48,49,50],[3,23,44,45,46,47,48,49,50],[4,26,44,45,46,47,48,49,50],[5,27,44,45,46,47,48,49,50],[6,30,44,45,46,47,48,49,50],[7,31,44,45,46,47,48,49,50],[8,34,44,45,46,47,48,49,50],[9,35,44,45,46,47,48,49,50],[10,38,44,45,46,47,48,49,50],[11,39,44,45,46,47,48,49,50],[12,42,44,45,46,47,48,49,50],[13,43,44,45,46,47,48,49,50],[14,44,45,46,47,48,49,50,51],[15,44,45,46,47,48,49,50,52],[16,17,18,19,45,46,47,48,49,50],[17,18,19,45,46,47,48,49,50],[18,19,44,45,46,47,48,49,50],[19,44,45,46,47,48,49,50],[20,21,22,23,45,46,47,48,49,50],[21,22,23,45,46,47,48,49,50],[22,23,44,45,46,47,48,49,50],[23,44,45,46,47,48,49,50],[24,25,26,27,45,46,47,48,49,50],[25,26,27,45,46,47,48,49,50],[26,27,44,45,46,47,48,49,50],[27,44,45,46,47,48,49,50],[28,29,30,31,45,46,47,48,49,50],[29,30,31,45,46,47,48,49,50],[30,31,44,45,46,47,48,49,50],[31,44,45,46,47,48,49,50],[32,33,34,35,45,46,47,48,49,50],[33,34,35,45,46,47,48,49,50],[34,35,44,45,46,47,48,49,50],[35,44,45,46,47,48,49,50],[36,37,38,39,45,46,47,48,49,50],[37,38,39,45,46,47,48,49,50],[38,39,44,45,46,47,48,49,50],[39,44,45,46,47,48,49,50],[40,41,42,43,45,46,47,48,49,50],[41,42,43,45,46,47,48,49,50],[42,43,44,45,46,47,48,49,50],[43,44,45,46,47,48,49,50],[44,45,46,47,48,49,50,51,52],[45,46,47,48,49,50,51,52,53,54],[46,47,48,49,50,51,52,53,54],[47,48,49,50,51,52,53,54],[48,49,50,51,52,53,54],[49,50,51,52,53,54],[50,51,52,53,54],[51,52,53,54],[52,53,54],[53,54],[54]];

  function draw() {
    svg.innerHTML = "";
    const fg = css("--fg"), muted = css("--muted"), hot = css("--hot-fill"), dual = css("--series-3"), rule = css("--rule");
    const body = { "font-family": css("--body"), "font-size": 12.5, fill: fg };
    // Left: J H~^-1 J^T, one row and column per closure row. The tree couples every closure through the frame. The
    // matrix-free sweep never forms it; it is drawn as the equivalent system the sweep applies row by row.
    const lx = 24, top = 62, s1 = 1.8, side = ROWS * s1;
    text(svg, lx, 22, "CONSTRAINT SPACE · ONE PER ROW", { fill: muted, "letter-spacing": ".07em" });
    text(svg, lx, 40, "equivalent system; the sweep never forms it", body);
    svg.appendChild(el("rect", { x: lx, y: top, width: side, height: side, fill: "none", stroke: rule }));
    svg.appendChild(el("path", { d: `M${lx},${top} L${lx},${top + side} L${lx + side},${top + side} Z`, fill: dual, opacity: 0.35 }));
    for (let k = 1; k < CLOSURES; k++) {
      const p = k * 5 * s1;
      svg.appendChild(el("line", { x1: lx, x2: lx + p, y1: top + p, y2: top + p, stroke: css("--bg"), "stroke-width": 0.6 }));
    }
    text(svg, lx, top + side + 22, `J H̃⁻¹ Jᵀ: ${ROWS} × ${ROWS}, dense`, { fill: fg });
    text(svg, lx, top + side + 38, `${((ROWS * (ROWS + 1)) / 2).toLocaleString("en-US")} entries in its triangle;`, { "font-size": 10.5 });
    text(svg, lx, top + side + 52, "applied implicitly by the sweep", { "font-size": 10.5 });

    // Right: the factor of K = H~ + J^T W J, one row and column per DOF.
    const rx = 404, s2 = 3.9, side2 = D * s2, rtop = top + side - side2;
    text(svg, rx, 22, "VELOCITY FORM · ONE PER DOF", { fill: css("--hot"), "letter-spacing": ".07em" });
    text(svg, rx, 40, "the direct solver factors this", body);
    svg.appendChild(el("rect", { x: rx, y: rtop, width: side2, height: side2, fill: "none", stroke: rule }));
    svg.appendChild(el("line", { x1: rx, y1: rtop, x2: rx + side2, y2: rtop + side2, stroke: rule }));
    const g = el("g", { fill: hot });
    let n = 0;
    COLS.forEach((rows, j) => rows.forEach((i) => { g.appendChild(el("rect", { x: rx + j * s2 + 0.3, y: rtop + i * s2 + 0.3, width: s2 - 0.6, height: s2 - 0.6 })); n++; }));
    svg.appendChild(g);
    text(svg, rx, top + side + 22, `factor of H̃ + JᵀWJ: ${D} × ${D}`, { fill: fg });
    text(svg, rx, top + side + 38, `${n} nonzero of ${((D * (D + 1)) / 2).toLocaleString("en-US")} entries;`, { "font-size": 10.5 });
    text(svg, rx, top + side + 52, "pattern fixed at construction", { "font-size": 10.5 });

    // Middle: the same velocity change, up to the compliance W^-1.
    const mx = (lx + side + rx) / 2, my = top + side * 0.45;
    const a = lx + side + 14, b = rx - 14;
    svg.appendChild(el("line", { x1: a + 6, x2: b - 6, y1: my, y2: my, stroke: muted, "stroke-width": 1.3 }));
    [[a, 1], [b, -1]].forEach(([x, dir]) => svg.appendChild(el("path", { d: `M${x},${my} l${7 * dir},-4 l0,8 Z`, fill: muted })));
    text(svg, mx, my - 30, "same velocity change", { fill: fg, "text-anchor": "middle", "font-family": css("--body"), "font-size": 12 });
    text(svg, mx, my - 15, "with compliance W⁻¹", { "text-anchor": "middle", "font-size": 10.5 });
    text(svg, mx, my + 22, "(J H̃⁻¹Jᵀ + W⁻¹) λ = −r", { "text-anchor": "middle", "font-size": 10.5 });
    text(svg, mx, my + 38, "(H̃ + JᵀWJ) Δv = −JᵀW r", { "text-anchor": "middle", "font-size": 10.5 });
    text(svg, mx, my + 54, "Δv = H̃⁻¹Jᵀλ", { "text-anchor": "middle", "font-size": 10.5 });
    text(svg, 24, 358, "Strandbeest walking linkage: 55 DOFs, 24 REVOLUTE closures of 5 rows each", { "font-size": 10.5 });
  }
  lib.onTheme(draw);
  draw();
});
