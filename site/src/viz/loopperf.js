// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/* Improving performance: what each group of options removes or resizes, drawn on one world's articulation rows and the
   contact buffer. Schematic: segment widths are illustrative, not measured. */
SteelViz.register("loopperf", (root, lib) => {
  const { css, el, text } = lib;
  const f = lib.frame(root, `
    <div class="vizbar"><span class="seg" data-role="tab"><button type="button" class="on" data-v="rows">fewer rows</button><button type="button" data-v="size">right-sized buffers</button><button type="button" data-v="closure">less closure-solver work</button></span></div>
    <svg class="vizsvg" viewBox="0 0 640 262" role="img"></svg>
    <p class="readout" aria-live="polite"></p>`);
  const svg = f.querySelector("svg"), out = f.querySelector(".readout");
  // One world's articulation rows, left to right. Widths are illustrative.
  const SEGS = [
    { k: "closure", label: "closure", w: 0.13 },
    { k: "kept", label: "limits, every step", w: 0.19 },
    { k: "limit", label: "limit", w: 0.06 },
    { k: "normal", label: "contact", w: 0.12 },
    { k: "friction", label: "friction", w: 0.14 },
    { k: "far", label: "far contacts", w: 0.13 },
    { k: "spare", label: "unused capacity", w: 0.23 },
  ];
  const TABS = {
    rows: {
      on: ["kept", "far", "friction"],
      notes: [
        ["kept", "joint_limit_activation_gap", ["a finite gap gates every limit row", "by distance and speed"], "keep it above 2·max|q̇|·h"],
        ["far", "contact_gap_gate", ["drops rows of contacts farther", "apart than the gate"], "fast, thin bodies need them"],
        ["friction", "contact_friction_gap_max=-inf", ["no contact friction rows", "at all"], "frictionless scenes only"],
      ],
      t: "Rows that rarely act. By default the limit rows of every joint a closure or mimic row can move are built every step; a finite joint_limit_activation_gap gates them like the rest. contact_gap_gate drops rows of speculative contacts in Steel; a smaller shape gap stops the pipeline from reporting them at all.",
    },
    size: {
      on: ["spare", "cspare"],
      notes: [
        ["spare", "articulation_constraint_max", ["the measured peak plus a margin,", "from check_constraint_capacity()"], "overflowed rows are dropped and flagged"],
        ["cspare", "CollisionPipeline first", ["Steel sizes its contact arrays from", "the pipeline's rigid_contact_max"], "else it takes the estimator's value"],
      ],
      t: "Capacity that every world pays for in memory and sweep time. None sizes the articulation rows for the busiest world from an estimate; pass the measured peak instead, and re-measure after any change to contacts or limits.",
    },
    closure: {
      on: ["closure"],
      notes: [
        ["closure", 'closure_row_basis="world"', ["skips the small eigendecomposition", "of each row group"], "only loops that stay in world-axis planes"],
        ["closure", "closure_direct_contact_refinements=0", ["skips the refinement solve of each", "contact response (direct solver)"], "measure the gap under contact load"],
      ],
      t: "Work per closure row. Both keep the same rows and solve them more cheaply, at some risk to accuracy: check the closure gap at every pose the task reaches.",
    },
  };
  let tab = "rows";

  function draw() {
    svg.innerHTML = "";
    const T = TABS[tab], fg = css("--fg"), muted = css("--muted"), hot = css("--hot"), hotFill = css("--hot-fill"), base = css("--panel"), rule = css("--static");
    svg.setAttribute("aria-label", `Schematic of one world's articulation rows and the contact buffer, with the parts that ${tab === "size" ? "the buffer options resize" : tab === "rows" ? "the row options remove" : "the closure options make cheaper"} highlighted.`);
    const X0 = 20, W = 600, badges = {};
    text(svg, X0, 14, "ONE WORLD'S ARTICULATION ROWS · SCHEMATIC", { fill: muted, "letter-spacing": ".07em", "font-size": 10.5 });
    let x = X0;
    SEGS.forEach((s) => {
      const w = s.w * W, on = T.on.includes(s.k);
      svg.appendChild(el("rect", { x: x + 1, y: 26, width: w - 2, height: 30, rx: 3, fill: on ? hotFill : base, stroke: on ? hot : rule, "stroke-width": 1, "stroke-dasharray": s.k === "spare" ? "4 3" : "none" }));
      text(svg, x + w / 2, 45, s.label, { "text-anchor": "middle", fill: on ? css("--bg") : muted, "font-size": s.w < 0.08 ? 9.5 : s.label.length * 6.4 > s.w * W - 6 ? 9.5 : 10.5 });
      badges[s.k] = x + w / 2; x += w;
    });
    text(svg, X0, 94, "CONTACT BUFFER", { fill: muted, "letter-spacing": ".07em", "font-size": 10.5 });
    const used = 0.42 * W, con = T.on.includes("cspare");
    svg.appendChild(el("rect", { x: X0 + 1, y: 102, width: used - 2, height: 20, rx: 3, fill: base, stroke: rule }));
    svg.appendChild(el("rect", { x: X0 + used + 1, y: 102, width: W - used - 2, height: 20, rx: 3, fill: con ? hotFill : base, stroke: con ? hot : rule, "stroke-dasharray": "4 3" }));
    text(svg, X0 + used / 2, 116, "contacts in use", { "text-anchor": "middle", "font-size": 10.5 });
    text(svg, X0 + used + (W - used) / 2, 116, "estimated, never used", { "text-anchor": "middle", fill: con ? css("--bg") : muted, "font-size": 10.5 });
    badges.cspare = X0 + used + (W - used) / 2;

    const colW = W / T.notes.length;
    T.notes.forEach(([k, lever, what, caveat], i) => {
      const bx = badges[k] + (T.notes.filter((n) => n[0] === k).length > 1 ? (T.notes.findIndex((n) => n === T.notes[i]) ? 14 : -14) : 0);
      const by = k === "cspare" ? 132 : 68;
      svg.appendChild(el("circle", { cx: bx, cy: by, r: 8, fill: hot }));
      text(svg, bx, by + 4, String(i + 1), { "text-anchor": "middle", fill: css("--bg"), "font-size": 10.5 });
      const cx = X0 + i * colW, cy = 164;
      svg.appendChild(el("circle", { cx: cx + 8, cy: cy - 4, r: 8, fill: hot }));
      text(svg, cx + 8, cy, String(i + 1), { "text-anchor": "middle", fill: css("--bg"), "font-size": 10.5 });
      text(svg, cx + 21, cy, lever, { fill: fg, "font-size": 10 });
      what.forEach((line, j) => text(svg, cx, cy + 22 + 15 * j, line, { "font-family": css("--body"), "font-size": 11.5 }));
      text(svg, cx, cy + 62, caveat, { fill: muted, "font-size": 10 });
    });
    out.textContent = T.t;
  }
  lib.tabs(f.querySelector("[data-role=tab]"), (v) => { tab = v; draw(); });
  lib.onTheme(draw);
  draw();
});
