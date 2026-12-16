// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/* Loop closures: the same looped ladder with its closure rows swept by Gauss-Seidel and solved directly. */
SteelViz.register("loops", (root, lib) => {
  const { css, el, text } = lib;
  const f = lib.frame(root, `
    <div class="vizbar">
      <button type="button" class="btn" data-role="play">Pause</button>
      <label>cells <output></output><input type="range" min="1" max="6" step="1" value="4" data-k="cells"></label>
      <label>bottom rung mass ratio <output></output><input type="range" min="1" max="50" step="1" value="20" data-k="ratio"></label>
      <label>sweep iterations <output></output><input type="range" min="1" max="64" step="1" value="4" data-k="iters"></label>
    </div>
    <svg class="vizsvg" data-role="scene" viewBox="0 0 640 300" role="img" aria-label="Two copies of a ladder of four-bar cells hanging from two pivots: closure rows swept by Gauss-Seidel on the left, solved directly on the right."></svg>
    <svg class="vizsvg" data-role="toy" role="img" aria-label="Largest closure gap over time in the toy model, for the sweep and the direct solver."></svg><div class="legend" data-role="lt"></div>
    <p class="readout" aria-live="polite"></p>
    <svg class="vizsvg" data-role="steel" role="img" aria-label="Closure gap of the four-bar tutorial measured with Steel."></svg><div class="legend" data-role="ls"></div>`);
  const svg = f.querySelector("[data-role=scene]"), toy = f.querySelector("[data-role=toy]"), steel = f.querySelector("[data-role=steel]");
  const out = f.querySelector(".readout"), inputs = [...f.querySelectorAll("input")];
  const FPS = 30, H = 1 / 120, EVERY = 4, SECONDS = 4;   // 120 Hz steps, a frame every 4 steps
  let sweep = null, direct = null, frame = 0, playing = !lib.reduceMotion(), raf = 0, p = {};

  function recompute() {
    p = Object.fromEntries(inputs.map((i) => [i.dataset.k, +i.value]));
    inputs.forEach((i) => (i.previousElementSibling.textContent = i.value));
    sweep = ladderRun(p.cells, p.ratio, "sweep", p.iters);
    direct = ladderRun(p.cells, p.ratio, "direct", 0);
    // Paused (or with reduced motion), show the frame where the sweep's gap peaks.
    frame = playing ? 0 : sweep.gap.indexOf(Math.max(...sweep.gap)); clock = 0; last = 0;
    const peak = (r) => Math.max(...r.gap) * 1000;
    out.innerHTML = `Toy model, ${p.cells} cell${p.cells > 1 ? "s" : ""}: the sweep at ${p.iters} iteration${p.iters > 1 ? "s" : ""} opens the loops by up to <b>${peak(sweep).toFixed(1)} mm</b>; the direct solver by up to <b>${peak(direct).toFixed(2)} mm</b>. Raise the iterations, or lighten the bottom rung, and the sweep catches up.`;
    drawCharts(); draw();
  }

  function drawCharts() { drawToy(); drawSteel(); }
  function drawToy() {
    lib.lineChart(toy, {
      h: 180, ylabel: "largest closure gap [mm] · toy model", legend: f.querySelector("[data-role=lt]"), ymin: 0,
      series: [
        { label: `Gauss-Seidel sweep, ${p.iters} iteration${p.iters > 1 ? "s" : ""}`, values: sweep.gap.map((g) => g * 1000), dt: 1 / FPS, color: css("--series-3") },
        { label: "direct solver", values: direct.gap.map((g) => g * 1000), dt: 1 / FPS, color: css("--series-2") },
      ],
      cursor: frame / FPS,
    });
  }
  function drawSteel() {
    if (!lib.data["loop-closure"]) return;
    lib.lineChart(steel, {
      h: 180, ymin: 0.1, log: true, ylabel: "four-bar tutorial: closure gap [mm] · measured with Steel", legend: f.querySelector("[data-role=ls]"),
      series: lib.series(lib.data, "loop-closure", "gap_mm", [css("--series-3"), css("--series-1"), css("--series-2")]).map((s) => Object.assign(s, { values: s.values.map((v) => Math.max(v, 0.1)) })),
    });
  }

  function draw() {
    if (!sweep) return;
    const k = Math.min(frame, sweep.frames.length - 1);
    svg.innerHTML = "";
    // Fit the whole swing (released 0.7 rad from vertical) into each half.
    const span = 0.25 * p.cells, scale = Math.min(300, 220 / span, 140 / (0.2 + Math.sin(0.7) * span));
    [[sweep, 165, `Gauss-Seidel sweep, ${p.iters} it.`], [direct, 475, "direct solver"]].forEach(([run, ox], side) => {
      const oy = 52, X = (q) => ox + q[0] * scale, Y = (q) => oy - q[1] * scale;
      text(svg, ox, 22, side ? "direct solver: one factorization" : `sweep: ${p.iters} Gauss-Seidel iteration${p.iters > 1 ? "s" : ""}`, { "text-anchor": "middle", fill: css("--fg") });
      [-0.2, 0.2].forEach((x) => svg.appendChild(el("rect", { x: X([x, 0]) - 12, y: oy - 8, width: 24, height: 6, fill: css("--static") })));
      const segs = run.frames[k], gaps = run.gaps[k], n = p.cells;
      segs.forEach(([a, b], j) => {
        const rung = j >= 2 * n, heavy = j === 3 * n - 1;
        svg.appendChild(el("line", { x1: X(a), y1: Y(a), x2: X(b), y2: Y(b), stroke: rung ? css("--series-4") : css("--series-1"), "stroke-width": heavy ? 7 : 4, "stroke-linecap": "round" }));
        svg.appendChild(el("circle", { cx: X(a), cy: Y(a), r: 3, fill: css("--bg"), stroke: css("--series-1"), "stroke-width": 1.5 }));
      });
      // The cut joint of each cell: where the rung's end meets the right rail. The ring grows with the gap.
      for (let i = 0; i < n; i++) {
        const q = segs[2 * n + i][1], mm = gaps[i] * 1000;
        svg.appendChild(el("circle", { cx: X(q), cy: Y(q), r: 4 + Math.min(22, mm * 0.6), fill: "none", stroke: mm > 1 ? css("--series-3") : css("--series-2"), "stroke-width": 2 }));
      }
      text(svg, ox, 292, `largest gap now ${(Math.max(...gaps) * 1000).toFixed(side ? 2 : 1)} mm`, { "text-anchor": "middle" });
    });
    svg.appendChild(el("line", { x1: 320, x2: 320, y1: 36, y2: 280, stroke: css("--rule") }));
  }

  // The clock sums frame times capped at 0.1 s, so a background tab does not skip ahead; it holds at 0 until seen.
  let clock = 0, last = 0, seen = false;
  function tick(now) {
    raf = 0;
    if (!playing || !sweep) return;
    if (seen) clock += last ? Math.max(0, Math.min(0.1, (now - last) / 1000)) : 0;
    last = now;
    const next = Math.floor(clock * FPS) % sweep.frames.length;
    if (next !== frame) { frame = next; draw(); drawToy(); }
    raf = requestAnimationFrame(tick);
  }
  new IntersectionObserver((entries) => { if (entries[0].isIntersecting) seen = true; }).observe(f);
  const playBtn = f.querySelector("[data-role=play]");
  playBtn.textContent = playing ? "Pause" : "Play";
  playBtn.addEventListener("click", () => {
    playing = !playing; playBtn.textContent = playing ? "Pause" : "Play"; clock = frame / FPS; last = 0;
    if (playing && !raf) raf = requestAnimationFrame(tick);
  });
  inputs.forEach((i) => i.addEventListener("input", recompute));
  lib.onTheme(() => { drawCharts(); draw(); });
  recompute();
  if (playing) raf = requestAnimationFrame(tick);

  // A planar ladder of parallelogram cells hanging from two pivots, released sheared. The state is the absolute angle
  // of every link (uniform rods: two rails of `cells` links and one rung per cell, the bottom rung `ratio` times
  // heavier). The rails and rungs form a tree; each rung's free end is pinned to its rail node by a cut joint, two
  // bilateral rows (world x and y) with Baumgarte 0.2. "sweep": velocity-level Gauss-Seidel over those rows with
  // responses Y = H^-1 J^T, `iters` times, no momentum. "direct": one solve of (H + J^T W J) dv = -J^T W r with
  // W_i = 1 / (eps sum_d J_id^2 / H_dd) and eps = 1e-3, the form of Steel's direct closure solve, without refinements.
  function ladderRun(cells, ratio, mode, iters) {
    const l = 0.25, w = 0.4, g = 9.81, beta = 0.2, eps = 1e-3, h = H;
    const B = [];
    for (let i = 0; i < cells; i++) B.push({ parent: i ? i - 1 : -1, anchor: [-w / 2, 0], len: l, m: 1 });
    for (let i = 0; i < cells; i++) B.push({ parent: i ? cells + i - 1 : -1, anchor: [w / 2, 0], len: l, m: 1 });
    for (let i = 0; i < cells; i++) B.push({ parent: i, len: w, m: i === cells - 1 ? ratio : 1 });
    const n = B.length, th = new Float64Array(n), om = new Float64Array(n);
    for (let i = 0; i < 2 * cells; i++) th[i] = -Math.PI / 2 + 0.7;
    const chains = B.map((_, j) => { const c = []; for (let k = j; k >= 0; k = B[k].parent) c.push(k); return c; });
    // A point at distance s along body j: its position, its Jacobian rows and the velocity-product term dJ/dt * qd.
    function point(j, s) {
      const p0 = B[chains[j][chains[j].length - 1]].anchor, p = [p0[0], p0[1]];
      const Jx = new Float64Array(n), Jy = new Float64Array(n), a = [0, 0];
      for (const k of chains[j]) {
        const L = k === j ? s : B[k].len, c = Math.cos(th[k]), si = Math.sin(th[k]);
        p[0] += L * c; p[1] += L * si; Jx[k] += -L * si; Jy[k] += L * c;
        a[0] -= L * c * om[k] * om[k]; a[1] -= L * si * om[k] * om[k];
      }
      return { p, Jx, Jy, a };
    }
    const frames = [], gaps = [], gap = [];
    for (let st = 0; st <= Math.round(SECONDS / h); st++) {
      const M = Array.from({ length: n }, () => new Float64Array(n)), force = new Float64Array(n);
      for (let j = 0; j < n; j++) {
        const { Jx, Jy, a } = point(j, B[j].len / 2), m = B[j].m;
        for (const r of chains[j]) {
          for (const c of chains[j]) M[r][c] += m * (Jx[r] * Jx[c] + Jy[r] * Jy[c]);
          force[r] -= m * (Jx[r] * a[0] + Jy[r] * (g + a[1]));
        }
        M[j][j] += (m * B[j].len * B[j].len) / 12;
      }
      const rows = [], cut = [];
      for (let i = 0; i < cells; i++) {
        const A = point(2 * cells + i, w), R = point(cells + i, l), dx = A.p[0] - R.p[0], dy = A.p[1] - R.p[1];
        cut.push(Math.hypot(dx, dy));
        rows.push({ J: A.Jx.map((v, k) => v - R.Jx[k]), phi: dx }, { J: A.Jy.map((v, k) => v - R.Jy[k]), phi: dy });
      }
      if (st % EVERY === 0) {
        frames.push(B.map((_, j) => [point(j, 0).p, point(j, B[j].len).p]));
        gaps.push(cut); gap.push(Math.max(...cut));
      }
      const acc = solve(M, force), v = Array.from(om, (x, k) => x + h * acc[k]);
      if (mode === "sweep") {
        const Yr = rows.map((r) => solve(M, Array.from(r.J))), d = rows.map((r, i) => dot(r.J, Yr[i]));
        for (let it = 0; it < iters; it++) {
          rows.forEach((r, i) => {
            const del = -(dot(r.J, v) + (beta * r.phi) / h) / d[i];
            for (let k = 0; k < n; k++) v[k] += Yr[i][k] * del;
          });
        }
      } else {
        const K = M.map((r) => Array.from(r)), rhs = new Array(n).fill(0);
        rows.forEach((r) => {
          let s = 0;
          for (let k = 0; k < n; k++) s += (r.J[k] * r.J[k]) / M[k][k];
          const W = 1 / (eps * s), res = dot(r.J, v) + (beta * r.phi) / h;
          for (let a = 0; a < n; a++) { rhs[a] -= r.J[a] * W * res; for (let b = 0; b < n; b++) K[a][b] += r.J[a] * W * r.J[b]; }
        });
        const dv = solve(K, rhs);
        for (let k = 0; k < n; k++) v[k] += dv[k];
      }
      for (let k = 0; k < n; k++) { om[k] = v[k]; th[k] += h * v[k]; }
    }
    return { frames, gaps, gap };
  }
  function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
  function solve(A, b) {
    const n = b.length, M = A.map((r, i) => [...r, b[i]]);
    for (let c = 0; c < n; c++) {
      let q = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[q][c])) q = r;
      [M[c], M[q]] = [M[q], M[c]];
      for (let r = c + 1; r < n; r++) { const fct = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= fct * M[c][k]; }
    }
    const x = new Array(n).fill(0);
    for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
    return x;
  }
});
