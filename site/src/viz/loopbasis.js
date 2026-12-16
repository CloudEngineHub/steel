// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/* World-axis against eigenbasis closure rows on a planar loop tilted out of a world-axis plane. Schematic: the loop
   plane seen edge-on along its in-plane x axis; the anchor error d_n is exaggerated. The miss is the page's
   estimate 1/2 * baumgarte * d_n / tan(tilt), evaluated, not measured. */
SteelViz.register("loopbasis", (root, lib) => {
  const { css, el, text } = lib;
  const f = lib.frame(root, `
    <div class="vizbar"><label>tilt of the loop plane <output></output><input type="range" min="1" max="40" step="1" value="6"></label></div>
    <svg class="vizsvg" viewBox="0 0 640 290" role="img" aria-label="A planar loop seen edge-on, tilted out of a world-axis plane. Left: world-axis rows, where the rescaled y row becomes a near copy of the z row. Right: eigenbasis rows, one live in-plane row and one inert normal row."></svg>
    <p class="readout" aria-live="polite"></p>`);
  const svg = f.querySelector("svg"), input = f.querySelector("input"), out = f.querySelector(".readout");

  function arrow(x1, y1, x2, y2, color, w, dash) {
    const ang = Math.atan2(y2 - y1, x2 - x1);
    svg.appendChild(el("line", Object.assign({ x1, y1, x2: x2 - 6 * Math.cos(ang), y2: y2 - 6 * Math.sin(ang), stroke: color, "stroke-width": w || 2.2 }, dash ? { "stroke-dasharray": dash } : {})));
    svg.appendChild(el("path", { d: `M${x2},${y2} L${x2 - 9 * Math.cos(ang - 0.4)},${y2 - 9 * Math.sin(ang - 0.4)} L${x2 - 9 * Math.cos(ang + 0.4)},${y2 - 9 * Math.sin(ang + 0.4)} Z`, fill: color }));
  }

  function draw() {
    svg.innerHTML = "";
    const deg = +input.value, a = (deg * Math.PI) / 180;
    input.previousElementSibling.textContent = `${deg}°`;
    const fg = css("--fg"), muted = css("--muted"), hot = css("--hot"), bad = css("--series-3"), inert = css("--static");
    // Screen: right = world y, up = world z. In-plane direction t and plane normal n.
    const t = [Math.sin(a), -Math.cos(a)], n = [Math.cos(a), Math.sin(a)], L = 96, R = 74, dn = 13;
    const panel = (cx, cy, title, sub, color) => {
      text(svg, cx - 140, 22, title, { fill: color, "letter-spacing": ".07em" });
      text(svg, cx - 140, 40, sub, { fill: fg, "font-family": css("--body"), "font-size": 12.5 });
      svg.appendChild(el("line", { x1: cx - t[0] * L, y1: cy - t[1] * L, x2: cx + t[0] * L, y2: cy + t[1] * L, stroke: css("--rule"), "stroke-width": 12, "stroke-linecap": "round" }));
      svg.appendChild(el("line", { x1: cx, y1: cy, x2: cx + n[0] * dn, y2: cy + n[1] * dn, stroke: muted, "stroke-dasharray": "2 2" }));
      svg.appendChild(el("circle", { cx, cy, r: 5, fill: css("--series-1") }));
      svg.appendChild(el("circle", { cx: cx + n[0] * dn, cy: cy + n[1] * dn, r: 4, fill: css("--bg"), stroke: css("--series-1"), "stroke-width": 2 }));
    };

    // Left: world-axis rows.
    const lx = 164, ly = 148;
    panel(lx, ly, 'closure_row_basis="world"', "rows along the world axes", muted);
    arrow(lx, ly, lx, ly - R, fg);
    text(svg, lx - 8, ly - R - 6, "z row", { fill: fg, "text-anchor": "end" });
    // The y row: the tree moves the anchor along y only through the plane's tilt, |J| ~ sin(tilt); normalized to 1
    // it acts along the plane, the z row's direction, with its own target.
    arrow(lx, ly, lx - t[0] * R, ly - t[1] * R + 0, bad, 2.2);
    arrow(lx, ly, lx + R * 0.55, ly, bad, 1.2, "3 3");
    text(svg, lx + R * 0.55 + 6, ly + 4, "y", { fill: bad });
    text(svg, lx + 14, ly + R - 6, "y row after normalization:", { fill: bad });
    text(svg, lx + 14, ly + R + 8, `|J| = sin(tilt) = ${Math.sin(a).toFixed(3)} → 1`, { fill: bad });
    text(svg, lx + 14, ly + R + 22, "a near copy of the z row", { fill: bad });
    text(svg, lx + 14, ly + 6 - 22, "dₙ", { fill: muted });

    // Right: eigenbasis rows.
    const rx = 466, ry = 148;
    panel(rx, ry, 'closure_row_basis="eig" (default)', "rows along the eigenvectors of RRᵀ", hot);
    arrow(rx, ry, rx + t[0] * R, ry + t[1] * R, hot, 2.6);
    text(svg, rx + t[0] * R - 8, ry + t[1] * R - 4, "in-plane row", { fill: hot, "text-anchor": "end" });
    arrow(rx, ry, rx + n[0] * R * 0.8, ry + n[1] * R * 0.8, inert, 1.6, "4 3");
    text(svg, rx + 18, ry + 34, "normal row: |J| = 0,", { fill: muted });
    text(svg, rx + 18, ry + 48, "inert at every tilt", { fill: muted });
    text(svg, rx + 14, ry + 6 - 22, "dₙ", { fill: muted });

    svg.appendChild(el("line", { x1: 322, x2: 322, y1: 12, y2: 256, stroke: css("--rule") }));
    // World axes.
    arrow(22, 282, 52, 282, muted, 1.2); arrow(22, 282, 22, 252, muted, 1.2);
    text(svg, 56, 286, "y"); text(svg, 16, 248, "z");
    text(svg, 80, 286, "x, out of the page, lies in the plane: an ordinary row in both bases", { "font-size": 10.5 });
    const miss = (0.5 * 0.2 * 0.1) / Math.tan(a);
    out.innerHTML = `Tilt <b>${deg}°</b>. The tree cannot move the anchors along the plane normal, so an anchor error d<sub>n</sub> along it stays. With world-axis rows the y row reaches the mechanism only through the tilt; normalized, it pulls along the plane against the z row with a different target, and the loop misses in plane by about ½·β·d<sub>n</sub>/tan(tilt): <b>${miss < 0.01 ? miss.toExponential(1) : miss.toFixed(3)} mm</b> for d<sub>n</sub> = 0.1 mm at the default β = 0.2. Eigenbasis rows turn with the loop: the normal row is exactly inert at every tilt.`;
  }
  input.addEventListener("input", draw);
  lib.onTheme(draw);
  draw();
});
