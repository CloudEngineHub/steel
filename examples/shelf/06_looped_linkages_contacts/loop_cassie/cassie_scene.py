# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Terrain, initial pose and the float64 measurements of the loop_cassie example (no Warp, no Newton).

Ported from the agility_cassie legged-terrain study's tooling (not included), unchanged in what it
computes: the seeded rough-terrain patches, Newton's heightfield triangulation, the initial pelvis pose over a patch,
and the measurement on recorded body poses that the study used for every solver (closure gap per loop from the
MuJoCo ``<connect>`` anchors, foot-capsule penetration against the triangulation by exact point-triangle distances,
pelvis pose, hinge angles from relative body rotations) and the tracking error against a reference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "cassie.json").read_text())
SEEDS = json.loads((HERE / "terrain_seeds.json").read_text())["seeds"]

N_VARIANTS = 64
FRAME_DT = 0.02  # 50 Hz control frame [s]
MOTORS = DATA["motors"]
TRACKED = DATA["tracked"]

# --- terrain -------------------------------------------------------------------------------------------
# The LeRobot legs generator with every length scaled by Cassie's hip-to-sole height over LeRobot's (0.916 / 0.667):
# a coarse lattice of uniform noise interpolated bilinearly, a plane slope, and on one patch in three a step within
# 16.4 cm of the robot. Slopes are angles and keep the LeRobot range.
SCALE = 1.37
HX = HY = 0.8 * SCALE  # patch half-extent [m]
N = 65  # samples per axis (3.43 cm spacing)
LATTICE = 0.20 * SCALE  # coarse noise lattice [m]
NOISE_A = (0.005 * SCALE, 0.010 * SCALE, 0.015 * SCALE)  # noise half-range [m], by seed % 3
SLOPE_MAX = 0.05  # [rad]
STEP_H = (0.010 * SCALE, 0.020 * SCALE)  # step height range [m]
STEP_R = 0.12 * SCALE  # step line distance from the robot centre, at most [m]
STEP_EVERY = 3


def terrain_patch(variant: int) -> dict:
    """Heights [m] (N x N, row = y, col = x) of terrain variant ``variant`` (seed from terrain_seeds.json)."""
    seed = int(SEEDS[variant])
    rng = np.random.default_rng(10_000 + seed)
    a = float(NOISE_A[seed % len(NOISE_A)])
    nl = int(round(2 * HX / LATTICE)) + 1
    coarse = rng.uniform(-a, a, size=(nl, nl))
    xs = np.linspace(-HX, HX, N)
    u = (xs + HX) / LATTICE
    i0 = np.clip(np.floor(u).astype(int), 0, nl - 2)
    f = u - i0
    rowi = coarse[i0, :] * (1 - f)[:, None] + coarse[i0 + 1, :] * f[:, None]
    h = rowi[:, i0] * (1 - f)[None, :] + rowi[:, i0 + 1] * f[None, :]
    slope = float(rng.uniform(0.0, SLOPE_MAX))
    ang = float(rng.uniform(0, 2 * np.pi))
    X, Y = np.meshgrid(xs, xs)
    h = h + np.tan(slope) * (np.cos(ang) * X + np.sin(ang) * Y)
    if (seed // len(NOISE_A)) % STEP_EVERY == STEP_EVERY - 1:
        sh = float(rng.uniform(*STEP_H))
        sa = float(rng.uniform(0, 2 * np.pi))
        r = float(rng.uniform(0, STEP_R))
        pa = float(rng.uniform(0, 2 * np.pi))
        p0 = np.array([r * np.cos(pa), r * np.sin(pa)])
        h = h + sh * ((np.cos(sa) * (X - p0[0]) + np.sin(sa) * (Y - p0[1])) > 0)
    return dict(variant=int(variant), seed=seed, heights=h.astype(np.float64), hx=HX, hy=HY, n=N)


def height_at(h, x, y, hx=HX, hy=HY):
    """Surface height [m] at (x, y) on Newton's heightfield triangulation (cells split along (0,0)-(1,1))."""
    nrow, ncol = h.shape
    dx, dy = 2 * hx / (ncol - 1), 2 * hy / (nrow - 1)
    cf = np.clip((np.clip(x, -hx, hx) + hx) / dx, 0, ncol - 1)
    rf = np.clip((np.clip(y, -hy, hy) + hy) / dy, 0, nrow - 1)
    c = np.minimum(cf.astype(int), ncol - 2)
    r = np.minimum(rf.astype(int), nrow - 2)
    fx, fy = cf - c, rf - r
    h00, h10, h01, h11 = h[r, c], h[r, c + 1], h[r + 1, c], h[r + 1, c + 1]
    return np.where(fx >= fy, h00 + fx * (h10 - h00) + fy * (h11 - h10), h00 + fy * (h01 - h00) + fx * (h11 - h01))


# --- geometry ------------------------------------------------------------------------------------------
def qmat(q):
    """xyzw quaternion(s) -> rotation matrix(es)."""
    q = np.asarray(q, np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty((*q.shape[:-1], 3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _closest_on_tris(P, A, B, C):
    """Closest points on triangles (A, B, C) to points P, all [..., 3] (Ericson, vectorized)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = P - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = P - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    out = A + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]  # interior
    # edge and vertex regions, applied in reverse priority so the first true case wins
    e_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t_bc = np.clip((d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1e-30, (d4 - d3) + (d5 - d6)), 0, 1)
    out = np.where(e_bc[..., None], B + (C - B) * t_bc[..., None], out)
    e_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t_ac = np.clip(d2 / np.where(d2 - d6 == 0, 1e-30, d2 - d6), 0, 1)
    out = np.where(e_ac[..., None], A + ac * t_ac[..., None], out)
    e_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t_ab = np.clip(d1 / np.where(d1 - d3 == 0, 1e-30, d1 - d3), 0, 1)
    out = np.where(e_ab[..., None], A + ab * t_ab[..., None], out)
    out = np.where(((d6 >= 0) & (d5 <= d6))[..., None], C, out)
    out = np.where(((d3 >= 0) & (d4 <= d3))[..., None], B, out)
    out = np.where(((d1 <= 0) & (d2 <= 0))[..., None], A, out)
    return out


def surface_signed_distance(h, P, hx=HX, hy=HY):
    """Signed distance [m] from points P [n, 3] to the triangulation, negative below it (exact within the 3 x 3
    cells around each point, enough for points within one cell of the surface)."""
    nrow, ncol = h.shape
    dx, dy = 2 * hx / (ncol - 1), 2 * hy / (nrow - 1)
    c = np.clip(np.floor((P[:, 0] + hx) / dx).astype(int), 0, ncol - 2)
    r = np.clip(np.floor((P[:, 1] + hy) / dy).astype(int), 0, nrow - 2)
    best = np.full(len(P), np.inf)
    for oc in (-1, 0, 1):
        for orr in (-1, 0, 1):
            cc = np.clip(c + oc, 0, ncol - 2)
            rr = np.clip(r + orr, 0, nrow - 2)
            x0, x1 = -hx + cc * dx, -hx + (cc + 1) * dx
            y0, y1 = -hy + rr * dy, -hy + (rr + 1) * dy
            v00 = np.stack([x0, y0, h[rr, cc]], -1)
            v10 = np.stack([x1, y0, h[rr, cc + 1]], -1)
            v01 = np.stack([x0, y1, h[rr + 1, cc]], -1)
            v11 = np.stack([x1, y1, h[rr + 1, cc + 1]], -1)
            for A, B, Cc in ((v00, v10, v11), (v00, v11, v01)):
                best = np.minimum(best, np.linalg.norm(P - _closest_on_tris(P, A, B, Cc), axis=1))
    below = P[:, 2] < height_at(h, P[:, 0], P[:, 1], hx, hy)
    return np.where(below, -best, best)


CAP_SAMPLES = 65  # points along a capsule axis (2.5 mm on a 16 cm foot: union-of-spheres error < 0.04 mm)


def capsule_penetration(h, p0, p1, radius, hx=HX, hy=HY):
    """Deepest penetration [m] of a capsule (axis p0-p1, radius) into the terrain (negative = clearance)."""
    s = np.linspace(0, 1, CAP_SAMPLES)[:, None]
    return float(radius - surface_signed_distance(h, p0[None] * (1 - s) + p1[None] * s, hx, hy).min())


def initial_root_pose(patch: dict, clearance: float) -> tuple[np.ndarray, np.ndarray]:
    """Pelvis pose (position, xyzw quaternion) at the initial joint pose with both foot capsules parallel to the
    least-squares plane of the terrain under them and the deepest capsule point ``clearance`` [m] above it."""
    h, hx, hy = patch["heights"], patch["hx"], patch["hy"]
    caps = DATA["foot_caps_pelvis_frame"]
    pts = []
    for c in caps.values():
        a, b = np.array(c["p0"]), np.array(c["p1"])
        s = np.linspace(0, 1, 33)[:, None]
        pts.append(a[None] * (1 - s) + b[None] * s - np.array([0, 0, c["radius"]]))
    P = np.concatenate(pts)
    A = np.stack([np.ones(len(P)), P[:, 0], P[:, 1]], 1)
    coef = np.linalg.lstsq(A, height_at(h, P[:, 0], P[:, 1], hx, hy), rcond=None)[0]
    n = np.array([-coef[1], -coef[2], 1.0])
    n /= np.linalg.norm(n)
    ax = np.cross([0.0, 0.0, 1.0], n)
    s = np.linalg.norm(ax)
    half = np.arcsin(min(s, 1.0)) / 2
    quat = np.array([0.0, 0.0, 0.0, 1.0]) if s < 1e-12 else np.concatenate([ax / s * np.sin(half), [np.cos(half)]])
    R = qmat(quat)
    z = -min(c["p0"][2] for c in caps.values()) + 0.05  # start well above, then fix the clearance exactly
    for _ in range(6):
        pen = max(
            capsule_penetration(
                h, R @ np.array(c["p0"]) + [0, 0, z], R @ np.array(c["p1"]) + [0, 0, z], c["radius"], hx, hy
            )
            for c in caps.values()
        )
        z += pen + clearance
    return np.array([0.0, 0.0, z]), quat


# --- worlds --------------------------------------------------------------------------------------------
def variant_of(w: int, worlds: int) -> int:
    """World w stands on terrain variant floor(64 w / W)."""
    return (w * N_VARIANTS) // worlds


def sampled_worlds(worlds: int) -> list[int]:
    """The measured worlds: world 0, 9 spread, the last (all worlds when W <= 11)."""
    if worlds <= 11:
        return list(range(worlds))
    inner = np.linspace(1, worlds - 2, 9).round().astype(int)
    return sorted({0, worlds - 1, *[int(x) for x in inner]})


# --- measurement ---------------------------------------------------------------------------------------
class Geometry:
    """Measurement on body poses of one world (body order = the robot's body labels, MJCF names)."""

    def __init__(self, body_labels):
        bi = {b: i for i, b in enumerate(body_labels)}
        self.eq = [
            (bi[e["body1"]], np.array(e["anchor1"]), bi[e["body2"]], np.array(e["anchor2"])) for e in DATA["loops"]
        ]
        self.hinge = []
        for n in TRACKED:
            hj = DATA["hinges"][n]
            q = hj["body_quat_wxyz"]
            self.hinge.append((bi[hj["parent"]], qmat([q[1], q[2], q[3], q[0]]), bi[hj["body"]], np.array(hj["axis"])))
        self.pelvis = bi[DATA["pelvis_body"]]
        self.feet = [(bi[c["body"]], np.array(c["p0"]), np.array(c["p1"]), c["radius"]) for c in DATA["foot_capsules"]]

    def frame(self, bq, patch):
        """bq [bodies, 7] (pos, xyzw) -> closure gaps [loops], foot penetration [feet], pelvis [7], angles [tracked]."""
        R = qmat(bq[:, 3:7])
        p = bq[:, :3]
        gap = np.array([np.linalg.norm(p[a] + R[a] @ xa - (p[c] + R[c] @ xc)) for a, xa, c, xc in self.eq])
        h = patch["heights"]
        pen = np.array([capsule_penetration(h, p[b] + R[b] @ a0, p[b] + R[b] @ a1, r) for b, a0, a1, r in self.feet])
        qs = []
        for pa, Rb, ch, axis in self.hinge:
            Rr = (R[pa] @ Rb).T @ R[ch]
            s = axis @ np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
            qs.append(math.atan2(float(s), float(np.trace(Rr) - 1.0)))
        return gap, pen, bq[self.pelvis].copy(), np.array(qs)

    def series(self, BQ, patch):
        """BQ [frames, bodies, 7] -> per-frame arrays (gap, pen, pelvis, q, finite) of one world."""
        out = dict(gap=[], pen=[], pelvis=[], q=[], finite=[])
        for f in range(len(BQ)):
            fin = bool(np.isfinite(BQ[f]).all())
            out["finite"].append(fin)
            if fin:
                g, pe, pv, q = self.frame(BQ[f], patch)
            else:
                g, pe, pv, q = (np.full(n, np.nan) for n in (len(self.eq), len(self.feet), 7, len(self.hinge)))
            out["gap"].append(g)
            out["pen"].append(pe)
            out["pelvis"].append(pv)
            out["q"].append(q)
        return {k: np.array(v) for k, v in out.items()}


def summarize(series: dict) -> dict:
    """Closure, penetration and fall statistics over the measured worlds ({world: series})."""
    out = dict(finite=all(bool(np.all(a["finite"])) for a in series.values()))
    gaps = np.concatenate([a["gap"] for a in series.values()])
    g = gaps[np.isfinite(gaps).all(1)] * 1e3
    out["closure_peak_mm"] = float(g.max()) if len(g) else float("nan")
    P = np.concatenate([a["pen"] for a in series.values()]).ravel()
    P = P[np.isfinite(P)] * 1e3
    active = P > -0.5  # foot-frames within 0.5 mm of contact
    out["pen_peak_mm"] = float(P.max()) if len(P) else float("nan")
    out["pen_p99_mm"] = float(np.percentile(P[active], 99)) if active.any() else 0.0
    falls, tilt_max = [], 0.0
    for w, a in series.items():
        pel = a["pelvis"]
        ok = np.isfinite(pel).all(1)
        if not ok.all():
            falls.append(int(w))
            continue
        tilt = np.degrees(np.arccos(np.clip(qmat(pel[:, 3:7])[:, 2, 2], -1, 1)))
        tilt_max = max(tilt_max, float(tilt.max()))
        if tilt.max() > 30.0 or (pel[:, 2] - pel[0, 2]).min() < -0.25:
            falls.append(int(w))
    out.update(falls=falls, pelvis_tilt_max_deg=tilt_max)
    return out


def tracking_error(series: dict, variant_of_world: dict, reference: dict, stride: int = 1) -> dict:
    """Pelvis position [mm], orientation [deg] and joint-angle [deg] error vs a reference ({variant: {"pelvis",
    "q"}}), max over frames and over the measured worlds whose variant the reference has. ``stride``: the
    reference holds every ``stride``-th frame."""
    out = dict(pelvis_pos_err_mm=0.0, pelvis_rot_err_deg=0.0, joint_err_deg=0.0, compared_worlds=[])
    for w, a in series.items():
        ref = reference.get(variant_of_world[w])
        if ref is None:
            continue
        out["compared_worlds"].append(int(w))
        P = a["pelvis"][::stride]
        n = min(len(P), len(ref["pelvis"]))
        P, Q = P[:n], ref["pelvis"][:n]
        if not np.isfinite(P).all():
            out.update(pelvis_pos_err_mm=math.inf, pelvis_rot_err_deg=math.inf, joint_err_deg=math.inf)
            continue
        e = np.linalg.norm(P[:, :3] - Q[:, :3], axis=1) * 1e3
        cos = (np.einsum("nij,nij->n", qmat(P[:, 3:7]), qmat(Q[:, 3:7])) - 1) / 2
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        dq = np.degrees(np.abs(np.angle(np.exp(1j * (a["q"][::stride][:n] - ref["q"][:n])))))
        out["pelvis_pos_err_mm"] = max(out["pelvis_pos_err_mm"], float(e.max()))
        out["pelvis_rot_err_deg"] = max(out["pelvis_rot_err_deg"], float(ang.max()))
        out["joint_err_deg"] = max(out["joint_err_deg"], float(dq.max()))
    return out


def load_reference(scene: str) -> tuple[dict, int]:
    """The shipped reference of ``scene`` ({variant: {"pelvis", "q"}}) and its frame stride; empty if untiered."""
    z = np.load(HERE / "reference.npz")
    if f"{scene}_v0_pelvis" not in z:
        return {}, 1
    ref = {int(v): {k: z[f"{scene}_v{int(v)}_{k}"] for k in ("pelvis", "q")} for v in z["variants"]}
    return ref, int(z["frame_stride"])
