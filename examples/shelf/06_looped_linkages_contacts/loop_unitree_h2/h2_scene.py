# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Terrain, initial pose and float64 metrics of the Unitree H2 terrain scene (loop_unitree_h2).

Numpy only (no Warp). The same code as the Steel legged-terrain study's tooling (not included), so a
run here is measured exactly as the study measured its presets:

* ``patch(v)``: the rough-terrain heightfield of variant ``v`` (seeded, generated in code; seeds in
  terrain_seeds.json). The LeRobot terrain generator rescaled to the H2: lengths x1.488 (H2 hip-pitch-to-sole
  0.992 m / LeRobot 0.667 m), grid spacing from the sole-width ratio (2.975 cm, 81 x 81 samples), slopes unchanged.
* ``initial_root_pose``: the pelvis pose that puts both soles parallel to the least-squares terrain plane under them,
  the lowest sole point 3 mm above the terrain.
* ``Probe`` / ``summarize`` / ``compare``: closure gaps, sole penetration, pelvis pose and tracked joint angles from
  body poses, and the tracking errors against the shipped reference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SETUP = json.loads((HERE / "h2_setup.json").read_text())

FRAME_DT = 0.02  # [s] 50 Hz control step
N_VARIANTS = 64
SAMPLE_FRACS = [i / 8 for i in range(8)]  # + the last world
DROP_CLEARANCE = 0.003  # [m] lowest sole point above the terrain at t = 0
FOOT_WIN = 0.17  # [m] half window for terrain vertices under a sole (sole half diagonal 0.119 m)
_LEG = [
    f"{s}_{j}"
    for s in ("left", "right")
    for j in ("hip_pitch_joint", "hip_roll_joint", "hip_yaw_joint", "knee_motor_joint", "ankle_A_joint", "ankle_roll_joint")
]
TRACKED_MOTORS = [*_LEG, "waist_yaw_joint", "torso_constraint_L_joint", "torso_constraint_R_joint"]
TRACKED = TRACKED_MOTORS + list(SETUP["passive"])  # legs + waist, then the rod-driven passive joints

# terrain generator (lengths scale with the leg, S_LEG = 1.488)
S_LEG = 1.488
HX = HY = 0.8 * S_LEG  # [m] patch half extent
N_GRID = 81  # samples per axis (2.975 cm)
LATTICE = 0.20 * S_LEG  # [m] coarse noise lattice
NOISE_A = (0.005 * S_LEG, 0.010 * S_LEG, 0.015 * S_LEG)  # [m] noise half range, by seed % 3
SLOPE_MAX = 0.05  # [rad]
STEP_H = (0.010 * S_LEG, 0.020 * S_LEG)  # [m]
STEP_R = 0.12 * S_LEG  # [m] step edge distance from the centre
STEP_EVERY = 3
SEEDS = json.loads((HERE / "terrain_seeds.json").read_text())["seeds"]


def variant_of(w: int, worlds: int) -> int:
    """Terrain variant of world ``w``: floor(64 w / W)."""
    return (w * N_VARIANTS) // worlds


def sampled_worlds(worlds: int) -> list[int]:
    """Worlds measured by the test: 0, W/8, ..., 7W/8 and the last one."""
    return sorted({min(int(f * worlds), worlds - 1) for f in SAMPLE_FRACS} | {worlds - 1})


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


# ------------------------------------------------------------------------------------------------ terrain
def patch(v: int) -> dict:
    """Heights [m] (N x N, row = y, col = x) of terrain variant ``v``."""
    seed = int(SEEDS[v])
    rng = np.random.default_rng(10_000 + seed)
    a = float(NOISE_A[seed % len(NOISE_A)])
    nl = round(2 * HX / LATTICE) + 1
    coarse = rng.uniform(-a, a, size=(nl, nl))
    xs = np.linspace(-HX, HX, N_GRID)
    # bilinear interpolation of the coarse lattice onto the fine grid
    u = (xs + HX) / LATTICE
    i0 = np.clip(np.floor(u).astype(int), 0, nl - 2)
    f = u - i0
    rowi = coarse[i0, :] * (1 - f)[:, None] + coarse[i0 + 1, :] * f[:, None]
    h = rowi[:, i0] * (1 - f)[None, :] + rowi[:, i0 + 1] * f[None, :]
    slope = float(rng.uniform(0.0, SLOPE_MAX))
    ang = float(rng.uniform(0, 2 * np.pi))
    X, Y = np.meshgrid(xs, xs)
    h = h + np.tan(slope) * (np.cos(ang) * X + np.sin(ang) * Y)
    if (seed // len(NOISE_A)) % STEP_EVERY == STEP_EVERY - 1:  # one patch in three has a step
        sh = float(rng.uniform(*STEP_H))
        sa = float(rng.uniform(0, 2 * np.pi))
        r = float(rng.uniform(0, STEP_R))
        pa = float(rng.uniform(0, 2 * np.pi))
        p0 = np.array([r * np.cos(pa), r * np.sin(pa)])
        h = h + sh * ((np.cos(sa) * (X - p0[0]) + np.sin(sa) * (Y - p0[1])) > 0)
    return {"variant": int(v), "seed": seed, "heights": h.astype(np.float64), "hx": HX, "hy": HY, "n": N_GRID}


def height_at(h: np.ndarray, x: np.ndarray, y: np.ndarray, hx: float = HX, hy: float = HY) -> np.ndarray:
    """Surface height [m] at (x, y) on Newton's heightfield triangulation (cells split along (0,0)-(1,1))."""
    nrow, ncol = h.shape
    dx, dy = 2 * hx / (ncol - 1), 2 * hy / (nrow - 1)
    cf = np.clip((np.clip(x, -hx, hx) + hx) / dx, 0, ncol - 1)
    rf = np.clip((np.clip(y, -hy, hy) + hy) / dy, 0, nrow - 1)
    c = np.minimum(cf.astype(int), ncol - 2)
    r = np.minimum(rf.astype(int), nrow - 2)
    fx, fy = cf - c, rf - r
    h00, h10, h01, h11 = h[r, c], h[r, c + 1], h[r + 1, c], h[r + 1, c + 1]
    up = fx >= fy
    return np.where(up, h00 + fx * (h10 - h00) + fy * (h11 - h10), h00 + fy * (h01 - h00) + fx * (h11 - h01))


def grid_xy() -> np.ndarray:
    return np.linspace(-HX, HX, N_GRID)


def sole_boxes_pelvis() -> dict:
    """Sole box (centre, half extents) per foot in the pelvis frame at the stance (soles level)."""
    out = {}
    for s, so in SETUP["soles"].items():
        fp = SETUP["sole_stance_pelvis"][s]
        out[s] = (np.array(fp["center"]), np.array(so["half_extents_m"]))
    return out


def initial_root_pose(h: np.ndarray, soles: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pelvis position and xyzw quaternion: soles parallel to the least-squares terrain plane under them, the lowest
    sole point (or terrain vertex poking into a footprint) DROP_CLEARANCE below the soles. Pre-tilting avoids a
    toe-first landing that the stiff PD stance cannot recover from."""
    pts = []
    for c, half in soles.values():
        xs = np.linspace(c[0] - half[0], c[0] + half[0], 31)
        ys = np.linspace(c[1] - half[1], c[1] + half[1], 13)
        X, Y = np.meshgrid(xs, ys)
        pts.append(np.stack([X.ravel(), Y.ravel(), np.full(X.size, c[2] - half[2])], 1))
    P = np.concatenate(pts)
    A = np.stack([np.ones(len(P)), P[:, 0], P[:, 1]], 1)
    coef = np.linalg.lstsq(A, height_at(h, P[:, 0], P[:, 1]), rcond=None)[0]
    n = np.array([-coef[1], -coef[2], 1.0])
    n /= np.linalg.norm(n)
    ax = np.cross([0.0, 0.0, 1.0], n)
    s = np.linalg.norm(ax)
    if s < 1e-12:
        quat = np.array([0.0, 0.0, 0.0, 1.0])
    else:
        ang = np.arcsin(min(s, 1.0))
        quat = np.concatenate([ax / s * np.sin(ang / 2), [np.cos(ang / 2)]])
    R = qmat(quat)
    W = P @ R.T
    clear = W[:, 2] - height_at(h, W[:, 0], W[:, 1])
    z = DROP_CLEARANCE - clear.min()
    gx = grid_xy()
    for c, half in soles.values():
        cw = R @ c
        xr, yr = np.abs(gx - cw[0]) < FOOT_WIN, np.abs(gx - cw[1]) < FOOT_WIN
        X, Y = np.meshgrid(gx[xr], gx[yr])
        H = h[np.ix_(yr, xr)]
        V = np.stack([X.ravel(), Y.ravel(), H.ravel()], 1)
        L = (V - np.array([0, 0, z]) - cw) @ R
        inside = (np.abs(L[:, 0]) <= half[0]) & (np.abs(L[:, 1]) <= half[1])
        if inside.any():
            up = L[inside, 2] + half[2]
            if up.max() > -DROP_CLEARANCE:
                z += up.max() + DROP_CLEARANCE
    return np.array([0.0, 0.0, z]), quat


# ------------------------------------------------------------------------------------------------ metrics
class Probe:
    """Float64 measurement of the sampled worlds from body poses (identical for every solver)."""

    def __init__(self, info: dict, worlds_sampled: list[int], variants: list[int], patches: dict):
        """``info``: per-world model data the example reads once (body labels, loop anchors, tracked joint frames,
        sole boxes); see ``Example._probe_info``."""
        self.nb = info["bodies_per_world"]
        self.sw = list(worlds_sampled)
        self.lp = info["loops"]  # (parent body, anchor, child body, anchor) per loop, in the body frames
        self.rev = info["revolute"]  # (name, parent body, parent frame quat, child body, child frame quat, axis)
        self.pelvis = info["pelvis"]
        self.sole = info["sole_body"]
        self.sole_box = info["sole_box"]  # body-frame (centre, rotation, half extents)
        u, v = np.linspace(-1, 1, 13), np.linspace(-1, 1, 5)
        U, V = np.meshgrid(u, v)
        self.uv = np.stack([U.ravel(), V.ravel()], 1)
        self.patches = patches
        self.variants = variants
        self.gx = grid_xy()
        self.rec = {w: {"gap": [], "pen": [], "pelvis": [], "q": [], "finite": []} for w in self.sw}

    def measure(self, body_q: np.ndarray):
        """Record one frame. ``body_q``: every body's pose of the whole model (N x 7, xyzw)."""
        for w in self.sw:
            bq = body_q[w * self.nb : (w + 1) * self.nb].astype(np.float64)
            r = self.rec[w]
            fin = bool(np.isfinite(bq).all())
            r["finite"].append(fin)
            if not fin:
                r["gap"].append(np.full(len(self.lp), np.nan))
                r["pen"].append(np.full(2, np.nan))
                r["pelvis"].append(np.full(7, np.nan))
                r["q"].append(np.full(len(self.rev), np.nan))
                continue
            R = qmat(bq[:, 3:7])
            p = bq[:, :3]
            r["gap"].append(np.array([np.linalg.norm((p[a] + R[a] @ xa) - (p[c] + R[c] @ xc)) for a, xa, c, xc in self.lp]))
            h = self.patches[self.variants[w]]["heights"]
            pens = []
            for s in ("R", "L"):
                b = self.sole[s]
                c, Rl, half = self.sole_box[s]
                Rw = R[b] @ Rl
                cw = p[b] + R[b] @ c
                # sole bottom-face sample points against the triangulated surface
                loc = np.stack([self.uv[:, 0] * half[0], self.uv[:, 1] * half[1], np.full(len(self.uv), -half[2])], 1)
                pts = cw + loc @ Rw.T
                d1 = height_at(h, pts[:, 0], pts[:, 1]) - pts[:, 2]
                # terrain vertices under the footprint: height above the bottom face along the sole normal
                xr, yr = np.abs(self.gx - cw[0]) < FOOT_WIN, np.abs(self.gx - cw[1]) < FOOT_WIN
                X, Y = np.meshgrid(self.gx[xr], self.gx[yr])
                H = h[np.ix_(yr, xr)]
                L = (np.stack([X.ravel(), Y.ravel(), H.ravel()], 1) - cw) @ Rw
                inside = (np.abs(L[:, 0]) <= half[0]) & (np.abs(L[:, 1]) <= half[1])
                d2 = (L[inside, 2] + half[2]) if inside.any() else np.array([-1.0])
                pens.append(max(float(d1.max()), float(d2.max())))
            r["pen"].append(np.array(pens))
            r["pelvis"].append(bq[self.pelvis].copy())
            qs = []
            for _n, a, qa, c, qc, axis in self.rev:
                Rr = (R[a] @ qmat(qa)).T @ (R[c] @ qmat(qc))
                qs.append(
                    math.atan2(
                        float(axis @ np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])),
                        float(np.trace(Rr) - 1.0),
                    )
                )
            r["q"].append(np.array(qs))

    def arrays(self) -> dict:
        return {w: {k: np.array(v) for k, v in r.items()} for w, r in self.rec.items()}


def summarize(arr: dict) -> dict:
    """Closure gap, sole penetration and fall statistics over the sampled worlds (worst / pooled)."""
    gaps = np.concatenate([a["gap"] for a in arr.values()])
    pens = np.concatenate([a["pen"] for a in arr.values()])
    out = {"finite": all(bool(np.all(a["finite"])) for a in arr.values())}
    g = gaps[np.isfinite(gaps).all(1)] * 1e3
    out["closure_peak_mm"] = float(g.max()) if len(g) else float("inf")
    P = pens[np.isfinite(pens)] * 1e3
    act = P > -0.5  # foot-frames within 0.5 mm of contact
    out["pen_peak_mm"] = float(P.max()) if len(P) else float("inf")
    out["pen_p99_mm"] = float(np.percentile(P[act], 99)) if act.any() else 0.0
    falls, tilt_max = [], 0.0
    for w, a in arr.items():
        Pel = a["pelvis"]
        ok = np.isfinite(Pel).all(1)
        if not ok.all():
            falls.append(int(w))
            continue
        tilt = np.degrees(np.arccos(np.clip(qmat(Pel[:, 3:7])[:, 2, 2], -1, 1)))
        tilt_max = max(tilt_max, float(tilt.max()))
        if tilt.max() > 30.0 or (Pel[:, 2] - Pel[0, 2]).min() < -0.25:
            falls.append(int(w))
    out.update(fall_worlds=falls, pelvis_tilt_max_deg=tilt_max)
    return out


def compare(arr: dict, ref_pelvis: np.ndarray, ref_q: np.ndarray, ref_variants: list[int], variants: list[int]) -> dict:
    """Tracking error against the reference (matched by terrain variant): pelvis position [mm], orientation [deg]
    and joint angles [deg]; max over frames, worst over the compared worlds."""
    rv = {int(v): i for i, v in enumerate(ref_variants)}
    out = {"pelvis_pos_err_mm": 0.0, "pelvis_rot_err_deg": 0.0, "joint_err_deg": 0.0, "compared_worlds": 0}
    for w, a in arr.items():
        if variants[w] not in rv:
            continue
        i = rv[variants[w]]
        n = min(len(a["pelvis"]), ref_pelvis.shape[1])
        P, Q = a["pelvis"][:n], ref_pelvis[i, :n].astype(np.float64)
        out["compared_worlds"] += 1
        if not np.isfinite(P).all():
            out.update(pelvis_pos_err_mm=float("inf"), pelvis_rot_err_deg=float("inf"), joint_err_deg=float("inf"))
            continue
        e = np.linalg.norm(P[:, :3] - Q[:, :3], axis=1) * 1e3
        cosang = np.clip((np.einsum("nij,nij->n", qmat(P[:, 3:7]), qmat(Q[:, 3:7])) - 1) / 2, -1, 1)
        dq = np.degrees(np.abs(np.angle(np.exp(1j * (a["q"][:n] - ref_q[i, :n].astype(np.float64))))))
        out["pelvis_pos_err_mm"] = max(out["pelvis_pos_err_mm"], float(e.max()))
        out["pelvis_rot_err_deg"] = max(out["pelvis_rot_err_deg"], float(np.degrees(np.arccos(cosang)).max()))
        out["joint_err_deg"] = max(out["joint_err_deg"], float(dq.max()))
    return out
