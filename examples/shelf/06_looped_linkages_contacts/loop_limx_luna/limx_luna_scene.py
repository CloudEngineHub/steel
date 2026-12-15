# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Scene data and measurements of loop_limx_luna: terrain patches, stances and PD targets, the reference check.

Terrain: 64 variants of 1.6 m heightfield patches on a 2.5 cm grid (65 x 65 samples). Variant v has a kind fixed by
its block v // 8 (rough, fore-aft slope, side slope, diagonal slope, then the same four again); its generator seed
comes from ``terrain_seeds.json`` (the first seed of that kind on which the PD-held robot stands, picked in MuJoCo C).

Stances and targets (``motion.npz``): per variant an upright stance solved on MuJoCo kinematics (torso level, soles
flat 3 mm above the terrain, centre of mass over the soles, the six rods closed), the joint-space targets that hold it
(drop and push) and the squat's targets (the 12 leg motors move; every other motor holds its stance target). The
squat table is stored losslessly as the float32 values the simulation reads: second differences of their uint32 bit
patterns along time, in 4 byte planes.

Measurements (``Probe``): float64 from body poses of the sampled worlds, the same for every solver: closure gap of
each loop joint, penetration of each sole box into the heightfield triangulation, pelvis pose, angles of the tracked
revolute joints.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# terrain (patch = 1.6 m square, 65 x 65 heights, row = y, col = x)
HX = HY = 0.8
N = 65
LATTICE = 0.25
ROUGH_A = (0.006, 0.012, 0.018)
ROUGH_SLOPE_MAX = 0.05
STEP_H = (0.012, 0.024)
SLOPE_DEG = (6.0, 12.0)
SLOPE_NOISE_A = 0.004
KINDS = ("rough", "fore_aft", "side", "diagonal")
N_VARIANTS = 64

_SEEDS: dict[str, int] | None = None


def kind_of(v: int) -> str:
    return KINDS[(v // 8) % 4]


def variant_seed(v: int) -> int:
    global _SEEDS
    if _SEEDS is None:
        _SEEDS = json.loads((HERE / "terrain_seeds.json").read_text())["seeds"]
    return int(_SEEDS[str(v)])


def _lattice_noise(rng, a: float) -> np.ndarray:
    nl = int(np.ceil(2 * HX / LATTICE)) + 2
    coarse = rng.uniform(-a, a, size=(nl, nl))
    xs = np.linspace(-HX, HX, N)
    u = (xs + HX) / LATTICE
    i0 = np.floor(u).astype(int)
    f = u - i0
    rowi = coarse[i0, :] * (1 - f)[:, None] + coarse[i0 + 1, :] * f[:, None]
    return rowi[:, i0] * (1 - f)[None, :] + rowi[:, i0 + 1] * f[None, :]


def patch(v: int) -> dict:
    """Heights [m] (N x N, row = y, col = x) and parameters of terrain variant ``v``.

    rough: 0.25 m lattice noise of half range 0.6 / 1.2 / 1.8 cm on a plane of grade <= 0.05 rad, and on every third
    seed a 1.2-2.4 cm straight step through a point within 15 cm of the robot. Slopes: a plane of grade 6-12 deg plus
    0.4 cm lattice noise, along x (fore-aft: toes up for v < 32, down from 32), along y (side: left foot high for
    v < 32, right foot high from 32) or 45 deg off x (diagonal).
    """
    seed = variant_seed(v)
    kind = kind_of(v)
    rng = np.random.default_rng(20_000 + 1_000 * KINDS.index(kind) + seed)
    xs = np.linspace(-HX, HX, N)
    X, Y = np.meshgrid(xs, xs)
    info = {"variant": int(v), "seed": int(seed), "kind": kind, "hx": HX, "hy": HY, "n": N}
    if kind == "rough":
        a = float(ROUGH_A[seed % len(ROUGH_A)])
        h = _lattice_noise(rng, a)
        slope = float(rng.uniform(0.0, ROUGH_SLOPE_MAX))
        ang = float(rng.uniform(0, 2 * np.pi))
        if (seed // len(ROUGH_A)) % 3 == 2:
            sh = float(rng.uniform(*STEP_H))
            sa = float(rng.uniform(0, 2 * np.pi))
            r = float(rng.uniform(0, 0.15))
            pa = float(rng.uniform(0, 2 * np.pi))
            p0 = np.array([r * np.cos(pa), r * np.sin(pa)])
            h = h + sh * ((np.cos(sa) * (X - p0[0]) + np.sin(sa) * (Y - p0[1])) > 0)
    else:
        h = _lattice_noise(rng, SLOPE_NOISE_A)
        slope = float(np.radians(rng.uniform(*SLOPE_DEG)))
        s = 1 if v < 32 else -1
        if kind == "fore_aft":
            ang = 0.0 if s > 0 else np.pi
        elif kind == "side":
            ang = 0.5 * np.pi if s > 0 else 1.5 * np.pi
        else:
            k = (v // 32) * 2 + (v % 2)  # 24 -> 0, 56 -> 2, 63 -> 3
            ang = 0.25 * np.pi + 0.5 * np.pi * k
    h = h + np.tan(slope) * (np.cos(ang) * X + np.sin(ang) * Y)
    info.update(heights=h.astype(np.float64), slope_deg=float(np.degrees(slope)))
    return info


def grid_xy() -> np.ndarray:
    return np.linspace(-HX, HX, N)


def height_at(h: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Surface height at (x, y) on Newton's heightfield triangulation (patch coordinates) [m]."""
    nrow, ncol = h.shape
    dx, dy = 2 * HX / (ncol - 1), 2 * HY / (nrow - 1)
    cf = np.clip((np.clip(x, -HX, HX) + HX) / dx, 0, ncol - 1)
    rf = np.clip((np.clip(y, -HY, HY) + HY) / dy, 0, nrow - 1)
    c = np.minimum(cf.astype(int), ncol - 2)
    r = np.minimum(rf.astype(int), nrow - 2)
    fx, fy = cf - c, rf - r
    h00, h10, h01, h11 = h[r, c], h[r, c + 1], h[r + 1, c], h[r + 1, c + 1]
    up = fx >= fy
    return np.where(up, h00 + fx * (h10 - h00) + fy * (h11 - h10), h00 + fy * (h01 - h00) + fx * (h11 - h01))


class Motion:
    """Stances and joint-space PD targets per terrain variant (``motion.npz``)."""

    def __init__(self):
        z = np.load(HERE / "motion.npz", allow_pickle=False)
        self.joint_qadr = {str(n): int(a) for n, a in zip(z["joint_names"], z["joint_qadr"])}
        self.motors = [str(x) for x in z["motors"]]
        self.qpos = z["qpos"]  # variant x MuJoCo qpos (no root)
        self.root_pos = z["root_pos"]
        self.root_pos_drop = z["root_pos_drop"]  # lowest sole point 20 mm above the terrain
        self.hold = z["hold_targets"]  # variant x motors [rad]
        shape = tuple(int(x) for x in z["squat_shape"])
        planes = z["squat_leg_planes"]
        d = np.ascontiguousarray(planes.T).view(np.uint32).reshape(shape)
        self.squat_legs = np.cumsum(np.cumsum(d, axis=1, dtype=np.uint32), axis=1, dtype=np.uint32).view(np.float32)

    def table(self, v: int, scene: str, frames: int) -> np.ndarray:
        """Targets [rad] of variant ``v`` per 20 ms frame (frames x motors, float32 as simulated)."""
        tab = np.tile(self.hold[v].astype(np.float32), (frames, 1))
        if scene == "squat":
            tab[:, : self.squat_legs.shape[2]] = self.squat_legs[v]
        return tab


def qmat(q: np.ndarray) -> np.ndarray:
    """xyzw quaternion(s) -> rotation matrix(es)."""
    q = np.asarray(q, np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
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


class Probe:
    """Float64 measurement of the sampled worlds from body poses (the same code for every solver)."""

    def __init__(self, model, labels, variants, patches, worlds, tracked, torso, soles, newton):
        self.W = model.world_count
        self.nb = model.body_count // self.W
        self.worlds = list(worlds)
        self.variants = variants
        self.patches = patches
        blab = [str(x).split("/")[-1] for x in model.body_label][: self.nb]
        nj = model.joint_count // self.W
        art = model.joint_articulation.numpy()[:nj]
        jp, jc = model.joint_parent.numpy()[:nj], model.joint_child.numpy()[:nj]
        Xp, Xc = model.joint_X_p.numpy()[:nj].astype(np.float64), model.joint_X_c.numpy()[:nj].astype(np.float64)
        jt = model.joint_type.numpy()[:nj]
        ax = model.joint_axis.numpy().astype(np.float64)
        qd0 = model.joint_qd_start.numpy()
        self.loops = [(int(jp[j]), Xp[j, :3], int(jc[j]), Xc[j, :3]) for j in range(nj) if art[j] < 0 and jc[j] >= 0]
        self.rev = []
        for n in tracked:
            j = labels.index(n)
            assert jt[j] == int(newton.JointType.REVOLUTE), n
            self.rev.append((int(jp[j]), Xp[j, 3:], int(jc[j]), Xc[j, 3:], ax[qd0[j]]))
        self.torso = blab.index(torso)
        sb, st = model.shape_body.numpy(), model.shape_type.numpy()
        sx, ss = model.shape_transform.numpy().astype(np.float64), model.shape_scale.numpy().astype(np.float64)
        self.soles = []
        for body in soles:
            b = blab.index(body)
            idx = [i for i in range(model.shape_count) if sb[i] == b and st[i] == int(newton.GeoType.BOX)]
            assert len(idx) == 1, (body, idx)
            i = idx[0]
            self.soles.append((b, sx[i, :3], qmat(sx[i, 3:]), ss[i]))
        U, V = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 5))
        self.uv = np.stack([U.ravel(), V.ravel()], 1)
        self.gx = grid_xy()
        self.rec = {w: {"gap": [], "pen": [], "pelvis": [], "q": []} for w in self.worlds}

    def measure(self, body_q) -> None:
        for w in self.worlds:
            bq = body_q[w * self.nb : (w + 1) * self.nb].numpy().astype(np.float64)
            r = self.rec[w]
            if not np.isfinite(bq).all():
                r["gap"].append(np.full(len(self.loops), np.nan))
                r["pen"].append(np.full(len(self.soles), np.nan))
                r["pelvis"].append(np.full(7, np.nan))
                r["q"].append(np.full(len(self.rev), np.nan))
                continue
            R = qmat(bq[:, 3:7])
            p = bq[:, :3]
            r["gap"].append(
                np.array([np.linalg.norm((p[a] + R[a] @ xa) - (p[c] + R[c] @ xc)) for a, xa, c, xc in self.loops])
            )
            h = self.patches[self.variants[w]]["heights"]
            pens = []
            for b, c, Rl, half in self.soles:
                Rw = R[b] @ Rl
                cw = p[b] + R[b] @ c
                # sole bottom-face samples below the heightfield
                loc = np.stack([self.uv[:, 0] * half[0], self.uv[:, 1] * half[1], np.full(len(self.uv), -half[2])], 1)
                pts = cw + loc @ Rw.T
                d1 = height_at(h, pts[:, 0], pts[:, 1]) - pts[:, 2]
                # terrain vertices inside the footprint above the bottom face (along the sole normal)
                xr, yr = np.abs(self.gx - cw[0]) < 0.12, np.abs(self.gx - cw[1]) < 0.12
                X, Y = np.meshgrid(self.gx[xr], self.gx[yr])
                L = (np.stack([X.ravel(), Y.ravel(), h[np.ix_(yr, xr)].ravel()], 1) - cw) @ Rw
                inside = (np.abs(L[:, 0]) <= half[0]) & (np.abs(L[:, 1]) <= half[1])
                d2 = (L[inside, 2] + half[2]) if inside.any() else np.array([-1.0])
                pens.append(max(float(d1.max()), float(d2.max())))
            r["pen"].append(np.array(pens))
            r["pelvis"].append(bq[self.torso].copy())
            qs = []
            for a, qa, c, qc, axis in self.rev:
                Rr = (R[a] @ qmat(qa)).T @ (R[c] @ qmat(qc))
                vee = np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]])
                qs.append(math.atan2(float(axis @ vee), float(np.trace(Rr) - 1.0)))
            r["q"].append(np.array(qs))

    def arrays(self) -> dict:
        return {w: {k: np.array(v) for k, v in r.items()} for w, r in self.rec.items()}


def summarize(arr: dict) -> dict:
    """Closure gap, sole penetration and fall statistics over the sampled worlds and frames."""
    gaps = np.concatenate([a["gap"] for a in arr.values()])
    pens = np.concatenate([a["pen"] for a in arr.values()])
    out = {"finite": all(bool(np.isfinite(a["pelvis"]).all()) for a in arr.values())}
    g = gaps[np.isfinite(gaps).all(1)] * 1e3
    out["closure_peak_mm"] = float(g.max()) if len(g) else float("inf")
    P = pens[np.isfinite(pens)] * 1e3
    act = P > -0.5  # sole within 0.5 mm of the terrain
    out["pen_peak_mm"] = float(P.max()) if len(P) else float("inf")
    out["pen_p99_mm"] = float(np.percentile(P[act], 99)) if act.any() else 0.0
    falls, tilt_max, dz_min = [], 0.0, 0.0
    for w, a in arr.items():
        P = a["pelvis"]
        ok = np.isfinite(P).all(1)
        if not ok.all():
            falls.append(int(w))
            continue
        tilt = np.degrees(np.arccos(np.clip(qmat(P[:, 3:7])[:, 2, 2], -1, 1)))
        dz = P[:, 2] - P[0, 2]
        tilt_max, dz_min = max(tilt_max, float(tilt.max())), min(dz_min, float(dz.min()))
        if tilt.max() > 30.0 or dz.min() < -0.25:
            falls.append(int(w))
    out.update(fall_worlds=falls, pelvis_tilt_max_deg=tilt_max, pelvis_drop_max_mm=-1e3 * dz_min)
    return out


def compare(arr: dict, variants, ref: dict) -> dict:
    """Worst pelvis position [mm], pelvis orientation [deg] and joint angle [deg] errors vs the reference, over the
    sampled worlds whose terrain variant the reference has, at the reference's frames."""
    out = {"pelvis_pos_err_mm": 0.0, "pelvis_rot_err_deg": 0.0, "joint_err_deg": 0.0, "compared_worlds": 0}
    for w, a in arr.items():
        v = variants[w]
        if v not in ref["index"]:
            continue
        i = ref["index"][v]
        f = ref["frames"]
        f = f[f < len(a["pelvis"])]
        P, Q = a["pelvis"][f], ref["pelvis"][i, : len(f)]
        if not np.isfinite(P).all():
            return dict(
                out, pelvis_pos_err_mm=float("inf"), pelvis_rot_err_deg=float("inf"), joint_err_deg=float("inf")
            )
        e = np.linalg.norm(P[:, :3] - Q[:, :3], axis=1) * 1e3
        cosang = np.clip((np.einsum("nij,nij->n", qmat(P[:, 3:7]), qmat(Q[:, 3:7])) - 1) / 2, -1, 1)
        dq = np.degrees(np.abs(np.angle(np.exp(1j * (a["q"][f] - ref["q"][i, : len(f)])))))
        out["pelvis_pos_err_mm"] = max(out["pelvis_pos_err_mm"], float(e.max()))
        out["pelvis_rot_err_deg"] = max(out["pelvis_rot_err_deg"], float(np.degrees(np.arccos(cosang)).max()))
        out["joint_err_deg"] = max(out["joint_err_deg"], float(dq.max()))
        out["compared_worlds"] += 1
    return out


def load_reference(scene: str) -> dict:
    """The comparison reference (Steel, 128 iterations, 1 ms) of ``scene`` on its 9 terrain variants."""
    z = np.load(HERE / "reference.npz", allow_pickle=False)
    return {
        "index": {int(v): i for i, v in enumerate(z["variants"])},
        "tracked": [str(x) for x in z["tracked"]],
        "frames": z[f"{scene}_frames"],
        "pelvis": z[f"{scene}_pelvis"],
        "q": z[f"{scene}_q"],
    }
