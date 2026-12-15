# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""DR Legs on seeded rough terrain: terrain patches, start pose, scripted targets and pushes, and the scene metrics.

The terrain scenes of ``loop_dr_legs`` (``--scene drop,push,walk``), ported from the Steel legged-scaling study's
DR Legs row (the study's tooling is not included). See README.md for the scene and the tiers this module measures.
``reference_terrain.npz`` is a Steel self-reference (serial PGS, 128 iterations, 1 ms) and a frozen study output that
this repo cannot regenerate; ``terrain_seeds.json`` is an input, not a reference.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import warp as wp

import newton

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------------------------------------ scene constants
ANIM_DT = 0.01  # the clip's sample period [s] (dr_legs_animation_100fps.npy)
N_VARIANTS = 64  # terrain variants; world w stands on variant floor(64 w / W)
MU = 0.55  # friction of every shape, robot and terrain (the example's foot-ground pair: robot 0.1 / ground 1.0 averaged)
MARGIN = 1e-6  # contact margin of every shape [m] (the example's value)
KE = 150.0  # PD stiffness of the 12 driven hinges [N m/rad] (the example's animated mode)
ARMATURE_DRIVEN = 0.011  # servo rotor inertia on the 12 driven hinges [kg m^2] (the example's own armature value)
CLEARANCE = 0.02  # lowest sole point above the terrain at t = 0 [m]
PUSH = (1.0, 0.1, 10.0)  # push scene: start [s], duration [s], lateral (+y) force on the pelvis [N]
SCENES = {  # length [s], clip on the driven hinges (else hold q = 0), push
    "drop": dict(seconds=3.0, anim=False, push=False),
    "push": dict(seconds=3.0, anim=False, push=True),
    "walk": dict(seconds=22.4, anim=True, push=False),
}
STANCE_TILT, STANCE_DROP = 30.0, 0.10  # drop / push fall: pelvis tilt > 30 deg or pelvis 0.10 m below its start
WALK_TILT, WALK_CLEAR = 60.0, 0.12  # walking "down": tilt > 60 deg or pelvis < 0.12 m above the terrain under it
DOWN_TILT, DOWN_DROP = 45.0, 0.15  # penetration counts frames before the robot first goes down (tilt, drop)
LOOP_LABELS = ["j5_l_i", "j5_r_i", "j9_l_i", "j9_l_o", "j9_r_i", "j9_r_o"]  # the 6 cut hinges of the tree build
FEET = {"L": "foot_l", "R": "foot_r"}
PELVIS = "pelvis"
SAMPLE_FRACS = [i / 8 for i in range(8)]  # sampled worlds: 0, W/8, ..., 7W/8 and the last

# tier H of the row (legged-scaling study, fixed before any tuning run)
TIERS = {
    "closure_peak_mm": 0.1,
    "pen_peak_mm": 1.0,
    "pen_p99_mm": 0.5,
    "drop_pelvis_pos_err_mm": 16.747,
    "drop_pelvis_rot_err_deg": 3.304,
    "drop_joint_err_deg": 1.68,
    "push_pelvis_pos_err_mm": 37.618,
    "push_pelvis_rot_err_deg": 10.434,
    "push_joint_err_deg": 2.631,
}


def short(label) -> str:
    return str(label).split("/")[-1]


def variant_of(w: int, worlds: int) -> int:
    return (w * N_VARIANTS) // worlds


def sampled_worlds(worlds: int) -> list[int]:
    return sorted({min(int(f * worlds), worlds - 1) for f in SAMPLE_FRACS} | {worlds - 1})


# ------------------------------------------------------------------------------------------------ terrain
# The LeRobot terrain generator rescaled by the leg-length ratio 0.40 (hip-to-sole 0.264 m vs 0.667 m): random noise
# on an 8 cm lattice, bilinear onto a 1 cm grid, half range 2/4/6 mm; a slope of 0-0.05 rad; on one patch in three a
# 4-8 mm step edge within 5 cm of the robot. 2.4 m x 2.4 m patches (the clip walks 0.93 m in +x).
HX = HY = 1.2  # patch half extents [m]
N = 241  # samples per side (1 cm)
LATTICE = 0.08
NOISE_A = (0.002, 0.004, 0.006)
SLOPE_MAX = 0.05
STEP_H = (0.004, 0.008)
STEP_R = 0.05
STEP_EVERY = 3
_SEEDS: list[int] | None = None


def variant_seed(v: int) -> int:
    """Seed of terrain variant ``v`` (terrain_seeds.json: seeds that pass drop + push on MuJoCo C)."""
    global _SEEDS
    if _SEEDS is None:
        _SEEDS = [int(s) for s in json.loads((HERE / "terrain_seeds.json").read_text())["seeds"]]
    return _SEEDS[v]


def patch(v: int) -> dict:
    """Heights [m] of terrain variant ``v`` on the N x N grid (rows y, columns x)."""
    seed = variant_seed(v)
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
    return dict(variant=int(v), seed=seed, heights=h.astype(np.float64), hx=HX, hy=HY, n=N)


def height_at(h: np.ndarray, x, y, hx: float = HX, hy: float = HY):
    """Surface height at (x, y) on Newton's heightfield triangulation (patch-local coordinates) [m]."""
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


def grid_xy():
    return np.linspace(-HX, HX, N)


# ------------------------------------------------------------------------------------------------ geometry / pose
def qmat(q):
    """Rotation matrices of quaternions (x, y, z, w)."""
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


class Geo:
    """The q = 0 geometry of one robot builder: the two sole boxes in the pelvis frame."""

    def __init__(self, b):
        self.blab = [short(x) for x in b.body_label]
        bq = np.array([np.array(x, np.float64) for x in b.body_q])
        self.pelvis = self.blab.index(PELVIS)
        P0 = bq[self.pelvis]
        Rp = qmat(P0[3:])
        self.soles = {}
        for s, bn in FEET.items():
            bi = self.blab.index(bn)
            idx = [i for i in range(b.shape_count) if b.shape_body[i] == bi and int(b.shape_type[i]) == int(newton.GeoType.BOX)]
            assert len(idx) == 1, (bn, idx)
            i = idx[0]
            xf = np.array(b.shape_transform[i], np.float64)
            half = np.array(b.shape_scale[i], np.float64)
            Rb = qmat(bq[bi, 3:])
            Rs = Rb @ qmat(xf[3:])
            c = bq[bi, :3] + Rb @ xf[:3]
            self.soles[s] = (Rp.T @ (c - P0[:3]), Rp.T @ Rs, half)

    def sole_points(self, nu=13, nv=9):
        pts = []
        for c, Rs, half in self.soles.values():
            u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(-1, 1, nv))
            loc = np.stack([u.ravel() * half[0], v.ravel() * half[1], np.full(u.size, -half[2])], 1)
            pts.append(c + loc @ Rs.T)
        return np.concatenate(pts)


def initial_pelvis_pose(geo: Geo, h: np.ndarray, clearance=CLEARANCE):
    """Pelvis pose (position, xyzw quaternion) at q = 0: soles parallel to the least-squares plane of the terrain under
    them, the lowest sole point ``clearance`` above the terrain (terrain vertices inside the footprints included)."""
    P = geo.sole_points()
    A = np.stack([np.ones(len(P)), P[:, 0], P[:, 1]], 1)
    coef = np.linalg.lstsq(A, height_at(h, P[:, 0], P[:, 1]), rcond=None)[0]
    n = np.array([-coef[1], -coef[2], 1.0])
    n /= np.linalg.norm(n)
    ax = np.cross([0.0, 0.0, 1.0], n)
    s = np.linalg.norm(ax)
    if s < 1e-12:
        quat = np.array([0.0, 0.0, 0.0, 1.0])
    else:
        half_angle = np.arcsin(min(s, 1.0)) / 2
        quat = np.concatenate([ax / s * np.sin(half_angle), [np.cos(half_angle)]])
    R = qmat(quat)
    W = P @ R.T
    z = clearance - (W[:, 2] - height_at(h, W[:, 0], W[:, 1])).min()
    gx = grid_xy()
    for c, Rs, half in geo.soles.values():
        cw = R @ c
        xr, yr = np.abs(gx - cw[0]) < 0.1, np.abs(gx - cw[1]) < 0.1
        X, Y = np.meshgrid(gx[xr], gx[yr])
        V = np.stack([X.ravel(), Y.ravel(), h[np.ix_(yr, xr)].ravel()], 1)
        L = (V - np.array([0, 0, z]) - cw) @ (R @ Rs)
        inside = (np.abs(L[:, 0]) <= half[0]) & (np.abs(L[:, 1]) <= half[1])
        if inside.any():
            up = L[inside, 2] + half[2]
            if up.max() > -clearance:
                z += up.max() + clearance
    return np.array([0.0, 0.0, z]), quat


# ------------------------------------------------------------------------------------------------ targets / push
@wp.kernel
def _set_targets(
    table: wp.array2d[float],
    params: wp.array[int],
    S: int,
    samples_per_frame: int,
    q_idx: wp.array[int],
    stride: int,
    target: wp.array[float],
):
    tid = wp.tid()
    n = q_idx.shape[0]
    w = tid // n
    k = tid - w * n
    value = float(0.0)
    if params[1] != 0:
        # the clip sample in effect at the substep start (zero-order hold of the 100 Hz clip)
        f = wp.min((samples_per_frame * params[0]) // S, table.shape[0] - 1)
        value = table[f, k]
    target[w * stride + q_idx[k]] = value


@wp.kernel
def _push(params: wp.array[int], S: int, pelvis: wp.array[int], force: wp.vec3, body_f: wp.array[wp.spatial_vector]):
    w = wp.tid()
    f = params[0] // S
    if f >= params[2] and f < params[3]:
        b = pelvis[w]
        body_f[b] = body_f[b] + wp.spatial_vector(force, wp.vec3(0.0))


@wp.kernel
def _advance(params: wp.array[int]):
    params[0] = params[0] + 1


class Targets:
    """PD targets of the 12 driven hinges and the pelvis push, on the device so one captured frame serves every scene.

    ``params`` = [substep counter, clip on, push start frame, push end frame].
    """

    def __init__(self, model, clip: np.ndarray, joint_paths: list[str], substeps: int, frame_dt: float, device):
        W = model.world_count
        self.W = W
        self.S = substeps
        self.frame_dt = frame_dt
        self.samples_per_frame = int(round(frame_dt / ANIM_DT))
        assert abs(self.samples_per_frame * ANIM_DT - frame_dt) < 1e-9, "the frame must be a whole number of clip samples"
        labels = [short(x) for x in model.joint_label]
        jq0 = model.joint_q_start.numpy()
        idx = []
        for name in (short(p) for p in joint_paths):
            js = [j for j, label in enumerate(labels) if label == name]
            assert len(js) == W, (name, len(js))
            idx.append(int(jq0[js[0]]))
        self.q_idx = wp.array(np.array(idx, np.int32), dtype=int, device=device)
        self.n = len(idx)
        self.stride = model.joint_coord_count // W
        self.table = wp.array(np.asarray(clip, np.float32), dtype=float, device=device)
        self.params = wp.zeros(4, dtype=int, device=device)
        blab = [short(x) for x in model.body_label]
        pelvis = [i for i, label in enumerate(blab) if label == PELVIS]
        assert len(pelvis) == W
        self.pelvis = wp.array(np.array(pelvis, np.int32), dtype=int, device=device)
        self.force = wp.vec3(0.0, PUSH[2], 0.0)

    def start(self, scene: str):
        """Zero the counter and set the scene's clip and push window (host write, outside any graph)."""
        sc = SCENES[scene]
        f0 = int(round(PUSH[0] / self.frame_dt)) if sc["push"] else 0
        f1 = int(round((PUSH[0] + PUSH[1]) / self.frame_dt)) if sc["push"] else 0
        self.params.assign(np.array([0, int(sc["anim"]), f0, f1], np.int32))

    def substep(self, control, state):
        """Once per substep, after clear_forces and before the solver step."""
        wp.launch(
            _set_targets,
            dim=self.W * self.n,
            inputs=[self.table, self.params, self.S, self.samples_per_frame, self.q_idx, self.stride],
            outputs=[control.joint_target_q],
        )
        wp.launch(_push, dim=self.W, inputs=[self.params, self.S, self.pelvis, self.force], outputs=[state.body_f])

    def advance(self):
        wp.launch(_advance, dim=1, inputs=[self.params])


# ------------------------------------------------------------------------------------------------ all-world monitor
@wp.func
def _hf_height(h: wp.array[float], base: int, n: int, hx: float, x: float, y: float):
    d = 2.0 * hx / float(n - 1)
    cf = wp.clamp((wp.clamp(x, -hx, hx) + hx) / d, 0.0, float(n - 1))
    rf = wp.clamp((wp.clamp(y, -hx, hx) + hx) / d, 0.0, float(n - 1))
    c = wp.min(int(cf), n - 2)
    r = wp.min(int(rf), n - 2)
    fx = cf - float(c)
    fy = rf - float(r)
    h00 = h[base + r * n + c]
    h10 = h[base + r * n + c + 1]
    h01 = h[base + (r + 1) * n + c]
    h11 = h[base + (r + 1) * n + c + 1]
    if fx >= fy:
        return h00 + fx * (h10 - h00) + fy * (h11 - h10)
    return h00 + fy * (h01 - h00) + fx * (h11 - h01)


@wp.kernel
def _monitor(
    body_q: wp.array[wp.transform],
    nb: int,
    pelvis: int,
    wvar: wp.array[int],
    heights: wp.array[float],
    n: int,
    hx: float,
    finite: wp.array[int],
    tilt_max: wp.array[float],
    clear_min: wp.array[float],
):
    w = wp.tid()
    for b in range(nb):
        X = body_q[w * nb + b]
        p = wp.transform_get_translation(X)
        r = wp.transform_get_rotation(X)
        s = p[0] + p[1] + p[2] + r[0] + r[1] + r[2] + r[3]
        if not wp.isfinite(s):
            finite[w] = 0
            return
    Xp = body_q[w * nb + pelvis]
    p = wp.transform_get_translation(Xp)
    up = wp.quat_rotate(wp.transform_get_rotation(Xp), wp.vec3(0.0, 0.0, 1.0))
    tilt = wp.acos(wp.clamp(up[2], -1.0, 1.0)) * 57.29577951308232
    tilt_max[w] = wp.max(tilt_max[w], tilt)
    hz = _hf_height(heights, wvar[w] * n * n, n, hx, p[0], p[1])
    clear_min[w] = wp.min(clear_min[w], p[2] - hz)


class Monitor:
    """Every world, every frame: finite poses, peak pelvis tilt, lowest pelvis clearance above the terrain."""

    def __init__(self, model, variants: list[int], patches: dict, device):
        W = model.world_count
        self.W = W
        self.nb = model.body_count // W
        blab = [short(x) for x in model.body_label[: self.nb]]
        self.pelvis = blab.index(PELVIS)
        vs = sorted(patches)
        vmap = {v: i for i, v in enumerate(vs)}
        self.heights = wp.array(
            np.concatenate([patches[v]["heights"].ravel() for v in vs]).astype(np.float32), dtype=float, device=device
        )
        self.wvar = wp.array(np.array([vmap[v] for v in variants], np.int32), dtype=int, device=device)
        self.finite = wp.ones(W, dtype=int, device=device)
        self.tilt = wp.zeros(W, dtype=float, device=device)
        self.clear = wp.full(W, 1e9, dtype=float, device=device)
        self.clear0 = np.zeros(W)
        self.device = device

    def reset(self):
        self.finite.fill_(1)
        self.tilt.zero_()
        self.clear.fill_(1e9)

    def measure(self, state):
        wp.launch(
            _monitor,
            dim=self.W,
            inputs=[state.body_q, self.nb, self.pelvis, self.wvar, self.heights, N, HX],
            outputs=[self.finite, self.tilt, self.clear],
            device=self.device,
        )

    def start(self, state):
        """Record each world's starting pelvis clearance, then start the scene's records at the initial state."""
        self.reset()
        self.measure(state)
        self.clear0 = self.clear.numpy().astype(np.float64)
        self.reset()
        self.measure(state)

    def result(self, scene: str) -> dict:
        fin = self.finite.numpy().astype(bool)
        tilt = self.tilt.numpy()
        clear = self.clear.numpy()
        if scene == "walk":
            down = (~fin) | (tilt > WALK_TILT) | (clear < WALK_CLEAR)
        else:
            down = (~fin) | (tilt > STANCE_TILT) | (clear < self.clear0 - STANCE_DROP)
        return dict(
            all_finite=bool(fin.all()),
            nonfinite_worlds=[int(x) for x in np.flatnonzero(~fin)[:20]],
            falls=int(down.sum()),
            fall_frac=float(down.mean()),
            fall_worlds=[int(x) for x in np.flatnonzero(down)[:20]],
            tilt_max_deg=float(tilt[fin].max()) if fin.any() else None,
        )


# ------------------------------------------------------------------------------------------------ sampled-world probe
class Probe:
    """Float64 measurement of the sampled worlds from body poses: closure gap of the 6 cut hinges, sole penetration
    (sole bottom-face points vs the heightfield triangulation and terrain vertices inside the sole slab), pelvis pose,
    and the 36 hinge angles. Identical code for every solver (Kamino's maximal-coordinate scene included)."""

    def __init__(self, model, variants: list[int], patches: dict, worlds: list[int]):
        self.W = model.world_count
        self.nb = model.body_count // self.W
        self.sw = list(worlds)
        blab = [short(x) for x in model.body_label[: self.nb]]
        nj = model.joint_count // self.W
        jl = [short(x) for x in model.joint_label[:nj]]
        jt = model.joint_type.numpy()[:nj]
        jp, jc = model.joint_parent.numpy()[:nj], model.joint_child.numpy()[:nj]
        Xp, Xc = model.joint_X_p.numpy()[:nj].astype(np.float64), model.joint_X_c.numpy()[:nj].astype(np.float64)
        ax = model.joint_axis.numpy().astype(np.float64)
        qd0 = model.joint_qd_start.numpy()
        self.hinges = sorted(jl[j] for j in range(nj) if jt[j] == int(newton.JointType.REVOLUTE))
        assert len(self.hinges) == 36, len(self.hinges)
        self.rev = []
        for name in self.hinges:
            j = jl.index(name)
            self.rev.append((name, int(jp[j]), Xp[j], int(jc[j]), Xc[j], ax[qd0[j]]))
        self.loops = [self.rev[self.hinges.index(name)] for name in LOOP_LABELS]
        self.pelvis = blab.index(PELVIS)
        sb = model.shape_body.numpy()
        st = model.shape_type.numpy()
        sx = model.shape_transform.numpy().astype(np.float64)
        ss = model.shape_scale.numpy().astype(np.float64)
        self.sole = {}
        for s, bn in FEET.items():
            b = blab.index(bn)
            idx = [i for i in range(model.shape_count) if sb[i] == b and st[i] == int(newton.GeoType.BOX)]
            assert len(idx) == 1
            i = idx[0]
            self.sole[s] = (b, sx[i, :3], qmat(sx[i, 3:]), ss[i])
        u, v = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 5))
        self.uv = np.stack([u.ravel(), v.ravel()], 1)
        self.patches = patches
        self.variants = variants
        self.gx = grid_xy()
        self.rec = {}

    def start(self):
        self.rec = {w: dict(gap=[], pen=[], pelvis=[], q=[], finite=[]) for w in self.sw}

    def measure(self, state):
        body_q = state.body_q.numpy().astype(np.float64)
        for w in self.sw:
            self._measure(w, body_q[w * self.nb : (w + 1) * self.nb])

    def _measure(self, w, bq):
        r = self.rec[w]
        fin = bool(np.isfinite(bq).all())
        r["finite"].append(fin)
        if not fin:
            for k, n in (("gap", 6), ("pen", 2), ("pelvis", 7), ("q", 36)):
                r[k].append(np.full(n, np.nan))
            return
        R = qmat(bq[:, 3:7])
        p = bq[:, :3]
        r["gap"].append(np.array([np.linalg.norm((p[a] + R[a] @ Xa[:3]) - (p[c] + R[c] @ Xc[:3])) for _, a, Xa, c, Xc, _ in self.loops]))
        h = self.patches[self.variants[w]]["heights"]
        pens = []
        for s in ("R", "L"):
            b, c, Rl, half = self.sole[s]
            Rw = R[b] @ Rl
            cw = p[b] + R[b] @ c
            loc = np.stack([self.uv[:, 0] * half[0], self.uv[:, 1] * half[1], np.full(len(self.uv), -half[2])], 1)
            pts = cw + loc @ Rw.T
            d1 = height_at(h, pts[:, 0], pts[:, 1]) - pts[:, 2]
            xr = np.abs(self.gx - cw[0]) < 0.08
            yr = np.abs(self.gx - cw[1]) < 0.08
            X, Y = np.meshgrid(self.gx[xr], self.gx[yr])
            L = (np.stack([X.ravel(), Y.ravel(), h[np.ix_(yr, xr)].ravel()], 1) - cw) @ Rw
            # terrain vertices inside the sole footprint and within the box slab (+2 cm beyond the top face)
            inside = (np.abs(L[:, 0]) <= half[0]) & (np.abs(L[:, 1]) <= half[1]) & (L[:, 2] >= -half[2]) & (L[:, 2] <= half[2] + 0.02)
            d2 = (L[inside, 2] + half[2]) if inside.any() else np.array([-1.0])
            pens.append(max(float(d1.max()), float(d2.max())))
        r["pen"].append(np.array(pens))
        r["pelvis"].append(bq[self.pelvis].copy())
        qs = []
        for _, a, Xa, c, Xc, axis in self.rev:
            Rr = (R[a] @ qmat(Xa[3:])).T @ (R[c] @ qmat(Xc[3:]))
            sin = float(axis @ np.array([Rr[2, 1] - Rr[1, 2], Rr[0, 2] - Rr[2, 0], Rr[1, 0] - Rr[0, 1]]))
            qs.append(math.atan2(sin, float(np.trace(Rr) - 1.0)))
        r["q"].append(np.array(qs))

    def arrays(self):
        return {w: {k: np.array(v) for k, v in r.items()} for w, r in self.rec.items()}


def tilt_deg(P):
    x, y = P[:, 3], P[:, 4]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def summarize(arr: dict) -> dict:
    """Closure gap (every frame) and sole penetration (frames before the robot first goes down) over the sampled worlds."""
    out = dict(finite=all(bool(np.all(a["finite"])) for a in arr.values()))
    gaps = np.concatenate([a["gap"] for a in arr.values()])
    g = gaps[np.isfinite(gaps).all(1)] * 1e3
    out["closure_peak_mm"] = float(g.max()) if len(g) else float("inf")
    pens = []
    for a in arr.values():
        P = a["pelvis"]
        ok = np.isfinite(P).all(1)
        bad = ~ok
        bad[ok] = (tilt_deg(P[ok]) >= DOWN_TILT) | (P[ok, 2] < P[0, 2] - DOWN_DROP)
        first = int(np.argmax(bad)) if bad.any() else len(bad)
        pens.append(a["pen"][:first].ravel())
    v = np.concatenate(pens) * 1e3 if pens else np.array([])
    v = v[np.isfinite(v)]
    active = v > -0.5
    out["pen_peak_mm"] = float(v.max()) if len(v) else None
    out["pen_p99_mm"] = float(np.percentile(v[active], 99)) if active.any() else None
    return out


def load_reference():
    """The R1 reference (Steel serial PGS, 128 iterations, 1 ms) of the drop and push scenes on 9 terrain variants."""
    z = np.load(HERE / "reference_terrain.npz")
    return dict(
        variants=[int(v) for v in z["variants"]],
        hinges=str(z["hinges"]).split(","),
        q_stride=int(z["q_frame_stride"]),
        **{k: z[k] for k in ("drop_pelvis", "drop_q", "push_pelvis", "push_q")},
    )


def compare(arr: dict, scene: str, variants_run: list[int], hinges: list[str], ref: dict) -> dict:
    """Tracking vs the reference matched by terrain variant: pelvis position [mm], pelvis orientation [deg], 36 hinge
    angles [deg]; max over frames, worst sampled world (pelvis every frame, hinges every q_stride-th frame)."""
    assert hinges == ref["hinges"]
    out = dict(pelvis_pos_err_mm=0.0, pelvis_rot_err_deg=0.0, joint_err_deg=0.0, compared_worlds=0)
    rv = {v: i for i, v in enumerate(ref["variants"])}
    for w, a in arr.items():
        v = variants_run[w]
        if v not in rv:
            continue
        RP, RQ = ref[f"{scene}_pelvis"][rv[v]], ref[f"{scene}_q"][rv[v]]
        n = min(len(a["pelvis"]), len(RP))
        P = a["pelvis"][:n]
        if not np.isfinite(P).all():
            out.update(pelvis_pos_err_mm=float("inf"), pelvis_rot_err_deg=float("inf"), joint_err_deg=float("inf"))
            continue
        e = np.linalg.norm(P[:, :3] - RP[:n, :3], axis=1) * 1e3
        cosang = np.clip((np.einsum("nij,nij->n", qmat(P[:, 3:7]), qmat(RP[:n, 3:7])) - 1) / 2, -1, 1)
        s = ref["q_stride"]
        m = min((n + s - 1) // s, len(RQ))
        dq = np.degrees(np.abs(np.angle(np.exp(1j * (a["q"][: n : s][:m] - RQ[:m])))))
        out["pelvis_pos_err_mm"] = max(out["pelvis_pos_err_mm"], float(e.max()))
        out["pelvis_rot_err_deg"] = max(out["pelvis_rot_err_deg"], float(np.degrees(np.arccos(cosang)).max()))
        out["joint_err_deg"] = max(out["joint_err_deg"], float(dq.max()))
        out["compared_worlds"] += 1
    return out
