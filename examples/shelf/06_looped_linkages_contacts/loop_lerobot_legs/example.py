# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example LeRobot looped legs on rough terrain
#
# The Hugging Face LeRobot humanoid legs (13.3 kg) with their real linkages: a four-bar drives each knee and two
# rods (2-RSS) drive each ankle, six BALL loop closures in all. Held by stiff motor PD drives, the robot drops a few
# millimetres onto a seeded rough-terrain patch (drop), squats on a scripted trajectory (squat) or takes a 30 N
# sideways push (push). World w stands on terrain variant floor(64 w / W); all worlds share the origin and each
# collides only with its own patch.
#
# Scene, metrics and tiers come from the LeRobot terrain study; see README.md. In test mode the example records
# 9 sampled worlds and checks the tier-H limits: closure gap, sole penetration, falls, and pelvis / joint tracking
# against reference.npz: a Steel self-reference (a stiff Steel run, 1 ms steps, 128 iterations), a frozen study
# output that this repo cannot regenerate. The viewer draws the decimated vendor meshes (lerobot_visual_meshes.npz)
# and capsules for the ankle-rod tubes the vendor model lacks, visual only and added only when drawn.
#
# Command: python -m shelf run loop_lerobot_legs --world-count 64 --scene squat
#
###########################################################################

import json
import math
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets

# terrain colour, display only: a warm grey shared by the legged-terrain examples, apart from every robot colour
TERRAIN_COLOR = (0.60, 0.57, 0.51)

HERE = Path(__file__).resolve().parent
MODEL_XML = HERE / "lerobot_legs.xml"

N_VARIANTS = 64  # terrain variants; world w stands on variant (64 w) // W
SAMPLE_FRACS = [i / 8 for i in range(8)]  # recorded worlds: 0, W/8, ..., 7W/8 and the last
TORSO = "torso_subassembly"
# Motor PD gains (ke [N m/rad], kd [N m s/rad]) and effort limits [N m]: the vendor config.json forcerange of the
# serial joint each motor replaces. Every other joint (passive knee / ankle hinges, rod BALL joints) is undriven.
DRIVES = {}
EFFORT = {}
for _s, _sn in (("R", "right"), ("L", "left")):
    DRIVES.update({
        f"hipz_{_sn}": (300.0, 10.0), f"hipx_{_sn}": (300.0, 10.0), f"hipy_{_sn}": (400.0, 12.0),
        f"knee_motor_{_s}": (400.0, 12.0), f"ankle_motor_up_{_s}": (80.0, 2.0), f"ankle_motor_lo_{_s}": (80.0, 2.0),
    })  # fmt: skip
    EFFORT.update({
        f"hipz_{_sn}": 88.0, f"hipx_{_sn}": 88.0, f"hipy_{_sn}": 88.0,
        f"knee_motor_{_s}": 88.0, f"ankle_motor_up_{_s}": 44.0, f"ankle_motor_lo_{_s}": 44.0,
    })  # fmt: skip
PASSIVE = [f"{j}_{sn}" for sn in ("right", "left") for j in ("knee", "ankley", "anklex")]
TRACKED = list(DRIVES) + PASSIVE
SCENES = {
    # name: duration [s], scripted squat targets or hold q = 0, push (t0 [s], duration [s], force [N] along +y on the torso)
    "drop": dict(seconds=3.0, squat=False, push=None),
    "squat": dict(seconds=7.8, squat=True, push=None),
    "push": dict(seconds=3.0, squat=False, push=(1.0, 0.1, 30.0)),
}
# Sole boxes at q = 0 with the torso origin at (0, 0, 0.77): centre [m] and half extents [m] (the study's model data)
SOLES = {
    "R": dict(body="foot_subassembly", center=(0.013368234427095553, -0.10481127763225781, 0.054999941953153456),
              half=(0.07482185332764771, 0.03010586975167421, 0.005)),
    "L": dict(body="foot_subassembly_2", center=(0.013367204179140973, 0.10828138527935902, 0.055011217377127226),
              half=(0.07482960164234513, 0.03010600641142777, 0.005)),
}  # fmt: skip
DROP_CLEARANCE = 0.003  # lowest sole point above the terrain at t = 0 [m]

# Tier H of the row (the study's, fixed 2026-12-09): a scene passes when every limit holds.
TIER_H = {
    "closure_peak_mm": 0.1,
    "pen_peak_mm": 1.0,
    "pen_p99_mm": 0.5,
    "drop": {"pelvis_pos_err_mm": 3.0, "pelvis_rot_err_deg": 0.5, "joint_err_deg": 0.5},
    "squat": {"pelvis_pos_err_mm": 11.0, "pelvis_rot_err_deg": 1.0, "joint_err_deg": 1.0},
    "push": {"pelvis_pos_err_mm": 5.5, "pelvis_rot_err_deg": 1.7, "joint_err_deg": 0.5},
}
FALL_TILT_DEG = 30.0
FALL_DROP_M = 0.25


# ------------------------------------------------------------------------------------------------ terrain
# Seeded rough-terrain patches (the study's generator): uniform noise of half range 0.5 / 1.0 / 1.5 cm on a 0.2 m
# lattice, bilinearly interpolated onto a 2.5 cm grid, a slope of up to 0.05 rad in a random direction and, on one
# patch in three, a 1-2 cm step edge within 12 cm of the robot. 1.6 m x 1.6 m, 65 x 65 samples, robot at the centre.
HX = HY = 0.8
N_GRID = 65
LATTICE = 0.20
NOISE_A = (0.005, 0.010, 0.015)
SLOPE_MAX = 0.05
STEP_H = (0.010, 0.020)
STEP_EVERY = 3
_SEEDS = json.loads((HERE / "terrain_seeds.json").read_text())["seeds"]


def terrain_patch(v: int) -> dict:
    """Heights [m] (N x N, row = y, col = x) of terrain variant ``v``."""
    seed = int(_SEEDS[v])
    rng = np.random.default_rng(10_000 + seed)
    a = float(NOISE_A[seed % len(NOISE_A)])
    nl = int(round(2 * HX / LATTICE)) + 1
    coarse = rng.uniform(-a, a, size=(nl, nl))
    xs = np.linspace(-HX, HX, N_GRID)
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
        r = float(rng.uniform(0, 0.12))
        pa = float(rng.uniform(0, 2 * np.pi))
        p0 = np.array([r * np.cos(pa), r * np.sin(pa)])
        h = h + sh * ((np.cos(sa) * (X - p0[0]) + np.sin(sa) * (Y - p0[1])) > 0)
    return dict(heights=h.astype(np.float64), n=N_GRID, hx=HX, hy=HY)


def height_at(h: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Surface height [m] at (x, y) on Newton's heightfield triangulation (cells split along (0,0)-(1,1))."""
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


GRID_X = np.linspace(-HX, HX, N_GRID)


def qmat(q):
    """xyzw quaternion(s) -> rotation matrix(es), float64."""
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


def initial_root_pose(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Torso pose (position, xyzw quaternion) at q = 0: both soles parallel to the least-squares plane of the terrain
    under them, the lowest sole point DROP_CLEARANCE above the terrain (terrain vertices inside the footprint included).
    Pre-tilting avoids a toe-first landing that the stiff PD stance cannot recover from."""
    soles = [(np.array(s["center"]) - np.array([0.0, 0.0, 0.77]), np.array(s["half"])) for s in SOLES.values()]
    pts = []
    for c, half in soles:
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
    z = DROP_CLEARANCE - (W[:, 2] - height_at(h, W[:, 0], W[:, 1])).min()
    for c, half in soles:
        cw = R @ c
        xr, yr = np.abs(GRID_X - cw[0]) < 0.12, np.abs(GRID_X - cw[1]) < 0.12
        X, Y = np.meshgrid(GRID_X[xr], GRID_X[yr])
        V = np.stack([X.ravel(), Y.ravel(), h[np.ix_(yr, xr)].ravel()], 1)
        L = (V - np.array([0, 0, z]) - cw) @ R
        inside = (np.abs(L[:, 0]) <= half[0]) & (np.abs(L[:, 1]) <= half[1])
        if inside.any():
            up = L[inside, 2] + half[2]
            if up.max() > -DROP_CLEARANCE:
                z += up.max() + DROP_CLEARANCE
    return np.array([0.0, 0.0, z]), quat


def variant_of(w: int, worlds: int) -> int:
    return (w * N_VARIANTS) // worlds


def sampled_worlds(worlds: int) -> list[int]:
    return sorted({min(int(f * worlds), worlds - 1) for f in SAMPLE_FRACS} | {worlds - 1})


# ------------------------------------------------------------------------------------------------ kernels
@wp.kernel
def set_targets_kernel(
    table: wp.array2d[float], counter: wp.array[int], q_idx: wp.array[int], stride: int, target: wp.array[float]
):
    tid = wp.tid()
    n = q_idx.shape[0]
    w = tid // n
    k = tid - w * n
    f = wp.min(counter[0], table.shape[0] - 1)
    target[w * stride + q_idx[k]] = table[f, k]


@wp.kernel
def advance_kernel(counter: wp.array[int]):
    counter[0] = counter[0] + 1


@wp.kernel
def push_kernel(
    counter: wp.array[int], f0: int, f1: int, torso: wp.array[int], force: wp.vec3, body_f: wp.array[wp.spatial_vector]
):
    w = wp.tid()
    f = counter[0]
    if f >= f0 and f < f1:
        b = torso[w]
        body_f[b] = body_f[b] + wp.spatial_vector(force, wp.vec3(0.0))


@wp.kernel
def contact_peak_kernel(count: wp.array[int], peak: wp.array[int]):
    wp.atomic_max(peak, 0, count[0])


@wp.kernel
def mujoco_overflow_kernel(overflow: wp.array[int], acc: wp.array[int]):
    w = wp.tid()
    acc[w] = acc[w] | overflow[w]


# ------------------------------------------------------------------------------------------------ measurement
class Probe:
    """Float64 measurement of the sampled worlds from body poses, identical for every solver (the study's Probe):
    loop-closure gaps from the loop joints' anchors, sole penetration from the sole box against the heightfield
    triangulation, pelvis pose, and tracked joint angles from relative body rotations."""

    def __init__(self, model, labels, variants, patches, worlds):
        self.W = model.world_count
        self.nb = model.body_count // self.W
        self.sw = list(worlds)
        blab = [str(x).split("/")[-1] for x in model.body_label][: self.nb]
        nj = model.joint_count // self.W
        art = model.joint_articulation.numpy()[:nj]
        jp, jc = model.joint_parent.numpy()[:nj], model.joint_child.numpy()[:nj]
        Xp = model.joint_X_p.numpy()[:nj].astype(np.float64)
        Xc = model.joint_X_c.numpy()[:nj].astype(np.float64)
        jt = model.joint_type.numpy()[:nj]
        loops = [j for j in range(nj) if art[j] < 0 and jc[j] >= 0]
        self.loop_names = [labels[j] for j in loops]
        self.lp = [(int(jp[j]), Xp[j, :3], int(jc[j]), Xc[j, :3]) for j in loops]
        ax = model.joint_axis.numpy().astype(np.float64)
        qd0 = model.joint_qd_start.numpy()
        self.rev = []
        for name in TRACKED:
            j = labels.index(name)
            assert jt[j] == int(newton.JointType.REVOLUTE), name
            self.rev.append((int(jp[j]), Xp[j, 3:], int(jc[j]), Xc[j, 3:], ax[qd0[j]]))
        self.torso = blab.index(TORSO)
        sb, st = model.shape_body.numpy(), model.shape_type.numpy()
        sx, ss = model.shape_transform.numpy().astype(np.float64), model.shape_scale.numpy().astype(np.float64)
        self.sole = {}
        for side, sole in SOLES.items():
            b = blab.index(sole["body"])
            idx = [i for i in range(model.shape_count) if sb[i] == b and st[i] == int(newton.GeoType.BOX)]
            assert len(idx) == 1, (side, idx)
            self.sole[side] = (b, sx[idx[0], :3], qmat(sx[idx[0], 3:]), ss[idx[0]])
        U, V = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 5))
        self.uv = np.stack([U.ravel(), V.ravel()], 1)
        self.heights = {w: patches[variants[w]]["heights"] for w in self.sw}
        self.rec = {w: dict(gap=[], pen=[], pelvis=[], q=[], finite=[]) for w in self.sw}

    def measure(self, body_q: np.ndarray):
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
            h = self.heights[w]
            pens = []
            for side in ("R", "L"):
                b, c, Rl, half = self.sole[side]
                Rw = R[b] @ Rl
                cw = p[b] + R[b] @ c
                loc = np.stack([self.uv[:, 0] * half[0], self.uv[:, 1] * half[1], np.full(len(self.uv), -half[2])], 1)
                pts = cw + loc @ Rw.T
                d1 = height_at(h, pts[:, 0], pts[:, 1]) - pts[:, 2]
                xr, yr = np.abs(GRID_X - cw[0]) < 0.12, np.abs(GRID_X - cw[1]) < 0.12
                X, Y = np.meshgrid(GRID_X[xr], GRID_X[yr])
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
    """Closure, penetration and fall statistics over the sampled worlds (worst / pooled), as the study."""
    gaps = np.concatenate([a["gap"] for a in arr.values()])
    pens = np.concatenate([a["pen"] for a in arr.values()])
    out = dict(finite=all(bool(np.all(a["finite"])) for a in arr.values()))
    g = gaps[np.isfinite(gaps).all(1)] * 1e3
    out["closure_peak_mm"] = float(g.max()) if len(g) else float("inf")
    P = pens[np.isfinite(pens)] * 1e3
    act = P > -0.5
    out["pen_peak_mm"] = float(P.max()) if len(P) else float("inf")
    out["pen_p99_mm"] = float(np.percentile(P[act], 99)) if act.any() else 0.0
    falls, tilt_max, dz_min = [], 0.0, 0.0
    for w, a in arr.items():
        P = a["pelvis"]
        ok = np.isfinite(P).all(1)
        if not ok.any():
            falls.append(int(w))
            continue
        tilt = np.degrees(np.arccos(np.clip(qmat(P[ok, 3:7])[:, 2, 2], -1, 1)))
        dz = P[ok, 2] - P[ok, 2][0]
        tilt_max, dz_min = max(tilt_max, float(tilt.max())), min(dz_min, float(dz.min()))
        if tilt.max() > FALL_TILT_DEG or dz.min() < -FALL_DROP_M or not ok.all():
            falls.append(int(w))
    out.update(falls=len(falls), fall_worlds=falls, pelvis_tilt_max_deg=tilt_max, pelvis_drop_max_mm=-1e3 * dz_min)
    return out


def compare(arr: dict, variants: list[int], ref: dict, scene: str) -> dict:
    """Tracking error against the reference of the same terrain variant: pelvis position [mm], pelvis orientation
    [deg], joint angles [deg]; max over the reference's frames, worst over the sampled worlds."""
    ref_index = {int(v): i for i, v in enumerate(ref["variants"])}
    frames = ref[f"{scene}_frames"]
    out = dict(pelvis_pos_err_mm=0.0, pelvis_rot_err_deg=0.0, joint_err_deg=0.0, compared_worlds=0)
    for w, a in arr.items():
        i = ref_index.get(variants[w])
        if i is None:
            continue
        keep = frames < len(a["pelvis"])
        P, Q = a["pelvis"][frames[keep]], ref[f"{scene}_pelvis"][i][keep]
        if not np.isfinite(P).all():
            out.update(pelvis_pos_err_mm=float("inf"), pelvis_rot_err_deg=float("inf"), joint_err_deg=float("inf"))
            continue
        e = np.linalg.norm(P[:, :3] - Q[:, :3], axis=1) * 1e3
        cosang = np.clip((np.einsum("nij,nij->n", qmat(P[:, 3:7]), qmat(Q[:, 3:7])) - 1) / 2, -1, 1)
        dq = np.degrees(np.abs(np.angle(np.exp(1j * (a["q"][frames[keep]] - ref[f"{scene}_q"][i][keep])))))
        out["pelvis_pos_err_mm"] = max(out["pelvis_pos_err_mm"], float(e.max()))
        out["pelvis_rot_err_deg"] = max(out["pelvis_rot_err_deg"], float(np.degrees(np.arccos(cosang)).max()))
        out["joint_err_deg"] = max(out["joint_err_deg"], float(dq.max()))
        out["compared_worlds"] += 1
    return out


# ------------------------------------------------------------------------------------------------ example
class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args=None):
        self.preset = presets.load(__file__)
        self.kind = self.preset.kind
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        # collide on substeps k with k % collide_every == 0 (collide_every = substeps: once per frame)
        self.collide_every = int(self.preset.sim.get("collide_every", 1))
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.world_count = args.world_count if args else 1
        self.scene = args.scene if args else "squat"
        self.test_mode = bool(getattr(args, "test", False))
        self.viewer = viewer
        self.device = wp.get_device()
        render = not isinstance(viewer, newton.viewer.ViewerNull)

        self.variants = [variant_of(w, self.world_count) for w in range(self.world_count)]
        self.patches = {v: terrain_patch(v) for v in sorted(set(self.variants))}
        self.model, self.labels = self._build_model(render)

        self.build_solver()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.control = self.model.control()
        if self.kind in ("steel", "kamino"):
            # the study's recorded run starts from solver.reset() on the initial state
            self.solver.reset(self.state_0)
        self._init_scene()

        self.viewer.set_model(self.model)
        if render:
            # the worlds share the origin; draw them on a 2 m grid and look at the front-right corner robot
            corner = np.zeros(3)
            if self.world_count > 1:
                self.viewer.set_world_offsets((2.0, 2.0, 0.0))
                offsets = self.viewer.world_offsets.numpy()
                corner = offsets[int(np.argmax(offsets[:, 0] - offsets[:, 1]))]
            if hasattr(self.viewer, "set_camera"):
                self.viewer.set_camera(wp.vec3(*(corner + np.array([1.25, -1.25, 0.75]))), -14.0, 135.0)

        self.probe = None
        if self.test_mode:
            self.probe = Probe(self.model, self.labels, self.variants, self.patches, sampled_worlds(self.world_count))
            self.probe.measure(self.state_0.body_q.numpy())
            self.first_nonfinite_frame = None
            self.reduction_overflow_frames = 0
            self.frames_done = 0

        self.graph = None
        self.capture()

    # -------------------------------------------------------------------------------------------- build
    def _build_model(self, render: bool):
        """W co-located worlds; world w is the robot plus terrain patch variant_of(w) (the study's build_model)."""
        gap = float(self.preset.model.need("rigid_gap"))

        def register(b):
            # as the study: Steel's attributes on every model, Kamino's when Kamino runs
            newton.solvers.SolverSteel.register_custom_attributes(b)
            if self.kind == "kamino":
                newton.solvers.SolverKamino.register_custom_attributes(b)

        def new_builder():
            b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
            register(b)
            self.preset.apply_rigid_gap(b)
            return b

        robot = new_builder()
        robot.add_mjcf(str(MODEL_XML), floating=True, enable_self_collisions=False, parse_visuals=False)
        labels = [str(x).split("/")[-1] for x in robot.joint_label]
        qd_start = [*list(robot.joint_qd_start), robot.joint_dof_count]
        for j, name in enumerate(labels):
            for d in range(qd_start[j], qd_start[j + 1]):
                if name in DRIVES:
                    robot.joint_target_ke[d], robot.joint_target_kd[d] = DRIVES[name]
                    robot.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
                    robot.joint_effort_limit[d] = EFFORT[name]
                else:
                    robot.joint_target_ke[d], robot.joint_target_kd[d] = 0.0, 0.0
                    robot.joint_target_mode[d] = int(newton.JointTargetMode.NONE)
        for i in range(len(robot.shape_gap)):
            robot.shape_gap[i] = gap
        if render:
            self._add_visuals(robot)

        terrain_cfg = newton.ModelBuilder.ShapeConfig(mu=0.6, gap=gap)
        main = new_builder()
        runs = []  # contiguous blocks of equal variant
        for v in self.variants:
            if runs and runs[-1][0] == v:
                runs[-1][1] += 1
            else:
                runs.append([v, 1])
        templates = {}
        for v, count in runs:
            if v not in templates:
                t = new_builder()
                t.add_builder(robot)
                p = self.patches[v]
                hf = newton.Heightfield(data=p["heights"], nrow=p["n"], ncol=p["n"], hx=p["hx"], hy=p["hy"])
                t.add_shape_heightfield(heightfield=hf, cfg=terrain_cfg, color=TERRAIN_COLOR, label=f"terrain_{v}")
                templates[v] = t
            main.replicate(templates[v], count)
        model = main.finalize()

        # per-world contact budget on the model (Steel and Kamino size from it; MuJoCo from its nconmax)
        per_world = self.preset.collision.get("rigid_contact_max_per_world")
        if per_world:
            model.rigid_contact_max = int(per_world) * self.world_count
        # Steel model edit: the free root's angular damping (Steel's default 0.05 1/s; the reference has none)
        damping = self.preset.model.get("rigid_body_angular_damping")
        if damping is not None:
            model.steel.rigid_body_angular_damping.fill_(float(damping))

        # initial pose per world: the root on its patch (initial_root_pose), every joint at q = 0
        q = model.joint_q.numpy()
        q_start = model.joint_q_start.numpy()
        joint_world = model.joint_world.numpy()
        root = {v: initial_root_pose(self.patches[v]["heights"]) for v in self.patches}
        for j in np.flatnonzero(model.joint_type.numpy() == int(newton.JointType.FREE)):
            q[q_start[j] : q_start[j] + 7] = np.concatenate(root[self.variants[int(joint_world[j])]])
        model.joint_q.assign(q)
        newton.eval_fk(model, model.joint_q, model.joint_qd, model)  # body defaults for solvers that reset to them
        return model, labels

    @staticmethod
    def _add_visuals(robot):
        """Decimated vendor visual meshes (lerobot_visual_meshes.npz) and the four ankle-rod tubes, visual only (no
        mass, no collision); the sole boxes are hidden from the default view.

        Added only when the viewer renders, so headless runs (check, bench) build the study's model exactly. The vendor
        model draws no ankle-rod tubes (only their rod ends), so each ankle rod gets a capsule from its crank-end ball
        to its foot-end ball.
        """
        data = np.load(HERE / "lerobot_visual_meshes.npz")
        meta = json.loads(str(data["meta"]))
        body = {str(lab).split("/")[-1]: i for i, lab in enumerate(robot.body_label)}
        for s in range(robot.shape_count):  # the sole boxes stay in the model, drawn only under Show Collision
            robot.shape_flags[s] &= ~int(newton.ShapeFlags.VISIBLE)
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        for k, m in enumerate(meta["meshes"]):
            lo, hi = data[f"m{k}_box"].astype(np.float64)
            verts = lo + data[f"m{k}_v"].astype(np.float64) / 65535.0 * (hi - lo)
            faces = data[f"m{k}_f"].astype(np.int32).ravel()
            mesh = newton.Mesh(verts.astype(np.float32), faces, compute_inertia=False)
            w, x, y, z = m["quat_wxyz"]
            robot.add_shape_mesh(
                body[m["body"]], xform=wp.transform(m["pos"], wp.quat(x, y, z, w)), mesh=mesh, cfg=cfg,
                color=tuple(m["rgb"]),
            )  # fmt: skip
        for j in range(robot.joint_count):  # the loop joints parented on an ankle rod: its foot-end ball
            parent = robot.joint_parent[j]
            if parent < 0 or not str(robot.body_label[parent]).split("/")[-1].startswith("ankle_rod"):
                continue
            b = np.array(robot.joint_X_p[j], dtype=np.float64)[:3]  # the anchor in the rod frame (origin: crank end)
            length = float(np.linalg.norm(b))
            rot = wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(*(b / length)))
            robot.add_shape_capsule(
                parent, xform=wp.transform(wp.vec3(*(0.5 * b)), rot), radius=0.004, half_height=0.5 * length,
                cfg=cfg, color=(0.85, 0.55, 0.2),
            )  # fmt: skip

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        W = self.world_count
        if self.kind == "kamino":
            config = self.preset.make_config(self.model)
            config.use_collision_detector = False  # the example's CollisionPipeline contacts, as the study
            self.solver = newton.solvers.SolverKamino(self.model, config=config)
        else:
            self.solver = self.preset.make_solver(self.model)
        if self.kind == "mujoco":
            m = self.solver.mjw_model
            import mujoco_warp as mjw  # noqa: PLC0415

            # MuJoCo-Warp prints a host line per step at its iteration cap; mask only those two bits (as the study)
            m.opt.warn_overflow = int(m.opt.warn_overflow) & ~(
                int(mjw.OverflowType.ITERATIONS) | int(mjw.OverflowType.LS_ITERATIONS)
            )
            self._apply_mujoco_edits()
            notify = self.solver.notify_model_changed

            def notify_and_reapply(flags, _notify=notify):
                _notify(flags)
                self._apply_mujoco_edits()

            self.solver.notify_model_changed = notify_and_reapply

        # CollisionPipeline budgets (as the study set them): max_triangle_pairs = max(1_000_000, T * W) with
        # T = max_triangle_pairs_per_world (Newton's default per-pair budget overflows the contact reducer above
        # ~2,048 worlds); rigid_contact_max = C * W, or the MuJoCo solver's own contact count (nconmax per world).
        tri = int(self.preset.collision.need("max_triangle_pairs_per_world"))
        kw = dict(max_triangle_pairs=max(1_000_000, tri * W))
        if self.kind == "mujoco":
            kw["rigid_contact_max"] = self.solver.get_max_contact_count()
        else:
            kw["rigid_contact_max"] = int(self.preset.collision.need("rigid_contact_max_per_world")) * W
        self.collision_pipeline = newton.CollisionPipeline(self.model, **kw)
        self.contacts = self.collision_pipeline.contacts()
        self.contact_peak = wp.zeros(1, dtype=int, device=self.device)
        self.mj_overflow = None
        if self.kind == "mujoco":
            self.mj_overflow = wp.zeros(int(self.solver.mjw_data.overflow.shape[0]), dtype=int, device=self.device)

    def _apply_mujoco_edits(self):
        """Stiff contacts and loop closures: solref / solimp of every geom and equality (CONNECT) from the preset."""
        m = self.solver.mjw_model
        cfg = self.preset.model
        for key in ("eq_solref", "geom_solref"):
            if key in cfg:
                v = np.array(getattr(m, key).numpy())
                v[..., 0], v[..., 1] = cfg[key]
                getattr(m, key).assign(v)
        for key in ("eq_solimp", "geom_solimp"):
            if key in cfg:
                v = np.array(getattr(m, key).numpy())
                v[..., : len(cfg[key])] = cfg[key]
                getattr(m, key).assign(v)

    def _init_scene(self):
        """PD targets per 20 ms frame (zero-order hold) and the push, driven by a frame counter on the device."""
        sc = SCENES[self.scene]
        self.scene_frames = int(round(sc["seconds"] / self.frame_dt))
        W = self.world_count
        q_start = self.model.joint_q_start.numpy()
        self.q_idx = wp.array(np.array([int(q_start[self.labels.index(n)]) for n in DRIVES], np.int32), dtype=int)
        self.stride = self.model.joint_coord_count // W
        data = np.load(HERE / "reference.npz")
        assert list(data["drives"]) == list(DRIVES)
        table = data["squat_targets"] if sc["squat"] else np.zeros((self.scene_frames, len(DRIVES)), np.float32)
        self.target_table = wp.array(table, dtype=float)
        self.frame_counter = wp.zeros(1, dtype=int)
        self.push = sc["push"]
        if self.push:
            nb = self.model.body_count // W
            blab = [str(x).split("/")[-1] for x in self.model.body_label]
            torso = [i for i in range(self.model.body_count) if blab[i] == TORSO]
            assert len(torso) == W and all(t // nb == w for w, t in enumerate(torso))
            self.torso_ids = wp.array(np.array(torso, np.int32), dtype=int)
            t0, duration, force = self.push
            self.push_frames = (int(round(t0 / self.frame_dt)), int(round((t0 + duration) / self.frame_dt)))
            self.push_force = wp.vec3(0.0, force, 0.0)

    # -------------------------------------------------------------------------------------------- step
    def capture(self):
        self.graph = None
        if self.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        W = self.world_count
        wp.launch(
            set_targets_kernel,
            dim=W * self.q_idx.shape[0],
            inputs=[self.target_table, self.frame_counter, self.q_idx, self.stride],
            outputs=[self.control.joint_target_q],
        )
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            if self.push:
                wp.launch(
                    push_kernel,
                    dim=W,
                    inputs=[self.frame_counter, *self.push_frames, self.torso_ids, self.push_force],
                    outputs=[self.state_0.body_f],
                )
            self.viewer.apply_forces(self.state_0)
            if substep % self.collide_every == 0:
                self.collision_pipeline.collide(self.state_0, self.contacts)
                if self.test_mode:
                    wp.launch(contact_peak_kernel, dim=1, inputs=[self.contacts.rigid_contact_count, self.contact_peak])
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self.test_mode and self.mj_overflow is not None:
                d = self.solver.mjw_data
                wp.launch(mujoco_overflow_kernel, dim=self.mj_overflow.shape[0], inputs=[d.overflow, self.mj_overflow])
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # an odd count under graph capture: copy the last result into state_0 instead of swapping,
                # so every replay of the captured graph starts from the newest state
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(advance_kernel, dim=1, inputs=[self.frame_counter])

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    # -------------------------------------------------------------------------------------------- test
    def test_post_step(self):
        """Record the sampled worlds each frame; watch every world for non-finite poses and the contact reducer."""
        self.frames_done += 1
        body_q = self.state_0.body_q.numpy()
        if self.first_nonfinite_frame is None and not np.isfinite(body_q).all():
            self.first_nonfinite_frame = self.frames_done
        flag = getattr(self.contacts, "_reduction_overflow", None)
        if flag is not None and int(flag.numpy()[0]) != 0:
            self.reduction_overflow_frames += 1
        self.probe.measure(body_q)

    def metrics(self) -> dict:
        """The row's tier-H metrics of this run (worst over the sampled worlds)."""
        arr = self.probe.arrays()
        out = dict(scene=self.scene, worlds=self.world_count, preset=self.preset.name, frames=self.frames_done)
        out.update(summarize(arr))
        ref = np.load(HERE / "reference.npz")
        out.update(compare(arr, self.variants, ref, self.scene))
        out["finite_all_worlds"] = self.first_nonfinite_frame is None
        out["first_nonfinite_frame"] = self.first_nonfinite_frame
        out["contacts_peak"] = int(self.contact_peak.numpy()[0])
        out["rigid_contact_max"] = int(self.contacts.rigid_contact_max)
        out["reduction_overflow_frames"] = self.reduction_overflow_frames
        if self.mj_overflow is not None:
            import mujoco_warp as mjw  # noqa: PLC0415

            bits = int(np.bitwise_or.reduce(self.mj_overflow.numpy()))
            ignored = int(mjw.OverflowType.ITERATIONS) | int(mjw.OverflowType.LS_ITERATIONS)
            out["mujoco_overflow_bits"] = bits
            out["mujoco_capacity_overflow"] = bool(bits & ~ignored)
        return out

    def test_final(self):
        """Tier H of the row on the sampled worlds, against reference.npz for the scene that ran."""
        m = self.metrics()
        print("LEROBOT_METRICS " + json.dumps(m, default=float), flush=True)
        assert m["finite_all_worlds"], f"non-finite body poses from frame {m['first_nonfinite_frame']}"
        assert m["falls"] == 0, f"robots fell in sampled worlds {m['fall_worlds']}"
        assert m["contacts_peak"] < m["rigid_contact_max"], "the rigid contact buffer filled up (contacts dropped)"
        assert m["reduction_overflow_frames"] == 0, "the contact reducer overflowed (contacts dropped)"
        assert not m.get("mujoco_capacity_overflow", False), f"MuJoCo-Warp capacity overflow {m['mujoco_overflow_bits']}"
        if self.kind == "steel":
            self.solver.check_constraint_capacity()
        limits = {k: TIER_H[k] for k in ("closure_peak_mm", "pen_peak_mm", "pen_p99_mm")}
        limits.update(TIER_H[self.scene])
        failed = {k: (round(m[k], 4), lim) for k, lim in limits.items() if not m[k] <= lim}
        assert m["compared_worlds"] > 0, "no sampled world has a reference terrain variant"
        assert not failed, f"tier H missed ({self.scene}, {self.world_count} worlds): {failed}"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--scene",
            choices=list(SCENES),
            default="squat",
            help="drop: PD hold, 3 s; squat: scripted squat, 7.8 s (the timing scene); push: 30 N side push, 3 s.",
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
