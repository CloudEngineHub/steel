# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Scissor lift
#
# A four-stage scissor lift raises a 500 kg payload from 2.1 m to 4.1 m and lowers it again. Eight 1.2 m arms
# cross at four middle pins; a roller slides under each end of the stack and one hydraulic ram (a prismatic PD
# drive, 2e7 N/m) pushes on the bottom arm. 14 bodies and 20 joints: the tree is a chassis weld, 9 revolutes and
# 3 prismatics (base roller, top roller, ram), 13 DOF; 6 revolute loop closures (the four middle pins, the top
# roller pin and the ram's eye) close it to 1 DOF. The ram holds 15.7x the payload's weight at rest and the
# middle pins carry up to 24x, so the loops are closed under large internal forces.
#
# The ram follows a 6 s cycle, its target written inside the CUDA graph from a step counter: hold 0.25 s, raise
# the stroke 0 -> 0.30 m in 2.5 s (minimum-jerk), hold 0.5 s, lower in 2.5 s, hold 0.25 s; it then repeats.
# A preload (from the reference's static equilibrium) makes the stowed pose a rest pose, so the run starts still.
# Shapes only set mass, centre of mass and inertia (from their densities) and are drawn; nothing collides, and
# every world sits at the same pose.
#
# MuJoCo gets the loop joints as CONNECT equality pairs (SolverMuJoCo's own conversion); the example then sets
# their solref / solimp and MuJoCo's disable flags from the preset's ``model`` table. Kamino takes the model as is.
#
# check runs the full cycle and compares body positions, the platform's orientation and the loop gaps with
# reference.npz: a float64 maximal-coordinate integration with exact constraints (SciPy DOP853, rtol 1e-9; its own
# loop gaps stay below 2e-9 mm), written by ground_truth.py next to this file, which regenerates it (CPU only;
# 18 s). Bounds: loop gap 0.1 mm, body position 0.5 mm, platform tilt 0.05 deg.
#
# Command: python -m shelf run loop_scissor_lift --world-count 16
#
###########################################################################

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets
from common.steel_scenes import camera_from_eye

X, Y, Z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

STAGES = 4
PAYLOAD_KG = 500.0  # [kg]
PAYLOAD_HALF = (0.4, 0.3, 0.25)  # [m] half extents of the payload box
STROKE = 0.30  # [m] ram stroke at the top of the cycle
RAM_KE = 2.0e7  # [N/m]
RAM_KD = 4.0e5  # [N s/m]
# (time [s], stroke [m]) knots of the cycle, minimum-jerk blends between consecutive knots
KNOTS = [(0.0, 0.0), (0.25, 0.0), (2.75, STROKE), (3.25, STROKE), (5.75, 0.0), (6.0, 0.0)]
DURATION = KNOTS[-1][0]  # [s]

AMBER = (0.95, 0.55, 0.12)
DARK = (0.22, 0.23, 0.25)
STEEL = (0.62, 0.64, 0.67)
PAYLOAD = (0.25, 0.45, 0.70)


# ----------------------------------------------------------------------------------------------- mechanism


@dataclass
class Shape:
    kind: str  # capsule | cylinder | box
    pos: np.ndarray  # world position at the build pose [m]
    quat: np.ndarray  # xyzw
    size: tuple
    density: float | None = None  # [kg/m^3], None: the body's
    color: tuple | None = None


@dataclass
class Body:
    name: str
    pos: np.ndarray  # body origin [m]; every body starts with an identity orientation
    density: float
    color: tuple
    shapes: list = field(default_factory=list)


@dataclass
class Joint:
    kind: str  # fixed | revolute | prismatic
    parent: int
    child: int
    anchor: np.ndarray  # world point [m] at the build pose
    axis: np.ndarray | None  # world direction
    cut: bool
    label: str
    ke: float = 0.0
    kd: float = 0.0


def quat_z_to(d):
    """Quaternion (xyzw) rotating +Z onto direction ``d``."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    if d[2] > 1 - 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    if d[2] < -1 + 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = np.cross(Z, d)
    ax /= np.linalg.norm(ax)
    a = math.acos(max(-1.0, min(1.0, float(d[2]))))
    return np.concatenate([ax * math.sin(a / 2), [math.cos(a / 2)]])


def rot_to_quat(R):
    """Rotation matrix (columns = frame axes) -> quaternion (xyzw)."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


class Mech:
    """Bodies with world-placed shapes and world-anchored joints, all at the build pose (identity orientations)."""

    def __init__(self, name):
        self.name = name
        self.bodies: list[Body] = []
        self.joints: list[Joint] = []

    def body(self, name, pos, density, color=STEEL):
        self.bodies.append(Body(name, np.asarray(pos, float), density, color))
        return len(self.bodies) - 1

    def ground(self, name, pos):
        """A body welded to the world: the articulation's root."""
        g = self.body(name, pos, 1000.0, DARK)
        self.joints.append(Joint("fixed", -1, g, np.asarray(pos, float), None, False, f"{name}_weld"))
        return g

    def _add(self, b, shape):
        self.bodies[b].shapes.append(shape)

    def rod(self, b, p, q, r, color=None):
        p, q = np.asarray(p, float), np.asarray(q, float)
        n = float(np.linalg.norm(q - p))
        self._add(b, Shape("capsule", 0.5 * (p + q), quat_z_to(q - p), (r, max(0.5 * n, 1e-4)), color=color))

    def cyl(self, b, c, axis, r, half, color=None):
        self._add(b, Shape("cylinder", np.asarray(c, float), quat_z_to(axis), (r, half), color=color))

    def tube(self, b, p, q, r, color=None):
        """Cylinder spanning p..q (flat ends)."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        n = float(np.linalg.norm(q - p))
        self._add(b, Shape("cylinder", 0.5 * (p + q), quat_z_to(q - p), (r, 0.5 * n), color=color))

    def box(self, b, c, half, density=None, color=None):
        self._add(b, Shape("box", np.asarray(c, float), np.array([0.0, 0.0, 0.0, 1.0]), tuple(half), density, color))

    def bar(self, b, p, q, w, t, up=Z, color=None):
        """Flat bar (box) from p to q, width w along ``up`` x direction, thickness t."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        n = float(np.linalg.norm(q - p))
        ex = (q - p) / n
        ez = np.cross(ex, up)
        if np.linalg.norm(ez) < 1e-9:
            ez = np.cross(ex, X)
        ez /= np.linalg.norm(ez)
        ey = np.cross(ez, ex)
        R = np.stack([ex, ey, ez], axis=1)
        self._add(b, Shape("box", 0.5 * (p + q), rot_to_quat(R), (0.5 * n, 0.5 * w, 0.5 * t), color=color))

    def joint(self, kind, parent, child, anchor, axis, cut=False, label=None, ke=0.0, kd=0.0):
        ax = np.asarray(axis, float) / np.linalg.norm(axis)
        self.joints.append(Joint(kind, parent, child, np.asarray(anchor, float), ax, cut, label, ke, kd))


def build_mech(n=STAGES, L=1.2, alpha=math.radians(20.0), payload=PAYLOAD_KG):
    """The scissor lift: ``n`` stages of arms of length ``L`` stowed at ``alpha``, a payload box on the platform."""
    m = Mech(f"scissor_lift_{n}")
    z0 = 0.42
    c, h = L * math.cos(alpha), L * math.sin(alpha)
    xl, xr = -0.5 * c, 0.5 * c
    ch = m.ground("chassis", (0, 0, 0.25))
    m.box(ch, (0.05, 0, 0.27), (1.05, 0.62, 0.1))
    for sx in (-0.75, 0.8):
        for sy in (-0.56, 0.56):
            m.cyl(ch, (sx, sy, 0.16), Y, 0.15, 0.06, color=(0.1, 0.1, 0.1))
    for sy in (-0.5, 0.5):
        m.box(ch, (0.25, sy, z0 - 0.04), (0.55, 0.03, 0.03))
        m.box(ch, (xl, sy * 0.9, z0 - 0.02), (0.05, 0.03, 0.06))
    m.box(ch, (0.95, 0, z0 - 0.02), (0.06, 0.12, 0.06))

    def P(x, z, y=0.0):
        return np.array([x, y, z])

    def arm(name, p, q, yside):
        b = m.body(name, 0.5 * (p + q), 2700, AMBER)
        for sy in (-yside, yside):
            m.bar(b, p + np.array([0, sy, 0]), q + np.array([0, sy, 0]), 0.035, 0.08, up=Y)
        m.rod(b, p + np.array([0, -yside, 0]), p + np.array([0, yside, 0]), 0.022, color=STEEL)
        m.rod(b, q + np.array([0, -yside, 0]), q + np.array([0, yside, 0]), 0.022, color=STEEL)
        return b

    A, B = [], []
    roller0 = m.body("base_roller", P(xr, z0), 4000)
    for sy in (-0.5, 0.5):
        m.cyl(roller0, P(xr, z0, sy), Y, 0.045, 0.03)
    for k in range(n):
        zb = z0 + k * h
        A.append(arm(f"A{k}", P(xl, zb), P(xr, zb + h), 0.40))
        B.append(arm(f"B{k}", P(xr, zb), P(xl, zb + h), 0.47))
    ztop = z0 + n * h
    plat = m.body("platform", P(0, ztop + 0.06), 700, DARK)
    m.box(plat, P(0.05, ztop + 0.06), (0.95, 0.6, 0.03))
    for sy in (-0.58, 0.58):
        for x in (-0.9, -0.3, 0.3, 0.95):
            m.rod(plat, P(x, ztop + 0.09, sy), P(x, ztop + 1.05, sy), 0.015, color=AMBER)
        m.rod(plat, P(-0.9, ztop + 1.05, sy), P(0.95, ztop + 1.05, sy), 0.018, color=AMBER)
        m.rod(plat, P(-0.9, ztop + 0.6, sy), P(0.95, ztop + 0.6, sy), 0.014, color=AMBER)
        m.box(plat, P(0.25, ztop - 0.01, sy * 0.86), (0.55, 0.03, 0.03))
    for x in (-0.9, 0.95):
        m.rod(plat, P(x, ztop + 1.05, -0.58), P(x, ztop + 1.05, 0.58), 0.018, color=AMBER)
    if payload > 0:
        hx, hy, hz = PAYLOAD_HALF
        m.box(plat, P(0.05, ztop + 0.09 + hz), (hx, hy, hz), density=payload / (8 * hx * hy * hz), color=PAYLOAD)
    roller1 = m.body("top_roller", P(xr, ztop), 4000)
    for sy in (-0.5, 0.5):
        m.cyl(roller1, P(xr, ztop, sy), Y, 0.045, 0.03)

    m.joint("revolute", ch, A[0], P(xl, z0), Y, label="A0_fixed_pivot")
    m.joint("prismatic", ch, roller0, P(xr, z0), X, label="base_roller_slide")
    m.joint("revolute", roller0, B[0], P(xr, z0), Y, label="B0_roller_pin")
    for k in range(1, n):
        zb = z0 + k * h
        m.joint("revolute", A[k - 1], B[k], P(xr, zb), Y, label=f"A{k - 1}_B{k}_pin")
        m.joint("revolute", B[k - 1], A[k], P(xl, zb), Y, label=f"B{k - 1}_A{k}_pin")
    m.joint("revolute", B[n - 1], plat, P(xl, ztop), Y, label="platform_pin")
    m.joint("prismatic", plat, roller1, P(xr, ztop), X, label="top_roller_slide")
    for k in range(n):
        m.joint("revolute", A[k], B[k], P(0, z0 + k * h + 0.5 * h), Y, cut=True, label=f"mid_pin{k}_cut")
    m.joint("revolute", roller1, A[n - 1], P(xr, ztop), Y, cut=True, label="top_roller_cut")
    # the ram: a barrel on a trunnion at the chassis front, its rod pinned to a cross bar on the bottom A arm
    Pc0 = P(0.95, z0 + 0.02)
    Pr = P(xl, z0) + 0.6 * (P(xr, z0 + h) - P(xl, z0))
    m.rod(A[0], Pr + np.array([0, -0.4, 0]), Pr + np.array([0, 0.4, 0]), 0.03, color=STEEL)
    u = (Pr - Pc0) / np.linalg.norm(Pr - Pc0)
    Lc = float(np.linalg.norm(Pr - Pc0))
    barrel = m.body("lift_barrel", Pc0 + 0.3 * Lc * u, 3000, DARK)
    m.tube(barrel, Pc0 + 0.03 * u, Pc0 + 0.62 * Lc * u, 0.06)
    rod = m.body("lift_rod", Pc0 + 0.7 * Lc * u, 3000, STEEL)
    m.rod(rod, Pc0 + 0.3 * Lc * u, Pr, 0.028)
    m.cyl(rod, Pr, Y, 0.045, 0.05)
    m.joint("revolute", ch, barrel, Pc0, Y, label="lift_trunnion")
    m.joint("prismatic", barrel, rod, Pc0, u, label="lift_ram", ke=RAM_KE, kd=RAM_KD)
    m.joint("revolute", rod, A[0], Pr, Y, cut=True, label="lift_eye_cut")
    return m


# ----------------------------------------------------------------------------------------------- motion


def _minjerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s)), 30.0 * s * s * (1.0 - s) ** 2


def stroke(t):
    """Ram stroke [m] and rate [m/s] at time t [s] (without the preload)."""
    if t <= KNOTS[0][0]:
        return KNOTS[0][1], 0.0
    for (ta, va), (tb, vb) in zip(KNOTS[:-1], KNOTS[1:], strict=True):
        if t <= tb:
            w, dw = _minjerk((t - ta) / (tb - ta))
            return va + (vb - va) * w, (vb - va) * dw / (tb - ta)
    return KNOTS[-1][1], 0.0


def target_table(dt, n_steps, preload):
    """(n_steps, 2) ram target position [m] and rate [m/s] at the END of each solver step k, t = (k + 1) dt."""
    rows = []
    for k in range(n_steps):
        s, ds = stroke((k + 1) * dt)
        rows.append((preload + s, ds))
    return np.array(rows, dtype=np.float64)


# ----------------------------------------------------------------------------------------------- model


def build_model(mech: Mech, world_count: int, kamino: bool = False):
    """``world_count`` copies of the lift at the same pose (spacing 0; nothing collides).

    Tree joints form one articulation; the cut joints are loop-closing joints outside it. The shapes carry the
    mass (their densities) and are drawn, but take no contact, so MuJoCo drops them as visual-only geoms.
    """
    t = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    ids = []
    for body in mech.bodies:
        bid = t.add_link(xform=wp.transform(wp.vec3(*body.pos), wp.quat_identity()), label=body.name)
        ids.append(bid)
        for s in body.shapes:
            cfg = newton.ModelBuilder.ShapeConfig(
                density=body.density if s.density is None else s.density,
                has_shape_collision=False,
                has_particle_collision=False,
                mu=0.8,
            )
            xf = wp.transform(wp.vec3(*(s.pos - body.pos)), wp.quat(*s.quat))
            kw = dict(xform=xf, cfg=cfg, color=s.color or body.color)
            if s.kind == "capsule":
                t.add_shape_capsule(bid, radius=s.size[0], half_height=s.size[1], **kw)
            elif s.kind == "cylinder":
                t.add_shape_cylinder(bid, radius=s.size[0], half_height=s.size[1], **kw)
            else:
                t.add_shape_box(bid, hx=s.size[0], hy=s.size[1], hz=s.size[2], **kw)
    tree, jid = [], {}
    for j in [j for j in mech.joints if not j.cut] + [j for j in mech.joints if j.cut]:
        pp = j.anchor if j.parent < 0 else j.anchor - mech.bodies[j.parent].pos
        cp = j.anchor - mech.bodies[j.child].pos
        kw = dict(
            parent=ids[j.parent] if j.parent >= 0 else -1,
            child=ids[j.child],
            parent_xform=wp.transform(wp.vec3(*pp), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*cp), wp.quat_identity()),
            label=j.label,
            collision_filter_parent=True,
        )
        if j.kind == "fixed":
            k = t.add_joint_fixed(**kw)
        else:
            if j.cut or not (j.ke or j.kd):
                drive = dict(target_ke=0.0, target_kd=0.0, actuator_mode=newton.JointTargetMode.NONE)
            else:
                drive = dict(target_ke=j.ke, target_kd=j.kd, actuator_mode=newton.JointTargetMode.POSITION_VELOCITY)
            add = t.add_joint_revolute if j.kind == "revolute" else t.add_joint_prismatic
            k = add(axis=wp.vec3(*j.axis), armature=0.0, friction=0.0, **drive, **kw)
        jid[j.label] = k
        if not j.cut:
            tree.append(k)
    t.add_articulation(tree, label=mech.name)

    main = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    if kamino:
        newton.solvers.SolverKamino.register_custom_attributes(main)
    main.replicate(t, world_count, spacing=(0.0, 0.0, 0.0))
    return main.finalize(), t, jid


def apply_mujoco_options(solver, settings):
    """MuJoCo options the constructor does not take, set on the MJWarp model after it is built.

    ``eq_solref`` / ``eq_solimp`` go to every equality (the CONNECT pairs SolverMuJoCo makes from the loop joints),
    ``disable_flags`` names mujoco_warp ``DisableBit`` flags to set.
    """
    import mujoco_warp as mjw

    m = solver.mjw_model
    for name in settings.get("disable_flags", []):
        m.opt.disableflags |= int(getattr(mjw.DisableBit, name.upper()))
    if "eq_solref" in settings:
        v = m.eq_solref.numpy()
        v[..., 0], v[..., 1] = settings["eq_solref"]
        m.eq_solref.assign(v)
    if "eq_solimp" in settings:
        v = m.eq_solimp.numpy()
        v[..., : len(settings["eq_solimp"])] = settings["eq_solimp"]
        m.eq_solimp.assign(v)


def quat_rot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def quat_angle(qa, qb):
    """Rotation angle [rad] between unit quaternions (xyzw), from atan2 of the relative quaternion."""
    qa = qa / np.linalg.norm(qa, axis=-1, keepdims=True)
    qb = qb / np.linalg.norm(qb, axis=-1, keepdims=True)
    va, wa, vb, wb = qa[..., :3], qa[..., 3], qb[..., :3], qb[..., 3]
    w = wb * wa + np.einsum("...k,...k->...", vb, va)
    v = wb[..., None] * va - wa[..., None] * vb - np.cross(vb, va)
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), np.abs(w))


@wp.kernel(enable_backward=False)
def _set_ram_target(
    table: wp.array2d[float],
    step: wp.array[int],
    q0: int,
    nq: int,
    d0: int,
    nqd: int,
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    w = wp.tid()
    k = step[0] % table.shape[0]  # the cycle repeats
    target_q[w * nq + q0] = table[k, 0]
    target_qd[w * nqd + d0] = table[k, 1]


@wp.kernel(enable_backward=False)
def _advance(step: wp.array[int]):
    step[0] = step[0] + 1


class Example:
    # tier H of the study: worst over every recorded frame and sampled world
    max_gap_mm = 0.1
    max_pos_mm = 0.5
    max_tilt_deg = 0.05

    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.world_count = int(getattr(args, "world_count", None) or 1)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.ref = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference.npz"))
        self.mech = build_mech()
        self.model, template, jid = build_model(self.mech, self.world_count, kamino=self.preset.kind == "kamino")
        self.build_solver()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)

        # ram targets: one row per solver step of the cycle, float32 on the device, indexed by a step counter
        W = self.world_count
        steps = round(DURATION * self.fps * self.sim_substeps)
        table = target_table(self.sim_dt, steps, float(self.ref["preload"]))
        device = self.model.device
        self._table = wp.array(table.astype(np.float32), dtype=float, device=device)
        self._ram = (
            int(template.joint_q_start[jid["lift_ram"]]),
            self.model.joint_coord_count // W,
            int(template.joint_qd_start[jid["lift_ram"]]),
            self.model.joint_dof_count // W,
        )
        self._step = wp.zeros(1, dtype=int, device=device)

        # test mode: body poses of up to 11 worlds spread over the range, every frame (frame 0 = the build pose)
        self._nb = self.model.body_count // W
        self._sample = (
            [0] if W == 1 else sorted({0, W - 1, *[int(x) for x in np.linspace(1, W - 2, 9).round() if 0 < x < W - 1]})
        )
        self._finite = True
        self._rec = [self._record()] if self.test_mode else []

        self.viewer.set_model(self.model)
        pos, pitch, yaw = camera_from_eye((4.6, -9.2, 4.2), (0.0, 0.0, 2.7))
        self.viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
        self.capture()

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        self.solver = self.preset.make_solver(self.model)
        if self.preset.kind == "mujoco":
            apply_mujoco_options(self.solver, self.preset.model)

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            wp.launch(
                _set_ram_target,
                dim=self.world_count,
                inputs=[self._table, self._step, *self._ram],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
                device=self.model.device,
            )
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            wp.launch(_advance, dim=1, inputs=[self._step], device=self.model.device)
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # the graph starts from state_0 every frame: with an odd count, copy the last result back
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def _record(self):
        bq = self.state_0.body_q.numpy().reshape(self.world_count, self._nb, 7)
        self._finite = self._finite and bool(np.isfinite(bq).all())
        return bq[self._sample].astype(np.float64)

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        if self.test_mode and len(self._rec) < len(self.ref["t"]):
            self._rec.append(self._record())

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def score(self):
        """Worst loop gap [mm], body position error [mm] and platform tilt [deg] against reference.npz."""
        rec = np.array(self._rec)  # (frames, sampled worlds, bodies, 7)
        P, Q = rec[..., :3], rec[..., 3:7]
        out = {"frames": len(rec) - 1, "worlds": len(self._sample)}
        gaps = []
        for j in (j for j in self.mech.joints if j.cut):
            pa = P[:, :, j.parent] + quat_rot(Q[:, :, j.parent], j.anchor - self.mech.bodies[j.parent].pos)
            pc = P[:, :, j.child] + quat_rot(Q[:, :, j.child], j.anchor - self.mech.bodies[j.child].pos)
            gaps.append(np.linalg.norm(pa - pc, axis=-1).max())
        out["gap_mm"] = 1e3 * float(max(gaps))
        if self.fps == int(self.ref["fps"]):  # positions and tilt need the reference's frame times
            n = min(len(rec), len(self.ref["t"]))
            out["pos_mm"] = 1e3 * float(np.linalg.norm(P[:n] - self.ref["body_pos"][:n, None], axis=-1).max())
            ip = [b.name for b in self.mech.bodies].index("platform")
            ref_q = np.broadcast_to(self.ref["platform_quat"][:n, None], Q[:n, :, ip].shape)
            out["tilt_deg"] = float(np.degrees(quat_angle(Q[:n, :, ip], ref_q)).max())
        return out

    def test_final(self):
        """Finite in every world; loops closed; bodies and platform on the reference cycle (tier H)."""
        for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        assert self._finite, "a body pose went non-finite during the run"
        ref_fps = int(self.ref["fps"])
        assert self.fps == ref_fps, f"reference.npz is sampled at {ref_fps} fps; the preset runs at {self.fps}"
        assert len(self._rec) == len(self.ref["t"]), f"{len(self._rec)} of the reference's {len(self.ref['t'])} frames"
        s = self.score()
        print("scissor lift vs reference: " + ", ".join(f"{k} {v:.4g}" for k, v in s.items()))
        assert s["gap_mm"] <= self.max_gap_mm, f"worst loop gap {s['gap_mm']:.4f} mm > {self.max_gap_mm} mm"
        if "pos_mm" in s:
            assert s["pos_mm"] <= self.max_pos_mm, f"bodies {s['pos_mm']:.4f} mm from the reference"
            assert s["tilt_deg"] <= self.max_tilt_deg, f"platform tilted {s['tilt_deg']:.5f} deg from the reference"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
