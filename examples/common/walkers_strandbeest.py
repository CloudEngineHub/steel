# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Theo Jansen's Strandbeest walker for the impact examples (loop_strandbeest_terrain, loop_strandbeest_blocks).

Shared by the two scenes of the "Jansen walkers under impacts" studies: the walker (bodies, shapes, tree joints and
24 revolute loop closures, built as the studies' tooling builds it), the wind load, the torque-limited crank motor
with anti-windup, the seeded per-world jitter of the throw schedules, and the measurement kernels the examples'
checks use (closure gaps in float64, contact penetration per contact class, block distances).

The walker: a free frame, one crank with four throws (0, 180, 90 and 270 deg) and a mirrored pair of Jansen legs on
each throw. Each leg is six links (j, k, c, f and the triangles bde and ghi) on Jansen's link lengths (in cm: a 38,
b 41.5, c 39.3, d 40.1, e 55.8, f 39.4, g 36.7, h 65.7, i 49.0, j 50.0, k 61.9, l 7.8, m 15.0) and closes three
loops: 50 bodies, 55 tree DOFs, 24 revolute closures, eight sphere feet (r 3 cm). A PD drive (ke 3000 N m/rad,
kd 60 N m s/rad) turns the crank to 0.5 rev/s after a 1 s ramp; the walker heads toward -x. Every body is built at
its reference pose with an identity orientation and every joint frame is world-aligned at its anchor, so each
closure's two anchors coincide at the start.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import warp as wp

import newton

G = 9.81  # [m/s^2]
FPS = 60.0  # [Hz] frame rate of every schedule
# Jansen's link lengths [cm] and the circle-intersection branches that give the flat-bottomed foot path
L = dict(a=38.0, b=41.5, c=39.3, d=40.1, e=55.8, f=39.4, g=36.7, h=65.7, i=49.0, j=50.0, k=61.9, l=7.8, m=15.0)
BRANCH = (1, 1, 0, 1, 1)
SCALE = 0.01  # [m per cm]
HEIGHT = 0.918 + 0.03 + 0.004  # [m] crank axle height: feet 4 mm above the ground at the start
AXLE_Y = (-0.45, -0.15, 0.15, 0.45)  # [m] the four crank throws along the axle
PHASES = (0.0, math.pi, 0.5 * math.pi, 1.5 * math.pi)  # [rad] their crank angles
FOOT_RADIUS = 0.03  # [m]
CRANK_KE, CRANK_KD = 3000.0, 60.0  # [N m/rad], [N m s/rad]
RATE = 0.5  # [rev/s] crank speed after the ramp
RAMP = 1.0  # [s]
DIRECTION = -1.0  # the crank turns backwards: the walker walks toward -x
OMEGA = 2.0 * math.pi * RATE * DIRECTION  # [rad/s]
MU = 1.0  # friction of every shape
X_AXIS, Y_AXIS = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


# --------------------------------------------------------------------------------------------- walker geometry
def circle_points(c1, r1, c2, r2):
    """Both intersections of two circles in a plane."""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    d = np.linalg.norm(c2 - c1)
    a = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h = math.sqrt(r1 * r1 - a * a)
    e = (c2 - c1) / d
    p = c1 + a * e
    n = np.array([-e[1], e[0]])
    return p + h * n, p - h * n


def leg_points(theta: float) -> dict:
    """Joint points of one leg in its plane [cm] at crank angle ``theta`` [rad]; the crank axle is the origin."""
    z = np.array([L["m"] * math.cos(theta), L["m"] * math.sin(theta)])
    y = np.array([-L["a"], -L["l"]])
    x = circle_points(z, L["j"], y, L["b"])[BRANCH[0]]
    w = circle_points(x, L["e"], y, L["d"])[BRANCH[1]]
    v = circle_points(z, L["k"], y, L["c"])[BRANCH[2]]
    u = circle_points(w, L["f"], v, L["g"])[BRANCH[3]]
    t = circle_points(u, L["h"], v, L["i"])[BRANCH[4]]
    return dict(Z=z, Y=y, X=x, W=w, V=v, U=u, T=t)


def quat_z_to(d) -> np.ndarray:
    """Quaternion (x, y, z, w) rotating +z onto direction ``d``."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    c = float(d[2])
    if c > 1 - 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    if c < -1 + 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    ax = np.cross([0.0, 0.0, 1.0], d)
    ax /= np.linalg.norm(ax)
    a = math.acos(max(-1.0, min(1.0, c)))
    return np.concatenate([ax * math.sin(a / 2), [math.cos(a / 2)]])


def rot_to_quat(m) -> np.ndarray:
    """Quaternion (x, y, z, w) of a rotation matrix."""
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


@dataclasses.dataclass
class Shape:
    kind: str  # capsule | box | sphere
    pos: np.ndarray  # [m] world position at the build pose
    quat: np.ndarray  # (x, y, z, w)
    size: tuple  # capsule (radius, half height), box half extents, sphere (radius,) [m]
    foot: bool = False


@dataclasses.dataclass
class Body:
    name: str
    pos: np.ndarray  # [m]
    density: float  # [kg/m^3] of every shape of the body
    shapes: list = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Joint:
    kind: str  # free | revolute
    parent: int  # walker body index, -1 = world
    child: int
    anchor: np.ndarray  # [m] world anchor at the build pose
    cut: bool  # a loop closure, left out of the articulation
    label: str
    ke: float = 0.0
    kd: float = 0.0


class Walker:
    """Bodies, shapes and joints of one walker (the studies' ``jansen.build("walker")``, same order)."""

    def __init__(self):
        self.bodies: list[Body] = []
        self.joints: list[Joint] = []
        s, H = SCALE, HEIGHT
        self.frame = self._body("frame", (0.0, 0.0, H), 300.0)
        self.joints.append(Joint("free", -1, self.frame, np.array([0.0, 0.0, H]), False, "frame_free"))
        self._box(self.frame, (0.0, 0.0, H + 0.09), (0.5, 0.56, 0.015))  # deck
        for y in AXLE_Y:
            for sg in (1, -1):
                pin = (sg * -s * L["a"], y, H - s * L["l"])
                self._rod(self.frame, (pin[0], y - 0.06, pin[2]), (pin[0], y + 0.06, pin[2]), 0.012)
                self._bar(self.frame, pin, (0.0, y, H + 0.08), 0.03, 0.02)
        self.crank = self._body("crank", (0.0, 0.0, H), 800.0)
        self._rod(self.crank, (0.0, AXLE_Y[0] - 0.1, H), (0.0, AXLE_Y[-1] + 0.1, H), 0.02)
        for y, ph in zip(AXLE_Y, PHASES, strict=True):
            zp = np.array([s * L["m"] * math.cos(ph), y, H + s * L["m"] * math.sin(ph)])
            self._bar(self.crank, (0.0, y - 0.045, H), zp + np.array([0.0, -0.045, 0.0]), 0.04, 0.012)
            self._rod(self.crank, zp + np.array([0.0, -0.05, 0.0]), zp + np.array([0.0, 0.05, 0.0]), 0.011)
        self.joints.append(Joint("revolute", self.frame, self.crank, np.array([0.0, 0.0, H]), False, "crank",
                                 CRANK_KE, CRANK_KD))  # fmt: skip
        for n, (y, ph) in enumerate(zip(AXLE_Y, PHASES, strict=True)):
            self._leg(ph, False, y, f"L{n}a")
            self._leg(ph, True, y, f"L{n}b")

    def _body(self, name, pos, density):
        self.bodies.append(Body(name, np.asarray(pos, float), density))
        return len(self.bodies) - 1

    def _rod(self, b, p, q, r, foot=False):
        p, q = np.asarray(p, float), np.asarray(q, float)
        ln = float(np.linalg.norm(q - p))
        self.bodies[b].shapes.append(Shape("capsule", 0.5 * (p + q), quat_z_to(q - p), (r, max(0.5 * ln, 1e-4))))

    def _box(self, b, c, half):
        self.bodies[b].shapes.append(Shape("box", np.asarray(c, float), np.array([0.0, 0.0, 0.0, 1.0]), tuple(half)))

    def _bar(self, b, p, q, width, thickness):
        """Flat bar (box) from p to q, ``width`` across along y and ``thickness`` thick."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        ln = float(np.linalg.norm(q - p))
        ex = (q - p) / ln
        ez = np.cross(ex, Y_AXIS)
        if np.linalg.norm(ez) < 1e-9:
            ez = np.cross(ex, X_AXIS)
        ez /= np.linalg.norm(ez)
        ey = np.cross(ez, ex)
        rot = rot_to_quat(np.stack([ex, ey, ez], axis=1))
        self.bodies[b].shapes.append(Shape("box", 0.5 * (p + q), rot, (0.5 * ln, 0.5 * width, 0.5 * thickness)))

    def _leg(self, phase, mirror, y, tag):
        """One leg at crank angle ``phase``; ``mirror`` reflects it about the crank's vertical plane."""
        p2 = leg_points(math.pi - phase if mirror else phase)
        sg = -1.0 if mirror else 1.0

        def P(name, dy=0.0):
            u, v = p2[name]
            return np.array([sg * SCALE * u, y + dy, HEIGHT + SCALE * v])

        dj, r = 0.022, 0.011  # crossing links sit 22 mm apart along the axle so they do not pass through each other
        bj = self._body(f"{tag}_j", 0.5 * (P("Z") + P("X")), 600.0)
        self._rod(bj, P("Z", dj), P("X", dj), r)
        bk = self._body(f"{tag}_k", 0.5 * (P("Z") + P("V")), 600.0)
        self._rod(bk, P("Z", dj), P("V", dj), r)
        bt = self._body(f"{tag}_bde", (P("Y") + P("X") + P("W")) / 3, 600.0)
        for a, b in (("Y", "X"), ("X", "W"), ("W", "Y")):
            self._rod(bt, P(a), P(b), r)
        bc = self._body(f"{tag}_c", 0.5 * (P("Y") + P("V")), 600.0)
        self._rod(bc, P("Y", -dj), P("V", -dj), r)
        bf = self._body(f"{tag}_f", 0.5 * (P("W") + P("U")), 600.0)
        self._rod(bf, P("W", dj), P("U", dj), r)
        bft = self._body(f"{tag}_foot", (P("U") + P("V") + P("T")) / 3, 600.0)
        for a, b in (("U", "V"), ("V", "T"), ("T", "U")):
            self._rod(bft, P(a), P(b), r)
        self.bodies[bft].shapes.append(Shape("sphere", P("T"), np.array([0.0, 0.0, 0.0, 1.0]), (FOOT_RADIUS,), True))
        for label, parent, child, at, cut in (
            ("Y_bde", self.frame, bt, "Y", False),
            ("Y_c", self.frame, bc, "Y", False),
            ("Z_j", self.crank, bj, "Z", False),
            ("Z_k", self.crank, bk, "Z", False),
            ("W_f", bt, bf, "W", False),
            ("V_foot", bc, bft, "V", False),
            ("X_cut", bj, bt, "X", True),
            ("V_cut", bk, bc, "V", True),
            ("U_cut", bf, bft, "U", True),
        ):
            self.joints.append(Joint("revolute", parent, child, P(at), cut, f"{tag}_{label}"))

    @property
    def feet(self) -> list[tuple[int, np.ndarray]]:
        """(walker body, body-local centre [m]) of each foot sphere."""
        return [(i, s.pos - b.pos) for i, b in enumerate(self.bodies) for s in b.shapes if s.foot]

    def add_bodies(self, builder: newton.ModelBuilder, shape_cfg) -> dict:
        """Add the walker's bodies and shapes; ``shape_cfg(body, shape)`` returns each shape's ShapeConfig."""
        ids, foot_shapes, link_shapes = [], [], []
        for body in self.bodies:
            bid = builder.add_link(xform=wp.transform(wp.vec3(*body.pos), wp.quat_identity()), label=body.name)
            ids.append(bid)
            for s in body.shapes:
                cfg = shape_cfg(body, s)
                xf = wp.transform(wp.vec3(*(s.pos - body.pos)), wp.quat(*s.quat))
                if s.kind == "capsule":
                    k = builder.add_shape_capsule(bid, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=cfg)
                elif s.kind == "box":
                    k = builder.add_shape_box(bid, xform=xf, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=cfg)
                else:
                    k = builder.add_shape_sphere(bid, xform=xf, radius=s.size[0], cfg=cfg)
                (foot_shapes if s.foot else link_shapes).append(k)
        return dict(ids=ids, foot_shapes=foot_shapes, link_shapes=link_shapes)

    def _add_joint(self, builder, ids, j: Joint, filter_parent: bool) -> int:
        if j.kind == "free":  # the frame's shapes keep colliding with the ground
            return builder.add_joint_free(child=ids[j.child], label=j.label, collision_filter_parent=False)
        driven = (j.ke or j.kd) and not j.cut
        pp = j.anchor if j.parent < 0 else j.anchor - self.bodies[j.parent].pos
        return builder.add_joint_revolute(
            parent=ids[j.parent] if j.parent >= 0 else -1,
            child=ids[j.child],
            parent_xform=wp.transform(wp.vec3(*pp), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*(j.anchor - self.bodies[j.child].pos)), wp.quat_identity()),
            axis=wp.vec3(*Y_AXIS),
            target_ke=j.ke if driven else 0.0,
            target_kd=j.kd if driven else 0.0,
            actuator_mode=newton.JointTargetMode.POSITION_VELOCITY if driven else newton.JointTargetMode.NONE,
            armature=0.0,
            damping=0.0,
            friction=0.0,
            label=j.label,
            collision_filter_parent=filter_parent,
        )

    def add_tree_joints(self, builder, ids, filter_parent: bool) -> tuple[list[int], dict[str, int]]:
        """Add the tree joints (frame free joint first); returns their indices and the indices by label."""
        tree, by_label = [], {}
        for j in self.joints:
            if not j.cut:
                k = self._add_joint(builder, ids, j, filter_parent)
                tree.append(k)
                by_label[j.label] = k
        return tree, by_label

    def add_closures(self, builder, ids, filter_parent: bool) -> list[int]:
        """Add the 24 loop-closing revolute joints (not in any articulation)."""
        return [self._add_joint(builder, ids, j, filter_parent) for j in self.joints if j.cut]


# --------------------------------------------------------------------------------------------- schedules
def jitter_schedules(base: dict, world_ids, spin: float, seed: int = 12345) -> dict:
    """Per-world throw and wind schedules: world 0 runs ``base``, world g > 0 a seeded jitter of it.

    The studies' ``world_schedules``, vectorized: world g draws from ``default_rng([seed, g])`` in the same order
    (per launch: time +-0.1 s on the frame grid, aim +-4 cm, speed +-8 %, spin up to ``spin`` [rad/s], orientation;
    per gust: time +-0.15 s, amplitude +-15 %; then the steady wind +-10 %), so any slice of worlds is the same set of
    ensemble members. ``world_ids`` [W] are the jitter indices of the worlds. Returns arrays over (W, launches) and
    (W, gusts): ``lframe`` launch frame, ``p``, ``v``, ``w`` (W, K, 3), ``q`` (W, K, 4), ``steady`` (W, 3) and
    ``g_t0``, ``g_dur`` (W, NG), ``g_a`` (W, NG, 3); wind in units of g.
    """
    launches, gusts = base["launches"], base["gusts"]
    K, NG = len(launches), len(gusts)
    t0 = np.array([ln["t"] for ln in launches])
    tf0 = np.array([ln["flight"] for ln in launches])
    tgt0 = np.array([ln["target"] for ln in launches])
    p0 = np.array([ln["p"] for ln in launches])
    v0 = np.array([ln["v"] for ln in launches])
    w0 = np.array([ln["w"] for ln in launches])
    q0 = np.array([ln["q"] for ln in launches])
    gt0 = np.array([g["t0"] for g in gusts])
    gdur = np.array([g["dur"] for g in gusts])
    ga0 = np.array([g["a"] for g in gusts])
    ids = np.asarray(world_ids, dtype=np.int64)
    uniq, inverse = np.unique(ids, return_inverse=True)
    n = len(uniq)
    t = np.tile(t0, (n, 1))
    p = np.tile(p0, (n, 1, 1))
    v = np.tile(v0, (n, 1, 1))
    w = np.tile(w0, (n, 1, 1))
    q = np.tile(q0, (n, 1, 1))
    steady = np.tile(np.asarray(base["steady"], float), (n, 1))
    g_t0 = np.tile(gt0, (n, 1))
    g_a = np.tile(ga0, (n, 1, 1))
    for i, g in enumerate(uniq):
        if g == 0:
            continue
        r = np.random.default_rng([seed, int(g)]).random(K * 11 + NG * 2 + 1)
        rl = r[: K * 11].reshape(K, 11)
        t[i] = t0 + np.round((-0.1 + 0.2 * rl[:, 0]) * FPS) / FPS
        tg = tgt0 + (-0.04 + 0.08 * rl[:, 1:4])
        tf2 = tf0 / (0.92 + 0.16 * rl[:, 4])
        v[i, :, :2] = (tg[:, :2] - p0[:, :2]) / tf2[:, None]
        v[i, :, 2] = (tg[:, 2] - p0[:, 2]) / tf2 + 0.5 * G * tf2
        w[i] = -spin + 2.0 * spin * rl[:, 5:8]
        u = rl[:, 8:11]
        qq = np.stack(
            [
                np.sqrt(1 - u[:, 0]) * np.sin(2 * np.pi * u[:, 1]),
                np.sqrt(1 - u[:, 0]) * np.cos(2 * np.pi * u[:, 1]),
                np.sqrt(u[:, 0]) * np.sin(2 * np.pi * u[:, 2]),
                np.sqrt(u[:, 0]) * np.cos(2 * np.pi * u[:, 2]),
            ],
            axis=1,
        )
        q[i] = qq / np.linalg.norm(qq, axis=1, keepdims=True)
        rg = r[K * 11 : K * 11 + NG * 2].reshape(NG, 2)
        g_t0[i] = gt0 + np.round((-0.15 + 0.3 * rg[:, 0]) * FPS) / FPS
        g_a[i] = ga0 * (0.85 + 0.3 * rg[:, 1])[:, None]
        steady[i] = np.asarray(base["steady"], float) * (0.9 + 0.2 * r[-1])
    out = dict(t=t, p=p, v=v, w=w, q=q, steady=steady, g_t0=g_t0, g_dur=np.tile(gdur, (n, 1)), g_a=g_a)
    out = {k: a[inverse] for k, a in out.items()}
    out["lframe"] = np.rint(out["t"] * FPS).astype(np.int64)
    out.update(K=K, NG=NG)
    return out


# --------------------------------------------------------------------------------------------- device kernels
@wp.kernel(enable_backward=False)
def wind_forces(
    step: wp.array[wp.int32],
    dt: float,
    nbw: int,
    nwb: int,
    body_mass: wp.array[float],
    steady: wp.array[wp.vec3],
    ramp: float,
    ng: int,
    g_t0: wp.array[float],
    g_dur: wp.array[float],
    g_a: wp.array[wp.vec3],
    body_f: wp.array[wp.spatial_vector],
):
    """Wind as a COM force m_b a_w(t) on every walker body (not the blocks), after clear_forces():
    a_w = smoothstep(t / ramp) a_steady + sum over gusts of a_g sin^2(pi (t - t_g) / T_g) on t_g < t < t_g + T_g."""
    tid = wp.tid()
    w = tid // nwb
    b = w * nbw + (tid - w * nwb)
    t = float(step[0]) * dt
    x = wp.clamp(t / ramp, 0.0, 1.0)
    a = steady[w] * (x * x * (3.0 - 2.0 * x))
    for k in range(ng):
        i = w * ng + k
        s = (t - g_t0[i]) / g_dur[i]
        if s > 0.0 and s < 1.0:
            sn = wp.sin(wp.pi * s)
            a = a + g_a[i] * (sn * sn)
    body_f[b] = wp.spatial_vector(body_mass[b] * a, wp.vec3(0.0))


@wp.kernel(enable_backward=False)
def crank_targets(
    step: wp.array[wp.int32],
    dt: float,
    omega: float,
    ramp: float,
    lead: float,
    angle: wp.array[float],
    angle_index: wp.array[wp.int32],
    q_index: wp.array[wp.int32],
    qd_index: wp.array[wp.int32],
    target: wp.array[float],
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    """Torque-limited crank motor with anti-windup: the position target advances at the ramped crank speed but never
    leads or trails the crank angle ``angle[angle_index[i]]`` by more than ``lead`` = effort limit / ke."""
    i = wp.tid()
    t = float(step[0] + 1) * dt  # the target at the end of this substep
    qd = omega
    if t < ramp:
        qd = omega * t / ramp
    q = angle[angle_index[i]]
    x = wp.clamp(target[i] + qd * dt, q - lead, q + lead)
    target[i] = x
    target_q[q_index[i]] = x
    target_qd[qd_index[i]] = qd


@wp.kernel(enable_backward=False)
def crank_track(
    nbw: int,
    frame_b: int,
    crank_b: int,
    body_q: wp.array[wp.transform],
    prev: wp.array[float],
    unwrapped: wp.array[float],
):
    """Crank angle [rad] from the frame and crank poses (about the frame's y axis), unwrapped across substeps."""
    w = wp.tid()
    qf = wp.transform_get_rotation(body_q[w * nbw + frame_b])
    qc = wp.transform_get_rotation(body_q[w * nbw + crank_b])
    qr = wp.quat_inverse(qf) * qc
    a = 2.0 * wp.atan2(qr[1], qr[3])
    d = a - prev[w]  # 2 atan2(y, w) has period 4 pi; wrap the increment to (-pi, pi]
    d = d - 2.0 * wp.pi * wp.floor((d + wp.pi) / (2.0 * wp.pi))
    unwrapped[w] = unwrapped[w] + d
    prev[w] = a


@wp.kernel(enable_backward=False)
def advance(counter: wp.array[wp.int32]):
    counter[0] = counter[0] + 1


@wp.kernel(enable_backward=False)
def check_finite(body_q: wp.array[wp.transform], frame: wp.array[wp.int32], bad: wp.array[wp.int32]):
    """bad = [any body of any world non-finite, the first frame it happened]."""
    i = wp.tid()
    x = body_q[i]
    p = wp.transform_get_translation(x)
    r = wp.transform_get_rotation(x)
    if not wp.isfinite((p[0] + p[1] + p[2] + r[0] + r[1] + r[2] + r[3]) * 0.0):
        if wp.atomic_max(bad, 0, 1) == 0:
            bad[1] = frame[0]


@wp.kernel(enable_backward=False)
def track_peak(count: wp.array[wp.int32], peak: wp.array[wp.int32]):
    wp.atomic_max(peak, 0, count[0])


# --------------------------------------------------------------------------------------------- measurement
@wp.kernel(enable_backward=False)
def gather_worlds(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    worlds: wp.array[wp.int32],
    nbw: int,
    out_q: wp.array[wp.transform],
    out_qd: wp.array[wp.spatial_vector],
):
    """Copy every body of the measured worlds into the measurement model's state (same per-world layout)."""
    i = wp.tid()
    s = i // nbw
    j = worlds[s] * nbw + (i - s * nbw)
    out_q[i] = body_q[j]
    out_qd[i] = body_qd[j]


@wp.kernel(enable_backward=False)
def closure_gaps(
    f: int,
    nbw: int,
    nl: int,
    body_q: wp.array[wp.transform],
    lp: wp.array[wp.int32],
    lc: wp.array[wp.int32],
    xp: wp.array[wp.vec3d],
    xc: wp.array[wp.vec3d],
    gap: wp.array2d[wp.float64],
):
    """Worst closure gap (anchor distance [m]) of each measured world at frame f, float64 math on float32 poses."""
    s = wp.tid()
    worst = wp.float64(0.0)
    for k in range(nl):
        A = body_q[s * nbw + lp[k]]
        B = body_q[s * nbw + lc[k]]
        ra = wp.transform_get_rotation(A)
        rb = wp.transform_get_rotation(B)
        pa = wp.transform_get_translation(A)
        pb = wp.transform_get_translation(B)
        qa = wp.quatd(wp.float64(ra[0]), wp.float64(ra[1]), wp.float64(ra[2]), wp.float64(ra[3]))
        qb = wp.quatd(wp.float64(rb[0]), wp.float64(rb[1]), wp.float64(rb[2]), wp.float64(rb[3]))
        a = wp.vec3d(wp.float64(pa[0]), wp.float64(pa[1]), wp.float64(pa[2])) + wp.quat_rotate(qa, xp[k])
        b = wp.vec3d(wp.float64(pb[0]), wp.float64(pb[1]), wp.float64(pb[2])) + wp.quat_rotate(qb, xc[k])
        worst = wp.max(worst, wp.length(a - b))
    gap[f, s] = worst


NBIN = 250000  # penetration histograms: 1 um bins from -0.5 mm (the active threshold) to 249.5 mm
CLASSES = ("foot_ground", "block_ground", "block_walker", "block_block")


@wp.kernel(enable_backward=False)
def contact_reduce(
    f: int,
    count: wp.array[wp.int32],
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    shape_body: wp.array[wp.int32],
    shape_kind: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    nbw: int,
    nwb: int,
    pooled: wp.array[wp.int32],
    BW: wp.array3d[float],
    BG: wp.array3d[float],
    BB: wp.array3d[float],
    hist: wp.array2d[wp.int32],
):
    """Signed distance of every measurement contact, dot(n, x1 - x0) - thickness0 - thickness1 [m] (< 0:
    penetration), reduced per class (shape kinds 0 foot, 1 other walker shape, 2 block, 3 ground or terrain; classes
    0 foot-ground, 1 block-ground, 2 block-walker, 3 block-block): a 1 um histogram of the active samples
    (penetration > -0.5 mm) of the worlds with ``pooled`` set, and per (frame, world, block) the smallest distance
    to the walker (BW), the ground (BG) and another block (BB)."""
    c = wp.tid()
    if c >= count[0]:
        return
    s0 = shape0[c]
    s1 = shape1[c]
    if s0 < 0 or s1 < 0:
        return
    b0 = shape_body[s0]
    b1 = shape_body[s1]
    x0 = point0[c]
    x1 = point1[c]
    if b0 >= 0:
        x0 = wp.transform_point(body_q[b0], x0)
    if b1 >= 0:
        x1 = wp.transform_point(body_q[b1], x1)
    d = wp.dot(normal[c], x1 - x0) - margin0[c] - margin1[c]
    k0 = shape_kind[s0]
    k1 = shape_kind[s1]
    lo = wp.min(k0, k1)
    hi = wp.max(k0, k1)
    cls = int(-1)
    if lo == 0 and hi == 3:
        cls = 0
    elif lo == 2 and hi == 3:
        cls = 1
    elif lo <= 1 and hi == 2:
        cls = 2
    elif lo == 2 and hi == 2:
        cls = 3
    if cls < 0:
        return
    bb = b0
    if bb < 0:
        bb = b1
    w = bb // nbw
    if pooled[w] != 0 and -d > -0.5e-3:
        wp.atomic_add(hist, cls, wp.clamp(int((-d + 0.5e-3) * 1.0e6), 0, NBIN - 1), 1)
    if cls >= 1:
        for side in range(2):
            kk = k0
            bs = b0
            if side == 1:
                kk = k1
                bs = b1
            if kk == 2:
                slot = bs - w * nbw - nwb
                if cls == 1:
                    wp.atomic_min(BG, f, w, slot, d)
                elif cls == 2:
                    wp.atomic_min(BW, f, w, slot, d)
                else:
                    wp.atomic_min(BB, f, w, slot, d)


def hist_p99(h: np.ndarray) -> float:
    """p99 [mm] of a 1 um penetration histogram (bin centre); 0 with no samples."""
    n = int(h.sum())
    if n == 0:
        return 0.0
    i = int(np.searchsorted(np.cumsum(h), 0.99 * n))
    return (i + 0.5) * 1e-3 - 0.5


def qrot(q, v):
    """Rotate ``v`` by unit quaternions ``q`` (x, y, z, w), broadcasting."""
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def qrot_inv(q, v):
    qc = q.copy()
    qc[..., :3] *= -1.0
    return qrot(qc, v)


class Measurement:
    """The studies' tier measurement on a subset of worlds, every frame, outside the simulation's CUDA graph.

    The measured worlds are copied into a second model of the same scene (built by ``build(n)``), whose own
    CollisionPipeline (the scene's authored contact gaps, no speculative contacts, the same for every solver)
    finds the contacts; their signed distances give the penetration histograms per class and each block's distance
    to the walker, the ground and the other blocks. Closure gaps come from the poses in float64, and the poses and
    twists of the blocks and the frame are kept for the energy, settled-block and walk statistics.
    """

    def __init__(self, build, walker: Walker, worlds: list[int], pooled: list[bool], nbw: int, blocks: int, frames: int,
                 shape_kind_world: np.ndarray, contacts_per_world: int, broad_phase: str):  # fmt: skip
        self.model = build(len(worlds))
        self.state = self.model.state()
        self.pipeline = newton.CollisionPipeline(
            self.model, broad_phase=broad_phase, rigid_contact_max=contacts_per_world * len(worlds)
        )
        self.contacts = self.pipeline.contacts()
        self.peak = wp.zeros(1, dtype=wp.int32)
        S, K, F = len(worlds), blocks, frames
        self.S, self.K, self.F, self.nbw, self.nwb = S, K, F, nbw, len(walker.bodies)
        self.worlds = wp.array(np.asarray(worlds, np.int32), dtype=wp.int32)
        nsw = len(shape_kind_world)
        kinds = np.concatenate([np.tile(shape_kind_world, S), np.full(self.model.shape_count - nsw * S, 3, np.int32)])
        self.kinds = wp.array(kinds.astype(np.int32), dtype=wp.int32)
        self.pooled = wp.array(np.asarray(pooled, np.int32), dtype=wp.int32)
        art = self.model.joint_articulation.numpy()
        nj = self.model.joint_count // S
        cut = [j for j in range(nj) if art[j] < 0]
        X_p, X_c = self.model.joint_X_p.numpy().astype(np.float64), self.model.joint_X_c.numpy().astype(np.float64)
        self.nl = len(cut)
        self.lp = wp.array(self.model.joint_parent.numpy()[cut], dtype=wp.int32)
        self.lc = wp.array(self.model.joint_child.numpy()[cut], dtype=wp.int32)
        self.xp = wp.array(X_p[cut, :3], dtype=wp.vec3d)
        self.xc = wp.array(X_c[cut, :3], dtype=wp.vec3d)
        self.gap = wp.zeros((F, S), dtype=wp.float64)
        self.BW = wp.full((F, S, max(K, 1)), 1e9, dtype=float)
        self.BG = wp.full((F, S, max(K, 1)), 1e9, dtype=float)
        self.BB = wp.full((F, S, max(K, 1)), 1e9, dtype=float)
        self.hist = wp.zeros((len(CLASSES), NBIN), dtype=wp.int32)
        # kept per frame: the frame (body 0) and the blocks (after the walker's bodies) of every measured world
        self.keep = np.array([walker.frame, *range(self.nwb, self.nwb + K)], dtype=np.int64)
        self.body_q = []  # per frame: (S, 1 + K, 7) float32 poses
        self.body_qd = []

    def __call__(self, f: int, body_q: wp.array, body_qd: wp.array):
        S, nbw = self.S, self.nbw
        wp.launch(gather_worlds, dim=S * nbw, inputs=[body_q, body_qd, self.worlds, nbw],
                  outputs=[self.state.body_q, self.state.body_qd])  # fmt: skip
        wp.launch(closure_gaps, dim=S, inputs=[f, nbw, self.nl, self.state.body_q, self.lp, self.lc, self.xp, self.xc],
                  outputs=[self.gap])  # fmt: skip
        self.pipeline.collide(self.state, self.contacts)
        wp.launch(track_peak, dim=1, inputs=[self.contacts.rigid_contact_count, self.peak])
        c = self.contacts
        wp.launch(
            contact_reduce,
            dim=c.rigid_contact_max,
            inputs=[f, c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1, c.rigid_contact_point0,
                    c.rigid_contact_point1, c.rigid_contact_normal, c.rigid_contact_margin0, c.rigid_contact_margin1,
                    self.model.shape_body, self.kinds, self.state.body_q, nbw, self.nwb, self.pooled],
            outputs=[self.BW, self.BG, self.BB, self.hist],
        )  # fmt: skip
        self.body_q.append(self.state.body_q.numpy().reshape(S, nbw, 7)[:, self.keep])
        self.body_qd.append(self.state.body_qd.numpy().reshape(S, nbw, 6)[:, self.keep])

    def results(self) -> dict:
        """Host arrays: frame and block poses (F, S, 1 + K, 7) and twists (F, S, 1 + K, 6) in float32, worst gap (F, S) [m], BW/BG/BB (F, S, K) [m],
        histograms per class, the measurement's contact peak and capacity."""
        return dict(
            q=np.stack(self.body_q),
            qd=np.stack(self.body_qd),
            gap=self.gap.numpy(),
            BW=self.BW.numpy(),
            BG=self.BG.numpy(),
            BB=self.BB.numpy(),
            hist=self.hist.numpy(),
            contacts_peak=int(self.peak.numpy()[0]),
            contacts_max=int(self.contacts.rigid_contact_max),
        )


def box_inertia(mass: np.ndarray, half: np.ndarray) -> np.ndarray:
    """Principal inertia [kg m^2] of solid boxes of ``mass`` [kg] and half extents ``half`` [m], shape (K, 3)."""
    h2 = half**2
    return (mass[:, None] / 3.0) * np.stack([h2[:, 1] + h2[:, 2], h2[:, 0] + h2[:, 2], h2[:, 0] + h2[:, 1]], axis=1)
