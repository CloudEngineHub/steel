# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""A small toolkit for procedural looped machines: the Jansen leg, the excavator, the suspension.

The machines in ``shelf/05_looped_linkages`` and ``shelf/06_looped_linkages_contacts`` that come from the looped
linkage gallery are written with this toolkit. Every body is built at its reference pose with an identity
orientation, and every joint frame is world-aligned at that pose (anchor = a world point, axis = a world direction),
so a closure's two anchors coincide at t = 0 by construction. Tree joints go into one articulation; joints flagged
``cut`` are left out of it and become loop closures (Steel: BALL = 3 rows, REVOLUTE = 5 rows).

    m = Mech("name"); g = m.ground(); b = m.body("link"); m.rod(b, p, q, r); m.joint("revolute", g, b, p, axis=Y)
    model, jid = m.build()

An example that needs a different build (MuJoCo equalities in place of cut joints, extra model attributes) reads
``Mech.bodies`` / ``Mech.joints`` and writes its own; this module stays the shared geometry and topology.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton

X, Y, Z = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
ROWS = {"ball": 3, "revolute": 5, "fixed": 6}


def quat_z_to(d):
    """Quaternion (xyzw) rotating +Z onto direction ``d``."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    c = float(d[2])
    if c > 1 - 1e-12:
        return np.array([0, 0, 0, 1.0])
    if c < -1 + 1e-12:
        return np.array([1.0, 0, 0, 0])
    ax = np.cross([0, 0, 1.0], d)
    ax /= np.linalg.norm(ax)
    a = math.acos(max(-1.0, min(1.0, c)))
    return np.concatenate([ax * math.sin(a / 2), [math.cos(a / 2)]])


def quat_axis_angle(axis, ang):
    """Quaternion (xyzw) of a rotation by ``ang`` [rad] about ``axis``."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.concatenate([axis * math.sin(ang / 2), [math.cos(ang / 2)]])


def circle_pts(c1, r1, c2, r2):
    """Both intersections of two circles in a plane (2D points)."""
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    d = np.linalg.norm(c2 - c1)
    a = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h2 = r1 * r1 - a * a
    if h2 < 0:
        raise ValueError(f"circles do not meet (d={d:.4f}, r1={r1:.4f}, r2={r2:.4f})")
    h = math.sqrt(h2)
    e = (c2 - c1) / d
    p = c1 + a * e
    n = np.array([-e[1], e[0]])
    return p + h * n, p - h * n


@dataclass
class Shape:
    kind: str  # capsule | cylinder | box | sphere
    pos: np.ndarray  # [m] world position at the reference pose
    quat: np.ndarray  # world orientation (xyzw)
    size: tuple  # [m] radius (, half height) or box half extents
    collide: bool = False
    mu: float = 0.8
    density: float | None = None  # [kg/m^3] overrides the body's density when set


@dataclass
class Body:
    name: str
    pos: np.ndarray  # [m] body origin (world) at the reference pose
    density: float  # [kg/m^3]
    shapes: list = field(default_factory=list)
    mass: float | None = None


@dataclass
class Joint:
    kind: str  # fixed | free | revolute | prismatic | ball
    parent: int  # body index, -1 for the world
    child: int
    anchor: np.ndarray  # [m] world anchor at the reference pose
    axis: np.ndarray | None  # world axis (revolute, prismatic)
    cut: bool  # True: a loop closure, outside the articulation
    label: str
    ke: float = 0.0  # drive stiffness [N m/rad or N/m]
    kd: float = 0.0  # drive damping [N m s/rad or N s/m]
    damping: float = 0.0
    armature: float = 0.0


class Mech:
    """Bodies and joints of one machine at its reference pose, in world coordinates."""

    def __init__(self, name):
        self.name = name
        self.bodies: list[Body] = []
        self.joints: list[Joint] = []
        self.ground_plane = False
        self.free_root = None

    # ---------------------------------------------------------------- bodies and shapes (world coordinates)
    def body(self, name, pos=(0, 0, 0), density=2000.0, mass=None):
        self.bodies.append(Body(name, np.asarray(pos, float), density, mass=mass))
        return len(self.bodies) - 1

    def ground(self, name="ground", pos=(0, 0, 0)):
        """A body welded to the world: the articulation root that everything hangs off."""
        g = self.body(name, pos, density=1000.0)
        self.joints.append(Joint("fixed", -1, g, np.asarray(pos, float), None, False, f"{name}_weld"))
        return g

    def free(self, name, pos, density=1000.0):
        g = self.body(name, pos, density)
        self.free_root = g
        self.joints.append(Joint("free", -1, g, np.asarray(pos, float), None, False, f"{name}_free"))
        return g

    def _add(self, b, s):
        self.bodies[b].shapes.append(s)

    def rod(self, b, p, q, r, collide=False):
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = q - p
        ln = float(np.linalg.norm(d))
        self._add(b, Shape("capsule", 0.5 * (p + q), quat_z_to(d), (r, max(0.5 * ln, 1e-4)), collide))

    def cyl(self, b, c, axis, r, half, collide=False):
        self._add(b, Shape("cylinder", np.asarray(c, float), quat_z_to(axis), (r, half), collide))

    def tube(self, b, p, q, r):
        """Cylinder spanning p..q (flat ends)."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = q - p
        self._add(b, Shape("cylinder", 0.5 * (p + q), quat_z_to(d), (r, 0.5 * float(np.linalg.norm(d)))))

    def box(self, b, c, half, quat=(0, 0, 0, 1.0), collide=False, mu=0.8, density=None):
        self._add(b, Shape("box", np.asarray(c, float), np.asarray(quat, float), tuple(half), collide, mu, density))

    def bar(self, b, p, q, w, t, up=Z):
        """Flat bar (box) from p to q, width w along ``up`` x direction, thickness t."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        d = q - p
        ln = float(np.linalg.norm(d))
        ex = d / ln
        ez = np.cross(ex, up)
        if np.linalg.norm(ez) < 1e-9:
            ez = np.cross(ex, X)
        ez /= np.linalg.norm(ez)
        ey = np.cross(ez, ex)
        R = np.stack([ex, ey, ez], axis=1)
        self._add(b, Shape("box", 0.5 * (p + q), rot_to_quat(R), (0.5 * ln, 0.5 * w, 0.5 * t)))

    def sphere(self, b, c, r, collide=False, mu=0.8):
        self._add(b, Shape("sphere", np.asarray(c, float), np.array([0, 0, 0, 1.0]), (r,), collide, mu))

    # ---------------------------------------------------------------- joints (world anchor, world axis)
    def joint(
        self, kind, parent, child, anchor, axis=None, cut=False, label=None, ke=0.0, kd=0.0, damping=0.0, armature=0.0
    ):
        label = label or f"j{len(self.joints)}_{kind}{'_cut' if cut else ''}"
        ax = None if axis is None else np.asarray(axis, float) / np.linalg.norm(axis)
        self.joints.append(
            Joint(kind, parent, child, np.asarray(anchor, float), ax, cut, label, ke, kd, damping, armature)
        )
        return label

    def loops(self):
        """Loop count, closures per kind and Steel closure rows."""
        cuts = [j for j in self.joints if j.cut]
        return dict(
            loops=len(cuts),
            closures={k: sum(1 for j in cuts if j.kind == k) for k in sorted({j.kind for j in cuts})},
            rows=sum(ROWS[j.kind] for j in cuts),
        )

    def dof_count(self):
        """Degrees of freedom of the tree (before the closures remove theirs)."""
        n = {"revolute": 1, "prismatic": 1, "ball": 3, "free": 6, "fixed": 0}
        return sum(n[j.kind] for j in self.joints if not j.cut)

    # ---------------------------------------------------------------- build
    def build(self, gravity=-9.81, builder=None):
        """One articulation of the tree joints plus the cut joints as loop closures.

        Returns the finalized model and the joint index of every joint label. Pass ``builder`` to add the machine
        to a builder the caller made (registered custom attributes, a contact gap); it is finalized here.
        """
        b = builder or newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, gravity))
        if self.ground_plane:
            b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=1.0))
        ids = []
        for body in self.bodies:
            bid = b.add_link(xform=wp.transform(wp.vec3(*body.pos), wp.quat_identity()), label=body.name)
            ids.append(bid)
            for s in body.shapes:
                cfg = newton.ModelBuilder.ShapeConfig(
                    density=body.density if s.density is None else s.density,
                    has_shape_collision=s.collide,
                    has_particle_collision=False,
                    mu=s.mu,
                )
                xf = wp.transform(wp.vec3(*(s.pos - body.pos)), wp.quat(*s.quat))
                if s.kind == "capsule":
                    b.add_shape_capsule(bid, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=cfg)
                elif s.kind == "cylinder":
                    b.add_shape_cylinder(bid, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=cfg)
                elif s.kind == "box":
                    b.add_shape_box(bid, xform=xf, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=cfg)
                else:
                    b.add_shape_sphere(bid, xform=xf, radius=s.size[0], cfg=cfg)
        tree, jid = [], {}
        for j in [j for j in self.joints if not j.cut] + [j for j in self.joints if j.cut]:
            pp = j.anchor if j.parent < 0 else j.anchor - self.bodies[j.parent].pos
            cp = j.anchor - self.bodies[j.child].pos
            kw = dict(
                parent=ids[j.parent] if j.parent >= 0 else -1,
                child=ids[j.child],
                parent_xform=wp.transform(wp.vec3(*pp), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*cp), wp.quat_identity()),
                label=j.label,
                collision_filter_parent=True,
            )
            if j.kind == "fixed":
                k = b.add_joint_fixed(**kw)
            elif j.kind == "free":
                k = b.add_joint_free(child=kw["child"], label=j.label)
            elif j.kind == "ball":
                k = b.add_joint_ball(armature=j.armature, damping=j.damping, friction=0.0, **kw)
            else:
                drive = dict(
                    target_ke=j.ke,
                    target_kd=j.kd,
                    actuator_mode=newton.JointTargetMode.POSITION_VELOCITY
                    if (j.ke or j.kd)
                    else newton.JointTargetMode.NONE,
                )
                if j.cut:
                    drive = dict(target_ke=0.0, target_kd=0.0, actuator_mode=newton.JointTargetMode.NONE)
                fn = b.add_joint_revolute if j.kind == "revolute" else b.add_joint_prismatic
                k = fn(
                    axis=wp.vec3(*j.axis),
                    armature=0.0 if j.cut else j.armature,
                    damping=0.0 if j.cut else j.damping,
                    friction=0.0,
                    **drive,
                    **kw,
                )
            jid[j.label] = k
            if not j.cut:
                tree.append(k)
        if tree:
            b.add_articulation(tree, label=self.name)
        model = b.finalize()
        return model, jid


def rot_to_quat(R):
    """Rotation matrix (columns = frame axes) -> quaternion (xyzw)."""
    m = R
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


def _qrot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def closure_gaps(mech, body_q):
    """Per-closure anchor separation [m] for one body_q frame (builder body order == model order)."""
    out = []
    for j in mech.joints:
        if not j.cut:
            continue

        def world(b, x):
            if b < 0:
                return x
            q = body_q[b]
            return q[:3] + _qrot(q[3:7], x)

        pa = world(j.parent, j.anchor - (mech.bodies[j.parent].pos if j.parent >= 0 else 0))
        pc = world(j.child, j.anchor - mech.bodies[j.child].pos)
        out.append(float(np.linalg.norm(pa - pc)))
    return np.array(out)


def smooth(a, b, s):
    """Cosine blend from a to b for s in [0, 1]."""
    s = min(max(s, 0.0), 1.0)
    w = 0.5 - 0.5 * math.cos(math.pi * s)
    return a + (b - a) * w


def keyframes(t, keys):
    """Piecewise cosine interpolation of a list of (time, value-tuple); returns (values, rates) via finite difference."""

    def at(tt):
        if tt <= keys[0][0]:
            return np.asarray(keys[0][1], float)
        for (ta, va), (tb, vb) in zip(keys[:-1], keys[1:], strict=True):
            if tt <= tb:
                return np.array([smooth(a, b, (tt - ta) / (tb - ta)) for a, b in zip(va, vb, strict=True)])
        return np.asarray(keys[-1][1], float)

    h = 1e-3
    v = at(t)
    return v, (at(t + h) - at(t - h)) / (2 * h)
