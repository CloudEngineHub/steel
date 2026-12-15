# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Strandbeest
#
# Theo Jansen's Strandbeest walker: a free-floating frame, one crank with four throws (0, 180, 90 and 270 deg) and
# a mirrored pair of Jansen legs on each throw, eight legs in all. Each leg is six links (j, k, c, f and the two
# triangles bde and ghi) on Jansen's "holy numbers" (in cm: a 38, b 41.5, c 39.3, d 40.1, e 55.8, f 39.4, g 36.7,
# h 65.7, i 49.0, j 50.0, k 61.9, l 7.8, m 15.0) and closes three loops, so the walker is 50 bodies and 55
# degrees of freedom in its tree (6 for the frame, 1 for the crank, 48 for the legs) with 24 revolute loop
# closures. A PD drive (ke 3000 N m/rad, kd 60 N m s/rad) turns the crank to 0.5 rev/s after a 1 s ramp, and the
# eight sphere feet (r 3 cm, mu 1) walk the frame about 6.3 m along -x in 10 s.
#
# The tree is the frame (free joint), the crank and, per leg: frame -> bde and frame -> c at Y, crank -> j and
# crank -> k at the crank pin Z, bde -> f at W, c -> ghi at V. The closures are j-bde at X, k-c at V and f-ghi at U,
# REVOLUTE joints left out of the articulation. Every hinge axis is the world y axis. Every solver gets the same
# model: Steel solves the closures as loop rows, MuJoCo turns each into two CONNECT equalities along its axis, and
# Kamino treats every joint, tree or closure, as one maximal-coordinate constraint. Only the feet collide.
#
# check runs one 10 s walk and bounds the worst closure gap (0.1 mm), the crank's lag behind its target (0.1 rad:
# a jammed loop cannot follow the drive), the mean distance walked (within 5% of 6.27 m), the foot penetration and
# that the state stays finite; it prints the gap, penetration (mean / p99 / peak over feet within 0.5 mm of the
# ground) and walk of every world. There is no reference file: the check gates physical invariants (closed loops,
# a crank that follows its drive, bounded foot penetration, finite state) plus the walked distance against the
# study's 6.27 m.
#
# Command: python -m shelf run loop_strandbeest --world-count 16
#
###########################################################################

import math

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets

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
DIRECTION = -1.0  # the walker walks toward -x
WALK = 6.27  # [m] distance walked in 10 s
PITCH = 0.05  # [m] world grid pitch; worlds never touch, and a small pitch keeps far worlds near the origin
Y = np.array([0.0, 1.0, 0.0])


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


def quat_z_to(d) -> wp.quat:
    """Rotation taking +z onto direction ``d``."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    if d[2] > 1.0 - 1e-12:
        return wp.quat_identity()
    if d[2] < -1.0 + 1e-12:
        return wp.quat(1.0, 0.0, 0.0, 0.0)
    axis = np.cross([0.0, 0.0, 1.0], d)
    return wp.quat_from_axis_angle(wp.vec3(*(axis / np.linalg.norm(axis))), math.acos(float(d[2])))


class Walker:
    """Bodies, shapes and joints of one walker, every body at its build pose with an identity orientation.

    Joint frames are world-aligned at their anchor point, so a closure's two anchors coincide at the start.
    """

    def __init__(self):
        self.bodies = []  # (label, position, density)
        self.shapes = []  # (body, kind, position, rotation, size, collides)
        self.joints = []  # (label, parent, child, anchor, closure, ke, kd); parent -1 = the free joint
        frame = self._body("frame", (0.0, 0.0, HEIGHT), 300.0)
        self.joints.append(("frame", -1, frame, None, False, 0.0, 0.0))
        self._box(frame, (0.0, 0.0, HEIGHT + 0.09), (0.5, 0.56, 0.015))  # deck
        s = SCALE
        for y in AXLE_Y:
            for sign in (1.0, -1.0):
                pin = (sign * -s * L["a"], y, HEIGHT - s * L["l"])
                self._rod(frame, (pin[0], y - 0.06, pin[2]), (pin[0], y + 0.06, pin[2]), 0.012)
                self._bar(frame, pin, (0.0, y, HEIGHT + 0.08), 0.03, 0.02)
        crank = self._body("crank", (0.0, 0.0, HEIGHT), 800.0)
        self._rod(crank, (0.0, AXLE_Y[0] - 0.1, HEIGHT), (0.0, AXLE_Y[-1] + 0.1, HEIGHT), 0.02)
        for y, phase in zip(AXLE_Y, PHASES, strict=True):
            zp = np.array([s * L["m"] * math.cos(phase), y, HEIGHT + s * L["m"] * math.sin(phase)])
            self._bar(crank, (0.0, y - 0.045, HEIGHT), zp + (0.0, -0.045, 0.0), 0.04, 0.012)
            self._rod(crank, zp + (0.0, -0.05, 0.0), zp + (0.0, 0.05, 0.0), 0.011)
        self.joints.append(("crank", frame, crank, (0.0, 0.0, HEIGHT), False, CRANK_KE, CRANK_KD))
        self.feet = []  # (body, local centre) per foot
        for n, (y, phase) in enumerate(zip(AXLE_Y, PHASES, strict=True)):
            self._leg(frame, crank, phase, False, y, f"L{n}a")
            self._leg(frame, crank, phase, True, y, f"L{n}b")

    def _body(self, label, pos, density):
        self.bodies.append((label, np.asarray(pos, float), density))
        return len(self.bodies) - 1

    def _rod(self, b, p, q, r, collides=False):
        p, q = np.asarray(p, float), np.asarray(q, float)
        half = max(0.5 * float(np.linalg.norm(q - p)), 1e-4)
        self.shapes.append((b, "capsule", 0.5 * (p + q), quat_z_to(q - p), (r, half), collides))

    def _box(self, b, c, half):
        self.shapes.append((b, "box", np.asarray(c, float), wp.quat_identity(), tuple(half), False))

    def _bar(self, b, p, q, width, thickness):
        """Flat bar from p to q, ``width`` across along y and ``thickness`` thick."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        ex = (q - p) / np.linalg.norm(q - p)
        ez = np.cross(ex, Y)
        ez /= np.linalg.norm(ez)
        ey = np.cross(ez, ex)
        rot = wp.quat_from_matrix(wp.mat33(*np.stack([ex, ey, ez], axis=1).flatten().tolist()))
        size = (0.5 * float(np.linalg.norm(q - p)), 0.5 * width, 0.5 * thickness)
        self.shapes.append((b, "box", 0.5 * (p + q), rot, size, False))

    def _leg(self, frame, crank, phase, mirror, y, tag):
        """One leg at crank angle ``phase``; ``mirror`` reflects it about the crank's vertical plane."""
        p2 = leg_points(math.pi - phase if mirror else phase)
        sign = -1.0 if mirror else 1.0

        def P(name, dy=0.0):
            u, v = p2[name]
            return np.array([sign * SCALE * u, y + dy, HEIGHT + SCALE * v])

        dy, r = 0.022, 0.011  # crossing links sit 22 mm apart along the axle so they do not pass through each other
        bj = self._body(f"{tag}_j", 0.5 * (P("Z") + P("X")), 600.0)
        self._rod(bj, P("Z", dy), P("X", dy), r)
        bk = self._body(f"{tag}_k", 0.5 * (P("Z") + P("V")), 600.0)
        self._rod(bk, P("Z", dy), P("V", dy), r)
        bt = self._body(f"{tag}_bde", (P("Y") + P("X") + P("W")) / 3.0, 600.0)
        for a, b in (("Y", "X"), ("X", "W"), ("W", "Y")):
            self._rod(bt, P(a), P(b), r)
        bc = self._body(f"{tag}_c", 0.5 * (P("Y") + P("V")), 600.0)
        self._rod(bc, P("Y", -dy), P("V", -dy), r)
        bf = self._body(f"{tag}_f", 0.5 * (P("W") + P("U")), 600.0)
        self._rod(bf, P("W", dy), P("U", dy), r)
        bft = self._body(f"{tag}_ghi", (P("U") + P("V") + P("T")) / 3.0, 600.0)
        for a, b in (("U", "V"), ("V", "T"), ("T", "U")):
            self._rod(bft, P(a), P(b), r)
        self.shapes.append((bft, "sphere", P("T"), wp.quat_identity(), (FOOT_RADIUS,), True))
        self.feet.append((bft, P("T") - self.bodies[bft][1]))
        for label, parent, child, at, closure in (
            ("Y_bde", frame, bt, "Y", False),
            ("Y_c", frame, bc, "Y", False),
            ("Z_j", crank, bj, "Z", False),
            ("Z_k", crank, bk, "Z", False),
            ("W_f", bt, bf, "W", False),
            ("V_ghi", bc, bft, "V", False),
            ("X_loop", bj, bt, "X", True),
            ("V_loop", bk, bc, "V", True),
            ("U_loop", bf, bft, "U", True),
        ):
            self.joints.append((f"{tag}_{label}", parent, child, P(at), closure, 0.0, 0.0))

    def closures(self):
        """(parent, child, parent-local anchor, child-local anchor) of every loop closure."""
        out = []
        for _label, p, c, anchor, closure, _ke, _kd in self.joints:
            if closure:
                out.append((p, c, anchor - self.bodies[p][1], anchor - self.bodies[c][1]))
        return out

    def add_to(self, b: newton.ModelBuilder) -> int:
        """Add the walker to ``b``; returns the crank joint's index."""
        ids = []
        for label, pos, density in self.bodies:
            ids.append(b.add_link(xform=wp.transform(wp.vec3(*pos), wp.quat_identity()), label=label))
        for body, kind, pos, rot, size, collides in self.shapes:
            cfg = newton.ModelBuilder.ShapeConfig(
                density=self.bodies[body][2], mu=1.0, has_shape_collision=collides, has_particle_collision=False
            )
            xf = wp.transform(wp.vec3(*(pos - self.bodies[body][1])), rot)
            if kind == "capsule":
                b.add_shape_capsule(ids[body], xform=xf, radius=size[0], half_height=size[1], cfg=cfg)
            elif kind == "box":
                b.add_shape_box(ids[body], xform=xf, hx=size[0], hy=size[1], hz=size[2], cfg=cfg)
            else:
                b.add_shape_sphere(ids[body], xform=xf, radius=size[0], cfg=cfg)
        tree, crank = [], None
        joints = [j for j in self.joints if not j[4]] + [j for j in self.joints if j[4]]  # closures last
        for label, parent, child, anchor, closure, ke, kd in joints:
            if parent < 0:
                tree.append(b.add_joint_free(child=ids[child], label=label))
                continue
            frame_p = wp.transform(wp.vec3(*(anchor - self.bodies[parent][1])), wp.quat_identity())
            frame_c = wp.transform(wp.vec3(*(anchor - self.bodies[child][1])), wp.quat_identity())
            driven = ke > 0.0 or kd > 0.0
            j = b.add_joint_revolute(
                parent=ids[parent],
                child=ids[child],
                parent_xform=frame_p,
                child_xform=frame_c,
                axis=wp.vec3(*Y),
                target_ke=ke,
                target_kd=kd,
                actuator_mode=newton.JointTargetMode.POSITION_VELOCITY if driven else newton.JointTargetMode.NONE,
                armature=0.0,
                friction=0.0,
                collision_filter_parent=True,
                label=label,
            )
            if label == "crank":
                crank = j
            if not closure:
                tree.append(j)
        b.add_articulation(tree, label="strandbeest")
        return crank


@wp.kernel(enable_backward=False)
def _crank_targets(
    step: wp.array[wp.int32],
    dt: float,
    omega: float,
    ramp: float,
    q_index: wp.array[wp.int32],
    qd_index: wp.array[wp.int32],
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    i = wp.tid()
    t = float(step[0] + 1) * dt  # the target at the end of this substep
    q = omega * (t - 0.5 * ramp)
    qd = omega
    if t < ramp:
        q = 0.5 * omega * t * t / ramp
        qd = omega * t / ramp
    target_q[q_index[i]] = q
    target_qd[qd_index[i]] = qd


@wp.kernel(enable_backward=False)
def _advance(step: wp.array[wp.int32]):
    step[0] = step[0] + 1


def crank_target(t: float) -> float:
    """The crank's target angle [rad] at time ``t`` [s], as _crank_targets sets it."""
    omega = 2.0 * math.pi * RATE * DIRECTION
    return 0.5 * omega * t * t / RAMP if t < RAMP else omega * (t - 0.5 * RAMP)


def quat_rotate(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def quat_to_mat(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


class Metrics:
    """Per frame and per world, from body poses in float64: closure gaps, foot penetration, crank angle."""

    def __init__(self, walker: Walker, worlds: int):
        cl = walker.closures()
        self.W, self.nb = worlds, len(walker.bodies)
        self.cp = np.array([c[0] for c in cl])
        self.cc = np.array([c[1] for c in cl])
        self.ap = np.array([c[2] for c in cl])
        self.ac = np.array([c[3] for c in cl])
        self.fb = np.array([f[0] for f in walker.feet])
        self.fp = np.array([f[1] for f in walker.feet])
        self.gap_peak = np.zeros(worlds)  # [m]
        self.gap_sum, self.gap_n = 0.0, 0
        self.pen = []  # active penetration samples [m]
        self.pen_peak = np.full(worlds, -np.inf)
        self.lag_peak = np.zeros(worlds)  # [rad]
        self.crank = None  # unwrapped crank angle per world [rad]
        self.start = None  # frame origin per world at the start [m]
        self.last = None

    def __call__(self, body_q: np.ndarray, t: float):
        B = body_q.reshape(self.W, self.nb, 7).astype(np.float64)
        pos, q = B[..., :3], B[..., 3:]
        if self.start is None:
            self.start = pos[:, 0].copy()
        gap = np.linalg.norm(
            pos[:, self.cp]
            + quat_rotate(q[:, self.cp], self.ap)
            - pos[:, self.cc]
            - quat_rotate(q[:, self.cc], self.ac),
            axis=2,
        )
        self.gap_peak = np.fmax(self.gap_peak, gap.max(axis=1))
        self.gap_sum += float(gap.sum())
        self.gap_n += gap.size
        pen = FOOT_RADIUS - (pos[:, self.fb, 2] + quat_rotate(q[:, self.fb], self.fp)[..., 2])
        self.pen.append(pen[pen > -0.5e-3])
        self.pen_peak = np.fmax(self.pen_peak, pen.max(axis=1))
        # crank angle about +y relative to the frame, unwrapped from frame to frame
        R = np.einsum("wji,wjk->wik", quat_to_mat(q[:, 0]), quat_to_mat(q[:, 1]))
        angle = np.arctan2(R[:, 0, 2], R[:, 0, 0])
        if self.crank is None:
            self.crank = angle
        else:
            self.crank = self.crank + (angle - self.crank + np.pi) % (2.0 * np.pi) - np.pi
        self.lag_peak = np.fmax(self.lag_peak, np.abs(self.crank - crank_target(t)))
        self.last = pos[:, 0].copy()

    def summary(self) -> dict:
        pen = np.concatenate(self.pen) if self.pen else np.zeros(0)
        if pen.size == 0:  # no foot came within 0.5 mm of the ground
            pen = np.full(1, np.nan)
        walk = np.linalg.norm((self.last - self.start)[:, :2], axis=1)
        return dict(
            gap_mean_mm=1e3 * self.gap_sum / max(self.gap_n, 1),
            gap_peak_mm=1e3 * float(self.gap_peak.max()),
            pen_mean_mm=1e3 * float(pen.mean()),
            pen_p99_mm=1e3 * float(np.percentile(pen, 99)),
            pen_peak_mm=1e3 * float(self.pen_peak.max()),
            crank_lag_max_rad=float(self.lag_peak.max()),
            walk_min_m=float(walk.min()),
            walk_mean_m=float(walk.mean()),
            walk_max_m=float(walk.max()),
        )


class Example:
    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.world_count = int(getattr(args, "world_count", 1) or 1)
        kind = self.preset.kind

        self.walker = Walker()
        walker_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        if kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(walker_builder)
        if kind == "steel":
            newton.solvers.SolverSteel.register_custom_attributes(walker_builder)
        crank = self.walker.add_to(walker_builder)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        if kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)
        if kind == "steel":
            newton.solvers.SolverSteel.register_custom_attributes(builder)
        side = math.ceil(math.sqrt(self.world_count))
        xforms = [
            wp.transform(wp.vec3((w % side) * PITCH, (w // side) * PITCH, 0.0), wp.quat_identity())
            for w in range(self.world_count)
        ]
        builder.replicate(walker_builder, self.world_count, xforms=xforms)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=1.0))
        self.model = builder.finalize()
        if kind == "steel" and self.preset.model.get("rigid_body_angular_damping") is not None:
            # Steel damps free bodies' angular velocity by 0.05 1/s by default; the walker's frame should not be
            self.model.steel.rigid_body_angular_damping.fill_(
                float(self.preset.model.need("rigid_body_angular_damping"))
            )

        nj = self.model.joint_count // self.world_count
        q_start, qd_start = self.model.joint_q_start.numpy(), self.model.joint_qd_start.numpy()
        self._q_index = wp.array([int(q_start[crank + w * nj]) for w in range(self.world_count)], dtype=wp.int32)
        self._qd_index = wp.array([int(qd_start[crank + w * nj]) for w in range(self.world_count)], dtype=wp.int32)
        self._step = wp.zeros(1, dtype=wp.int32)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        self.build_solver()
        if kind == "kamino":
            self.solver.reset(state=self.state_0)
            self.state_1.assign(self.state_0)

        self.metrics = Metrics(self.walker, self.world_count) if self.test_mode else None
        if self.metrics is not None:
            self.metrics(self.state_0.body_q.numpy(), 0.0)
        self._frames = 0

        self.viewer.set_model(self.model)
        if self.world_count > 1:
            self.viewer.set_world_offsets((2.5, 2.0, 0.0))
        self.viewer.set_camera(pos=wp.vec3(1.2, -3.2, 1.4), pitch=-12.0, yaw=110.0)
        self.capture()

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        kind = self.preset.kind
        per_world = self.preset.collision.get("rigid_contact_max_per_world")
        # The pipeline first: it publishes its contact capacity to the model, and the solver sizes its contact arrays
        # from that (the default estimate is far larger than the eight feet need)
        self.collision_pipeline = newton.CollisionPipeline(
            self.model, rigid_contact_max=None if per_world is None else int(per_world) * self.world_count
        )
        self.contacts = self.collision_pipeline.contacts()
        if kind == "kamino":
            config = self.preset.make_config(self.model)
            config.use_collision_detector = False  # every solver takes Newton's collision pipeline
            # Config.from_model takes rotation_correction from the model's kamino attributes over the keyword. The
            # crank turns past 2 pi, where the default "twopi" wraps its coordinate away from the drive's unwrapped
            # target, so the preset's "continuous" has to win.
            if "rotation_correction" in self.preset.solver:
                config.rotation_correction = self.preset.solver.need("rotation_correction")
            self.solver = newton.solvers.SolverKamino(self.model, config=config)
        else:
            self.solver = self.preset.make_solver(self.model)
        if kind == "mujoco":
            self._apply_mujoco_impedance()

    def _apply_mujoco_impedance(self):
        """Set the loop closures' and contacts' solref / solimp and the overflow warnings from the preset."""
        m = self.solver.mjw_model
        for key, array, width in (
            ("eq_solref", m.eq_solref, 2),
            ("eq_solimp", m.eq_solimp, 5),
            ("geom_solref", m.geom_solref, 2),
            ("geom_solimp", m.geom_solimp, 5),
        ):
            value = self.preset.model.get(key)
            if value is None:
                continue
            v = array.numpy()
            v[..., : len(value)] = value
            array.assign(v)
        if self.preset.model.get("warn_overflow") is not None:
            # 0: no device-side print each step that the solver stops at its iteration cap (it does by design here)
            m.opt.warn_overflow = int(self.preset.model.need("warn_overflow"))

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        omega = 2.0 * math.pi * RATE * DIRECTION
        for substep in range(self.sim_substeps):
            wp.launch(
                _crank_targets,
                dim=self.world_count,
                inputs=[self._step, self.sim_dt, omega, RAMP, self._q_index, self._qd_index],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
            )
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            wp.launch(_advance, dim=1, inputs=[self._step])
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # the graph starts from state_0 every frame: with an odd count, copy the last result back
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self._frames += 1
        if self.metrics is not None:
            self.metrics(self.state_0.body_q.numpy(), self._frames * self.frame_dt)

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        """Finite state; every loop closed; the crank follows its drive; the walker walks; the feet stay on top."""
        for name in ("body_q", "body_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        s = self.metrics.summary()
        print("strandbeest: " + ", ".join(f"{k} {v:.4g}" for k, v in s.items()))
        assert s["gap_peak_mm"] < 0.1, f"worst closure gap {s['gap_peak_mm']:.4f} mm"
        assert s["crank_lag_max_rad"] < 0.1, f"crank {s['crank_lag_max_rad']:.3f} rad behind its target (jammed)"
        assert s["pen_peak_mm"] < 10.0, f"a foot sank {s['pen_peak_mm']:.2f} mm into the ground"
        if self._frames == round(10.0 * self.fps):  # the 10 s walk that check runs
            # the mean over worlds, as the Strandbeest studies gate it: worlds at different grid offsets part at float32
            # rounding over 10 s, so single worlds spread by several percent (MJWarp at 1,024 worlds: 6.11-6.80 m)
            assert abs(s["walk_mean_m"] - WALK) < 0.05 * WALK, f"walked {s['walk_mean_m']:.3f} m, not {WALK} m +-5%"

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
