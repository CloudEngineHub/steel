# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Jansen Leg
#
# One leg of Theo Jansen's Strandbeest, built from his "holy numbers" (1 unit = 1 cm): a crank, links j, k, c, f,
# the triangle b-d-e and the foot triangle g-h-i on a frame welded to the world, crank axis 1.15 m up. Ten revolute
# pins make three planar loops: the tree is frame -> crank (driven), frame -> b-d-e and frame -> c at the fixed
# pivot Y, crank -> j and crank -> k at Z, b-d-e -> f at W and c -> foot at V; the pins X (j to b-d-e), V (k to c)
# and U (f to foot) close the loops as REVOLUTE closures (Steel: 15 rows, of which 6 are independent in the plane).
# One degree of freedom is left, the crank.
#
# A PD drive on the crank (4000 N m/rad, 40 N m s/rad) ramps its speed from rest to 1 rev/s over 1 s with a
# minimum-jerk profile and then turns it at 1 rev/s (about -y, the loop gallery's stride direction). Once per
# revolution the leg passes a near-toggle pose: the transmission angle at V falls to 8.7 deg, where the closure
# rows are nearly singular and the pin at V carries up to 258 N. No contact; gravity loads every pin.
#
# check runs the 5 s of the driven-machines study (the ramp plus 4 revolutions, 600 frames at 120 fps) and scores
# every world against reference.npz, a float64 maximal-coordinate DAE of the same leg (SciPy DOP853 at rtol 1e-10):
# worst closure gap <= 0.1 mm, worst link orientation error <= 0.5 deg, crank speed within 0.5 % of the reference's
# (as a fraction of 2 pi rad/s). reference.npz is a frozen output of the study's DAE; the generator is not included,
# so it cannot be regenerated from this repository.
#
# Command: python -m shelf run loop_jansen_leg --world-count 16
#
###########################################################################

import math
import os

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets
from common.machines_mechlib import Mech, Y, circle_pts
from common.steel_scenes import camera_from_eye

REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference.npz")

RATE = 1.0  # [rev/s] steady crank speed
DIR = -1.0  # crank direction about +y (the gallery's stride direction)
OMEGA = 2.0 * math.pi * RATE * DIR  # [rad/s]
RAMP = 1.0  # [s] minimum-jerk speed ramp from rest
REVS = 4  # revolutions at full speed after the ramp
DURATION = RAMP + REVS / RATE  # [s] the check horizon: 5 s
CRANK_KE = 4000.0  # [N m/rad]
CRANK_KD = 40.0  # [N m s/rad]

# Jansen's link lengths [cm] (a, l: the fixed pivot Y relative to the crank axis; m: the crank radius)
L = dict(a=38.0, b=41.5, c=39.3, d=40.1, e=55.8, f=39.4, g=36.7, h=65.7, i=49.0, j=50.0, k=61.9, l=7.8, m=15.0)
BRANCH = (1, 1, 0, 1, 1)  # which circle intersection each of X, W, V, U, T takes


def leg2d(th: float) -> dict[str, np.ndarray]:
    """In-plane pin positions [cm] (x, z relative to the crank axis) at crank angle ``th`` [rad]."""
    Zp = np.array([L["m"] * math.cos(th), L["m"] * math.sin(th)])
    Yp = np.array([-L["a"], -L["l"]])
    Xp = circle_pts(Zp, L["j"], Yp, L["b"])[BRANCH[0]]
    Wp = circle_pts(Xp, L["e"], Yp, L["d"])[BRANCH[1]]
    Vp = circle_pts(Zp, L["k"], Yp, L["c"])[BRANCH[2]]
    Up = circle_pts(Wp, L["f"], Vp, L["g"])[BRANCH[3]]
    Tp = circle_pts(Up, L["h"], Vp, L["i"])[BRANCH[4]]
    return dict(Z=Zp, Y=Yp, X=Xp, W=Wp, V=Vp, U=Up, T=Tp)


def build_mech() -> Mech:
    """The leg at crank angle 0: bodies, shapes (their density gives the mass properties) and joints."""
    s = 0.01  # [m/cm]
    H, th0 = 1.15, 0.0  # [m] crank axis height, [rad] crank angle at t = 0
    m = Mech("jansen_leg")
    frame = m.ground("frame", (0, 0, H))
    m.box(frame, (-0.19, 0.07, H - 0.04), (0.24, 0.015, 0.07))
    m.box(frame, (-0.19, 0.11, 0.5 * (H - 0.11)), (0.03, 0.03, 0.5 * (H - 0.11)))
    m.box(frame, (-0.19, 0.11, 0.02), (0.25, 0.2, 0.02))
    m.rod(frame, (-s * L["a"], -0.035, H - s * L["l"]), (-s * L["a"], 0.07, H - s * L["l"]), 0.012)
    crank = m.body("crank", (0, 0, H), density=1500)
    m.cyl(crank, (0, 0.04, H), Y, 0.035, 0.03)
    m.rod(crank, (0, 0, H), (s * L["m"] * math.cos(th0), 0, H + s * L["m"] * math.sin(th0)), 0.016)
    m.rod(
        crank,
        (s * L["m"] * math.cos(th0), -0.02, H + s * L["m"] * math.sin(th0)),
        (s * L["m"] * math.cos(th0), 0.03, H + s * L["m"] * math.sin(th0)),
        0.012,
    )
    m.joint("revolute", frame, crank, (0, 0, H), Y, label="crank", ke=CRANK_KE, kd=CRANK_KD)
    r, foot_r = 0.014, 0.03  # [m] link radius, foot ball radius
    p2 = leg2d(th0)

    def P(n, dy=0.0):
        u, v = p2[n]
        return np.array([s * u, dy, H + s * v])

    dj = 0.022  # [m] links j, k, f sit in front of the hinge plane and c behind it (the gallery's layering)
    bj = m.body("leg_j", 0.5 * (P("Z") + P("X")), density=600)
    m.rod(bj, P("Z", dj), P("X", dj), r)
    bk = m.body("leg_k", 0.5 * (P("Z") + P("V")), density=600)
    m.rod(bk, P("Z", dj), P("V", dj), r)
    bt = m.body("leg_bde", (P("Y") + P("X") + P("W")) / 3, density=600)
    for a_, b_ in (("Y", "X"), ("X", "W"), ("W", "Y")):
        m.rod(bt, P(a_), P(b_), r)
    bc = m.body("leg_c", 0.5 * (P("Y") + P("V")), density=600)
    m.rod(bc, P("Y", -dj), P("V", -dj), r)
    bf = m.body("leg_f", 0.5 * (P("W") + P("U")), density=600)
    m.rod(bf, P("W", dj), P("U", dj), r)
    bft = m.body("leg_foot", (P("U") + P("V") + P("T")) / 3, density=600)
    for a_, b_ in (("U", "V"), ("V", "T"), ("T", "U")):
        m.rod(bft, P(a_), P(b_), r)
    m.sphere(bft, P("T"), foot_r)
    m.joint("revolute", frame, bt, P("Y"), Y, label="leg_Y_bde")
    m.joint("revolute", frame, bc, P("Y"), Y, label="leg_Y_c")
    m.joint("revolute", crank, bj, P("Z"), Y, label="leg_Z_j")
    m.joint("revolute", crank, bk, P("Z"), Y, label="leg_Z_k")
    m.joint("revolute", bt, bf, P("W"), Y, label="leg_W_f")
    m.joint("revolute", bc, bft, P("V"), Y, label="leg_V_foot")
    m.joint("revolute", bj, bt, P("X"), Y, cut=True, label="leg_X_cut")
    m.joint("revolute", bk, bc, P("V"), Y, cut=True, label="leg_V_cut")
    m.joint("revolute", bf, bft, P("U"), Y, cut=True, label="leg_U_cut")
    return m


def crank_command(t: float) -> tuple[float, float]:
    """Commanded crank angle [rad] (without the preload) and speed [rad/s] at time ``t`` [s]."""
    if t <= 0.0:
        return 0.0, 0.0
    if t < RAMP:
        s = t / RAMP
        w = s * s * s * (10.0 + s * (-15.0 + 6.0 * s))  # minimum-jerk speed profile
        ang = RAMP * s**4 * (2.5 + s * (-3.0 + s))  # its integral
        return OMEGA * ang, OMEGA * w
    return OMEGA * (0.5 * RAMP + (t - RAMP)), OMEGA


def leg_builder(mech: Mech) -> tuple[newton.ModelBuilder, dict[str, int]]:
    """One world: the tree joints in one articulation, the cut joints as loop closures.

    The shapes are visual only (no contact); their density sets each body's mass, centre of mass and inertia.
    """
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    ids = []
    for body in mech.bodies:
        bid = b.add_link(xform=wp.transform(wp.vec3(*body.pos), wp.quat_identity()), label=body.name)
        ids.append(bid)
        for sh in body.shapes:
            cfg = newton.ModelBuilder.ShapeConfig(
                density=body.density if sh.density is None else sh.density,
                has_shape_collision=False,
                has_particle_collision=False,
            )
            xf = wp.transform(wp.vec3(*(sh.pos - body.pos)), wp.quat(*sh.quat))
            if sh.kind == "capsule":
                b.add_shape_capsule(bid, xform=xf, radius=sh.size[0], half_height=sh.size[1], cfg=cfg)
            elif sh.kind == "cylinder":
                b.add_shape_cylinder(bid, xform=xf, radius=sh.size[0], half_height=sh.size[1], cfg=cfg)
            elif sh.kind == "box":
                b.add_shape_box(bid, xform=xf, hx=sh.size[0], hy=sh.size[1], hz=sh.size[2], cfg=cfg)
            else:
                b.add_shape_sphere(bid, xform=xf, radius=sh.size[0], cfg=cfg)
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
            k = b.add_joint_fixed(**kw)
        else:
            if j.cut or not (j.ke or j.kd):
                drive = dict(target_ke=0.0, target_kd=0.0, actuator_mode=newton.JointTargetMode.NONE)
            else:
                drive = dict(target_ke=j.ke, target_kd=j.kd, actuator_mode=newton.JointTargetMode.POSITION_VELOCITY)
            k = b.add_joint_revolute(axis=wp.vec3(*j.axis), armature=0.0, friction=0.0, **drive, **kw)
        jid[j.label] = k
        if not j.cut:
            tree.append(k)
    b.add_articulation(tree, label=mech.name)
    return b, jid


@wp.kernel(enable_backward=False)
def _set_crank_targets(
    table: wp.array2d[float],
    step: wp.array[int],
    rows: int,
    rate: float,
    q0: int,
    nq: int,
    d0: int,
    nqd: int,
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    w = wp.tid()
    k = step[0]
    q = float(0.0)
    qd = float(0.0)
    if k < rows:
        q = table[k, 0]
        qd = table[k, 1]
    else:  # past the table (the check horizon) the crank keeps turning at full speed
        q = table[rows - 1, 0] + rate * float(k - rows + 1)
        qd = table[rows - 1, 1]
    target_q[w * nq + q0] = q
    target_qd[w * nqd + d0] = qd


@wp.kernel(enable_backward=False)
def _advance(step: wp.array[int]):
    step[0] = step[0] + 1


def _qrot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _quat_angle(qa, qb):
    """Rotation angle [rad] between unit quaternions (xyzw), accurate near zero."""
    qa = qa / np.linalg.norm(qa, axis=-1, keepdims=True)
    qb = qb / np.linalg.norm(qb, axis=-1, keepdims=True)
    va, wa, vb, wb = qa[..., :3], qa[..., 3], qb[..., :3], qb[..., 3]
    w = wb * wa + np.einsum("...k,...k->...", vb, va)
    v = wb[..., None] * va - wa[..., None] * vb - np.cross(vb, va)
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), np.abs(w))


class Score:
    """Worst closure gap, link orientation error and crank speed error over every world, frame by frame."""

    def __init__(self, ref, fps: float):
        self.ref = ref
        self.fps = fps
        self.frames = len(ref["body_pos"])  # frames + 1: t = 0 included
        self.crank = int(ref["crank_index"])
        self.prev_phi = None
        self.n = 0
        self.gap_mm = self.angle_deg = self.speed_pct = 0.0

    def __call__(self, body_q: np.ndarray):
        """``body_q`` (worlds, bodies, 7) of the next frame; frames past the reference are ignored."""
        f = self.n
        if f >= self.frames:
            return
        ref = self.ref
        bq = body_q.astype(np.float64)
        P, Q = bq[..., :3], bq[..., 3:7]
        for a, c, pa, pc in zip(ref["cl_parent"], ref["cl_child"], ref["cl_pa"], ref["cl_pc"], strict=True):
            gap = np.linalg.norm(P[:, a] + _qrot(Q[:, a], pa) - P[:, c] - _qrot(Q[:, c], pc), axis=-1)
            self.gap_mm = max(self.gap_mm, 1e3 * float(gap.max()))
        ang = _quat_angle(Q, np.broadcast_to(ref["body_quat"][f], Q.shape))
        self.angle_deg = max(self.angle_deg, math.degrees(float(ang.max())))
        qc = Q[:, self.crank]
        phi = 2.0 * np.arctan2(qc[:, 1], qc[:, 3])  # crank angle about +y
        if self.prev_phi is not None:
            d = (phi - self.prev_phi + math.pi) % (2.0 * math.pi) - math.pi
            err = np.abs(d * self.fps - ref["crank_speed_frame"][f - 1]).max() / abs(OMEGA) * 100.0
            self.speed_pct = max(self.speed_pct, float(err))
        self.prev_phi = phi
        self.n += 1


class Example:
    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.world_count = int(getattr(args, "world_count", 1) or 1)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.reference = dict(np.load(REFERENCE))
        # the crank target's offset that makes the build pose a static equilibrium under gravity (from the reference)
        self.preload = float(self.reference["preload"])

        self.mech = build_mech()
        leg, jid = leg_builder(self.mech)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        if self.preset.kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)
        # every world at the same place: nothing collides, so the worlds are independent (the viewer spreads them)
        builder.replicate(leg, self.world_count, spacing=(0.0, 0.0, 0.0))
        self.model = builder.finalize()
        self.body_count = self.model.body_count // self.world_count
        self.build_solver()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)

        # crank target per substep over the check horizon, at the END of each substep (float64 -> float32)
        rows = round(DURATION * self.fps) * self.sim_substeps
        table = []
        for k in range(rows):
            q, qd = crank_command((k + 1) * self.sim_dt)
            table.append((self.preload + q, qd))
        device = self.model.device
        self._table = wp.array(np.array(table, dtype=np.float64).astype(np.float32), dtype=float, device=device)
        self._rows = rows
        self._step = wp.zeros(1, dtype=int, device=device)
        crank = jid["crank"]
        self._crank_q = (int(leg.joint_q_start[crank]), self.model.joint_coord_count // self.world_count)
        self._crank_qd = (int(leg.joint_qd_start[crank]), self.model.joint_dof_count // self.world_count)

        self.score = None
        if self.test_mode:
            ref_fps = round((len(self.reference["body_pos"]) - 1) / DURATION)
            assert self.fps == ref_fps, f"reference.npz is sampled at {ref_fps} fps; the preset runs at {self.fps}"
            self.score = Score(self.reference, self.fps)
            self.score(self.state_0.body_q.numpy().reshape(self.world_count, self.body_count, 7))

        self.viewer.set_model(self.model)
        if self.world_count > 1:
            self.viewer.set_world_offsets((1.6, 0.8, 0.0))
        pos, pitch, yaw = camera_from_eye((0.15, -1.95, 1.05), (-0.45, 0.05, 0.75))
        self.viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
        self.capture()

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        if self.preset.kind == "kamino":
            config = self.preset.make_config(self.model)
            # Config.from_model lets the model's Kamino attributes (registered above, at their defaults) override
            # top-level keywords such as rotation_correction ("twopi"); set the preset's top-level values again,
            # as the study did after from_model. The crank turns without end, so it needs "continuous".
            for key, value in self.preset.solver.items():
                if not isinstance(value, dict):
                    setattr(config, key, value)
            self.solver = newton.solvers.SolverKamino(self.model, config=config)
            return
        self.solver = self.preset.make_solver(self.model)
        if self.preset.kind == "mujoco":
            self._configure_mujoco()

    def _configure_mujoco(self):
        """MJWarp options that are not SolverMuJoCo arguments, from the preset's ``model`` table.

        ``eq_solref`` / ``eq_solimp`` go to the CONNECT pairs SolverMuJoCo makes from the loop closures;
        ``mjw_disable`` names mujoco_warp DisableBit flags; ``mjw_graph_conditional`` sets opt.graph_conditional;
        ``mjw_warn_iteration_limits = false`` stops the per-world warning when a step uses all its (deliberately few)
        solver or line-search iterations (capacity overflows are still reported).
        """
        import mujoco_warp as mjw  # noqa: PLC0415

        cfg = self.preset.model
        m = self.solver.mjw_model
        if not cfg.get("mjw_warn_iteration_limits", True):
            quiet = int(mjw.OverflowType.ITERATIONS) | int(mjw.OverflowType.LS_ITERATIONS)
            m.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~quiet
        for name in cfg.get("mjw_disable", []):
            m.opt.disableflags |= int(getattr(mjw.DisableBit, name.upper()))
        if "mjw_graph_conditional" in cfg:
            m.opt.graph_conditional = bool(cfg["mjw_graph_conditional"])
        if "eq_solref" in cfg:
            v = m.eq_solref.numpy()
            v[..., 0], v[..., 1] = cfg["eq_solref"]
            m.eq_solref.assign(v)
        if "eq_solimp" in cfg:
            v = m.eq_solimp.numpy()
            v[..., : len(cfg["eq_solimp"])] = cfg["eq_solimp"]
            m.eq_solimp.assign(v)

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        q0, nq = self._crank_q
        d0, nqd = self._crank_qd
        for substep in range(self.sim_substeps):
            wp.launch(
                _set_crank_targets,
                dim=self.world_count,
                inputs=[self._table, self._step, self._rows, OMEGA * self.sim_dt, q0, nq, d0, nqd],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
                device=self.model.device,
            )
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            wp.launch(_advance, dim=1, inputs=[self._step], device=self.model.device)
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
        if self.score is not None:
            self.score(self.state_0.body_q.numpy().reshape(self.world_count, self.body_count, 7))

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        """Finite state; over the reference's 5 s every closure stays shut and the leg follows the reference."""
        for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        s = self.score
        assert s is not None, "no frames scored"
        assert s.n == s.frames, f"scored {s.n} of the reference's {s.frames} frames"
        print(
            f"jansen_leg vs reference over {s.n - 1} frames, {self.world_count} worlds: closure gap "
            f"{s.gap_mm:.4f} mm, link angle {s.angle_deg:.4f} deg, crank speed {s.speed_pct:.4f} %"
        )
        assert s.gap_mm <= 0.1, f"worst closure gap {s.gap_mm:.4f} mm > 0.1 mm"
        assert s.angle_deg <= 0.5, f"worst link orientation error {s.angle_deg:.4f} deg > 0.5 deg"
        assert s.speed_pct <= 0.5, f"crank speed {s.speed_pct:.4f} % from the reference's (bound 0.5 %)"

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
