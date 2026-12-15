# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Large articulations run the shelf's way: two passive many-DOF trees, in the air or dropped on the ground.

The scenes are the large-articulation scaling study's (its cable and tree scenes), built here unchanged:

* ``cable``: a fixed 7-DOF revolute arm holding a cable of ``k`` ball-jointed capsules (7 + 3 k DOFs; k = 60 is
  cable187), held out horizontally at the start and let go;
* ``tree``: a free torso box with five revolute chains (two legs, two arms, a neck) of alternating x / y hinges
  (6 + n DOFs; n = 128 is tree134), standing 5 cm above the ground at the start.

Every link is a capsule covering the middle 60 % of its bone, so non-adjacent links clear each other at rest;
parent-child pairs are filtered and everything else collides (self-collision on). Joints have 1e-3 armature and no
drives, springs or damping. ``--env ground`` adds a ground plane; ``--env air`` has none (the tree then falls freely
and only self-contacts act). One frame is 1/240 s of ``substeps`` solver steps with collision every substep, as in
the study; ``--world-count`` copies the scene into a 3 m grid.

The presets are the study's tier-H picks (Steel with the articulated-body mass solve, MJWarp with MuJoCo's own
contacts). ``check`` scores what the study scored, on the same worlds (world 0, nine spread worlds and the last):

* finite state in every world, no MJWarp capacity overflow, no full Steel contact buffer (``shelf check`` also fails a
  Steel run that dropped rows);
* per-frame worst ground and self penetration (from a separate collision pass on the frame's end state): p99 over the
  frames <= 5 mm and max <= 15 mm;
* trajectory error: the largest body-origin distance from ``reference_<env>.npz`` over the first 0.25 s, against the
  example's bound for that environment. The references are float64 MuJoCo C rollouts at 128 substeps per frame with
  stiff converged contact (``make_reference.py`` next to each example).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, ClassVar

import newton
import newton.examples
import numpy as np
import warp as wp

from common import presets
from common.steel_scenes import camera_from_eye

FPS = 240  # frames per second; the references are recorded at this rate
SPACING = 3.0  # [m] world grid spacing
TRIM = 0.2  # fraction of each bone left uncovered at each end
I_Q = wp.quat_identity()


def _tf(p, q=I_Q):
    return wp.transform(wp.vec3(*[float(x) for x in p]), q)


def _capsule_xform(bone):
    """Local transform of a capsule centred on a bone and aligned with it (Newton capsules run along local z)."""
    bone = np.asarray(bone, dtype=float)
    length = float(np.linalg.norm(bone))
    d = bone / length
    z = np.array([0.0, 0.0, 1.0])
    axis = np.cross(z, d)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        q = I_Q if d[2] > 0 else wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.pi)
    else:
        q = wp.quat_from_axis_angle(wp.vec3(*(axis / s)), math.atan2(s, float(np.dot(z, d))))
    return _tf(0.5 * bone, q), length


def _capsule_link(b, pos, bone, r):
    """A link at world ``pos`` whose capsule covers the middle (1 - 2 TRIM) of ``bone``."""
    body = b.add_link(xform=_tf(pos))
    xf, length = _capsule_xform(bone)
    half = max(0.5 * (1.0 - 2.0 * TRIM) * length, 1e-4)
    b.add_shape_capsule(body, xform=xf, radius=r, half_height=half)
    return body


def build_tree(n_dof: int) -> newton.ModelBuilder:
    """Free torso box with five revolute chains (two legs, two arms, neck); ``n_dof`` revolute DOFs."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    chains = 5
    per = [n_dof // chains + (1 if i < n_dof % chains else 0) for i in range(chains)]
    seg, r = 0.04, 0.012
    leg_len = max(per[0], per[1]) * seg
    root_p = np.array([0.0, 0.0, leg_len + 0.25])
    torso = b.add_link(xform=_tf(root_p))
    b.add_shape_box(torso, hx=0.12, hy=0.08, hz=0.2)
    joints = [b.add_joint_free(child=torso)]
    starts = [(-0.06, 0, -0.2), (0.06, 0, -0.2), (0, -0.08, 0.15), (0, 0.08, 0.15), (0, 0, 0.2)]
    dirs = [(0, 0, -1), (0, 0, -1), (0, -1, 0), (0, 1, 0), (0, 0, 1)]
    for ci in range(chains):
        parent, ppos = torso, root_p
        pos = root_p + np.array(starts[ci])
        for k in range(per[ci]):
            bone = np.array(dirs[ci], dtype=float) * seg
            body = _capsule_link(b, pos, bone, r)
            axis = (1.0, 0.0, 0.0) if k % 2 == 0 else (0.0, 1.0, 0.0)
            joints.append(
                b.add_joint_revolute(
                    parent=parent,
                    child=body,
                    axis=axis,
                    parent_xform=_tf(pos - ppos),
                    child_xform=wp.transform_identity(),
                )
            )
            parent, ppos, pos = body, pos, pos + bone
    b.add_articulation(joints)
    for dof in range(b.joint_dof_count):
        b.joint_armature[dof] = 1e-3
    return b


def build_cable(k_links: int) -> newton.ModelBuilder:
    """Fixed 7-DOF revolute arm holding a cable of ``k_links`` ball-jointed capsules; DOFs 7 + 3 k."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    seg, arm_seg = 0.03, 0.15
    joints, parent, ppos = [], -1, np.zeros(3)
    pos = np.array([0.0, 0.0, 0.035])  # the base capsule (radius 0.035) starts on the ground, not 5 mm in it
    axes = [(0, 0, 1), (0, 1, 0), (0, 0, 1), (0, 1, 0), (0, 0, 1), (0, 1, 0), (0, 0, 1)]
    for a in range(7):
        bone = np.array([0.0, 0.0, arm_seg])
        body = _capsule_link(b, pos, bone, 0.035)
        joints.append(
            b.add_joint_revolute(
                parent=parent,
                child=body,
                axis=axes[a],
                parent_xform=_tf(pos - ppos if parent >= 0 else pos),
                child_xform=wp.transform_identity(),
            )
        )
        parent, ppos, pos = body, pos, pos + bone
    pos = pos + np.array([0.05, 0.0, 0.0])
    for _ in range(k_links):
        bone = np.array([seg, 0.0, 0.0])
        body = _capsule_link(b, pos, bone, 0.008)
        joints.append(
            b.add_joint_ball(
                parent=parent, child=body, parent_xform=_tf(pos - ppos), child_xform=wp.transform_identity()
            )
        )
        parent, ppos, pos = body, pos, pos + bone
    b.add_articulation(joints)
    for dof in range(b.joint_dof_count):
        b.joint_armature[dof] = 1e-3
    return b


def make_model(scene: str, size: int, world_count: int = 1, air: bool = False) -> newton.Model:
    """The scene replicated into ``world_count`` worlds on a 3 m grid, with a ground plane unless ``air``."""
    builder = {"tree": build_tree, "cable": build_cable}[scene](size)
    main = newton.ModelBuilder(up_axis=newton.Axis.Z)
    main.replicate(builder, world_count, spacing=(SPACING, SPACING, 0.0))
    if not air:
        cfg = main.default_shape_cfg.copy()
        cfg.collision_group = -1
        main.add_ground_plane(cfg=cfg)
    return main.finalize()


def sample_worlds(n: int, k: int = 9) -> list[int]:
    """The worlds the study scores: world 0, ``k`` spread worlds and the last one."""
    if n <= 1:
        return [0]
    inner = np.linspace(1, n - 2, k).round().astype(int) if n > 2 else np.array([], dtype=int)
    return sorted({0, n - 1, *[int(x) for x in inner if 0 < x < n - 1]})


@wp.kernel(enable_backward=False)
def _worst_penetration(
    count: wp.array[wp.int32],
    shape0: wp.array[wp.int32],
    shape1: wp.array[wp.int32],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    margin0: wp.array[float],
    margin1: wp.array[float],
    shape_body: wp.array[wp.int32],
    shape_world: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    ground: wp.array[float],
    self_pen: wp.array[float],
):
    """Per world, the deepest ground and self penetration [m] among the contacts (arrays start at zero)."""
    i = wp.tid()
    if i >= count[0]:
        return
    s0 = shape0[i]
    s1 = shape1[i]
    if s0 < 0 or s1 < 0:
        return
    b0 = shape_body[s0]
    b1 = shape_body[s1]
    p0 = point0[i]
    p1 = point1[i]
    if b0 >= 0:
        p0 = wp.transform_point(body_q[b0], p0)
    if b1 >= 0:
        p1 = wp.transform_point(body_q[b1], p1)
    pen = -(wp.dot(p1 - p0, normal[i]) - margin0[i] - margin1[i])
    w = shape_world[s0]
    if w < 0:
        w = shape_world[s1]
    if w < 0:
        return
    if b0 < 0 or b1 < 0:
        wp.atomic_max(ground, w, pen)
    else:
        wp.atomic_max(self_pen, w, pen)


@wp.kernel(enable_backward=False)
def _or_overflow(overflow: wp.array[wp.int32], acc: wp.array[wp.int32]):
    w = wp.tid()
    acc[w] = acc[w] | overflow[w]


class LargeArticulationExample:
    """One large articulation in the air or on the ground, run with the shelf's preset.

    Subclasses set ``file`` (their ``__file__``), ``scene`` (``"cable"`` or ``"tree"``), ``size`` (cable links or
    tree revolute DOFs), ``camera`` (``{"eye", "target"}``) and ``max_trajectory_error`` per environment.
    """

    file: str = __file__
    scene: str = ""
    size: int = 0
    camera: ClassVar[dict[str, Any]] = {"eye": (2.5, -2.5, 1.5), "target": (0.0, 0.0, 0.6)}
    # tier H (the study's bounds): per-frame worst penetration p99 and max [m] over the run
    max_penetration_p99 = 5e-3
    max_penetration = 15e-3
    trajectory_horizon = 0.25  # [s] the trajectory error is taken over this start of the run
    max_trajectory_error: ClassVar[dict[str, float]] = {}  # [m] per environment

    def __init__(self, viewer, args):
        self.preset = presets.load(self.file)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.env = args.env
        self.world_count = args.world_count
        self.fps = FPS
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.model = make_model(self.scene, self.size, self.world_count, air=self.env == "air")
        # contact detection gap of every shape (and the ground) [m], set on the finalized model as in the study
        self.model.shape_gap.fill_(float(self.preset.model.need("shape_gap")))
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        self.build_solver()

        self._frame = 0
        if self.test_mode:
            self._init_check()

        self.viewer.set_model(self.model)
        pos, pitch, yaw = camera_from_eye(self.camera["eye"], self.camera["target"])
        self.viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
        self.capture()

    # --- solver ------------------------------------------------------------------------------------------------

    def build_solver(self):
        """Build the solver and its collision pipeline; the tuner calls this again to swap it."""
        self.collision_pipeline = None
        self.contacts = None
        self._mj_overflow = None
        if self.preset.kind == "mujoco":
            # MuJoCo's own contacts (no Newton pipeline), as in the study
            self.solver = self.preset.make_solver(self.model)
            self._tune_mujoco()
            return
        col = self.preset.collision
        kw = {k: col[k] for k in ("broad_phase", "speculative_contact_gap_max") if k in col}
        if "rigid_contact_max_per_world" in col:
            kw["rigid_contact_max"] = int(col["rigid_contact_max_per_world"]) * self.world_count
        if "shape_pairs_max_per_world" in col:
            kw["shape_pairs_max"] = int(col["shape_pairs_max_per_world"]) * self.world_count
        self._collide_dt = "speculative_contact_gap_max" in col  # speculative contacts size their gap from dt
        if col.get("pipeline_before_solver", False):
            # the pipeline publishes its contact capacity to the model, which then sizes Steel's per-contact arrays
            self.collision_pipeline = newton.CollisionPipeline(self.model, **kw)
            self.solver = self.preset.make_solver(self.model)
        else:
            self.solver = self.preset.make_solver(self.model)
            self.collision_pipeline = newton.CollisionPipeline(self.model, **kw)
        self.contacts = self.collision_pipeline.contacts()

    def _tune_mujoco(self):
        """MJWarp model options the constructor does not take: contact softness, margin, disabled terms, broad phase."""
        import mujoco_warp as mjw

        m = self.solver.mjw_model
        st = self.preset.model

        def fill(arr, value):
            a = arr.numpy()
            a[...] = np.asarray(value, dtype=a.dtype)
            arr.assign(a)

        # iteration-limit hits are expected at capped iterations and their per-world warnings cost milliseconds;
        # capacity overflows still warn (and fail the check)
        ignored = int(mjw.OverflowType.ITERATIONS) | int(mjw.OverflowType.LS_ITERATIONS)
        m.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~ignored
        self._mj_ignored = ignored
        for name in st.get("disable", []):
            m.opt.disableflags |= int(getattr(mjw.DisableBit, name.upper()))
        if "geom_solref" in st:
            fill(m.geom_solref, st["geom_solref"])
        if "geom_solimp" in st:
            fill(m.geom_solimp, st["geom_solimp"])
        if "geom_margin" in st:
            fill(m.geom_margin, st["geom_margin"])
        if "broadphase" in st:
            m.opt.broadphase = {
                "nxn": mjw.BroadphaseType.NXN,
                "sap_tile": mjw.BroadphaseType.SAP_TILE,
                "sap_segmented": mjw.BroadphaseType.SAP_SEGMENTED,
            }[st["broadphase"]]
        if self.test_mode:
            self._mj_overflow = wp.zeros(self.world_count, dtype=wp.int32, device=self.model.device)

    # --- stepping ----------------------------------------------------------------------------------------------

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
            self.viewer.apply_forces(self.state_0)
            if self.collision_pipeline is not None:  # collision every substep
                if self._collide_dt:
                    self.collision_pipeline.collide(self.state_0, self.contacts, dt=self.sim_dt)
                else:
                    self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self._mj_overflow is not None:
                d = self.solver.mjw_data
                wp.launch(_or_overflow, dim=self.world_count, inputs=[d.overflow, self._mj_overflow])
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
        self._frame += 1
        if self.test_mode:
            self._record()

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    # --- check -------------------------------------------------------------------------------------------------

    def _init_check(self):
        """A separate collision pass for scoring penetration, and the sampled worlds' start poses."""
        self._sample = sample_worlds(self.world_count)
        self._nb = self.model.body_count // self.world_count
        self._meas_pipeline = newton.CollisionPipeline(self.model)
        self._meas_contacts = self._meas_pipeline.contacts()
        device = self.model.device
        self._pen_ground = wp.zeros(self.world_count, dtype=float, device=device)
        self._pen_self = wp.zeros(self.world_count, dtype=float, device=device)
        self._pen_frames: list[np.ndarray] = []  # per frame: (sampled worlds, 2) worst ground / self [m]
        self._contacts_full = 0
        self._horizon_frames = round(self.trajectory_horizon * self.fps)
        self._track: list[np.ndarray] = []
        self._record()

    def _record(self):
        body_q = self.state_0.body_q
        if self._frame <= self._horizon_frames:
            q = body_q.numpy().reshape(self.world_count, self._nb, 7)
            self._track.append(q[self._sample, :, :3].astype(np.float64))
        self._pen_ground.zero_()
        self._pen_self.zero_()
        c = self._meas_contacts
        self._meas_pipeline.collide(self.state_0, c)
        wp.launch(
            _worst_penetration,
            dim=c.rigid_contact_max,
            inputs=[
                c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1, c.rigid_contact_point0,
                c.rigid_contact_point1, c.rigid_contact_normal, c.rigid_contact_margin0, c.rigid_contact_margin1,
                self.model.shape_body, self.model.shape_world, body_q,
            ],
            outputs=[self._pen_ground, self._pen_self],
            device=self.model.device,
        )  # fmt: skip
        self._pen_frames.append(
            np.stack([self._pen_ground.numpy()[self._sample], self._pen_self.numpy()[self._sample]], 1)
        )
        c = self.contacts
        if c is not None and self._frame > 0 and int(c.rigid_contact_count.numpy()[0]) >= c.rigid_contact_max:
            self._contacts_full += 1

    def metrics(self) -> dict[str, Any]:
        """The study's tier-H numbers for this run (penetrations and trajectory error in mm)."""
        pen = np.asarray(self._pen_frames) * 1e3  # (frames, sampled worlds, ground/self) [mm]
        ground, self_pen = pen[:, :, 0].ravel(), pen[:, :, 1].ravel()
        with np.load(os.path.join(os.path.dirname(self.file), f"reference_{self.env}.npz")) as ref_file:
            ref = np.asarray(ref_file["body_pos"], dtype=np.float64)  # (frames, bodies, 3) [m]
        track = np.asarray(self._track)  # (frames, sampled worlds, bodies, 3)
        track = track - (track[0, :, :1, :] - ref[0, :1, :])[None]  # move every world's root to the reference's
        n = min(len(track), len(ref))
        traj = np.linalg.norm(track[:n] - ref[:n, None], axis=-1).max(axis=(0, 2)) * 1e3
        return {
            "worlds": self.world_count,
            "frames": self._frame,
            "sampled_worlds": len(self._sample),
            "pen_ground_p99_mm": float(np.percentile(ground, 99)),
            "pen_self_p99_mm": float(np.percentile(self_pen, 99)),
            "pen_ground_max_mm": float(ground.max()),
            "pen_self_max_mm": float(self_pen.max()),
            "traj_err_mm": float(traj.max()),
            "traj_frames": n,
        }

    def test_final(self):
        """Finite state everywhere, no capacity overflow, the study's tier-H penetration and trajectory bounds."""
        joint_q = self.state_0.joint_q.numpy()
        assert np.isfinite(joint_q).all(), "joint_q has non-finite entries"
        assert np.isfinite(self.state_0.body_q.numpy()).all(), "body_q has non-finite entries"
        if self._mj_overflow is not None:
            bits = int(np.bitwise_or.reduce(self._mj_overflow.numpy())) & ~self._mj_ignored
            assert bits == 0, f"MJWarp overflow bits {bits:#x} (capacity or bad qacc)"
        assert self._contacts_full == 0, f"the rigid contact buffer was full in {self._contacts_full} frames"
        m = self.metrics()
        print("[largeart] " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}))
        p99, pmax = 1e3 * self.max_penetration_p99, 1e3 * self.max_penetration
        for kind in ("ground", "self"):
            assert m[f"pen_{kind}_p99_mm"] <= p99, f"{kind} penetration p99 {m[f'pen_{kind}_p99_mm']:.2f} mm > {p99} mm"
            assert m[f"pen_{kind}_max_mm"] <= pmax, (
                f"{kind} penetration max {m[f'pen_{kind}_max_mm']:.2f} mm > {pmax} mm"
            )
        bound = 1e3 * self.max_trajectory_error[self.env]
        assert m["traj_frames"] == self._horizon_frames + 1, f"only {m['traj_frames']} frames to score the trajectory"
        assert math.isfinite(m["traj_err_mm"]) and m["traj_err_mm"] <= bound, (
            f"bodies {m['traj_err_mm']:.2f} mm from the reference over {self.trajectory_horizon} s (bound {bound} mm)"
        )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        parser.add_argument(
            "--env", choices=("ground", "air"), default="ground",
            help="ground: dropped on a ground plane; air: no ground (the [*_air] presets are tuned for it)",
        )  # fmt: skip
        return parser


def mujoco_reference(scene: str, size: int, air: bool, seconds: float = 0.25, n: int = 128, tc: float = 1.25e-4):
    """Float64 MuJoCo C rollout of the scene (the study's reference): body origins [m] per 1/240 s frame.

    SolverMuJoCo converts the Newton model; ``mujoco.mj_step`` then runs at dt = 1/(240 n) with zero contact gap and
    margin, stiff contact and limit softness (solref ``tc`` with damping ratio 1, solimp 0.99 / 0.999), elliptic
    cones, implicitfast and a tight Newton solve (200 iterations, tolerance 1e-12). Joint coordinates go back to
    Newton at every frame and the body poses come from Newton's FK, as in the study's generator.
    """
    import mujoco

    model = make_model(scene, size, 1, air=air)
    model.shape_gap.fill_(0.0)
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    solver = newton.solvers.SolverMuJoCo(
        model, use_mujoco_cpu=True, update_data_interval=0, cone="elliptic", integrator="implicitfast",
        iterations=200, ls_iterations=50, tolerance=1e-12, impratio=1.0,
    )  # fmt: skip
    mjm, mjd = solver.mj_model, solver.mj_data
    dt = 1.0 / (FPS * n)
    mjm.opt.timestep = dt
    mjm.opt.ls_tolerance = 1e-10
    assert not model.shape_margin.numpy().any(), "these scenes have no shape margin to inflate the geoms by"
    mjm.geom_margin[:] = 0.0
    mjm.geom_gap[:] = 0.0
    mjm.geom_solref[:] = (tc, 1.0)
    mjm.geom_solimp[:] = (0.99, 0.999, 0.001, 0.5, 2.0)
    mjm.jnt_solref[:] = (tc, 1.0)
    mjm.jnt_solimp[:] = (0.99, 0.999, 0.001, 0.5, 2.0)
    mjm.dof_damping[:] = 0.0
    mjm.jnt_stiffness[:] = 0.0
    solver._update_mjc_data(mjd, model, s0)  # Newton state -> qpos / qvel once; the rollout stays float64
    mujoco.mj_forward(mjm, mjd)
    poses = [s0.body_q.numpy()[:, :3].astype(np.float64)]
    for _ in range(round(seconds * FPS)):
        for _ in range(n):
            mujoco.mj_step(mjm, mjd)
        solver._update_newton_state(model, s1, mjd, state_prev=s0)
        poses.append(s1.body_q.numpy()[:, :3].astype(np.float64))
    info = {"n": n, "tc": tc, "dt": dt, "mujoco": mujoco.__version__, "newton": newton.__version__}
    return np.asarray(poses), info
