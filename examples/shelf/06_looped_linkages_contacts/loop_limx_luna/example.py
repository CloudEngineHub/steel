# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example LimX Luna loops
#
# The LimX Dynamics Luna humanoid (HU_L04, 56.8 kg, 27 motors) with its six
# rod loops (BALL closures: a two-rod ankle per leg, a two-rod waist) held
# in a stance by stiff joint-space PD on rough and sloped terrain. Scenes:
# drop (released 20 mm above the terrain), squat (pelvis down 7 cm, centre
# of mass fore-aft and sideways, feet planted) and push (128 N sideways on
# the torso for 0.1 s). World w stands on terrain variant floor(64 w / W);
# all worlds share the origin and each collides only with its own patch.
#
# check scores the sampled worlds against reference.npz, a Steel self-reference (a stiff Steel run: 128 iterations,
# 1 ms, gap 5 mm) and a frozen study output that this repo cannot regenerate. motion.npz and terrain_seeds.json are
# inputs (stances, targets, terrain seeds), not references. See README.md. The viewer draws the decimated vendor
# meshes (luna_visual_meshes.npz, visual only, added only when drawn).
#
# Command: python -m shelf run loop_limx_luna --world-count 64 --scene squat
#
###########################################################################

import json
from pathlib import Path

import limx_luna_scene as LS
import newton
import newton.examples
import numpy as np
import warp as wp

from common import presets

# terrain colour, display only: a warm grey shared by the legged-terrain examples, apart from every robot colour
TERRAIN_COLOR = (0.60, 0.57, 0.51)

HERE = Path(__file__).resolve().parent
MODEL_XML = HERE / "luna_looped_sim.xml"

FRAME_DT = 0.02  # 50 Hz control: targets change once per 20 ms frame (zero-order hold)
SCENES = {"drop": 150, "squat": 390, "push": 150}  # frames
PUSH = (1.0, 0.1, 128.0)  # push scene: start [s], duration [s], force along +y on the torso [N]
TORSO = "base_link"
SOLES = ("right_ankle_roll_link", "left_ankle_roll_link")
PASSIVE = (
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)
# Vendor PD gains (kp = a (2 pi 10 Hz)^2, kd = 4 a 2 pi 10 Hz from luna-beyondmimic, a = armature) times the study's
# stance gain scale (kp x16, kd x8): with the vendor gains alone the PD hold cannot keep the robot up (no policy).
_HIP = (288.7633064303683, 18.38324304078112)
_MID = (70.19302128472356, 4.468626523207351)  # ankle (achilles) and waist motors, shoulders
_ELBOW = (50.40051661877895, 3.208596541705556)
_SMALL = (64.57642681215162, 4.111063013746374)  # head, wrists
GAIN_SCALE = (16.0, 8.0)
# motor: (kp [N m/rad], kd [N m s/rad], effort limit [N m]) before the gain scale; order = target table columns
MOTORS = {
    "left_hip_pitch_joint": (*_HIP, 200.0),
    "left_hip_roll_joint": (*_HIP, 200.0),
    "left_hip_yaw_joint": (*_HIP, 200.0),
    "left_knee_joint": (*_HIP, 200.0),
    "left_A_achilles_joint": (*_MID, 70.0),
    "left_B_achilles_joint": (*_MID, 70.0),
    "right_hip_pitch_joint": (*_HIP, 200.0),
    "right_hip_roll_joint": (*_HIP, 200.0),
    "right_hip_yaw_joint": (*_HIP, 200.0),
    "right_knee_joint": (*_HIP, 200.0),
    "right_A_achilles_joint": (*_MID, 70.0),
    "right_B_achilles_joint": (*_MID, 70.0),
    "waist_yaw_joint": (*_MID, 70.0),
    "waist_A_joint": (*_MID, 70.0),
    "waist_B_joint": (*_MID, 70.0),
    "head_yaw_joint": (*_SMALL, 15.8),
    "head_pitch_joint": (*_SMALL, 15.8),
    "left_shoulder_pitch_joint": (*_MID, 70.0),
    "left_shoulder_roll_joint": (*_MID, 70.0),
    "left_shoulder_yaw_joint": (*_MID, 70.0),
    "left_elbow_joint": (*_ELBOW, 30.0),
    "left_wrist_yaw_joint": (*_SMALL, 15.8),
    "right_shoulder_pitch_joint": (*_MID, 70.0),
    "right_shoulder_roll_joint": (*_MID, 70.0),
    "right_shoulder_yaw_joint": (*_MID, 70.0),
    "right_elbow_joint": (*_ELBOW, 30.0),
    "right_wrist_yaw_joint": (*_SMALL, 15.8),
}
# Tier H of the study: limits on the sampled worlds over the whole scene
LIMITS = {
    "closure_peak_mm": 0.1,
    "pen_peak_mm": 1.0,
    "pen_p99_mm": 0.5,
    "pelvis_pos_err_mm": 3.0,
    "pelvis_rot_err_deg": 0.5,
    "joint_err_deg": 0.5,
}
MJW_ITERATION_BITS = (1 << 9) | (1 << 10)  # MuJoCo-Warp ITERATIONS, LS_ITERATIONS: iteration caps, not capacity


@wp.kernel
def set_targets(
    table: wp.array2d[float],
    row0: wp.array[int],
    frames: int,
    counter: wp.array[int],
    q_idx: wp.array[int],
    stride: int,
    target: wp.array[float],
):
    tid = wp.tid()
    n = q_idx.shape[0]
    w = tid // n
    k = tid - w * n
    f = wp.min(counter[0], frames - 1)
    target[w * stride + q_idx[k]] = table[row0[w] + f, k]


@wp.kernel
def advance_counter(counter: wp.array[int]):
    counter[0] = counter[0] + 1


@wp.kernel
def push_torso(
    counter: wp.array[int], f0: int, f1: int, torso: wp.array[int], force: wp.vec3, body_f: wp.array[wp.spatial_vector]
):
    w = wp.tid()
    f = counter[0]
    if f >= f0 and f < f1:
        b = torso[w]
        body_f[b] = body_f[b] + wp.spatial_vector(force, wp.vec3(0.0))


@wp.kernel
def accumulate_overflow(overflow: wp.array[wp.int32], acc: wp.array[wp.int32]):
    w = wp.tid()
    acc[w] = acc[w] | overflow[w]


class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args=None):
        self.preset = presets.load(__file__)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        # collide on substeps k with k % collide_every == 0 (1: every substep)
        self.collide_every = int(self.preset.sim.get("collide_every", 1))
        self.sim_time = 0.0
        self.viewer = viewer
        self.device = wp.get_device()
        self.world_count = args.world_count if args else 1
        self.scene = args.scene if args else "squat"
        self.test_mode = bool(getattr(args, "test", False))
        self.kamino = self.preset.kind == "kamino"
        self.mujoco = self.preset.kind == "mujoco"

        self.variants = [(w * LS.N_VARIANTS) // self.world_count for w in range(self.world_count)]
        self.motion = LS.Motion()
        assert self.motion.motors == list(MOTORS), "motion.npz motor order differs from MOTORS"
        self._build_model()

        self.build_solver()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.control = self.model.control()
        self._init_targets()
        self.q0 = self.state_0.joint_q.numpy().copy()
        self.qd0 = self.state_0.joint_qd.numpy().copy()

        self.viewer.set_model(self.model)
        if self.world_count > 1 and hasattr(self.viewer, "set_world_offsets"):
            self.viewer.set_world_offsets((2.0, 2.0, 0.0))  # display only: the worlds share the origin

        # as the study: one eager frame (compiles kernels and initializes the solver), back to t = 0, then capture
        self.graph = None
        self.simulate()
        self.reset_scene()
        self.capture()

        self.probe = None
        self.contacts_max = 0
        if self.test_mode:
            self.sampled = sorted(
                {min(int(i / 8 * self.world_count), self.world_count - 1) for i in range(8)} | {self.world_count - 1}
            )
            self.probe = LS.Probe(
                self.model, self.labels, self.variants, self.patches, self.sampled,
                list(MOTORS) + list(PASSIVE), TORSO, SOLES, newton,
            )  # fmt: skip
            self.probe.measure(self.state_0.body_q)

        if hasattr(self.viewer, "set_camera"):
            if self.world_count == 1:
                self.viewer.set_camera(wp.vec3(2.6, 0.0, 1.0), -10.0, -180.0)
            else:  # in front of the grid of worlds, looking down at it
                self.viewer.set_camera(
                    wp.vec3(2.0 + 1.6 * np.sqrt(self.world_count), 0.0, 1.0 + 0.8 * np.sqrt(self.world_count)),
                    -25.0,
                    -180.0,
                )

    # ------------------------------------------------------------------ scene
    def _build_model(self):
        gap = float(self.preset.model.need("rigid_gap"))

        def register(b):
            # every solver gets the Steel attributes (the study's model), Kamino its own as well
            newton.solvers.SolverSteel.register_custom_attributes(b)
            if self.kamino:
                newton.solvers.SolverKamino.register_custom_attributes(b)

        def make_builder():
            b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
            register(b)
            self.preset.apply_rigid_gap(b)
            return b

        robot = make_builder()
        # MJCF <connect> -> BALL loop joints (excluded from the articulation); the importer adds the free root
        robot.add_mjcf(
            str(MODEL_XML), floating=True, enable_self_collisions=False, parse_visuals=False, hide_visuals=False
        )
        self.labels = [str(x).split("/")[-1] for x in robot.joint_label]
        qd_start = [*robot.joint_qd_start, robot.joint_dof_count]
        for j, name in enumerate(self.labels):
            for d in range(qd_start[j], qd_start[j + 1]):
                if name in MOTORS:
                    kp, kd, effort = MOTORS[name]
                    robot.joint_target_ke[d] = kp * GAIN_SCALE[0]
                    robot.joint_target_kd[d] = kd * GAIN_SCALE[1]
                    robot.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
                    robot.joint_effort_limit[d] = effort
                else:
                    robot.joint_target_ke[d], robot.joint_target_kd[d] = 0.0, 0.0
                    robot.joint_target_mode[d] = int(newton.JointTargetMode.NONE)
        for i in range(len(robot.shape_gap)):
            robot.shape_gap[i] = gap
        # vendor meshes only when the viewer draws: headless runs (check, bench) build the study's model exactly
        if not isinstance(self.viewer, newton.viewer.ViewerNull):
            self._add_visuals(robot)

        # one template per terrain variant (robot + its heightfield patch), replicated over contiguous worlds
        self.patches = {v: LS.patch(v) for v in sorted(set(self.variants))}
        terrain_cfg = newton.ModelBuilder.ShapeConfig(mu=1.0, gap=gap)  # mu 1.0 = the soles' mu
        main = make_builder()
        runs = []
        for v in self.variants:
            if runs and runs[-1][0] == v:
                runs[-1][1] += 1
            else:
                runs.append([v, 1])
        templates = {}
        for v, n in runs:
            if v not in templates:
                t = make_builder()
                t.add_builder(robot)
                p = self.patches[v]
                hf = newton.Heightfield(data=p["heights"], nrow=p["n"], ncol=p["n"], hx=p["hx"], hy=p["hy"])
                t.add_shape_heightfield(heightfield=hf, cfg=terrain_cfg, color=TERRAIN_COLOR, label=f"terrain_{v}")
                templates[v] = t
            main.replicate(templates[v], n)
        model = main.finalize()
        # Steel's default free-body angular damping (0.05 1/s) off: the other solvers and the reference have none
        if hasattr(model, "steel") and hasattr(model.steel, "rigid_body_angular_damping"):
            model.steel.rigid_body_angular_damping.fill_(0.0)

        # each world's initial state: its variant's stance, root lifted 17 mm more for the drop
        W = self.world_count
        q = model.joint_q.numpy()
        q_start = model.joint_q_start.numpy()
        jtype = model.joint_type.numpy()
        art = model.joint_articulation.numpy()
        nj = model.joint_count // W
        stride = model.joint_coord_count // W
        per_variant = {}
        for v in self.patches:
            qv = q[:stride].astype(np.float64).copy()  # loop joints keep the builder's coordinates
            qpos = self.motion.qpos[v]
            root = (self.motion.root_pos_drop if self.scene == "drop" else self.motion.root_pos)[v]
            for j in range(nj):
                s0 = q_start[j] - q_start[0]
                name = self.labels[j]
                if jtype[j] == int(newton.JointType.FREE):
                    qv[s0 : s0 + 7] = [root[0], root[1], root[2], 0.0, 0.0, 0.0, 1.0]
                elif name not in self.motion.joint_qadr:
                    assert art[j] < 0, f"joint {name} has no stance coordinate"
                elif jtype[j] == int(newton.JointType.BALL):
                    a = self.motion.joint_qadr[name]
                    w_, x_, y_, z_ = qpos[a : a + 4]
                    qv[s0 : s0 + 4] = [x_, y_, z_, w_]
                elif jtype[j] == int(newton.JointType.REVOLUTE):
                    qv[s0] = qpos[self.motion.joint_qadr[name]]
                else:
                    raise ValueError(f"joint {name} type {jtype[j]}")
            per_variant[v] = qv
        for w in range(W):
            q[w * stride : (w + 1) * stride] = per_variant[self.variants[w]]
        model.joint_q.assign(q)
        newton.eval_fk(model, model.joint_q, model.joint_qd, model)
        self.model = model

    @staticmethod
    def _add_visuals(robot):
        """Decimated vendor visual meshes (luna_visual_meshes.npz), visual only (no collision, no mass); the sole boxes
        and fitted capsules that collide are hidden from the default view."""
        data = np.load(HERE / "luna_visual_meshes.npz")
        meta = json.loads(str(data["meta"]))
        body = {str(lab).split("/")[-1]: i for i, lab in enumerate(robot.body_label)}
        for s in range(robot.shape_count):  # the stand-in shapes stay in the model, drawn only under Show Collision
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

    def _init_targets(self):
        model, W = self.model, self.world_count
        self.frames = SCENES[self.scene]
        q_start = model.joint_q_start.numpy()
        self.stride = model.joint_coord_count // W
        self.q_idx = wp.array([int(q_start[self.labels.index(n)]) for n in MOTORS], dtype=int)
        vs = sorted(self.patches)
        table = np.concatenate([self.motion.table(v, self.scene, self.frames) for v in vs], 0)
        self.table = wp.array(table, dtype=float)
        self.row0 = wp.array([vs.index(self.variants[w]) * self.frames for w in range(W)], dtype=int)
        self.counter = wp.zeros(1, dtype=int)
        self.push = self.scene == "push"
        if self.push:
            blab = [str(x).split("/")[-1] for x in model.body_label]
            torso = [i for i, n in enumerate(blab) if n == TORSO]
            assert len(torso) == W
            self.torso = wp.array(torso, dtype=int)
            t0, dur, force = PUSH
            self.push_f0, self.push_f1 = round(t0 / FRAME_DT), round((t0 + dur) / FRAME_DT)
            self.push_force = wp.vec3(0.0, force, 0.0)

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        W = self.world_count
        coll = self.preset.collision
        # the study's per-world contact budget, set on the model before the solver is built
        self.model.rigid_contact_max = int(coll.need("rigid_contact_max_per_world")) * W
        if self.kamino:
            config = self.preset.make_config(self.model)
            config.use_collision_detector = False  # contacts come from the example's CollisionPipeline
            self.solver = newton.solvers.SolverKamino(self.model, config=config)
        else:
            self.solver = self.preset.make_solver(self.model)
        self.overflow = None
        if self.mujoco:
            self._apply_mujoco_edits()
        # Triangle-pair budget: the study's formula, max(max_triangle_pairs_min, T x worlds) (Steel: T x worlds;
        # MuJoCo-Warp and Kamino: max(1,000,000, 1,536 x worlds), the robot's default budget)
        tri = max(int(coll.get("max_triangle_pairs_min", 0)), int(coll.need("max_triangle_pairs_per_world")) * W)
        kwargs = {"max_triangle_pairs": tri}
        if self.mujoco:
            kwargs["rigid_contact_max"] = self.solver.get_max_contact_count()  # MuJoCo-Warp's contact export
        self.collision_pipeline = newton.CollisionPipeline(self.model, **kwargs)
        self.contacts = self.collision_pipeline.contacts()

    def _apply_mujoco_edits(self):
        """MuJoCo-Warp model edits after construction: contact and loop softness, overflow warnings."""
        import mujoco_warp as mjw

        m = self.solver.mjw_model
        model_cfg = self.preset.model
        for key in ("eq_solref", "geom_solref"):
            if key in model_cfg:
                v = np.array(getattr(m, key).numpy())
                v[..., 0], v[..., 1] = model_cfg[key]
                getattr(m, key).assign(v)
        for key in ("eq_solimp", "geom_solimp"):
            if key in model_cfg:
                v = np.array(getattr(m, key).numpy())
                v[..., : len(model_cfg[key])] = model_cfg[key]
                getattr(m, key).assign(v)
        # iteration caps are hit by design: their per-world warning (a host print per step) stays muted
        m.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~MJW_ITERATION_BITS
        if self.test_mode:
            self.overflow = wp.zeros(self.solver.mjw_data.overflow.shape[0], dtype=wp.int32)

    def reset_scene(self):
        """Back to t = 0: the initial joint state, the first target row, and the solver's reset."""
        self.state_0.joint_q.assign(self.q0)
        self.state_0.joint_qd.assign(self.qd0)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.counter.zero_()
        if not self.mujoco:
            self.solver.reset(self.state_0)
        self.sim_time = 0.0

    # ------------------------------------------------------------------ stepping
    def capture(self):
        self.graph = None
        if self.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        W = self.world_count
        wp.launch(
            set_targets,
            dim=W * self.q_idx.shape[0],
            inputs=[self.table, self.row0, self.frames, self.counter, self.q_idx, self.stride],
            outputs=[self.control.joint_target_q],
        )
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            if self.push:
                wp.launch(
                    push_torso,
                    dim=W,
                    inputs=[self.counter, self.push_f0, self.push_f1, self.torso, self.push_force],
                    outputs=[self.state_0.body_f],
                )
            self.viewer.apply_forces(self.state_0)
            if substep % self.collide_every == 0:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self.overflow is not None:
                d = self.solver.mjw_data
                wp.launch(accumulate_overflow, dim=self.overflow.shape[0], inputs=[d.overflow], outputs=[self.overflow])
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # an odd count under graph capture: copy the last result into state_0 instead of swapping,
                # so every replay of the captured graph starts from the newest state
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(advance_counter, dim=1, inputs=[self.counter])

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

    # ------------------------------------------------------------------ checks
    def test_post_step(self):
        if self.probe is not None:
            self.probe.measure(self.state_0.body_q)
            self.contacts_max = max(self.contacts_max, int(self.contacts.rigid_contact_count.numpy()[0]))

    def metrics(self) -> dict:
        """Tier-H metrics of the sampled worlds (the legged-terrain study's definitions)."""
        arr = self.probe.arrays()
        out = LS.summarize(arr)
        ref = LS.load_reference(self.scene)
        assert ref["tracked"] == list(MOTORS) + list(PASSIVE), "reference joints differ from the tracked joints"
        out.update(LS.compare(arr, self.variants, ref))
        q = self.state_0.joint_q.numpy().reshape(self.world_count, -1)
        out["nonfinite_worlds"] = int((~np.isfinite(q).all(1)).sum())
        out["contacts_max"] = self.contacts_max
        out["contact_capacity"] = int(self.contacts.rigid_contact_max)
        if self.overflow is not None:
            bits = int(np.bitwise_or.reduce(self.overflow.numpy()))
            out["mujoco_overflow_bits"] = bits
            out["mujoco_iteration_cap_worlds"] = int(np.count_nonzero(self.overflow.numpy() & MJW_ITERATION_BITS))
        return out

    def test_final(self):
        """Tier H of the study on the sampled worlds: finite, standing, loops closed, soles on the terrain, and the
        pelvis and joints on the shipped reference (Steel, 1 ms, 128 iterations)."""
        m = self.metrics()
        print(f"loop_limx_luna [{self.preset.name}] {self.scene} W={self.world_count}: " + ", ".join(
            f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()
        ))  # fmt: skip
        assert m["nonfinite_worlds"] == 0, f"{m['nonfinite_worlds']} worlds went non-finite"
        assert m["finite"], "a sampled world went non-finite"
        assert not m["fall_worlds"], f"worlds {m['fall_worlds']} fell (tilt > 30 deg or pelvis drop > 0.25 m)"
        assert m["contacts_max"] < m["contact_capacity"], "the rigid contact buffer filled up"
        if "mujoco_overflow_bits" in m:
            assert not m["mujoco_overflow_bits"] & ~MJW_ITERATION_BITS, (
                f"MuJoCo-Warp overflow {m['mujoco_overflow_bits']}"
            )
        assert m["compared_worlds"] > 0, "no sampled world stands on a reference terrain variant"
        for key, limit in LIMITS.items():
            assert m[key] <= limit, f"{key} {m[key]:.4g} > {limit} (tier H)"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--scene",
            choices=list(SCENES),
            default="squat",
            help="drop: released 20 mm above the terrain; squat: pelvis down 7 cm and the centre of mass fore-aft and "
            "sideways (the timing scene); push: 128 N sideways on the torso for 0.1 s at t = 1 s",
        )
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
