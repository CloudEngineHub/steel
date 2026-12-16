# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Loop Cassie
#
# Agility Cassie (MuJoCo Menagerie) standing on seeded rough terrain. Per leg the achilles rod closes the
# knee-tarsus loop through the heel spring and the plantar rod closes the foot-crank loop: 4 BALL loop
# closures. The shin and heel leaf springs are stiff drives, ten PD motors hold the stance, and a 50 Hz
# pelvis balance law (ankle strategy for pitch, knee length for roll) runs in the CUDA graph. Scenes:
# drop (stand 3 s), squat (7.8 s scripted squat and sway), push (40 N sideways push for 0.1 s).
#
# World w stands on terrain variant floor(64 w / W); all worlds share the origin and each collides only
# with its own patch. check compares the measured worlds with reference.npz, a Steel self-reference: the study's
# stiff Steel run (serial PGS, 1 ms, 128 iterations), a frozen study output that this repo cannot regenerate
# (squat_targets.npz and terrain_seeds.json are inputs, not references). The viewer draws the decimated vendor
# meshes (cassie_visual_meshes.npz, visual only, added only when drawn).
#
# Command: python -m shelf run loop_cassie --world-count 64 --scene push
#
###########################################################################

import json
import os

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets

import cassie_scene as cs  # next to this file, which the runner puts on sys.path

# terrain colour, display only: a warm grey shared by the legged-terrain examples, apart from every robot colour
TERRAIN_COLOR = (0.60, 0.57, 0.51)

# Scene table: duration [s], scripted motor targets (squat_targets.npz) or the initial targets held, push
# (start [s], duration [s], force [N] along +y on the pelvis) or none. Every scene starts from the statically
# loaded stance with the lowest foot point 0.5 mm above the terrain.
SCENES = {
    "drop": dict(seconds=3.0, scripted=False, push=None),
    "squat": dict(seconds=7.8, scripted=True, push=None),
    "push": dict(seconds=3.0, scripted=False, push=(1.0, 0.1, 40.0)),
}
CLEARANCE = 0.0005  # initial clearance of the lowest foot-capsule point [m]

# 50 Hz stance balance, chosen on MuJoCo C in the study: Cassie does not stand on joint PD alone (the leaf springs
# leave a pelvis pitch/roll mode with passive stiffness below m g h). Once per control frame, from the pelvis pose
# at the frame start: both foot targets += KP * pitch + KD * d(pitch)/dt, and the knee targets += +-(RKP * roll +
# RKD * d(roll)/dt) (left +, right -); pitch = atan2(R02, R22), roll = atan2(R12, R22), rates = frame difference / 20 ms.
BAL_KP, BAL_KD, BAL_RKP, BAL_RKD = -5.0, -0.5, 1.5, 0.3

# Tier H of the study: closure and foot penetration in every scene; pelvis and joint tracking
# against the stiff reference in drop and push (1.5 x the spread of three stiff references, max over 64 variants).
CLOSURE_MM = 0.1
PEN_PEAK_MM = 1.0
PEN_P99_MM = 0.5
TRACKING = {  # scene: (pelvis position [mm], pelvis orientation [deg], joint angles [deg])
    "drop": (35.448, 15.764, 5.936),
    "push": (33.464, 15.742, 7.273),
}

# MuJoCo-Warp overflow bits that are no capacity overflow: the iteration caps (bits 9, 10).
_MJW_ITERATION_BITS = (1 << 9) | (1 << 10)


@wp.kernel
def _set_targets_bal(
    table: wp.array2d[wp.float32],
    counter: wp.array[wp.int32],
    q_idx: wp.array[wp.int32],
    stride: int,
    body_q: wp.array[wp.transform],
    pelvis: wp.array[wp.int32],
    prev: wp.array2d[wp.float32],
    pitch_w: wp.array[wp.float32],
    roll_w: wp.array[wp.float32],
    kp: float,
    kd: float,
    rkp: float,
    rkd: float,
    dt: float,
    target: wp.array[wp.float32],
):
    """Per world: motor targets = this frame's scripted row + pitch feedback on the feet + roll feedback on the knees."""
    w = wp.tid()
    f = wp.min(counter[0], table.shape[0] - 1)
    R = wp.quat_to_matrix(wp.transform_get_rotation(body_q[pelvis[w]]))
    th = wp.atan2(R[0, 2], R[2, 2])
    ph = wp.atan2(R[1, 2], R[2, 2])
    rt = float(0.0)
    rr = float(0.0)
    if counter[0] > 0:
        rt = (th - prev[w, 0]) / dt
        rr = (ph - prev[w, 1]) / dt
    prev[w, 0] = th
    prev[w, 1] = ph
    up = kp * th + kd * rt
    ur = rkp * ph + rkd * rr
    for k in range(q_idx.shape[0]):
        target[w * stride + q_idx[k]] = table[f, k] + pitch_w[k] * up + roll_w[k] * ur


@wp.kernel
def _push(
    counter: wp.array[wp.int32],
    f0: int,
    f1: int,
    pelvis: wp.array[wp.int32],
    force: wp.vec3,
    body_f: wp.array[wp.spatial_vector],
):
    w = wp.tid()
    f = counter[0]
    if f >= f0 and f < f1:
        b = pelvis[w]
        body_f[b] = body_f[b] + wp.spatial_vector(force, wp.vec3(0.0))


@wp.kernel
def _advance(counter: wp.array[wp.int32]):
    counter[0] = counter[0] + 1


@wp.kernel
def _record(
    body_q: wp.array[wp.transform],
    idx: wp.array[wp.int32],
    counter: wp.array[wp.int32],
    nb: int,
    max_frame: int,
    rec: wp.array3d[wp.transform],
):
    """Body poses of the measured worlds at the current frame (the last row keeps the newest once the scene ends)."""
    i = wp.tid()
    rec[wp.min(counter[0], max_frame), i // nb, i % nb] = body_q[idx[i]]


@wp.kernel
def _check_finite(body_q: wp.array[wp.transform], counter: wp.array[wp.int32], bad: wp.array[wp.int32]):
    """All-world finite check of every body pose; latches the first bad frame."""
    i = wp.tid()
    x = body_q[i]
    p = wp.transform_get_translation(x)
    r = wp.transform_get_rotation(x)
    if not wp.isfinite((p[0] + p[1] + p[2] + r[0] + r[1] + r[2] + r[3]) * 0.0):
        if wp.atomic_max(bad, 0, 1) == 0:
            bad[1] = counter[0]


@wp.kernel
def _track_falls(
    body_q: wp.array[wp.transform], pelvis: wp.array[wp.int32], z0: wp.array[wp.float32], fallen: wp.array[wp.int32]
):
    """All-world fall flag: pelvis tilt > 30 deg or pelvis more than 0.25 m below its start, latched."""
    w = wp.tid()
    x = body_q[pelvis[w]]
    R = wp.quat_to_matrix(wp.transform_get_rotation(x))
    z = wp.transform_get_translation(x)[2]
    if R[2, 2] < 0.8660254 or z < z0[w] - 0.25 or not wp.isfinite(z):
        fallen[w] = 1


@wp.kernel
def _track_contacts(counters: wp.array[wp.int32], cap: int, acc: wp.array[wp.int32]):
    """Max rigid contacts, contact-reduction overflow (counter 2) and a full contact buffer, latched."""
    wp.atomic_max(acc, 0, counters[0])
    if counters[2] != 0:
        acc[1] = 1
    if counters[0] >= cap:
        acc[2] = 1


@wp.kernel
def _track_mjw(overflow: wp.array[wp.int32], acc: wp.array[wp.int32]):
    w = wp.tid()
    acc[w] = acc[w] | overflow[w]


def _name(label) -> str:
    """Newton label -> MJCF name (the importer turns '-' into '_'; every Cassie MJCF name uses '-')."""
    return str(label).split("/")[-1].replace("_", "-")


class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args=None):
        self.preset = presets.load(__file__)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        # collide on substeps k with k % collide_every == 0 (collide_every = substeps: once per 20 ms frame)
        self.collide_every = int(self.preset.sim.get("collide_every", 1))
        self.sim_time = 0.0
        self.viewer = viewer
        self.device = wp.get_device()
        self.world_count = args.world_count if args else 1
        self.scene = args.scene if args else "squat"
        self.kind = self.preset.kind
        self.frames = int(round(SCENES[self.scene]["seconds"] * self.fps))

        self._build_model()
        self.build_solver()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.control = self.model.control()
        self._init_scene_buffers()
        self._initial = {k: v.numpy().copy() for k, v in vars(self.state_0).items() if isinstance(v, wp.array)}

        # one frame eagerly (kernel compiles, solver first-step setup), then back to the initial state, as the study
        self.simulate()
        wp.synchronize()
        self.reset_scene()

        self.viewer.set_model(self.model)
        if self.world_count > 1 and hasattr(self.viewer, "set_world_offsets"):
            self.viewer.set_world_offsets((2.5, 2.5, 0.0))  # visual only: every world simulates at the origin
        if hasattr(self.viewer, "set_camera"):
            if self.world_count > 1:
                self.viewer.set_camera(wp.vec3(7.0, -7.0, 3.2), -18.0, 135.0)
            else:
                self.viewer.set_camera(wp.vec3(2.6, -2.6, 1.4), -12.0, 135.0)

        self.graph = None
        self.capture()

    # --- model ---------------------------------------------------------------------------------------
    def _register(self, builder):
        if self.kind == "steel":
            newton.solvers.SolverSteel.register_custom_attributes(builder)
        elif self.kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)

    def _build_model(self):
        """W co-located worlds, world w = the robot + the heightfield patch of its terrain variant."""
        W = self.world_count
        gap = float(self.preset.model.need("rigid_gap"))  # contact gap of every robot shape and patch [m]
        robot = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        self._register(robot)
        self.preset.apply_rigid_gap(robot)
        robot.add_mjcf(_here("cassie.xml"), enable_self_collisions=False, parse_visuals=False)
        labels = [_name(x) for x in robot.joint_label]
        qd_start = [*robot.joint_qd_start, robot.joint_dof_count]
        q_start = list(robot.joint_q_start)
        drives = cs.DATA["drives"]
        init = cs.DATA["initial_joints"]
        for j, n in enumerate(labels):
            for d in range(qd_start[j], qd_start[j + 1]):
                if n in drives:  # motors (PD, effort limit) and leaf springs (ke = stiffness, kd 0, target 0)
                    robot.joint_target_ke[d] = drives[n]["ke"]
                    robot.joint_target_kd[d] = drives[n]["kd"]
                    robot.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
                    if drives[n]["effort"] is not None:
                        robot.joint_effort_limit[d] = float(drives[n]["effort"])
                else:
                    robot.joint_target_ke[d] = 0.0
                    robot.joint_target_kd[d] = 0.0
                    robot.joint_target_mode[d] = int(newton.JointTargetMode.NONE)
            jn = init.get(n)
            if jn is None:
                continue
            if jn["type"] == "hinge":
                robot.joint_q[q_start[j]] = jn["q"]
                motor = n in drives and drives[n]["kind"] == "motor"
                robot.joint_target_q[q_start[j]] = jn.get("target", jn["q"]) if motor else 0.0
            else:
                robot.joint_q[q_start[j] : q_start[j] + 4] = jn["quat_xyzw"]
        for i in range(len(robot.shape_gap)):
            robot.shape_gap[i] = gap
        # vendor meshes only when the viewer draws: headless runs (check, bench) build the study's model exactly
        if not isinstance(self.viewer, newton.viewer.ViewerNull):
            self._add_visuals(robot)

        variants = [cs.variant_of(w, W) for w in range(W)]
        patches = {v: cs.terrain_patch(v) for v in sorted(set(variants))}
        terrain_cfg = newton.ModelBuilder.ShapeConfig(mu=cs.DATA["friction"], gap=gap)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        self._register(builder)
        self.preset.apply_rigid_gap(builder)
        runs = []  # consecutive worlds on one variant
        for v in variants:
            if runs and runs[-1][0] == v:
                runs[-1][1] += 1
            else:
                runs.append([v, 1])
        for v, n in runs:
            world = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
            self._register(world)
            self.preset.apply_rigid_gap(world)
            world.add_builder(robot)
            p = patches[v]
            hf = newton.Heightfield(data=p["heights"], nrow=p["n"], ncol=p["n"], hx=p["hx"], hy=p["hy"])
            world.add_shape_heightfield(heightfield=hf, cfg=terrain_cfg, color=TERRAIN_COLOR, label=f"terrain_{v}")
            builder.replicate(world, n)
        self.model = builder.finalize()
        if hasattr(self.model, "steel") and hasattr(self.model.steel, "rigid_body_angular_damping"):
            self.model.steel.rigid_body_angular_damping.fill_(0.0)  # Steel's free-root default 0.05 1/s off

        # each world's pelvis: feet parallel to the terrain plane under them, lowest foot point 0.5 mm above it
        root = {v: cs.initial_root_pose(patches[v], CLEARANCE) for v in patches}
        q = self.model.joint_q.numpy()
        q0 = self.model.joint_q_start.numpy()
        jworld = self.model.joint_world.numpy()
        for j in np.flatnonzero(self.model.joint_type.numpy() == int(newton.JointType.FREE)):
            q[q0[j] : q0[j] + 7] = np.concatenate(root[variants[int(jworld[j])]])
        self.model.joint_q.assign(q)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.model)

        self.variants = variants
        self.patches = patches
        self.joint_labels = labels
        self.bodies_per_world = self.model.body_count // W
        self.body_labels = [_name(x) for x in self.model.body_label[: self.bodies_per_world]]

        # contact budget per world, set on the model before the solver (Steel sizes its contact scratch from it,
        # Kamino its per-world contact buffers)
        per_world = self.preset.model.get("rigid_contact_max_per_world")
        if per_world is not None:
            self.model.rigid_contact_max = int(per_world) * W

    @staticmethod
    def _add_visuals(robot):
        """Decimated vendor visual meshes (cassie_visual_meshes.npz), visual only (no collision, no mass); the collision
        capsules and the pelvis ellipsoid are hidden from the default view."""
        data = np.load(_here("cassie_visual_meshes.npz"))
        meta = json.loads(str(data["meta"]))
        body = {_name(lab): i for i, lab in enumerate(robot.body_label)}  # MJCF names, as in the npz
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

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        W = self.world_count
        self.solver = self.preset.make_solver(self.model)
        if self.kind == "mujoco":
            self._apply_mujoco_model()
        # Newton's collision pipeline for every solver. Triangle-pair budget as the study: max(1e6, T x W); rigid
        # contacts C x W when the preset sets C, MuJoCo-Warp: the solver's own count, else the model's.
        coll = self.preset.collision
        kw = {"max_triangle_pairs": max(1_000_000, int(coll.need("max_triangle_pairs_per_world")) * W)}
        if "rigid_contact_max_per_world" in coll:
            kw["rigid_contact_max"] = int(coll["rigid_contact_max_per_world"]) * W
        elif self.kind == "mujoco":
            kw["rigid_contact_max"] = self.solver.get_max_contact_count()
        self.collision_pipeline = newton.CollisionPipeline(self.model, **kw)
        self.contacts = self.collision_pipeline.contacts()
        self.contact_capacity = int(self.contacts.rigid_contact_max)

    def _apply_mujoco_model(self):
        """MuJoCo-Warp post-construction edits: contact and connect solref / solimp on every geom and equality, and
        no per-step host print for the iteration caps or BADQACC (BADQACC still fails the test via the overflow bits)."""
        import mujoco_warp as mjw  # noqa: PLC0415

        m = self.solver.mjw_model
        m.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~_MJW_ITERATION_BITS & ~int(mjw.OverflowType.BADQACC)
        for key in ("eq_solref", "geom_solref"):
            v = np.array(getattr(m, key).numpy())
            v[..., 0], v[..., 1] = self.preset.model.need(key)
            getattr(m, key).assign(v)
        for key in ("eq_solimp", "geom_solimp"):
            value = self.preset.model.need(key)
            v = np.array(getattr(m, key).numpy())
            v[..., : len(value)] = value
            getattr(m, key).assign(v)

    # --- scene ---------------------------------------------------------------------------------------
    def _init_scene_buffers(self):
        W, nb, dev = self.world_count, self.bodies_per_world, self.device
        q0 = self.model.joint_q_start.numpy()
        motors = cs.MOTORS
        self.q_idx = wp.array([int(q0[self.joint_labels.index(n)]) for n in motors], dtype=wp.int32, device=dev)
        self.stride = self.model.joint_coord_count // W
        init = cs.DATA["initial_joints"]
        table = np.array([[init[n].get("target", init[n]["q"]) for n in motors]] * self.frames, np.float64)
        if SCENES[self.scene]["scripted"]:
            traj = np.load(_here("squat_targets.npz"))
            tf = (np.arange(self.frames) + 1) * cs.FRAME_DT  # zero-order hold: frame f holds the target at its end
            for k, n in enumerate(motors):
                table[:, k] = np.interp(tf, traj["t"], traj[n])
        self.table = wp.array(table.astype(np.float32), dtype=wp.float32, device=dev)
        pelvis_b = self.body_labels.index(cs.DATA["pelvis_body"])
        self.pelvis = wp.array([w * nb + pelvis_b for w in range(W)], dtype=wp.int32, device=dev)
        pitch_w = np.zeros(len(motors), np.float32)
        roll_w = np.zeros(len(motors), np.float32)
        pitch_w[motors.index("left-foot")] = pitch_w[motors.index("right-foot")] = 1.0
        roll_w[motors.index("left-knee")], roll_w[motors.index("right-knee")] = 1.0, -1.0
        self.pitch_w = wp.array(pitch_w, dtype=wp.float32, device=dev)
        self.roll_w = wp.array(roll_w, dtype=wp.float32, device=dev)
        self.bal_prev = wp.zeros((W, 2), dtype=wp.float32, device=dev)
        self.counter = wp.zeros(1, dtype=wp.int32, device=dev)
        push = SCENES[self.scene]["push"]
        if push:
            t0, dur, force = push
            self.push_frames = (round(t0 / cs.FRAME_DT), round((t0 + dur) / cs.FRAME_DT))
            self.push_force = wp.vec3(0.0, force, 0.0)
        else:
            self.push_frames = None
        # measured worlds: their body poses every frame, on the device
        self.measured = cs.sampled_worlds(W)
        self.rec_idx = wp.array([w * nb + b for w in self.measured for b in range(nb)], dtype=wp.int32, device=dev)
        self.rec = wp.zeros((self.frames + 1, len(self.measured), nb), dtype=wp.transform, device=dev)
        self.bad = wp.zeros(2, dtype=wp.int32, device=dev)
        self.fallen = wp.zeros(W, dtype=wp.int32, device=dev)
        self.contact_acc = wp.zeros(3, dtype=wp.int32, device=dev)
        self.pelvis_z0 = wp.array(
            self.state_0.body_q.numpy()[self.pelvis.numpy()][:, 2].astype(np.float32), dtype=wp.float32, device=dev
        )
        self.mjw_overflow = None
        if self.kind == "mujoco":
            self.mjw_overflow = wp.zeros(int(self.solver.mjw_data.overflow.shape[0]), dtype=wp.int32, device=dev)

    def reset_scene(self):
        """Back to the initial state and frame 0, solver warm starts cleared, health flags cleared."""
        for st in (self.state_0, self.state_1):
            for k, v in self._initial.items():
                getattr(st, k).assign(v)
        self.counter.zero_()
        if self.kind == "steel":
            self.solver.reset(self.state_0)
        elif self.kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)
        elif self.kind == "mujoco" and hasattr(self.solver.mjw_data, "qacc_warmstart"):
            self.solver.mjw_data.qacc_warmstart.zero_()
        for a in (self.bad, self.fallen, self.contact_acc, self.mjw_overflow):
            if a is not None:
                a.zero_()
        self._record_frame()
        self.sim_time = 0.0

    def _record_frame(self):
        nb = self.bodies_per_world
        wp.launch(
            _record,
            dim=len(self.measured) * nb,
            inputs=[self.state_0.body_q, self.rec_idx, self.counter, nb, self.frames],
            outputs=[self.rec],
        )

    def capture(self):
        self.graph = None
        if self.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        """One 20 ms control frame: balance targets, then the substeps, then the frame's records and checks."""
        W = self.world_count
        wp.launch(
            _set_targets_bal,
            dim=W,
            inputs=[
                self.table,
                self.counter,
                self.q_idx,
                self.stride,
                self.state_0.body_q,
                self.pelvis,
                self.bal_prev,
                self.pitch_w,
                self.roll_w,
                BAL_KP,
                BAL_KD,
                BAL_RKP,
                BAL_RKD,
                cs.FRAME_DT,
            ],
            outputs=[self.control.joint_target_q],
        )
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            if self.push_frames:
                wp.launch(
                    _push,
                    dim=W,
                    inputs=[self.counter, *self.push_frames, self.pelvis, self.push_force],
                    outputs=[self.state_0.body_f],
                )
            self.viewer.apply_forces(self.state_0)
            if substep % self.collide_every == 0:
                self.collision_pipeline.collide(self.state_0, self.contacts)
                wp.launch(
                    _track_contacts,
                    dim=1,
                    inputs=[self.contacts.contact_counters, self.contact_capacity],
                    outputs=[self.contact_acc],
                )
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self.mjw_overflow is not None:
                wp.launch(
                    _track_mjw,
                    dim=self.mjw_overflow.shape[0],
                    inputs=[self.solver.mjw_data.overflow],
                    outputs=[self.mjw_overflow],
                )
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # an odd count under graph capture: copy the last result into state_0 instead of swapping,
                # so every replay of the captured graph starts from the newest state
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(_advance, dim=1, inputs=[self.counter])
        self._record_frame()
        wp.launch(
            _check_finite, dim=self.model.body_count, inputs=[self.state_0.body_q, self.counter], outputs=[self.bad]
        )
        wp.launch(_track_falls, dim=W, inputs=[self.state_0.body_q, self.pelvis, self.pelvis_z0], outputs=[self.fallen])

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

    # --- check ---------------------------------------------------------------------------------------
    def measure(self) -> dict:
        """The study's tier-H metrics over the frames run so far, on the measured worlds (float64, host)."""
        done = min(int(self.counter.numpy()[0]), self.frames)
        BQ = self.rec.numpy()[: done + 1].astype(np.float64)
        geo = cs.Geometry(self.body_labels)
        series = {w: geo.series(BQ[:, i], self.patches[self.variants[w]]) for i, w in enumerate(self.measured)}
        out = cs.summarize(series)
        out["frames"] = done
        bad = self.bad.numpy()
        out["finite_all_worlds"] = bool(bad[0] == 0) and bool(np.isfinite(self.state_0.body_q.numpy()).all())
        out["first_bad_frame"] = int(bad[1]) if bad[0] else None
        out["falls_all_worlds"] = int(self.fallen.numpy().sum())
        acc = self.contact_acc.numpy()
        out["contacts_max_per_world"] = float(acc[0]) / self.world_count
        out["contact_reduction_overflow"] = bool(acc[1])
        out["contact_capacity_hit"] = bool(acc[2])
        if self.mjw_overflow is not None:
            bits = int(np.bitwise_or.reduce(self.mjw_overflow.numpy()))
            out["mjw_overflow_bits"] = bits
            out["mjw_capacity_overflow"] = bool(bits & ~_MJW_ITERATION_BITS)
        reference, stride = cs.load_reference(self.scene)
        if reference:
            vw = {w: self.variants[w] for w in self.measured}
            out.update(cs.tracking_error(series, vw, reference, stride))
        return out

    def test_final(self):
        """Tier H of the agility_cassie study on the measured worlds (world 0, 9 spread, the last)."""
        m = self.measure()
        print(
            f"loop_cassie {self.scene} W={self.world_count} frames={m['frames']}: closure {m['closure_peak_mm']:.4f} mm, "
            f"penetration peak {m['pen_peak_mm']:.3f} / p99 {m['pen_p99_mm']:.3f} mm, tilt {m['pelvis_tilt_max_deg']:.2f} deg, "
            f"falls measured {len(m['falls'])} / all worlds {m['falls_all_worlds']}"
            + (
                f", tracking {m['pelvis_pos_err_mm']:.2f} mm / {m['pelvis_rot_err_deg']:.2f} deg / "
                f"{m['joint_err_deg']:.2f} deg on {len(m['compared_worlds'])} worlds"
                if "compared_worlds" in m
                else ""
            )
        )
        assert m["finite_all_worlds"], f"non-finite body poses from frame {m['first_bad_frame']}"
        assert not m["contact_reduction_overflow"], "contact reduction overflowed (contacts dropped)"
        assert not m["contact_capacity_hit"], "the rigid contact buffer filled up"
        assert not m.get("mjw_capacity_overflow", False), f"MuJoCo-Warp overflow bits {m.get('mjw_overflow_bits')}"
        assert not m["falls"], f"robots fell in measured worlds {m['falls']}"
        assert m["closure_peak_mm"] <= CLOSURE_MM, f"closure gap {m['closure_peak_mm']:.4f} mm > {CLOSURE_MM}"
        assert m["pen_peak_mm"] <= PEN_PEAK_MM, f"foot penetration peak {m['pen_peak_mm']:.3f} mm > {PEN_PEAK_MM}"
        assert m["pen_p99_mm"] <= PEN_P99_MM, f"foot penetration p99 {m['pen_p99_mm']:.3f} mm > {PEN_P99_MM}"
        if self.scene in TRACKING and "compared_worlds" in m:
            assert m["compared_worlds"], "no measured world stands on a terrain variant of reference.npz"
            pos, rot, joint = TRACKING[self.scene]
            assert m["pelvis_pos_err_mm"] <= pos, f"pelvis position error {m['pelvis_pos_err_mm']:.2f} mm > {pos}"
            assert m["pelvis_rot_err_deg"] <= rot, f"pelvis orientation error {m['pelvis_rot_err_deg']:.2f} deg > {rot}"
            assert m["joint_err_deg"] <= joint, f"joint angle error {m['joint_err_deg']:.2f} deg > {joint}"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--scene",
            choices=list(SCENES),
            default="squat",
            help="drop: stand 3 s; squat: 7.8 s scripted squat and sway (the timing scene); push: 40 N sideways for 0.1 s.",
        )
        parser.set_defaults(world_count=1)
        return parser


def _here(name: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), name)


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
