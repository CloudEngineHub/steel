# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Unitree H2 on rough terrain
#
# The full-size Unitree H2 humanoid (75.8 kg) whose knee, ankle-pitch and waist motors act only through six
# crank-rod loops (vendor MJCF <connect>s, BALL loop joints here) stands PD-held on a seeded rough-terrain patch.
# Scenes: drop (3 s hold from 3 mm above the terrain), squat (7.8 s scripted squat / sway through the rods) and
# push (3.5 s, two 120 N shoves on the torso). World w stands on terrain variant floor(64 w / W); every world sits at
# the origin and collides only with its own patch.
#
# The scene is the Steel legged-terrain study's (its Unitree H2 row); check scores the study's tier H on the
# sampled worlds against reference.npz, the study's stiff Steel reference (serial PGS, 128 iterations, 1 ms): a Steel
# self-reference and a frozen study output that this repo cannot regenerate (README.md). squat_targets.npz,
# h2_setup.json and terrain_seeds.json are inputs, not references.
#
# Command: python -m shelf run loop_unitree_h2 --world-count 64 --scene squat
#
###########################################################################

import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets

import h2_scene as H2

# terrain colour, display only: a warm grey shared by the legged-terrain examples, apart from every robot colour
TERRAIN_COLOR = (0.60, 0.57, 0.51)

HERE = Path(__file__).resolve().parent
SCENES = {
    # duration [s], scripted targets, pushes (start [s], duration [s], force [N] on the torso_link COM)
    "drop": {"seconds": 3.0, "squat": False, "push": []},
    "squat": {"seconds": 7.8, "squat": True, "push": []},
    "push": {"seconds": 3.5, "squat": False, "push": [(1.0, 0.1, (0.0, 120.0, 0.0)), (2.0, 0.1, (120.0, 0.0, 0.0))]},
}
# Tier H of the study (fixed before any tuning run): closure gap and sole penetration from the plan,
# tracking = max(floor, 1.5 x the largest disagreement among its three references)
LIMIT_CLOSURE_PEAK_MM = 0.1
LIMIT_PEN_PEAK_MM = 1.0
LIMIT_PEN_P99_MM = 0.5
LIMIT_TRACKING = {  # scene: (pelvis position [mm], pelvis orientation [deg], joint angles [deg])
    "drop": (13.34, 0.86, 0.68),
    "squat": (74.39, 5.74, 5.88),
    "push": (21.6, 1.77, 1.27),
}


@wp.kernel
def _set_targets(
    table: wp.array2d[float], counter: wp.array[int], q_idx: wp.array[int], stride: int, target: wp.array[float]
):
    tid = wp.tid()
    n = q_idx.shape[0]
    w = tid // n
    k = tid - w * n
    f = wp.min(counter[0], table.shape[0] - 1)
    target[w * stride + q_idx[k]] = table[f, k]


@wp.kernel
def _advance(counter: wp.array[int]):
    counter[0] = counter[0] + 1


@wp.kernel
def _push(
    counter: wp.array[int],
    f0: wp.array[int],
    f1: wp.array[int],
    forces: wp.array[wp.vec3],
    torso: wp.array[int],
    body_f: wp.array[wp.spatial_vector],
):
    w = wp.tid()
    f = counter[0]
    for k in range(f0.shape[0]):
        if f >= f0[k] and f < f1[k]:
            b = torso[w]
            body_f[b] = body_f[b] + wp.spatial_vector(forces[k], wp.vec3(0.0))


@wp.kernel
def _health(
    body_q: wp.array[wp.transform],
    root: wp.array[int],
    z0: wp.array[float],
    nb: int,
    bad: wp.array[int],
    fall: wp.array[int],
):
    """Every world: any non-finite body pose, or a fall (pelvis tilt > 30 deg or drop > 0.25 m)."""
    w = wp.tid()
    ok = int(1)
    for i in range(nb):
        X = body_q[w * nb + i]
        if not (wp.isfinite(wp.transform_get_translation(X)) and wp.isfinite(wp.transform_get_rotation(X))):
            ok = 0
    if ok == 0:
        bad[w] = 1
        return
    X = body_q[root[w]]
    zz = wp.quat_rotate(wp.transform_get_rotation(X), wp.vec3(0.0, 0.0, 1.0))[2]
    if zz < 0.8660254 or wp.transform_get_translation(X)[2] < z0[w] - 0.25:
        fall[w] = 1


@wp.kernel
def _mjw_track(ovf: wp.array[wp.int32], ovf_acc: wp.array[wp.int32]):
    w = wp.tid()
    ovf_acc[w] = ovf_acc[w] | ovf[w]


class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args=None):
        self.preset = presets.load(__file__)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        # collide on substeps k with k % collide_every == 0 (MuJoCo-Warp preset: every 2nd substep)
        self.collide_every = int(self.preset.sim.get("collide_every", 1))
        self.sim_time = 0.0
        self.viewer = viewer
        self.device = wp.get_device()
        self.world_count = args.world_count if args else 1
        self.scene = args.scene if args else "squat"
        self.test_mode = bool(getattr(args, "test", False)) if args else False
        self.kind = self.preset.kind
        # the vendor model has no collision geometry but its meshes; they are added (visual only) when drawn
        visuals = not isinstance(viewer, newton.viewer.ViewerNull)

        self.model, self.variants, self.patches = self._build_model(visuals)
        self.labels0 = self._labels0
        # contact budget per world (the study's measured counts: <= ~17 contacts per world on average)
        self.model.rigid_contact_max = int(self.preset.collision.need("rigid_contact_max_per_world")) * self.world_count

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        self._init_targets()

        self.mjw_overflow = None
        self.build_solver()
        if self.kind == "kamino":
            self.solver.reset(self.state_0)  # as the study before its measured run

        self.viewer.set_model(self.model)
        if self.world_count > 1:
            # display only (the worlds share the origin): every world on a grid up to 64 worlds; above that the
            # sampled worlds, up to 9 terrains, in a 3 x 3 grid (viewer speed)
            if self.world_count > 64 and hasattr(self.viewer, "set_visible_worlds"):
                self.viewer.set_visible_worlds(H2.sampled_worlds(self.world_count)[:9])
            self.viewer.set_world_offsets((2.8, 2.8, 0.0))
            camera = (wp.vec3(6.5, -6.5, 3.2), -16.0, 135.0)
        else:
            camera = (wp.vec3(2.4, -2.4, 1.3), -8.0, 135.0)
        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(*camera)

        self.probe = None
        if self.test_mode:
            self._init_test()

        self.graph = None
        self.capture()

    # ---------------------------------------------------------------------------------------------- build
    def _register(self, builder):
        # Steel's attributes on every builder, as the study did (its per-body angular damping is zeroed below)
        newton.solvers.SolverSteel.register_custom_attributes(builder)
        if self.kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)

    def _build_model(self, visuals: bool):
        gap = float(self.preset.model.need("rigid_gap"))
        setup = H2.SETUP
        drives = {n: tuple(v) for n, v in setup["drives_motor_space"].items()}
        effort = setup["effort_limits"]

        robot = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        self._register(robot)
        self.preset.apply_rigid_gap(robot)
        # h2_sim.xml: the vendor H2_loop.xml with its freejoint, actuators, limits, frictionloss and meshes removed and
        # one sole box per foot added (README.md); the six <connect>s become BALL loop joints
        robot.add_mjcf(str(HERE / "h2_sim.xml"), floating=True, enable_self_collisions=False, parse_visuals=False)
        labels = [str(x).split("/")[-1] for x in robot.joint_label]
        qd_start = [*list(robot.joint_qd_start), robot.joint_dof_count]
        # PD on the motor joints only (motor-space gains, README.md); the rod-driven joints are passive
        for j, n in enumerate(labels):
            for d in range(qd_start[j], qd_start[j + 1]):
                if n in drives:
                    robot.joint_target_ke[d], robot.joint_target_kd[d] = drives[n]
                    robot.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
                    robot.joint_effort_limit[d] = float(effort[n])
                else:
                    robot.joint_target_ke[d], robot.joint_target_kd[d] = 0.0, 0.0
                    robot.joint_target_mode[d] = int(newton.JointTargetMode.NONE)
        for i in range(len(robot.shape_gap)):
            robot.shape_gap[i] = gap
        # loop-consistent stance (closed-loop IK of the study); the FREE root is set per world below
        jt = list(robot.joint_type)
        qs = [*list(robot.joint_q_start), len(robot.joint_q)]
        stance = setup["stance_qpos"]
        for j, n in enumerate(labels):
            if n in stance:
                v, a = stance[n], qs[j]
                if isinstance(v, list):  # BALL, wxyz -> xyzw
                    assert jt[j] == int(newton.JointType.BALL), n
                    robot.joint_q[a : a + 4] = [v[1], v[2], v[3], v[0]]
                else:
                    robot.joint_q[a] = float(v)
        if visuals:
            self._add_visuals(robot)
        self._labels0 = labels

        variants = [H2.variant_of(w, self.world_count) for w in range(self.world_count)]
        patches = {v: H2.patch(v) for v in sorted(set(variants))}
        terrain_cfg = newton.ModelBuilder.ShapeConfig(mu=float(setup["sole_mu"]), gap=gap)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        self._register(builder)
        self.preset.apply_rigid_gap(builder)
        runs = []  # contiguous blocks of equal variant
        for v in variants:
            if runs and runs[-1][0] == v:
                runs[-1][1] += 1
            else:
                runs.append([v, 1])
        for v, n in runs:
            t = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
            self._register(t)
            self.preset.apply_rigid_gap(t)
            t.add_builder(robot)
            p = patches[v]
            hf = newton.Heightfield(data=p["heights"], nrow=p["n"], ncol=p["n"], hx=p["hx"], hy=p["hy"])
            t.add_shape_heightfield(heightfield=hf, cfg=terrain_cfg, color=TERRAIN_COLOR, label=f"terrain_{v}")
            builder.replicate(t, n)  # spacing 0: every world at the origin, colliding only with its own patch
        model = builder.finalize()
        # free-root angular damping off (Steel default 0.05 1/s; the other solvers and the reference have none)
        if hasattr(model, "steel") and hasattr(model.steel, "rigid_body_angular_damping"):
            model.steel.rigid_body_angular_damping.fill_(0.0)
        # initial pose per world: soles parallel to the terrain under them, 3 mm above it
        soles = H2.sole_boxes_pelvis()
        z0 = {v: H2.initial_root_pose(patches[v]["heights"], soles) for v in patches}
        q = model.joint_q.numpy()
        jq0 = model.joint_q_start.numpy()
        jw = model.joint_world.numpy()
        for j in np.flatnonzero(model.joint_type.numpy() == int(newton.JointType.FREE)):
            q[jq0[j] : jq0[j] + 7] = np.concatenate(z0[variants[int(jw[j])]])
        model.joint_q.assign(q)
        newton.eval_fk(model, model.joint_q, model.joint_qd, model)
        return model, variants, patches

    def _add_visuals(self, robot):
        """Decimated vendor meshes and the six rods, visual only (no collision, no mass)."""
        data = np.load(HERE / "h2_visual_meshes.npz")
        meta = json.loads(str(data["meta"]))
        body = {str(lab).split("/")[-1]: i for i, lab in enumerate(robot.body_label)}
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        for k, m in enumerate(meta["meshes"]):
            lo, hi = data[f"m{k}_box"].astype(np.float64)
            verts = lo + data[f"m{k}_v"].astype(np.float64) / 65535.0 * (hi - lo)
            mesh = newton.Mesh(verts.astype(np.float32), data[f"m{k}_f"].astype(np.int32).ravel())
            w, x, y, z = m["quat_wxyz"]
            robot.add_shape_mesh(
                body[m["body"]], xform=wp.transform(m["pos"], wp.quat(x, y, z, w)), mesh=mesh, cfg=cfg,
                color=tuple(m["rgb"]),
            )  # fmt: skip
        for r in meta["rods"]:
            a, b = np.array(r["fromto"][:3]), np.array(r["fromto"][3:])
            d = b - a
            length = float(np.linalg.norm(d))
            rot = wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(*(d / length)))
            robot.add_shape_capsule(
                body[r["body"]], xform=wp.transform(wp.vec3(*(0.5 * (a + b))), rot), radius=r["radius"],
                half_height=0.5 * length, cfg=cfg, color=(0.15, 0.15, 0.15),
            )  # fmt: skip

    def _init_targets(self):
        sc = SCENES[self.scene]
        self.scene_frames = round(sc["seconds"] / H2.FRAME_DT)
        names = list(H2.SETUP["drives_motor_space"])
        if sc["squat"]:
            z = np.load(HERE / "squat_targets.npz")
            assert list(z["names"]) == names
            table = z["targets"]
        else:
            table = np.tile(np.array([H2.SETUP["stance_targets"][n] for n in names], np.float32), (self.scene_frames, 1))
        W = self.world_count
        jq0 = self.model.joint_q_start.numpy()
        self.q_idx = wp.array([int(jq0[self.labels0.index(n)]) for n in names], dtype=int)
        self.stride = self.model.joint_coord_count // W
        self.table = wp.array(table.astype(np.float32), dtype=float)
        self.counter = wp.zeros(1, dtype=int)
        blab = [str(x).split("/")[-1] for x in self.model.body_label]
        self.push = [(round(t0 / H2.FRAME_DT), round((t0 + dur) / H2.FRAME_DT), f) for t0, dur, f in sc["push"]]
        if self.push:
            torso = [i for i, b in enumerate(blab) if b == H2.SETUP["push_body"]]
            assert len(torso) == W
            self.torso = wp.array(torso, dtype=int)
            self.push_f0 = wp.array([p[0] for p in self.push], dtype=int)
            self.push_f1 = wp.array([p[1] for p in self.push], dtype=int)
            self.push_force = wp.array([p[2] for p in self.push], dtype=wp.vec3)
        self.pelvis_ids = [i for i, b in enumerate(blab) if b == H2.SETUP["pelvis_body"]]
        assert len(self.pelvis_ids) == W

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        if self.kind == "mujoco":
            self.solver = self.preset.make_solver(self.model)
            self._apply_mujoco_edits()
            notify = self.solver.notify_model_changed

            def notify_and_reapply(flags, _notify=notify):
                _notify(flags)
                self._apply_mujoco_edits()  # a model change rewrites solref / solimp from the model

            self.solver.notify_model_changed = notify_and_reapply
        else:
            self.solver = self.preset.make_solver(self.model)
        coll = dict(self.preset.collision)
        coll.pop("rigid_contact_max_per_world")
        # max_triangle_pairs = max(1_000_000, T x W) as the study (the default per-pair budget overflows the contact
        # reducer above ~2,048 worlds)
        tri = int(coll.pop("max_triangle_pairs_per_world"))
        kw = {"max_triangle_pairs": max(1_000_000, tri * self.world_count), **coll}
        if self.kind == "mujoco":
            kw["rigid_contact_max"] = self.solver.get_max_contact_count()
        self.collision_pipeline = newton.CollisionPipeline(self.model, **kw)
        self.contacts = self.collision_pipeline.contacts()
        if self.kind == "mujoco" and self.test_mode:
            self.mjw_overflow = wp.zeros(self.solver.mjw_data.nworld, dtype=wp.int32)

    def _apply_mujoco_edits(self):
        """The study's post-construction MuJoCo-Warp edits (preset model table) and the iteration-cap warnings off."""
        m = self.solver.mjw_model
        cfg = self.preset.model
        for key in ("eq_solref", "geom_solref"):
            if key in cfg:
                v = getattr(m, key).numpy()
                v[..., 0], v[..., 1] = cfg[key]
                getattr(m, key).assign(v)
        for key in ("eq_solimp", "geom_solimp"):
            if key in cfg:
                v = getattr(m, key).numpy()
                v[..., : len(cfg[key])] = cfg[key]
                getattr(m, key).assign(v)
        if cfg.get("norefsafe"):
            import mujoco  # noqa: PLC0415

            m.opt.disableflags = int(m.opt.disableflags) | int(mujoco.mjtDisableBit.mjDSBL_REFSAFE)
        # iteration-cap hits (ITERATIONS | LS_ITERATIONS) print one host line per world and step: warn bits off
        import mujoco_warp as mjw  # noqa: PLC0415

        bits = int(mjw.OverflowType.LS_ITERATIONS) | int(mjw.OverflowType.ITERATIONS)
        wo = m.opt.warn_overflow
        if hasattr(wo, "numpy"):
            v = wo.numpy()
            v[...] = v & ~bits
            wo.assign(v)
        else:
            m.opt.warn_overflow = int(wo) & ~bits

    # ---------------------------------------------------------------------------------------------- step
    def capture(self):
        self.graph = None
        if self.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        wp.launch(
            _set_targets,
            dim=self.world_count * self.q_idx.shape[0],
            inputs=[self.table, self.counter, self.q_idx, self.stride],
            outputs=[self.control.joint_target_q],
        )
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            if self.push:
                wp.launch(
                    _push,
                    dim=self.world_count,
                    inputs=[self.counter, self.push_f0, self.push_f1, self.push_force, self.torso],
                    outputs=[self.state_0.body_f],
                )
            self.viewer.apply_forces(self.state_0)
            if substep % self.collide_every == 0:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self.mjw_overflow is not None:
                d = self.solver.mjw_data
                wp.launch(_mjw_track, dim=self.mjw_overflow.shape[0], inputs=[d.overflow], outputs=[self.mjw_overflow])
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # an odd count under graph capture: copy the last result into state_0 instead of swapping,
                # so every replay of the captured graph starts from the newest state
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(_advance, dim=1, inputs=[self.counter])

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

    # ---------------------------------------------------------------------------------------------- test
    def _probe_info(self) -> dict:
        """Per-world model data the float64 probe needs (from world 0; every world is the same robot)."""
        m = self.model
        W = self.world_count
        nb = m.body_count // W
        nj = m.joint_count // W
        blab = [str(x).split("/")[-1] for x in m.body_label][:nb]
        art = m.joint_articulation.numpy()[:nj]
        jp, jc = m.joint_parent.numpy()[:nj], m.joint_child.numpy()[:nj]
        Xp = m.joint_X_p.numpy()[:nj].astype(np.float64)
        Xc = m.joint_X_c.numpy()[:nj].astype(np.float64)
        jt = m.joint_type.numpy()[:nj]
        ax = m.joint_axis.numpy().astype(np.float64)
        qd0 = m.joint_qd_start.numpy()
        loops = [j for j in range(nj) if art[j] < 0 and jc[j] >= 0]
        assert len(loops) == 6, loops
        rev = []
        for n in H2.TRACKED:
            j = self.labels0.index(n)
            assert jt[j] == int(newton.JointType.REVOLUTE), n
            rev.append((n, int(jp[j]), Xp[j, 3:], int(jc[j]), Xc[j, 3:], ax[qd0[j]]))
        sb, st = m.shape_body.numpy(), m.shape_type.numpy()
        sx, ss = m.shape_transform.numpy().astype(np.float64), m.shape_scale.numpy().astype(np.float64)
        flags = m.shape_flags.numpy()
        coll = int(newton.ShapeFlags.COLLIDE_SHAPES)
        sole_body, sole_box = {}, {}
        for s, so in H2.SETUP["soles"].items():
            b = blab.index(so["body"])
            idx = [i for i in range(m.shape_count) if sb[i] == b and st[i] == int(newton.GeoType.BOX) and flags[i] & coll]
            assert len(idx) == 1, (s, idx)
            sole_body[s] = b
            sole_box[s] = (sx[idx[0], :3], H2.qmat(sx[idx[0], 3:]), ss[idx[0]])
        return {
            "bodies_per_world": nb,
            "loops": [(int(jp[j]), Xp[j, :3], int(jc[j]), Xc[j, :3]) for j in loops],
            "revolute": rev,
            "pelvis": blab.index(H2.SETUP["pelvis_body"]),
            "sole_body": sole_body,
            "sole_box": sole_box,
        }

    def _init_test(self):
        W = self.world_count
        self.sampled = H2.sampled_worlds(W)
        self.probe = H2.Probe(self._probe_info(), self.sampled, self.variants, self.patches)
        self.probe.measure(self.state_0.body_q.numpy())  # t = 0, as the reference's first frame
        self.health_root = wp.array(self.pelvis_ids, dtype=int)
        self.health_z0 = wp.array(self.model.body_q.numpy()[self.pelvis_ids, 2].astype(np.float32), dtype=float)
        self.health_bad = wp.zeros(W, dtype=int)
        self.health_fall = wp.zeros(W, dtype=int)
        self.contacts_max = 0
        self.frames_run = 0

    def test_post_step(self):
        self.frames_run += 1
        self.probe.measure(self.state_0.body_q.numpy())
        wp.launch(
            _health,
            dim=self.world_count,
            inputs=[self.state_0.body_q, self.health_root, self.health_z0, self.model.body_count // self.world_count],
            outputs=[self.health_bad, self.health_fall],
        )
        self.contacts_max = max(self.contacts_max, int(self.contacts.rigid_contact_count.numpy()[0]))

    def test_final(self):
        """Tier H of the study on the sampled worlds: finite everywhere, no fall, closure gap, sole penetration,
        and pelvis / joint tracking against the shipped reference."""
        assert np.isfinite(self.state_0.body_q.numpy()).all(), "body poses must remain finite"
        bad = int(self.health_bad.numpy().sum())
        falls_all = np.flatnonzero(self.health_fall.numpy())
        arr = self.probe.arrays()
        s = H2.summarize(arr)
        z = np.load(HERE / "reference.npz")
        t = H2.compare(arr, z[f"{self.scene}_pelvis"], z[f"{self.scene}_q"], [int(v) for v in z["variants"]], self.variants)
        cap = self.contacts.rigid_contact_max
        unsampled = sorted({self.variants[w] for w in falls_all if w not in self.sampled})
        print(
            f"loop_unitree_h2 [{self.preset.name}] {self.scene}, {self.world_count} worlds, {self.frames_run} frames: "
            f"closure peak {s['closure_peak_mm']:.4f} mm, sole penetration peak {s['pen_peak_mm']:.3f} / "
            f"p99 {s['pen_p99_mm']:.3f} mm, pelvis {t['pelvis_pos_err_mm']:.2f} mm / {t['pelvis_rot_err_deg']:.3f} deg, "
            f"joints {t['joint_err_deg']:.3f} deg ({t['compared_worlds']} worlds vs reference), tilt max "
            f"{s['pelvis_tilt_max_deg']:.2f} deg, contacts max {self.contacts_max} of {cap}; unsampled worlds that fell "
            f"(information, not the tier): {len(falls_all) - len([w for w in falls_all if w in self.sampled])} "
            f"(variants {unsampled})"
        )
        assert bad == 0, f"{bad} worlds went non-finite"
        assert s["finite"], "a sampled world went non-finite"
        assert not s["fall_worlds"], f"sampled worlds fell: {s['fall_worlds']}"
        assert s["closure_peak_mm"] <= LIMIT_CLOSURE_PEAK_MM, f"closure gap peak {s['closure_peak_mm']:.4f} mm"
        assert s["pen_peak_mm"] <= LIMIT_PEN_PEAK_MM, f"sole penetration peak {s['pen_peak_mm']:.3f} mm"
        assert s["pen_p99_mm"] <= LIMIT_PEN_P99_MM, f"sole penetration p99 {s['pen_p99_mm']:.3f} mm"
        assert t["compared_worlds"] > 0, "no sampled world has a reference variant"
        pos, rot, joint = LIMIT_TRACKING[self.scene]
        assert t["pelvis_pos_err_mm"] <= pos, f"pelvis position error {t['pelvis_pos_err_mm']:.2f} mm > {pos}"
        assert t["pelvis_rot_err_deg"] <= rot, f"pelvis orientation error {t['pelvis_rot_err_deg']:.3f} deg > {rot}"
        assert t["joint_err_deg"] <= joint, f"joint angle error {t['joint_err_deg']:.3f} deg > {joint}"
        assert self.contacts_max < cap, f"rigid contact buffer full ({self.contacts_max} of {cap})"
        if self.mjw_overflow is not None:
            import mujoco_warp as mjw  # noqa: PLC0415

            caps = int(mjw.OverflowType.LS_ITERATIONS) | int(mjw.OverflowType.ITERATIONS)
            ovf = int(np.bitwise_or.reduce(self.mjw_overflow.numpy()))
            assert not ovf & ~caps, f"MuJoCo-Warp capacity overflow (bits {ovf:#x})"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--scene", choices=sorted(SCENES), default="squat",
            help="drop: 3 s hold; squat: 7.8 s squat and sway (the study's timing scene); push: two 120 N shoves",
        )  # fmt: skip
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
