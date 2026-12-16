# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for Steel Shelf: preset-driven execution and shared runner integration.

###########################################################################
# Example Robot DR Legs
#
# Shows how to simulate DR Legs with multiple worlds using SolverKamino.
# --scene drop|push|walk (or a comma-separated sequence) puts the legs on
# seeded rough terrain instead (dr_legs_terrain.py, README.md).
#
# Command: python -m shelf run loop_dr_legs --world-count 16
#          python -m shelf run loop_dr_legs --solver steel_terrain --scene walk --world-count 64
#
###########################################################################

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets

TERRAIN_SCENES = ("drop", "push", "walk")

# Display colours: one saturated hue per body (the showcase clips' look), keyed by the body's name so Steel's
# parent-first body order and Kamino's file order colour a part the same. Shape colours only; no solver reads them.
BODY_COLORS = [
    (0.96, 0.33, 0.20),
    (0.12, 0.56, 0.98),
    (1.00, 0.76, 0.06),
    (0.16, 0.78, 0.44),
    (0.66, 0.36, 0.95),
    (0.98, 0.45, 0.70),
    (0.05, 0.78, 0.80),
    (1.00, 0.55, 0.10),
    (0.50, 0.82, 0.18),
    (0.30, 0.42, 0.95),
]


def _color_bodies(model):
    """Give every robot shape its body's display colour (model.shape_color, which only the viewer reads)."""
    names = [label.rsplit("/", 1)[-1] for label in model.body_label]
    slot = {name: i for i, name in enumerate(sorted(set(names)))}
    colors = model.shape_color.numpy()
    for s, b in enumerate(model.shape_body.numpy()):
        if b >= 0:
            colors[s] = BODY_COLORS[slot[names[b]] % len(BODY_COLORS)]
    model.shape_color.assign(colors)


def _download_asset():
    """The DR Legs asset folder (the one runtime download of this example)."""
    # Pinned to an older revision: the current one is better for RL but tips over
    # differently in simulation, which the DVI contact regressions detect. Drop the
    # ref once that is understood.
    return newton.utils.download_asset("disneyresearch", ref="261cd1f429619d8ef4f546bd788ab9dea906b5e1")


def _scene_list(text: str) -> list[str]:
    """The terrain scenes of ``--scene`` in run order; empty for the flat-ground scene."""
    if text == "flat":
        return []
    scenes = [s.strip() for s in text.split(",") if s.strip()]
    unknown = [s for s in scenes if s not in TERRAIN_SCENES]
    if not scenes or unknown:
        raise ValueError(f"--scene takes 'flat' or a comma-separated list of {TERRAIN_SCENES}, got {text!r}")
    return scenes


def _articulated_stage(asset_file: str):
    """The DR Legs stage as one articulation, for reduced-coordinate solvers (Steel).

    The asset has no articulation root: Kamino takes its 36 hinges as loose maximal-coordinate joints. Here the
    stage is changed in memory only: an articulation root on the robot, and one parent joint kept per body (the
    driven one where a body has two) to form the tree from the pelvis; the other hinges are marked as loop
    closures (excluded from the articulation). Steel ignores the drive of a loop-closing joint, so every servo
    must stay in the tree.
    """
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(asset_file)
    joints = [UsdPhysics.Joint(prim) for prim in stage.Traverse() if prim.IsA(UsdPhysics.Joint)]
    parent = [str(j.GetBody0Rel().GetTargets()[0]) for j in joints]
    child = [str(j.GetBody1Rel().GetTargets()[0]) for j in joints]
    driven = [any("DriveAPI" in s for s in j.GetPrim().GetAppliedSchemas()) for j in joints]
    tree = {}  # child body -> index of the joint kept as its tree parent
    for i in sorted(range(len(joints)), key=lambda i: not driven[i]):
        tree.setdefault(child[i], i)
    # the kept joints must reach every body from the root without a cycle
    roots = set(parent) - set(child)
    for body in tree:
        seen = set()
        while body not in roots:
            if body in seen:
                raise ValueError(f"DR Legs: the kept joints form a cycle at {body}")
            seen.add(body)
            body = parent[tree[body]]
    kept = set(tree.values())
    for i, joint in enumerate(joints):
        if i not in kept:
            if driven[i]:
                raise ValueError(f"DR Legs: driven joint {joint.GetPrim().GetPath()} would become a loop closure")
            joint.CreateExcludeFromArticulationAttr(True)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetDefaultPrim())
    return stage


class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args=None):
        self.preset = presets.load(__file__)
        self.scenes = _scene_list(getattr(args, "scene", "flat") if args else "flat")
        self.terrain = bool(self.scenes)
        if self.terrain:
            self._init_terrain(viewer, args)
            return
        if self.preset.kind == "mujoco":
            raise ValueError("the flat-ground scene has no MuJoCo code path; use --scene drop|push|walk")
        # Set simulation run-time configurations
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.world_count = args.world_count if args else 1
        self.kamino = self.preset.kind == "kamino"  # kamino and its kamino_dvi variant
        # Whether SolverKamino runs its own Newton collision pipeline inside step()
        self.use_kamino_contacts = (args.use_kamino_contacts if args else False) and self.kamino
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        # DVI benefits from early contact detection because it solves inequality
        # constraints slightly less accurately than PADMM. Contact forces remain
        # zero until the shapes overlap. The margin comes from the preset's model table.
        dvi_contact_margin = self.preset.model.need("shape_margin")
        self.viewer = viewer
        self.device = wp.get_device()
        self.animated = getattr(args, "animated", False) if args else False
        self.time = wp.zeros((self.world_count,), device=self.device)

        # Create a single-robot model builder and register the Kamino-specific custom attributes
        robot_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        if self.kamino:
            newton.solvers.SolverKamino.register_custom_attributes(robot_builder)
        robot_builder.default_shape_cfg.margin = dvi_contact_margin
        robot_builder.default_shape_cfg.gap = 1e-2
        if self.animated:
            robot_builder.default_shape_cfg.mu = 0.1
        # Load the DR Legs USD and add it to the builder.
        asset_path = _download_asset()
        asset_file = str(asset_path / "dr_legs" / "usd" / "dr_legs_with_meshes_and_boxes.usda")
        robot_builder.add_usd(
            asset_file if self.kamino else _articulated_stage(asset_file),
            # Kamino keeps the file's joint order; reduced-coordinate solvers (Steel) need a parent-first tree
            joint_ordering=None if self.kamino else "dfs",
            floating=None if self.kamino else True,
            force_show_colliders=True,
            force_position_velocity_actuation=True,
            collapse_fixed_joints=False,  # TODO @cavemor: Fails when True, investigate (doesn't have fixed joints)
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )

        if self.animated:
            # Increase P-gain for animation
            robot_builder.joint_target_ke = [150.0 if ke > 0.0 else 0.0 for ke in robot_builder.joint_target_ke]
        else:
            # Set joint armature and viscous damping for better
            # stability of the implicit joint-space PD controller
            # (on the hinges only: the free pelvis joint that reduced-coordinate solvers add gets neither)
            hinge = [
                mode != newton.JointTargetMode.NONE or not self._free_dof(robot_builder, d)
                for d, mode in enumerate(robot_builder.joint_target_mode)
            ]
            robot_builder.joint_armature = [0.011 if h else 0.0 for h in hinge]
            robot_builder.joint_damping = [0.044 if h else 0.0 for h in hinge]
            robot_builder.joint_target_ke = [
                10.0 if mode != newton.JointTargetMode.NONE else 0.0 for mode in robot_builder.joint_target_mode
            ]
            robot_builder.joint_target_kd = [
                2.0 if mode != newton.JointTargetMode.NONE else 0.0 for mode in robot_builder.joint_target_mode
            ]

        effort_limit_override = getattr(args, "joint_effort_limit", None) if args else None
        if effort_limit_override is not None:
            robot_builder.joint_effort_limit = [effort_limit_override] * robot_builder.joint_dof_count

        # Create the multi-world model by duplicating the single-robot
        # builder for the specified number of worlds
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.default_shape_cfg.margin = dvi_contact_margin
        builder.default_shape_cfg.gap = 1e-2
        for _ in range(self.world_count):
            builder.add_world(robot_builder)

        # Add a global ground plane applied to all worlds
        builder.add_ground_plane()

        # Create the model from the builder
        self.model = builder.finalize(skip_validation_joints=True)
        self.model.rigid_contact_max = 72 * self.world_count

        # Create the Kamino solver for the given model
        self.build_solver()

        # Create state and control data containers
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # Attach the model to the viewer for visualization
        _color_bodies(self.model)
        self.viewer.set_model(self.model)

        # Reset the simulation state to a valid initial configuration above the ground
        self.base_q = wp.zeros(shape=(self.world_count,), dtype=wp.transformf)
        q_b = wp.quat_identity(dtype=wp.float32)
        q_base = wp.transformf((0.0, 0.0, 0.4), q_b)
        self.base_q.assign([q_base] * self.world_count)
        if self.kamino:
            reset_config = newton.solvers.SolverKamino.ResetConfig(
                base_pose=newton.solvers.SolverKamino.ResetConfig.FromBaseQ(base_q=self.base_q),
            )
            self.solver.reset(state=self.state_0, config=reset_config)
            self.solver.reset(state=self.state_1, config=reset_config)
        else:
            self._place_bases(self.base_q.numpy())

        # Load animation
        if self.animated:
            animation_asset = str(asset_path / "dr_legs" / "animation" / "dr_legs_animation_100fps.npy")
            self._init_animation(asset_file, animation_asset)

        # Capture the simulation graph if running on CUDA
        # NOTE: This only has an effect on GPU devices
        self.graph = None
        self.capture()

        # If only a single-world is created, set initial
        # camera position for better view of the system
        if self.world_count == 1 and hasattr(self.viewer, "set_camera"):
            camera_pos = wp.vec3(1.34, 0.0, 0.25)
            pitch = -7.0
            yaw = -180.0
            self.viewer.set_camera(camera_pos, pitch, yaw)

    @staticmethod
    def _free_dof(builder, dof: int) -> bool:
        """Whether a builder DOF belongs to a free joint."""
        for j, kind in enumerate(builder.joint_type):
            if kind == newton.JointType.FREE and builder.joint_qd_start[j] <= dof < builder.joint_qd_start[j] + 6:
                return True
        return False

    def _place_bases(self, q_base):
        """Put each world's floating base at its pose, as Kamino's reset does, through the free joints."""
        joint_q = self.model.joint_q.numpy()
        q_start = self.model.joint_q_start.numpy()
        free = np.flatnonzero(self.model.joint_type.numpy() == int(newton.JointType.FREE))
        for w, j in enumerate(free):
            joint_q[q_start[j] : q_start[j] + 7] = q_base[w]
        self.model.joint_q.assign(joint_q)
        # reduced-coordinate solvers read the state's joint coordinates, so set those as well as the body poses
        self.state_0.joint_q.assign(joint_q)
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        if self.terrain:
            self._build_terrain_solver()
            return
        if self.kamino:
            self.config = self.preset.make_config(self.model)
            # The Moreau-Jean integrator detects contacts at the step midpoint, so it needs an owned pipeline
            owns_pipeline = self.use_kamino_contacts or self.config.integrator == "moreau"
            self.solver = newton.solvers.SolverKamino(
                self.model,
                config=self.config,
                collision_pipeline=newton.CollisionPipeline(self.model) if owns_pipeline else None,
            )
        else:
            self.solver = self.preset.make_solver(self.model)

        # The example runs Newton's collision pipeline unless the solver owns one
        if self.solver.collision_pipeline is not None:
            self.collision_pipeline = None
            self.contacts = self.solver.contacts
        else:
            self.collision_pipeline = newton.CollisionPipeline(self.model)
            self.contacts = self.collision_pipeline.contacts()
        self.solver_observables = self.solver.observables(
            contacts=self.contacts, kinds={self.solver.ObservableKind.CONTACT_F}
        )

    def capture(self):
        self.graph = None
        if self.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        if self.terrain:
            self._simulate_terrain()
            return
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            if self.animated:
                self._advance_time()
                self._update_animation()
            self.viewer.apply_forces(self.state_0)
            if self.collision_pipeline is not None:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                None if self.collision_pipeline is None else self.contacts,
                self.sim_dt,
                observables=self.solver_observables,
            )
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # an odd count under graph capture: copy the last result into state_0 instead of swapping,
                # so every replay of the captured graph starts from the newest state
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.terrain and self.scene_frame >= self.scene_frames and self.scene_index + 1 < len(self.scenes):
            self._finish_scene()
            self._start_scene(self.scene_index + 1)
            self.capture()
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt
        if self.terrain:
            self.scene_frame += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        if self.terrain:
            self.viewer.log_contacts(self.contacts, self.state_0)
        else:
            self.viewer.log_contacts(self.contacts, self.state_1, observables=self.solver_observables)
        self.viewer.end_frame()

    def test_post_step(self):
        """Terrain scenes: record the metrics of every frame (all worlds on the device, sampled worlds in float64)."""
        if self.terrain:
            self._record_frame()

    def test_final(self):
        """Verify finite body states and, without the animation, that the robots are standing."""
        if self.terrain:
            self._test_final_terrain()
            return
        assert np.isfinite(self.state_0.body_q.numpy()).all(), "Body poses must remain finite"
        assert np.isfinite(self.state_0.body_qd.numpy()).all(), "Body velocities must remain finite"
        if not self.animated:
            pelvis_ids = [i for i, label in enumerate(self.model.body_label) if label.endswith("/pelvis")]
            assert pelvis_ids, "No body label ends with '/pelvis'"
            newton.examples.test_body_state(
                self.model,
                self.state_0,
                "robots are standing",
                lambda q, qd: q[2] > 0.25,
                indices=pelvis_ids,
            )

    # ------------------------------------------------------------------------------------------ terrain scenes
    def _init_terrain(self, viewer, args):
        """The legs on seeded rough terrain (the legged-scaling study's DR Legs row; dr_legs_terrain.py, README.md).

        Steel and MuJoCo-Warp take the articulated stage (FREE pelvis, 30 tree hinges, 6 REVOLUTE loop closures),
        Kamino its native maximal-coordinate scene, from the same USD. Actuator for every solver: the clip's 12 driven
        hinges with ke 150 N m/rad, the USD's kd 1 N m s/rad and effort limit 100 N m, joint damping 0, and a 0.011
        kg m^2 servo armature on the driven hinges only. Friction 0.55 and margin 1e-6 m on every shape; the contact gap
        comes from the preset. World w stands on terrain variant floor(64 w / W); all worlds share the origin and each
        collides only with its own patch.
        """
        import dr_legs_terrain as T  # noqa: PLC0415  (the runner puts the example folder on sys.path)

        self.T = T
        self.viewer = viewer
        self.device = wp.get_device()
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.world_count = args.world_count if args else 1
        self.kamino = self.preset.kind == "kamino"
        self.mujoco = self.preset.kind == "mujoco"
        self.testing = bool(getattr(args, "test", False))
        gap = self.preset.model.need("rigid_gap")
        margin = self.preset.model.need("shape_margin")
        W = self.world_count

        registry = newton.solvers.SolverKamino if self.kamino else newton.solvers.SolverSteel

        def new_builder():
            b = newton.ModelBuilder(up_axis=newton.Axis.Z)
            registry.register_custom_attributes(b)
            b.default_shape_cfg.margin = margin
            # the study sets each shape's gap directly (robot, terrain), as model.rigid_gap means it
            b.default_shape_cfg.gap = gap
            return b

        asset_path = _download_asset()
        asset_file = str(asset_path / "dr_legs" / "usd" / "dr_legs_with_meshes_and_boxes.usda")
        robot = new_builder()
        robot.default_shape_cfg.mu = T.MU
        robot.add_usd(
            asset_file if self.kamino else _articulated_stage(asset_file),
            joint_ordering=None if self.kamino else "dfs",
            floating=None if self.kamino else True,
            force_show_colliders=True,
            force_position_velocity_actuation=True,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            hide_collision_shapes=True,
        )
        robot.joint_target_ke = [T.KE if ke > 0.0 else 0.0 for ke in robot.joint_target_ke]
        free = set()
        for j, kind in enumerate(robot.joint_type):
            if kind == newton.JointType.FREE:
                free.update(range(robot.joint_qd_start[j], robot.joint_qd_start[j] + 6))
        robot.joint_armature = [
            0.0 if d in free else (T.ARMATURE_DRIVEN if robot.joint_target_ke[d] > 0 else 0.0)
            for d in range(robot.joint_dof_count)
        ]
        for i in range(robot.shape_count):  # the USD material would override the default friction
            robot.shape_material_mu[i] = T.MU
        geo = T.Geo(robot)

        self.variants = [T.variant_of(w, W) for w in range(W)]
        self.patches = {v: T.patch(v) for v in sorted(set(self.variants))}
        terrain_cfg = newton.ModelBuilder.ShapeConfig(mu=T.MU, gap=gap, margin=margin)
        builder = new_builder()
        templates = {}
        runs = []
        for v in self.variants:
            if runs and runs[-1][0] == v:
                runs[-1][1] += 1
            else:
                runs.append([v, 1])
        for v, count in runs:
            if v not in templates:
                t = new_builder()
                t.add_builder(robot)
                p = self.patches[v]
                hf = newton.Heightfield(data=p["heights"], nrow=p["n"], ncol=p["n"], hx=p["hx"], hy=p["hy"])
                t.add_shape_heightfield(heightfield=hf, cfg=terrain_cfg, label=f"terrain_{v}")
                templates[v] = t
            builder.replicate(templates[v], count)
        self.model = builder.finalize(skip_validation_joints=self.kamino)
        self.model.rigid_contact_max = int(self.preset.collision.need("rigid_contact_max_per_world") * W)
        damping = self.preset.model.get("rigid_body_angular_damping")
        if damping is not None:
            self.model.steel.rigid_body_angular_damping.fill_(float(damping))

        # each world's pelvis at its start pose (soles parallel to the terrain under them, 2 cm above it)
        pose = {v: T.initial_pelvis_pose(geo, self.patches[v]["heights"]) for v in self.patches}
        self.base = np.array([np.concatenate(pose[v]) for v in self.variants], np.float32)
        if not self.kamino:
            joint_q = self.model.joint_q.numpy()
            q_start = self.model.joint_q_start.numpy()
            roots = np.flatnonzero(self.model.joint_type.numpy() == int(newton.JointType.FREE))
            assert len(roots) == W
            for w, j in enumerate(roots):
                joint_q[q_start[j] : q_start[j] + 7] = self.base[w]
            self.model.joint_q.assign(joint_q)
            newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.model)
        self.q0 = self.model.joint_q.numpy().copy()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.build_solver()

        from pxr import Usd  # noqa: PLC0415

        stage = Usd.Stage.Open(asset_file)
        driven = [str(p.GetPath()) for p in stage.Traverse() for s in p.GetAppliedSchemas() if "PhysicsDriveAPI" in s]
        clip = np.load(str(asset_path / "dr_legs" / "animation" / "dr_legs_animation_100fps.npy"), allow_pickle=True)
        self.targets = T.Targets(self.model, clip, driven, self.sim_substeps, self.frame_dt, self.device)
        if self.testing:
            self.sampled = T.sampled_worlds(W)
            self.monitor = T.Monitor(self.model, self.variants, self.patches, self.device)
            self.probe = T.Probe(self.model, self.variants, self.patches, self.sampled)
            self.reference = T.load_reference()
            self.results = {}

        _color_bodies(self.model)
        self.viewer.set_model(self.model)
        if W > 1:
            self.viewer.set_world_offsets((2.6, 2.6, 0.0))  # display only: the worlds share the origin
        if hasattr(self.viewer, "set_camera"):
            self.viewer.set_camera(wp.vec3(2.0, 0.0, 0.45), -10.0, -180.0)  # facing the walk (+x)

        self.scene_index = -1
        self._start_scene(0)
        self.graph = None
        self.capture()

    def _build_terrain_solver(self):
        """The terrain scenes' solver and collision pipeline, as the study's tooling (not included) built them."""
        W = self.world_count
        if self.kamino:
            self.config = self.preset.make_config(self.model)
            self.config.use_collision_detector = False  # the example's Newton pipeline supplies the contacts
            self.solver = newton.solvers.SolverKamino(self.model, config=self.config)
        else:
            self.solver = self.preset.make_solver(self.model)
        if self.mujoco:
            self._apply_mujoco_model_edits()
        # contact budget: model.rigid_contact_max = per world x W (MuJoCo: the solver's contact capacity, derived from
        # it); triangle pairs: max(100_000, per world x W), the study's formula
        kwargs = {"max_triangle_pairs": max(100_000, int(self.preset.collision.need("max_triangle_pairs_per_world")) * W)}
        if self.mujoco:
            kwargs["rigid_contact_max"] = self.solver.get_max_contact_count()
        self.collision_pipeline = newton.CollisionPipeline(self.model, **kwargs)
        self.contacts = self.collision_pipeline.contacts()

    def _apply_mujoco_model_edits(self):
        """Write the preset's equality / contact solref and solimp into MuJoCo's models after construction, and mask
        the iteration-cap warnings (one host print per step otherwise). Re-applied on every solver build."""
        import mujoco_warp  # noqa: PLC0415

        edits = {k: self.preset.model[k] for k in ("eq_solref", "eq_solimp", "geom_solref", "geom_solimp") if k in self.preset.model}
        for m in (self.solver.mjw_model, self.solver.mj_model):
            for key, value in edits.items():
                array = getattr(m, key)
                v = np.array(array.numpy() if hasattr(array, "numpy") else array)
                v[..., : len(value)] = value  # solref: (stiffness or time constant, damping); solimp: the leading terms
                if hasattr(array, "assign"):
                    array.assign(v)
                else:
                    array[...] = v
        opt = self.solver.mjw_model.opt
        if isinstance(opt.warn_overflow, int):
            bits = int(mujoco_warp.OverflowType.ITERATIONS) | int(mujoco_warp.OverflowType.LS_ITERATIONS)
            opt.warn_overflow = opt.warn_overflow & ~bits

    def _start_scene(self, index: int):
        """Reset every world to its start pose and start scene ``index`` (outside any captured graph)."""
        self.scene_index = index
        self.scene = self.scenes[index]
        self.scene_frame = 0
        self.scene_frames = int(round(self.T.SCENES[self.scene]["seconds"] * self.fps))
        self.state_0.joint_q.assign(self.q0)
        self.state_0.joint_qd.zero_()
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        if self.kamino:
            base_q = wp.array(self.base, dtype=wp.transformf, device=self.device)
            reset = newton.solvers.SolverKamino.ResetConfig(
                base_pose=newton.solvers.SolverKamino.ResetConfig.FromBaseQ(base_q=base_q)
            )
            self.solver.reset(state=self.state_0, config=reset)
            self.solver.reset(state=self.state_1, config=reset)
        elif self.preset.kind == "steel":
            self.solver.reset(self.state_0)
        self.state_1.assign(self.state_0)
        self.targets.start(self.scene)
        if self.testing:
            self.monitor.start(self.state_0)
            self.probe.start()
            self.probe.measure(self.state_0)
            self.contacts_max = 0
            self.triangle_pairs_max = 0

    def _simulate_terrain(self):
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.targets.substep(self.control, self.state_0)
            self.viewer.apply_forces(self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.targets.advance()
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                self.state_0.assign(self.state_1)  # odd count under graph capture, as in simulate()
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def _record_frame(self):
        self.monitor.measure(self.state_0)
        self.probe.measure(self.state_0)
        self.contacts_max = max(self.contacts_max, int(self.contacts.rigid_contact_count.numpy()[0]))
        count = getattr(getattr(self.collision_pipeline, "narrow_phase", None), "triangle_pairs_count", None)
        if count is not None:
            self.triangle_pairs_max = max(self.triangle_pairs_max, int(count.numpy()[0]))

    def _finish_scene(self):
        """Score the scene that just ran (test mode)."""
        if not self.testing or self.scene in self.results:
            return
        T = self.T
        arr = self.probe.arrays()
        res = T.summarize(arr)
        res.update(self.monitor.result(self.scene))
        if self.scene in ("drop", "push"):
            res.update(T.compare(arr, self.scene, self.variants, self.probe.hinges, self.reference))
        res["frames"] = self.scene_frame
        res["contacts_max"] = self.contacts_max
        res["contact_capacity"] = int(self.contacts.rigid_contact_max)
        res["triangle_pairs_max"] = self.triangle_pairs_max
        res["triangle_pair_capacity"] = max(100_000, int(self.preset.collision.need("max_triangle_pairs_per_world")) * self.world_count)
        if self.mujoco:
            d = self.solver.mjw_data
            res["mj_overflow"] = bool(int(d.nacon.numpy().max()) >= int(d.naconmax) or int(d.nefc.numpy().max()) >= int(d.njmax))
        self.results[self.scene] = res

    def _test_final_terrain(self):
        """Tier H of the study row on the sampled worlds (0, W/8, ..., 7W/8, last), as the study scored a run."""
        import json  # noqa: PLC0415

        T = self.T
        self._finish_scene()
        print("loop_dr_legs terrain:", json.dumps(self.results, default=float))
        assert len(self.results) == len(self.scenes), f"ran {sorted(self.results)} of {self.scenes}; pass --num-frames"
        for scene, r in self.results.items():
            assert r["all_finite"] and r["finite"], f"{scene}: non-finite body poses in worlds {r['nonfinite_worlds']}"
            assert r["contacts_max"] < r["contact_capacity"], f"{scene}: the rigid contact buffer filled ({r['contacts_max']})"
            assert r["triangle_pairs_max"] <= r["triangle_pair_capacity"], f"{scene}: triangle pairs overflowed"
            assert not r.get("mj_overflow"), f"{scene}: MuJoCo contact or constraint capacity reached"
            if scene == "walk":
                # the walking falls tier is an ensemble rate (about 11 % of worlds fall on this terrain with the
                # references too); variant 0 is walked by every reference and preset
                assert 0 not in r["fall_worlds"], "walk: the robot on terrain variant 0 went down"
            else:
                assert r["falls"] == 0, f"{scene}: robots fell in worlds {r['fall_worlds']}"
        metrics = {
            key: max((r[key] for r in self.results.values() if r[key] is not None), default=-1.0)
            for key in ("closure_peak_mm", "pen_peak_mm", "pen_p99_mm")
        }
        for scene in ("drop", "push"):
            r = self.results.get(scene)
            if r and r["compared_worlds"]:
                for key in ("pelvis_pos_err_mm", "pelvis_rot_err_deg", "joint_err_deg"):
                    metrics[f"{scene}_{key}"] = r[key]
        failed = [f"{k} {v:.4g} > {T.TIERS[k]}" for k, v in metrics.items() if not v <= T.TIERS[k]]
        assert not failed, "tier H: " + "; ".join(failed)

    def _init_animation(self, model_asset: str, animation_asset: str):
        import numpy as np  # noqa: PLC0415
        from pxr import Usd  # noqa: PLC0415

        # Get names of animated joints
        stage = Usd.Stage.Open(model_asset)
        animation_joint_paths = [
            str(prim.GetPath())
            for prim in stage.Traverse()
            for schema in prim.GetAppliedSchemas()
            if "PhysicsDriveAPI" in schema
        ]

        # Match joints from USD to model joints
        joint_label = list(self.model.joint_label)
        joint_q_start = self.model.joint_q_start.numpy()
        try:
            channel_coords = np.array(
                [joint_q_start[joint_label.index(path)] for path in animation_joint_paths],
                dtype=np.int32,
            )
        except ValueError as e:
            raise RuntimeError(f"Animation joint not found in model.joint_label: {e}") from e

        #
        world_coords_offsets = np.arange(self.model.world_count, dtype=np.int64) * (
            self.model.joint_coord_count // self.model.world_count
        )
        self.animation_data = wp.array(
            np.load(animation_asset, allow_pickle=True),
            dtype=wp.float32,
            device=self.device,
        )
        self.animation_indices = wp.array(
            channel_coords[None, :] + world_coords_offsets[:, None],
            dtype=wp.int32,
            device=self.device,
        )
        self.animation_dt = 0.01

    def _advance_time(self):
        """Advances the current simulation time by ``dt``."""

        @wp.kernel
        def advance_time_kernel(dt: wp.float32, time: wp.array[wp.float32]):
            """Advance the time in each world."""
            wid = wp.tid()
            time[wid] += dt

        wp.launch(
            advance_time_kernel,
            dim=self.model.world_count,
            inputs=[self.sim_dt, self.time],
            device=self.device,
        )

    def _update_animation(self):
        """Update the animation target for each world."""

        @wp.kernel
        def animation_target_update_kernel(
            animation_dt: wp.float32,
            animation_data: wp.array2d[wp.float32],
            animation_indices: wp.array2d[wp.int32],
            time: wp.array[wp.float32],
            joint_target_q: wp.array[wp.float32],
        ):
            # Retrieve the world and channel index from the thread ID
            wid, cid = wp.tid()
            t = time[wid]  # Current time
            # Compute animation index based on animation fps, clamp by animation length
            anim_id = wp.min(wp.int32(wp.floor(t / animation_dt)), animation_data.shape[0] - 1)
            # Update animation target
            joint_target_q[animation_indices[wid, cid]] = animation_data[anim_id, cid]

        wp.launch(
            animation_target_update_kernel,
            dim=(self.model.world_count, self.animation_data.shape[1]),
            inputs=[
                self.animation_dt,
                self.animation_data,
                self.animation_indices,
                self.time,
                self.control.joint_target_q,
            ],
            device=self.device,
        )

    @staticmethod
    def create_parser():
        import argparse  # noqa: PLC0415

        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--use-kamino-contacts",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="SolverKamino runs its own Newton collision pipeline inside step() instead of the example.",
        )
        parser.add_argument(
            "--animated",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="Animation the model based on imported motion.",
        )
        parser.add_argument(
            "--scene",
            default="flat",
            help="flat: the original scene on a ground plane (--animated for the clip). drop, push, walk, or a "
            "comma-separated sequence run back to back from a reset: the legs on seeded rough terrain, world w on "
            "terrain variant floor(64 w / W); drop = 3 s stance, push = 10 N lateral push at 1 s, walk = the 22.4 s clip.",
        )
        parser.add_argument(
            "--joint-effort-limit",
            type=float,
            default=None,
            help="Override effort limit for all joint DOFs (default: use USD values).",
        )
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
