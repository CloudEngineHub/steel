# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Hoberman Flower
#
# The Hoberman flower of Newton's example_kamino_earworm_flowers, mounted and driven as there: a sphere of six
# rings of angulated scissor struts (resolution 2: 20 cells per ring, 240 struts), joined inside each ring by
# revolute pins and between rings by 60 ball joints, 1 m across and 0.18 kg. A revolute bearing holds it by the outer
# crossing at its pole, 5 cm above the ground, and under gravity. Two PD drives move it: the opening hinge
# (ke 300 N m/rad, kd 3 N m s/rad) follows the example's six-second breath a(t), and the bearing (ke 600, kd 6)
# follows a(t) / 2, so the supported arms stay symmetric about the stem.
#
# The joint graph is a spanning tree (the bearing as its root, 179 revolute and 60 ball joints: 360 degrees of
# freedom) and 181 revolute loop closures (905 closure rows for Steel). The mechanism itself has two degrees of
# freedom, the bearing angle and the opening, so every other coordinate is fixed by the loops. Every solver gets
# the same model: Steel solves the closures as loop rows, MuJoCo turns each into two CONNECT equalities along its
# axis, and Kamino treats every joint as one maximal-coordinate constraint. Nothing collides. With --world-count,
# every world sits at the origin (the worlds never touch), as in the many-closure scaling study the presets come from.
#
# The exact motion is a two-coordinate ODE: every strut turns rigidly about its ring's normal and every pin stays on
# its ray from the centre (reference_breath.npz, written by ground_truth.py next to this file, which regenerates
# it). check bounds, over every world, the worst joint gap (0.1 mm) and hinge-axis misalignment (0.05 deg) over
# all 421 joints, and every body's distance from the exact trajectory (0.5 mm) over the 6 s breath: the study's
# tier H.
#
# Command: python -m shelf run loop_hoberman_flower --world-count 16
#
###########################################################################

import math

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets
from newton.examples.kamino.utils.hoberman import generate_sphere

DIAMETER = 1.0  # [m] at the build pose
MASS = 0.18  # [kg] the whole sphere
POLE_HEIGHT = 0.05  # [m] the bearing above the ground
OPEN_KE, OPEN_KD = 300.0, 3.0  # [N m/rad], [N m s/rad] opening hinge
MOUNT_KE, MOUNT_KD = 600.0, 6.0  # [N m/rad], [N m s/rad] bearing
COLORS = ((0.00, 0.53, 0.88), (0.06, 0.30, 0.88), (0.22, 0.12, 0.78), (0.42, 0.10, 0.76), (0.58, 0.08, 0.68))


def tf(values, scale=1.0) -> wp.transform:
    return wp.transform(wp.vec3(*values[:3]) * scale, wp.quat(*values[3:]))


def placement() -> wp.transform:
    """The sphere frame in the world: the example's turn of -x onto -z, the pole on the bearing."""
    return wp.transform(
        wp.vec3(0.0, 0.0, 0.0), wp.quat_between_vectors(wp.vec3(-1.0, 0.0, 0.0), wp.vec3(0.0, 0.0, -1.0))
    )


def build_flower(builder: newton.ModelBuilder, sphere):
    """Add one mounted flower to ``builder``; returns (opening joint, bearing joint)."""
    scale = DIAMETER / sphere.diameter_rest
    mass_scale = MASS / sum(body[4] for body in sphere.bodies)
    rot = placement().q
    pole = wp.quat_rotate(rot, wp.vec3(*sphere.pole) * scale)
    place = wp.transform(wp.vec3(0.0, 0.0, POLE_HEIGHT) - pole, rot)
    offset = builder.body_count
    for label, pose, com, inertia, mass in sphere.bodies:
        builder.add_link(
            xform=wp.transform_multiply(place, tf(pose, scale)),
            com=wp.vec3(*com) * scale,
            inertia=wp.mat33(np.asarray(inertia) * mass_scale * scale**2),
            mass=mass * mass_scale,
            lock_inertia=True,
            label=label,
        )

    def dofs(axes, driven):
        return [
            newton.ModelBuilder.JointDofConfig(
                axis=wp.vec3(*axis),
                target_ke=OPEN_KE if driven else 0.0,
                target_kd=OPEN_KD if driven else 0.0,
                actuator_mode=newton.JointTargetMode.POSITION_VELOCITY if driven else newton.JointTargetMode.NONE,
            )
            for axis in axes
        ]

    # The bearing replaces the generator's free root: a revolute joint from the world at the pole crossing, whose
    # tangential pin lets the supported strut turn as the sphere opens.
    mount_child = offset + sphere.mount_body
    mount_frame = tf(sphere.mount_frame, scale)
    bearing = builder.add_joint_revolute(
        -1,
        mount_child,
        parent_xform=wp.transform_multiply(builder.body_q[mount_child], mount_frame),
        child_xform=mount_frame,
        axis=newton.Axis.X,
        target_ke=MOUNT_KE,
        target_kd=MOUNT_KD,
        actuator_mode=newton.JointTargetMode.POSITION_VELOCITY,
        label="flower_mount",
    )
    tree, closures, opening = [bearing], [], None
    for index, (kind, label, parent, child, xp, xc, axes, _coordinates) in enumerate(sphere.joints):
        if kind == "FREE":
            continue
        driven = label == sphere.opening_label
        kwargs = dict(
            joint_type=newton.JointType[kind],
            parent=offset + parent,
            child=offset + child,
            parent_xform=tf(xp, scale),
            child_xform=tf(xc, scale),
            angular_axes=dofs(axes, driven),
            label=label,
        )
        if index >= sphere.tree_joint_count:
            closures.append(kwargs)  # added after the tree, outside the articulation
            continue
        joint = builder.add_joint(**kwargs)
        tree.append(joint)
        if driven:
            opening = joint
    builder.add_articulation(tree, label="hoberman_flower")
    for kwargs in closures:
        builder.add_joint(**kwargs)

    visual = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
    for body, pose, extents in sphere.tiles:
        builder.add_shape_box(
            offset + body,
            xform=tf(pose, scale),
            hx=extents[0] * scale,
            hy=extents[1] * scale,
            hz=extents[2] * scale,
            cfg=visual,
            color=COLORS[body % len(COLORS)],
        )
    builder.add_shape_cylinder(  # the stem up to the bearing
        -1,
        xform=wp.transform((0.0, 0.0, 0.5 * POLE_HEIGHT - 0.004), wp.quat_identity()),
        radius=0.009,
        half_height=0.5 * POLE_HEIGHT - 0.004,
        cfg=visual,
        color=(0.92, 0.65, 0.25),
    )
    return opening, bearing


@wp.func
def breath(t: float):
    """The example's opening a(t) [rad] (a slow six-second breath eased in from the build pose) and its rate."""
    w = 1.04719755
    env = 1.0 - wp.exp(-0.35 * t * t)
    denv = 0.7 * t * wp.exp(-0.35 * t * t)
    shape = 0.2 * (1.0 - wp.cos(w * t)) + 0.9 * wp.sin(w * t)
    dshape = w * (0.2 * wp.sin(w * t) + 0.9 * wp.cos(w * t))
    return env * shape, denv * shape + env * dshape


@wp.kernel(enable_backward=False)
def _set_targets(
    step: wp.array[wp.int32],
    dt: float,
    opening_slope: float,
    reference_slope: float,
    adapt: int,
    open_q: wp.array[int],
    open_qd: wp.array[int],
    mount_q: wp.array[int],
    mount_qd: wp.array[int],
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    w = wp.tid()
    t = float(step[0] + 1) * dt  # the target at the end of this substep
    a, da = breath(t)
    if adapt != 0:
        # finer rings close at smaller hinge angles: invert their aperture law to keep the same radial breath
        g = wp.cos(0.5 * a) + reference_slope * wp.sin(0.5 * a)
        dg = 0.5 * da * (-wp.sin(0.5 * a) + reference_slope * wp.cos(0.5 * a))
        mag = wp.sqrt(1.0 + opening_slope * opening_slope)
        x = wp.clamp(g / mag, -1.0, 1.0)
        a = 2.0 * (wp.asin(x) - wp.atan2(1.0, opening_slope))
        da = 2.0 * dg / mag / wp.sqrt(wp.max(1.0e-12, 1.0 - x * x))
    target_q[open_q[w]] = a
    target_qd[open_qd[w]] = da
    target_q[mount_q[w]] = 0.5 * a
    target_qd[mount_qd[w]] = 0.5 * da


@wp.kernel(enable_backward=False)
def _advance(step: wp.array[wp.int32]):
    step[0] = step[0] + 1


def _quat_rotate(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        -1,
    )


class JointErrors:
    """Worst position gap [m] and hinge-axis misalignment [rad] over every joint, from body poses in float64."""

    def __init__(self, model):
        self.parent = model.joint_parent.numpy()
        self.child = model.joint_child.numpy()
        self.xp = model.joint_X_p.numpy().astype(np.float64)
        self.xc = model.joint_X_c.numpy().astype(np.float64)
        jt = model.joint_type.numpy()
        self.hinge = np.flatnonzero(jt == int(newton.JointType.REVOLUTE))
        self.axis = model.joint_axis.numpy().astype(np.float64)[model.joint_qd_start.numpy()[self.hinge]]

    def __call__(self, body_q):
        bq = body_q.astype(np.float64)
        world = np.zeros((len(bq) + 1, 7))  # row -1 is the world frame
        world[:-1], world[-1, 6] = bq, 1.0
        P, C = world[self.parent], world[self.child]
        fp_pos = P[:, :3] + _quat_rotate(P[:, 3:], self.xp[:, :3])
        fc_pos = C[:, :3] + _quat_rotate(C[:, 3:], self.xc[:, :3])
        gap = np.linalg.norm(fp_pos - fc_pos, axis=1)
        h = self.hinge
        ap = _quat_rotate(_quat_mul(P[h, 3:], self.xp[h, 3:]), self.axis)
        ac = _quat_rotate(_quat_mul(C[h, 3:], self.xc[h, 3:]), self.axis)
        mis = np.arctan2(np.linalg.norm(np.cross(ap, ac), axis=1), np.abs(np.sum(ap * ac, axis=1)))
        return float(gap.max()), float(mis.max())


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
        self.resolution = int(getattr(args, "resolution", 2) or 2)

        self.sphere = generate_sphere(self.resolution)
        flower = newton.ModelBuilder(up_axis=newton.Axis.Z)
        self._register(flower)
        opening, bearing = build_flower(flower, self.sphere)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        self._register(builder)
        # every world at the origin: nothing collides, and no world pays float32 rounding for its distance from it
        builder.replicate(flower, self.world_count)
        self.model = builder.finalize()

        nj = self.model.joint_count // self.world_count
        q_start, qd_start = self.model.joint_q_start.numpy(), self.model.joint_qd_start.numpy()

        def index(starts, joint):
            return wp.array([int(starts[joint + w * nj]) for w in range(self.world_count)], dtype=int)

        self._open_q, self._open_qd = index(q_start, opening), index(qd_start, opening)
        self._mount_q, self._mount_qd = index(q_start, bearing), index(qd_start, bearing)
        self._step = wp.zeros(1, dtype=wp.int32)
        sp = self.sphere
        self._adapt = int(sp.opening_slope > 1.001 * sp.reference_opening_slope)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        self.build_solver()

        self.errors = JointErrors(self.model) if self.test_mode else None
        self._worst = {"gap_mm": 0.0, "axis_deg": 0.0, "traj_mm": 0.0}
        self._exact = self.exact_positions() if self.test_mode else None  # [frame, body, 3] of ground_truth.py
        self._scored = 0  # frames scored against it
        self._frames = 0

        self.viewer.set_model(self.model)
        if self.world_count > 1:
            self.viewer.set_world_offsets((1.4, 1.4, 0.0))
        self.viewer.set_camera(pos=wp.vec3(1.25, -1.25, 0.95), pitch=-15.0, yaw=135.0)
        self.capture()

    def _register(self, builder):
        """Register the custom attributes of the preset's solver (Steel, Kamino) on ``builder``."""
        if self.preset.kind == "steel":
            newton.solvers.SolverSteel.register_custom_attributes(builder)
        elif self.preset.kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        self.solver = self.preset.make_solver(self.model)
        if self.preset.kind == "mujoco":
            # all 363 equalities take the preset's impedance: the 362 CONNECTs SolverMuJoCo makes of the closures and
            # its inactive weld for a kinematic root (the study's probe set all of them the same way)
            m = self.solver.mjw_model
            for key, array in (("eq_solref", m.eq_solref), ("eq_solimp", m.eq_solimp)):
                value = self.preset.model.get(key)
                if value is not None:
                    v = array.numpy()
                    v[..., : len(value)] = value
                    array.assign(v)

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        sp = self.sphere
        for substep in range(self.sim_substeps):
            wp.launch(
                _set_targets,
                dim=self.world_count,
                inputs=[
                    self._step,
                    self.sim_dt,
                    float(sp.opening_slope),
                    float(sp.reference_opening_slope),
                    self._adapt,
                    self._open_q,
                    self._open_qd,
                    self._mount_q,
                    self._mount_qd,
                ],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
            )
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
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
        if self.errors is not None:
            body_q = self.state_0.body_q.numpy()
            gap, mis = self.errors(body_q)
            self._worst["gap_mm"] = max(self._worst["gap_mm"], 1e3 * gap)
            self._worst["axis_deg"] = max(self._worst["axis_deg"], math.degrees(mis))
            if self._exact is not None and self._frames < len(self._exact):
                # every world against the exact pose after this many frames (all worlds share the origin)
                pos = body_q[:, :3].astype(np.float64).reshape(self.world_count, -1, 3)
                err = np.linalg.norm(pos - self._exact[self._frames], axis=2).max()
                self._worst["traj_mm"] = max(self._worst["traj_mm"], 1e3 * float(err))
                self._scored += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        """Finite state; every joint closed and aligned; every body of every world on the exact trajectory."""
        for name in ("body_q", "body_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        w = self._worst
        print(
            f"flower ({self.world_count} worlds, {self._frames} frames): gap_max_mm {w['gap_mm']:.4g}, "
            f"axis_max_deg {w['axis_deg']:.4g}"
            + (f", traj_err_mm {w['traj_mm']:.4g} over {self._scored} frames" if self._scored else "")
        )
        assert w["gap_mm"] < 0.1, f"worst joint gap {w['gap_mm']:.4f} mm"
        assert w["axis_deg"] < 0.05, f"worst hinge-axis misalignment {w['axis_deg']:.4f} deg"
        import ground_truth  # next to this file, which the runner puts on sys.path

        assert self.fps == ground_truth.FPS and self.resolution == ground_truth.RESOLUTION, (
            f"ground_truth.py is {ground_truth.FPS} fps, resolution {ground_truth.RESOLUTION}; "
            f"this run is {self.fps} fps, resolution {self.resolution}"
        )
        assert self._scored, "no frames scored against ground_truth.py"
        assert w["traj_mm"] < 0.5, f"a body is {w['traj_mm']:.3f} mm from the exact trajectory"

    def exact_positions(self):
        """Body positions [frame, body, 3] of the exact trajectory (ground_truth.py); None where it has no reference."""
        import ground_truth  # next to this file, which the runner puts on sys.path

        if self.fps != ground_truth.FPS or self.resolution != ground_truth.RESOLUTION:
            return None
        return ground_truth.exact_positions()

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        parser.add_argument(
            "--resolution", type=int, default=2, help="cells per ring / 10 (2: 240 struts, 181 loop closures)"
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
