# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""The shared runner of the Steel for Kids examples: a Technic-style machine (:mod:`common.technic_kit`) on Steel.

An example only says how to build its machine (``make_kit``) and where to look from. This base builds one world from
the kit, replicates it ``--world-count`` times at the same place (nothing collides, so the worlds are independent and
the viewer spreads them), and turns the motor: a PD drive whose targets follow a speed ramp from rest to the motor's
rpm over the first second, written by a kernel every substep so the whole frame can be captured as a CUDA graph.

In test mode every frame is scored against the kit's own kinematics, which do not use the solver:

- every moving part is where the kinematics put it for the motor angle Steel reached (a wrong branch, a loop that
  opened or a part that slipped off a pin shows here);
- every loop-closing pin keeps its two anchors together and its two hinge axes parallel;
- every geared axle turns at its gear ratio to the motor;
- the motor follows its command once the ramp is over, and turns as many times as the check asks.

A machine with feet walks on a floor. Its parts are then scored where they sit on its frame (the frame's own pose
taken out), and the check adds how far the frame walked, how far it tipped and how deep a foot sank into the floor.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import newton
import newton.examples
import numpy as np
import warp as wp

from common import ldraw, presets
from common.steel_scenes import camera_from_eye
from common.technic_kit import AXIS, FOOT_MU, FOOT_RADIUS, Kit, quat_rotate

RAMP = 1.0  # [s] the motor comes up to speed over its first second


def quat_multiply(a, b):
    """Quaternion products ``a * b``, (x, y, z, w) on the last axis."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        axis=-1,
    )


def motor_command(t: float, omega: float) -> tuple[float, float]:
    """Motor angle [rad] and speed [rad/s] at ``t`` [s]: a minimum-jerk speed ramp over RAMP, then ``omega``."""
    if t <= 0.0:
        return 0.0, 0.0
    if t < RAMP:
        s = t / RAMP
        return omega * RAMP * s**4 * (2.5 + s * (-3.0 + s)), omega * s**3 * (10.0 + s * (-15.0 + 6.0 * s))
    return omega * (0.5 * RAMP + (t - RAMP)), omega


@wp.kernel(enable_backward=False)
def _motor_targets(
    step: wp.array[int],
    dt: float,
    ramp: float,
    omega: float,
    coords: wp.array[int],
    dofs: wp.array[int],
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    w = wp.tid()
    t = float(step[0] + 1) * dt  # the target at the end of this substep
    q = float(0.0)
    qd = float(0.0)
    if t < ramp:
        s = t / ramp
        q = omega * ramp * s * s * s * s * (2.5 + s * (-3.0 + s))
        qd = omega * s * s * s * (10.0 + s * (-15.0 + 6.0 * s))
    else:
        q = omega * (0.5 * ramp + (t - ramp))
        qd = omega
    target_q[coords[w]] = q
    target_qd[dofs[w]] = qd


@wp.kernel(enable_backward=False)
def _advance(step: wp.array[int]):
    step[0] = step[0] + 1


PEN_RADIUS = 0.0009  # [m] an ink dot


class TechnicExample:
    """One kit-built machine on the shelf's preset. Subclasses set ``file`` and ``camera`` and define ``make_kit``."""

    file: str = __file__
    camera: ClassVar[dict[str, Any]] = {"eye": (0.0, -0.45, 0.25), "target": (0.0, 0.0, 0.15)}
    world_spacing = (0.3, 0.0, 0.0)  # [m] how far apart the viewer shows the worlds
    motor_ke = 2.0  # [N m/rad] stiff enough to hold the angle under the machine's weight
    motor_kd = 0.02  # [N m s/rad]
    effort_limit = 0.5  # [N m] about the stall torque of a LEGO motor
    # holes that draw: the viewer leaves a trail of ink dots behind each, like a pen on paper (hole name -> rgb)
    pens: ClassVar[dict[str, tuple[float, float, float]]] = {}
    pen_dots = 720  # the trail keeps this many dots, one a frame (12 s at 60 fps)
    # check bounds (test mode)
    max_part_error = 5e-4  # [m] every moving part vs the kinematics at the motor angle Steel reached
    max_gap = 1e-4  # [m] the two anchors of every loop-closing pin
    max_axis_error = 0.5  # [deg] the two hinge axes of every loop-closing pin
    max_gear_error = 0.5  # [deg] every geared axle vs its ratio to the motor
    max_motor_error = 2.0  # [deg] the motor vs its command, after the ramp
    min_turns = 2.0  # turns of the slowest axle the check must see
    # a walker (a machine with feet) also has to
    min_walk = 0.0  # [m] walk at least this far along x, either way
    max_tilt = 20.0  # [deg] keep its frame this close to upright
    max_sink = 0.002  # [m] keep every foot this close to the top of the floor

    @staticmethod
    def make_kit() -> Kit:
        raise NotImplementedError

    def __init__(self, viewer, args=None):
        self.preset = presets.load(self.file)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.world_count = int(getattr(args, "world_count", 1) or 1)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.parts_root = self.parts_library(getattr(args, "parts", "ldraw"))  # an LDraw library, or None
        self.kit = self.make_kit()
        self.report = self.kit.check()
        one = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        self.built = self.kit.build(
            one,
            motor_ke=self.motor_ke,
            motor_kd=self.motor_kd,
            effort_limit=self.effort_limit,
            parts=self.parts_root,
            attach=self.attach,
        )
        self.add_extras(one)  # after the machine's bodies and joints, so its body slots stay first in every world
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        builder.replicate(one, self.world_count, spacing=(0.0, 0.0, 0.0))
        if self.built.free:  # a walker's floor; the worlds share it, but feet touch only their own world's floor
            builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=FOOT_MU, collision_group=-1))
        else:  # a fixed machine stands on a floor too, under its frame: only drawn, nothing touches it
            builder.add_ground_plane(
                height=self.frame_bottom(one, self.built.body_ids[0]),
                cfg=newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False),
            )
        self.model = builder.finalize()
        self.body_count = self.model.body_count // self.world_count
        self.joint_count = self.model.joint_count // self.world_count
        self.build_solver()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)

        rpm = self.kit.motor_axle.rpm
        self.omega = 2.0 * math.pi * rpm / 60.0
        q_start, qd_start = self.model.joint_q_start.numpy(), self.model.joint_qd_start.numpy()
        self._axle_coords = np.array(
            [[int(q_start[w * self.joint_count + j]) for j in self.built.axle_joints] for w in range(self.world_count)]
        )
        motor = self.built.motor_joint
        device = self.model.device
        self._coords = wp.array(
            [int(q_start[w * self.joint_count + motor]) for w in range(self.world_count)], dtype=int, device=device
        )
        self._dofs = wp.array(
            [int(qd_start[w * self.joint_count + motor]) for w in range(self.world_count)], dtype=int, device=device
        )
        self._step = wp.zeros(1, dtype=int, device=device)

        self._scores = {"part": 0.0, "gap": 0.0, "axis": 0.0, "gear": 0.0, "motor": 0.0, "frames": 0}
        self._followed = None
        if self.built.free:
            self._start = self.state_0.body_q.numpy().reshape(self.world_count, self.body_count, 7)[:, 0, :3].copy()
            self._scores.update(walk=0.0, tilt=0.0, sink=0.0)
        self._loops = self._loop_frames()
        self._pens = {name: (*self.kit.hole_anchor(self.built, name), []) for name in self.pens}

        self.viewer.set_model(self.model)
        if self.world_count > 1:
            self.viewer.set_world_offsets(self.world_spacing)
        pos, pitch, yaw = camera_from_eye(self.camera["eye"], self.camera["target"])
        self.viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
        self.capture()

    def attach(self, builder, frame_body, frame_centre) -> list:
        """Add bodies and tree joints that hang from the machine, in its articulation (see ``Kit.build``); returns
        the joints. None by default."""
        return []

    def add_extras(self, builder):
        """Add more to one world, after the machine: an example overrides this for things that are not Technic
        parts (a sleigh, presents). Their bodies come after the machine's in each world."""

    def build_solver(self):
        """Build the solver (and a walker's collision pipeline); the tuner calls this again to swap it."""
        self.collision_pipeline, self.contacts = None, None
        if self.built.free:  # the pipeline first: the solver sizes its contact arrays from its capacity
            per_world = int(self.preset.collision.get("rigid_contact_max_per_world", 2 * len(self.built.feet)))
            self.collision_pipeline = newton.CollisionPipeline(
                self.model, rigid_contact_max=per_world * self.world_count
            )
            self.contacts = self.collision_pipeline.contacts()
        self.solver = self.preset.make_solver(self.model)

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        for substep in range(self.sim_substeps):
            wp.launch(
                _motor_targets,
                dim=self.world_count,
                inputs=[self._step, self.sim_dt, RAMP, self.omega, self._coords, self._dofs],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
                device=self.model.device,
            )
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            if self.collision_pipeline is not None:
                self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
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
        if self.test_mode:
            self._score()

    def render(self):
        if self.built.free and getattr(self.viewer, "camera", None) is not None:
            # follow a walker: move the camera as far as the first world's frame walked, keeping the view's angle
            at = self.state_0.body_q.numpy()[0, :3].copy()  # on CPU, numpy() is a view of the live state
            if self._followed is not None:
                step = at - self._followed
                step[2] = 0.0
                self.viewer.set_camera(pos=wp.vec3(*(np.array(self.viewer.camera.pos, dtype=float) + step)))
            self._followed = at
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self._draw_pens()
        self.viewer.end_frame()

    def _draw_pens(self):
        """Each pen's trail in the first world, as the viewer shows it (moved by that world's offset)."""
        if not self._pens:
            return
        q = self.state_0.body_q.numpy()
        offsets = getattr(self.viewer, "world_offsets", None)
        shift = offsets.numpy()[0] if offsets is not None and len(offsets) else np.zeros(3)
        for name, (slot, local, trail) in self._pens.items():
            p = q[slot, :3] + quat_rotate(q[slot, 3:][None], local[None])[0] + shift
            trail.append(p.astype(np.float32))
            del trail[: -self.pen_dots]
            ink = np.broadcast_to(np.asarray(self.pens[name], np.float32), (len(trail), 3))
            self.viewer.log_points(
                f"pen_{name}", wp.array(np.array(trail), dtype=wp.vec3), PEN_RADIUS, wp.array(ink, dtype=wp.vec3)
            )

    # ------------------------------------------------------------------------------------------------ checks
    def _loop_frames(self):
        """Per loop-closing pin: (parent, child) body slots in one world and the anchor in each body's frame [m]."""
        slot = {bid: k for k, bid in enumerate(self.built.body_ids)}
        centers = self.built.body_centers
        out = []
        for anchor, parent, child in self.built.loop_anchors:
            a, b = slot[parent], slot[child]
            out.append((a, b, anchor - centers[a], anchor - centers[b]))
        return out

    def _on_frame(self, body_q):
        """Body poses with the frame's own motion taken out: where each part sits as if the frame stood still at its
        build pose (bodies are world-aligned at the build pose)."""
        pf, qf = body_q[:, :1, :3], body_q[:, :1, 3:]
        inv = np.broadcast_to(qf * np.array([-1.0, -1.0, -1.0, 1.0]), body_q[..., 3:].shape)
        out = np.empty_like(body_q)
        out[..., :3] = self.built.body_centers[0] + quat_rotate(inv, body_q[..., :3] - pf)
        out[..., 3:] = quat_multiply(inv, body_q[..., 3:])
        return out

    def _score_walk(self, body_q):
        s = self._scores
        frame = body_q[:, 0]
        s["walk"] = float(np.abs(frame[:, 0] - self._start[:, 0]).min())
        up = quat_rotate(frame[:, 3:], np.broadcast_to([0.0, 0.0, 1.0], (self.world_count, 3)))
        s["tilt"] = max(s["tilt"], float(np.degrees(np.arccos(np.clip(up[:, 2], -1.0, 1.0))).max()))
        for slot, offset in self.built.feet:
            q = body_q[:, slot]
            z = q[:, 2] + quat_rotate(q[:, 3:], np.broadcast_to(offset, (self.world_count, 3)))[:, 2]
            s["sink"] = max(s["sink"], float((FOOT_RADIUS - z).max()))

    def _score(self):
        # the machine's bodies come first in each world; anything an example adds after them is its own to score
        body_q = self.state_0.body_q.numpy().reshape(self.world_count, self.body_count, 7)[
            :, : len(self.built.body_ids)
        ]
        joint_q = self.state_0.joint_q.numpy()
        s = self._scores
        s["frames"] += 1
        if self.built.free:
            self._score_walk(body_q)
            body_q = self._on_frame(body_q)
        axis = np.broadcast_to(AXIS, (self.world_count, 3))
        for a, b, ra, rb in self._loops:  # world-aligned body frames at the build pose: anchors are plain offsets
            pa = body_q[:, a, :3] + quat_rotate(body_q[:, a, 3:], np.broadcast_to(ra, (self.world_count, 3)))
            pb = body_q[:, b, :3] + quat_rotate(body_q[:, b, 3:], np.broadcast_to(rb, (self.world_count, 3)))
            s["gap"] = max(s["gap"], float(np.linalg.norm(pa - pb, axis=1).max()))
            ua, ub = quat_rotate(body_q[:, a, 3:], axis), quat_rotate(body_q[:, b, 3:], axis)
            cos = np.clip(np.einsum("wk,wk->w", ua, ub), -1.0, 1.0)
            s["axis"] = max(s["axis"], float(np.degrees(np.arccos(cos)).max()))
        motor_slot = self.kit.motor_axle.index
        q_motor = joint_q[self._axle_coords[:, motor_slot]]
        for k, r in enumerate(self.built.axle_ratios):
            err = np.abs(joint_q[self._axle_coords[:, k]] - r * q_motor)
            s["gear"] = max(s["gear"], float(np.degrees(err).max()))
        if self.sim_time >= RAMP:
            cmd, _ = motor_command(self.sim_time, self.omega)
            s["motor"] = max(s["motor"], float(np.degrees(np.abs(q_motor - cmd)).max()))
        for w in range(self.world_count):
            expect = self.kit.body_poses(self.built, float(q_motor[w]))
            s["part"] = max(s["part"], float(np.linalg.norm(body_q[w, 1:, :3] - expect[1:], axis=1).max()))
            s["part"] = max(s["part"], self.kit.hole_error(self.built, body_q[w], float(q_motor[w])))
        s["turns"] = float(np.abs(q_motor).min()) * min(abs(r) for r in self.built.axle_ratios) / (2.0 * math.pi)

    def scores(self) -> dict:
        """The worst values over the run (test mode): part [m], gap [m], axis [deg], gear [deg], motor [deg], turns."""
        return dict(self._scores)

    def test_final(self):
        """Finite state; every part where the kinematics put it; loops shut; gears in ratio; the motor on command."""
        for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
            values = getattr(self.state_0, name).numpy()
            assert np.isfinite(values).all(), f"{name} has non-finite entries"
        s = self._scores
        assert s["frames"] > 0, "no frames recorded"
        assert s["part"] <= self.max_part_error, (
            f"a part is {1e3 * s['part']:.3f} mm from the kinematics (bound {1e3 * self.max_part_error:.2f} mm)"
        )
        assert s["gap"] <= self.max_gap, f"a loop opened by {1e3 * s['gap']:.3f} mm (bound {1e3 * self.max_gap:.2f} mm)"
        assert s["axis"] <= self.max_axis_error, (
            f"a loop's hinge axes are {s['axis']:.3f} deg apart (bound {self.max_axis_error} deg)"
        )
        assert s["gear"] <= self.max_gear_error, (
            f"a gear slipped by {s['gear']:.3f} deg (bound {self.max_gear_error} deg)"
        )
        assert s["motor"] <= self.max_motor_error, (
            f"the motor lagged its command by {s['motor']:.2f} deg (bound {self.max_motor_error} deg)"
        )
        assert s.get("turns", 0.0) >= self.min_turns, (
            f"the machine turned {s.get('turns', 0.0):.2f} times (needs {self.min_turns})"
        )
        if self.built.free:
            assert s["walk"] >= self.min_walk, f"it walked {s['walk']:.3f} m (needs {self.min_walk} m)"
            assert s["tilt"] <= self.max_tilt, f"it tipped {s['tilt']:.1f} deg (bound {self.max_tilt} deg)"
            assert s["sink"] <= self.max_sink, (
                f"a foot sank {1e3 * s['sink']:.2f} mm into the floor (bound {1e3 * self.max_sink:.1f} mm)"
            )

    @staticmethod
    def frame_bottom(builder, body: int) -> float:
        """The lowest world z [m] of the shapes drawn on ``body`` at the build pose."""
        pose = np.asarray(builder.body_q[body], float)
        low = math.inf
        for k, b in enumerate(builder.shape_body):
            if b != body:
                continue
            xf = np.asarray(builder.shape_transform[k], float)
            rot = quat_rotate(pose[3:], quat_rotate(xf[3:], np.eye(3)))  # the shape's own axes, in the world
            centre = pose[:3] + quat_rotate(pose[3:], xf[:3])
            scale, kind = np.asarray(builder.shape_scale[k], float), builder.shape_type[k]
            if kind == newton.GeoType.MESH:
                below = float((np.asarray(builder.shape_source[k].vertices, float) * scale @ rot)[:, 2].min())
            elif kind == newton.GeoType.BOX:  # half extents along its own axes
                below = -float(np.abs(rot[:, 2]) @ scale)
            elif kind in (newton.GeoType.CAPSULE, newton.GeoType.CYLINDER):  # radius, half height along its own z
                r, h = scale[0], scale[1]
                axis_z = abs(float(rot[2, 2]))
                rim = r if kind == newton.GeoType.CAPSULE else r * math.sqrt(max(0.0, 1.0 - axis_z**2))
                below = -(h * axis_z + rim)
            else:  # a sphere, or anything else: its bounding radius
                below = -float(builder.shape_collision_radius[k])
            low = min(low, float(centre[2]) + below)
        return low

    @staticmethod
    def parts_library(choice: str):
        """The LDraw library to draw real Technic parts from (the bundled parts, or ``LDRAWDIR``), or None for simple
        shapes. ``choice``: "ldraw" or "simple"."""
        return None if choice == "simple" else ldraw.library()

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        parser.add_argument(
            "--parts",
            choices=("ldraw", "simple"),
            default="ldraw",
            help="draw real Technic parts (LDraw, bundled, or the library in LDRAWDIR), or simple shapes",
        )
        return parser
