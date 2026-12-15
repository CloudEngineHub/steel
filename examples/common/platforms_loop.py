# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Scripted closed-loop platforms, heads and arms: the shared base of the examples ported from the parallel-platform
throughput study (Stewart platform, delta pick-and-place, five-bar, dual arm, ToddlerBot neck).

Each example builds ONE world of its mechanism (a tree articulation plus loop-closing joints outside it), and this
base replicates it ``--world-count`` times, runs a fixed scripted motion through PD targets written inside the CUDA
graph every substep, and scores the run against a float64 reference shipped next to the example. Unlike
:mod:`common.loop_linkage` it runs Steel, MuJoCo and Kamino from their presets, takes the per-solver settings the
study tuned that are not constructor arguments (MuJoCo equality softness and disable flags, the target sampling time
within a step), and checks the study's tier H bounds.

Conventions (the study's, kept so its presets mean the same here):

- every world at the same pose (``replicate`` spacing 0; nothing collides). The viewer spreads them out with
  ``set_world_offsets``; that is drawing only.
- the motion runs ``horizon`` seconds and then repeats from its start (every scripted motion here ends where it
  began, at rest). Step ``k`` (from 0) of a frame sequence targets the commanded joint position and rate at
  ``t = (k + target_phase) dt``; ``sim.target_phase`` defaults to 1, the end of the step.
- the targets add the reference's constant gravity preload (``preload`` in the reference file), so t = 0 is a rest
  pose.
- ``reference.npz`` holds, per frame of the horizon (frame 0 = the initial pose), the position of each tracked point
  and the orientation of its body from the float64 reference integration.

``check`` runs the horizon (``--num-frames``) and fails when a tier H metric is over its bound: the worst loop gap
(distance between the two anchors of any loop-closing joint), and the position and orientation errors of the tracked
points against the reference, worst over the frames of world 0 and of the last world. Steel's dropped rows are
checked by the runner. The metrics are printed as one ``METRICS {...}`` line.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, ClassVar

import numpy as np
import warp as wp

import newton
import newton.examples

from common import presets
from common.steel_scenes import camera_from_eye


@wp.kernel(enable_backward=False)
def _write_targets(
    table_q: wp.array2d[float],
    table_qd: wp.array2d[float],
    coords: wp.array[int],
    dofs: wp.array[int],
    step: wp.array[int],
    rows: int,
    actuated: int,
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    i = wp.tid()
    k = step[0] % rows
    a = i % actuated
    target_q[coords[i]] = table_q[k, a]
    target_qd[dofs[i]] = table_qd[k, a]


@wp.kernel(enable_backward=False)
def _advance(step: wp.array[int]):
    step[0] = step[0] + 1


def quat_angle(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Rotation angle [rad] between unit quaternions (x, y, z, w), robust near zero."""
    qa = qa / np.linalg.norm(qa, axis=-1, keepdims=True)
    qb = qb / np.linalg.norm(qb, axis=-1, keepdims=True)
    va, wa, vb, wb = qa[..., :3], qa[..., 3], qb[..., :3], qb[..., 3]
    w = wb * wa + np.einsum("...k,...k->...", vb, va)
    v = wb[..., None] * va - wa[..., None] * vb - np.cross(vb, va)
    return 2.0 * np.arctan2(np.linalg.norm(v, axis=-1), np.abs(w))


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate ``v`` by unit quaternions ``q`` (x, y, z, w); broadcasts."""
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def tune_mujoco(solver, model_settings) -> None:
    """Apply the study's MuJoCo Warp settings that are not SolverMuJoCo arguments (``model`` table).

    ``eq_solref`` / ``eq_solimp`` set every equality constraint (the loop closures SolverMuJoCo makes from the
    loop-closing joints); ``disable`` lists mujoco_warp ``DisableBit`` names; ``graph_conditional`` sets
    ``opt.graph_conditional``. Iteration-limit warnings are switched off (the presets cap the iterations on
    purpose; each warning is a per-world printf); capacity overflow warnings stay on.
    """
    import mujoco_warp as mjw

    m = solver.mjw_model
    if hasattr(mjw, "OverflowType") and hasattr(m.opt, "warn_overflow"):
        ignored = int(mjw.OverflowType.ITERATIONS) | int(mjw.OverflowType.LS_ITERATIONS)
        m.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~ignored
    for name in model_settings.get("disable", []):
        m.opt.disableflags |= int(getattr(mjw.DisableBit, name.upper()))
    if "graph_conditional" in model_settings:
        m.opt.graph_conditional = bool(model_settings["graph_conditional"])
    if model_settings.get("eq_solref") is not None:
        v = m.eq_solref.numpy()
        v[..., 0], v[..., 1] = model_settings["eq_solref"]
        m.eq_solref.assign(v)
    if model_settings.get("eq_solimp") is not None:
        v = m.eq_solimp.numpy()
        solimp = list(model_settings["eq_solimp"])
        v[..., : len(solimp)] = solimp
        m.eq_solimp.assign(v)


class PlatformLoopExample:
    """A scripted closed-loop mechanism run from its preset and scored against a shipped reference.

    Subclasses set ``file`` (their ``__file__``), ``horizon`` [s], ``camera`` (``{"eye", "target"}``), ``world_offset``
    (viewer spacing of worlds [m]), ``limits`` (tier H metric -> bound) and ``tracked``
    (``(position metric or None, orientation metric or None, body label, point in the body frame [m])`` per tracked
    point, in the order of the reference file), and implement :meth:`build_world` and :meth:`targets`. Optionally
    ``reference_file`` and ``default_preset`` (for a scene option whose presets are variant tables).
    """

    file: str = __file__
    horizon = 1.0  # [s]
    camera: ClassVar[dict[str, Any]] = {"eye": (0.0, -1.5, 0.6), "target": (0.0, 0.0, 0.5)}
    world_offset = (1.0, 1.0, 0.0)  # [m] viewer only
    gap_metric = "gap_mm"
    limits: ClassVar[dict[str, float]] = {}
    tracked: ClassVar[list[tuple[str, str | None, str, tuple[float, float, float]]]] = []
    reference_file = "reference.npz"
    default_preset: str | None = None  # the preset to load when the runner names none (default: the file's default)

    # --- subclass hooks -------------------------------------------------------------------------------------------

    def build_world(self, builder: newton.ModelBuilder) -> list[int]:
        """Add one world of the mechanism to ``builder``; return the actuated joints (indices in this world)."""
        raise NotImplementedError

    def targets(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Commanded positions and rates of the actuated joints at ``times`` [s]: two (len(times), actuated) arrays,
        without the preload."""
        raise NotImplementedError

    def extra_metrics(self, frames: np.ndarray, reference) -> dict[str, float]:
        """More metrics from the recorded frames (frames, worlds, bodies, 7) of one world's bodies."""
        return {}

    # --- the shared loop ------------------------------------------------------------------------------------------

    def __init__(self, viewer, args):
        self.preset = presets.load(self.file, None if presets.selected() else self.default_preset)
        self.viewer = viewer
        self.args = args
        self.test_mode = bool(getattr(args, "test", False))
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.world_count = max(1, int(getattr(args, "world_count", 1) or 1))
        with open(os.path.join(os.path.dirname(self.file), self.reference_file), "rb") as f:
            self.reference = dict(np.load(f))

        self.model, actuated = self.build_model()
        self.build_solver()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)

        # target table: one row per solver step over the horizon, then it repeats
        rows = round(self.horizon * self.fps) * self.sim_substeps
        phase = float(self.preset.sim.get("target_phase", 1.0))
        q, qd = self.targets((np.arange(rows) + phase) * self.sim_dt)
        q = q + np.asarray(self.reference["preload"], dtype=np.float64)[None, :]
        device = self.model.device
        self._table_q = wp.array(q.astype(np.float32), dtype=float, device=device)
        self._table_qd = wp.array(qd.astype(np.float32), dtype=float, device=device)
        joints = self.model.joint_count // self.world_count
        q_start, qd_start = self.model.joint_q_start.numpy(), self.model.joint_qd_start.numpy()
        w_j = [(w, j) for w in range(self.world_count) for j in actuated]
        self._coords = wp.array([int(q_start[w * joints + j]) for w, j in w_j], dtype=int, device=device)
        self._dofs = wp.array([int(qd_start[w * joints + j]) for w, j in w_j], dtype=int, device=device)
        self._rows, self._actuated = rows, len(actuated)
        self._step = wp.zeros(1, dtype=int, device=device)

        self._frames: list[np.ndarray] = []  # test mode: body_q of world 0 and the last world after every frame
        self._nonfinite_frame: int | None = None
        self._frame = 0

        self.viewer.set_model(self.model)
        if self.world_count > 1 and hasattr(self.viewer, "set_world_offsets"):
            self.viewer.set_world_offsets(self.world_offset)
        pos, pitch, yaw = camera_from_eye(self.camera["eye"], self.camera["target"])
        self.viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
        self.capture()

    def build_model(self) -> tuple[newton.Model, list[int]]:
        world = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        actuated = self.build_world(world)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        if self.preset.kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)
        builder.replicate(world, self.world_count, spacing=(0.0, 0.0, 0.0))
        return builder.finalize(), actuated

    def build_solver(self):
        """Build the solver; the tuner calls this again to swap it."""
        self.solver = self.preset.make_solver(self.model)
        if self.preset.kind == "mujoco":
            tune_mujoco(self.solver, self.preset.model)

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
            wp.launch(
                _write_targets,
                dim=self.world_count * self._actuated,
                inputs=[
                    self._table_q,
                    self._table_qd,
                    self._coords,
                    self._dofs,
                    self._step,
                    self._rows,
                    self._actuated,
                ],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
                device=self.model.device,
            )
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
        self._frame += 1
        if self.test_mode:
            body_q = self.state_0.body_q.numpy().reshape(self.world_count, -1, 7)
            if self._nonfinite_frame is None and not np.isfinite(body_q).all():
                self._nonfinite_frame = self._frame
            self._frames.append(body_q[[0, -1]].astype(np.float64))

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    # --- scoring --------------------------------------------------------------------------------------------------

    def body_index(self, label: str) -> int:
        """Index of the body ``label`` within one world."""
        bodies = self.model.body_count // self.world_count
        for i, name in enumerate(self.model.body_label[:bodies]):
            if name == label or name.rsplit("/", 1)[-1] == label:
                return i
        raise KeyError(f"no body {label!r}")

    def loop_anchors(self) -> list[tuple[int, np.ndarray, int, np.ndarray]]:
        """(parent body, anchor in the parent frame, child body, anchor in the child frame) of every loop-closing
        joint of one world (the joints outside every articulation); body -1 is the world."""
        joints = self.model.joint_count // self.world_count
        art = self.model.joint_articulation.numpy()[:joints]
        parent, child = self.model.joint_parent.numpy()[:joints], self.model.joint_child.numpy()[:joints]
        xp, xc = self.model.joint_X_p.numpy()[:joints], self.model.joint_X_c.numpy()[:joints]
        return [(int(parent[j]), xp[j, :3], int(child[j]), xc[j, :3]) for j in range(joints) if art[j] < 0]

    def metrics(self) -> dict[str, float]:
        """Tier H metrics of the recorded frames (world 0 and the last world)."""
        frames = np.asarray(self._frames)  # (frames, 2, bodies, 7)
        ref = self.reference
        n = min(len(frames), len(ref["track_pos"]) - 1)
        frames = frames[:n]
        pos, quat = frames[..., :3], frames[..., 3:7]
        out: dict[str, float] = {}
        gap = 0.0
        for p, a_p, c, a_c in self.loop_anchors():
            ends = []
            for body, anchor in ((p, a_p), (c, a_c)):
                if body < 0:
                    ends.append(np.broadcast_to(anchor, pos.shape[:2] + (3,)))
                else:
                    ends.append(pos[:, :, body] + quat_rotate(quat[:, :, body], anchor))
            gap = max(gap, float(np.linalg.norm(ends[0] - ends[1], axis=-1).max()))
        out[self.gap_metric] = 1e3 * gap
        for t, (pos_key, ang_key, label, point) in enumerate(self.tracked):
            b = self.body_index(label)
            p_sim = pos[:, :, b] + quat_rotate(quat[:, :, b], np.asarray(point, dtype=np.float64))
            p_ref = ref["track_pos"][1 : n + 1, t][:, None]
            if pos_key:
                out[pos_key] = max(out.get(pos_key, 0.0), 1e3 * float(np.linalg.norm(p_sim - p_ref, axis=-1).max()))
            if ang_key:
                q_ref = np.broadcast_to(ref["track_quat"][1 : n + 1, t][:, None], quat[:, :, b].shape)
                ang = math.degrees(float(quat_angle(quat[:, :, b], q_ref).max()))
                out[ang_key] = max(out.get(ang_key, 0.0), ang)
        out.update(self.extra_metrics(frames, ref))
        return out

    def test_final(self):
        """Finite in every world; the tier H metrics of the horizon within their bounds."""
        for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
            values = getattr(self.state_0, name).numpy()
            assert np.isfinite(values).all(), f"{name} has non-finite entries"
        assert self._nonfinite_frame is None, f"non-finite body poses at frame {self._nonfinite_frame}"
        assert self._frames, "no frames recorded"
        horizon = len(self.reference["track_pos"]) - 1
        assert len(self._frames) >= horizon, f"{len(self._frames)} frames recorded, the reference has {horizon}"
        m = self.metrics()
        print("METRICS " + json.dumps({k: round(v, 6) for k, v in m.items()}), flush=True)
        for key, bound in self.limits.items():
            assert math.isfinite(m[key]) and m[key] <= bound, f"{key} {m[key]:.4g} > {bound:.4g} (tier H)"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        return parser
