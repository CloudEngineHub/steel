# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example ToddlerBot neck
#
# The ToddlerBot 2.0 humanoid from MuJoCo Menagerie (toddlerbot_2xc, MIT), torso fixed to the world, looks along a
# figure-eight 0.6 m in front of it and then glances up and to the right and back. Its neck pitch is a
# parallelogram (motor plate, front and back rods, head) closed by four BALL joints, two per rod end 0.1 m apart
# along the hinge axis (the MJCF hinge idiom, 12 rows); nine gear couplings (neck yaw, hip yaw, shoulder yaw, elbow
# yaw, wrist pitch) are joint equalities, mimic constraints in Newton. 42 revolute DOFs in one articulation; the
# 30 servos are PD drives, all but the two neck servos holding the home pose.
#
# tb_scene.xml is the Menagerie model with the shapes, actuators, waist tendons and waist joints removed (by the
# parallel-platform study's tooling, not included; the file's opening comment lists the edits). Servo gains, the look-at
# path and the 120 Hz command stream are the study's, and check scores the head against its float64 reference
# (reference.npz, MuJoCo C with RK4 at 1,024 steps per frame). reference.npz is a frozen output of that MuJoCo C
# run; the script is not included, so it cannot be regenerated from this repository.
#
# Kamino has no mimic or equality constraints: its preset sets model.mimic_mode = "emulate", which turns each gear
# coupling q_f = c q_l into a servo on the follower with the reflected gains kp / c^2, kd / c^2, target c * target_l
# and rotor inertia armature_l / c^2 (exact for the head to 3.4e-5 deg in the float64 reference). Its mimic error
# (printed for information) is then not comparable with the constrained solvers'.
#
# Command: python -m shelf run loop_toddlerbot_neck --world-count 16
#
###########################################################################

import json
import math
import os
import xml.etree.ElementTree as ET
from typing import ClassVar

import numpy as np
import warp as wp

import newton
import newton.examples
from common import loop_mechanisms as LM
from common.platforms_loop import PlatformLoopExample

HERE = os.path.dirname(os.path.abspath(__file__))
ASSET = os.path.join(HERE, "tb_scene.xml")
with open(os.path.join(HERE, "tb_home.json")) as _f:
    HOME = json.load(_f)  # the Menagerie "home" keyframe [rad] by joint name
FPS = 120  # the servo command stream rate [Hz]; one frame = 1/120 s

# servo stiffness [N m/rad] from Menagerie toddlerbot_2xc_pos.xml; kd = 2 sqrt(kp armature) (critical on the rotor)
KP = {n: 10.0 for n in ("neck_yaw_drive", "neck_pitch_act", "waist_act_1", "waist_act_2")}
for _s in ("left", "right"):
    KP.update({f"{_s}_hip_pitch": 14.0, f"{_s}_hip_roll": 14.0, f"{_s}_hip_yaw_drive": 10.0, f"{_s}_knee": 14.0,
               f"{_s}_ankle_roll": 10.0, f"{_s}_ankle_pitch": 14.0})  # fmt: skip
    for _n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw_drive", "elbow_roll", "elbow_yaw_drive",
               "wrist_pitch_drive", "wrist_roll"):  # fmt: skip
        KP[f"{_s}_{_n}"] = 4.0
NECK = ("neck_yaw_drive", "neck_pitch_act")  # the two moving servos
YAW_GEAR = -0.9090909091  # neck yaw: head yaw = YAW_GEAR * neck_yaw_drive

# --- the look-at path ---------------------------------------------------------------------------------------------
LOOK_D = 0.6  # [m] distance of the figure-eight plane in front of the neck
T_HOLD, T_RAMP = 0.5, 1.0  # [s] hold, then amplitude ramp-up
T_FADE0, T_FADE1 = 3.5, 4.0  # [s] amplitude ramp-down back to the centre
PERIOD = 4.0  # [s] figure-eight period
G1, G2, TG = 4.0, 4.9, 0.4  # [s] glance out / back start times and duration
GLANCE = np.array([0.6 * math.cos(0.87), -0.6 * math.sin(0.87), 0.6 * math.tan(0.26)])  # [m] right and up


def smooth(x: float) -> float:
    """Min-jerk ramp 0 -> 1 over x in [0, 1]."""
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def look_point(t: float) -> np.ndarray:
    """Look-at target [m] in the torso frame relative to the neck yaw axis: hold 0.5 s, figure-eight (width +-0.45 m,
    height +-0.12 m, period 4 s) ramped in over 1 s and out at 3.5-4 s, glance out at 4 s and back at 4.9 s."""
    a = smooth((t - T_HOLD) / T_RAMP) * (1.0 - smooth((t - T_FADE0) / (T_FADE1 - T_FADE0)))
    w = 2.0 * math.pi / PERIOD
    tt = max(t - T_HOLD, 0.0)
    p = np.array([LOOK_D, a * 0.45 * math.sin(w * tt), 0.0 - a * 0.12 * math.sin(2.0 * w * tt)])
    s = smooth((t - G1) / TG) - smooth((t - G2) / TG)
    return (1.0 - s) * p + s * GLANCE


def neck_targets(t: float) -> tuple[float, float]:
    """Servo commands [rad] (neck_yaw_drive, neck_pitch_act) that point the head at ``look_point(t)``: head yaw
    through the yaw gear, head pitch (> 0 looks down) equal to the parallelogram's motor angle."""
    p = look_point(t)
    psi = math.atan2(p[1], p[0])
    theta = -math.atan2(p[2], math.hypot(p[0], p[1]))
    return psi / YAW_GEAR, theta


def mimics() -> list[tuple[str, str, float]]:
    """(follower, leader, coefficient) of the MJCF joint equalities: q_follower = coefficient * q_leader."""
    out = []
    for e in ET.parse(ASSET).getroot().find("equality").findall("joint"):
        out.append((e.get("joint1"), e.get("joint2"), [float(x) for x in e.get("polycoef").split()][1]))
    return out


def joint_angle(quat: np.ndarray, parent: int, child: int, xp_q, xc_q, axis) -> np.ndarray:
    """Revolute joint angle [rad] from body orientations (..., bodies, 4): the child joint frame relative to the
    parent joint frame about the joint axis."""

    def mul(a, b):
        av, aw, bv, bw = a[..., :3], a[..., 3:4], b[..., :3], b[..., 3:4]
        return np.concatenate([aw * bv + bw * av + np.cross(av, bv), aw * bw - np.sum(av * bv, -1, keepdims=True)], -1)

    qp = quat[..., parent, :] if parent >= 0 else np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), quat[..., 0, :].shape)
    fp = mul(qp, np.broadcast_to(xp_q, qp.shape))
    fc = mul(quat[..., child, :], np.broadcast_to(xc_q, qp.shape))
    r = mul(np.concatenate([-fp[..., :3], fp[..., 3:]], -1), fc)
    r = r * np.where(r[..., 3:4] < 0, -1.0, 1.0)
    return 2.0 * np.arctan2(np.einsum("...k,k->...", r[..., :3], axis), r[..., 3])


class Example(PlatformLoopExample):
    file = __file__
    horizon = 6.0  # [s] the look-at path; it then repeats
    camera: ClassVar = {"eye": (0.75, -0.6, 0.62), "target": (0.0, 0.0, 0.42)}
    world_offset = (0.6, 0.6, 0.0)
    # tier H: loop gap, head body origin and orientation against the reference, every frame of the path
    limits: ClassVar = {"gap_mm": 0.1, "head_pos_mm": 1.0, "head_ang_deg": 0.1}
    tracked: ClassVar = [("head_pos_mm", "head_ang_deg", "head", (0.0, 0.0, 0.0))]

    @property
    def mimic_mode(self) -> str:
        """``"constraint"`` (the MJCF joint equalities) or ``"emulate"`` (follower servos, for Kamino)."""
        return str(self.preset.model.get("mimic_mode", "constraint"))

    def new_builder(self) -> newton.ModelBuilder:
        """A builder with the solvers' custom attributes registered (MuJoCo always, as in the study; Kamino for it)."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        if self.preset.kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(builder)
        return builder

    def build_model(self) -> tuple[newton.Model, list[int]]:
        # the base's, with the MuJoCo attributes registered on both builders before the MJCF import (study scene)
        world = self.new_builder()
        actuated = self.build_world(world)
        builder = self.new_builder()
        builder.replicate(world, self.world_count, spacing=(0.0, 0.0, 0.0))
        return builder.finalize(), actuated

    def build_world(self, builder: newton.ModelBuilder) -> list[int]:
        """The MJCF robot with the servo drives, the home pose, and (Kamino) the emulated gear couplings."""
        b0, j0 = builder.body_count, builder.joint_count
        builder.add_mjcf(ASSET, floating=False, enable_self_collisions=False)
        jidx = {str(label).rsplit("/", 1)[-1]: j - j0 for j, label in enumerate(builder.joint_label[j0:], start=j0)}
        qs, ds = builder.joint_q_start, builder.joint_qd_start
        for d in range(ds[j0], len(builder.joint_target_ke)):
            builder.joint_target_mode[d] = int(newton.JointTargetMode.NONE)
            builder.joint_target_ke[d] = 0.0
            builder.joint_target_kd[d] = 0.0
            builder.joint_friction[d] = 0.0
        for name, kp in KP.items():
            d = ds[j0 + jidx[name]]
            builder.joint_target_mode[d] = int(newton.JointTargetMode.POSITION_VELOCITY)
            builder.joint_target_ke[d] = kp
            builder.joint_target_kd[d] = 2.0 * math.sqrt(kp * builder.joint_armature[d])
        for name, v in HOME.items():
            builder.joint_q[qs[j0 + jidx[name]]] = v
        self.gears = mimics()
        actuated = [jidx[n] for n in NECK]
        if self.mimic_mode == "emulate":
            # reflected servo on each follower; the leader (a separate small gear body) keeps its own servo
            for f, lead, c in self.gears:
                df, dl = ds[j0 + jidx[f]], ds[j0 + jidx[lead]]
                builder.joint_target_mode[df] = int(newton.JointTargetMode.POSITION_VELOCITY)
                builder.joint_target_ke[df] = builder.joint_target_ke[dl] / c**2
                builder.joint_target_kd[df] = builder.joint_target_kd[dl] / c**2
                builder.joint_armature[df] += builder.joint_armature[dl] / c**2
            self._driven = [(f, c) for f, lead, c in self.gears if lead in NECK]  # followers of a moving servo
            actuated += [jidx[f] for f, _ in self._driven]
        # hold targets: the initial coordinates (emulated followers: c * the leader's); the table drives the actuated
        assert len(builder.joint_target_q) == len(builder.joint_q)
        k0 = qs[j0]
        builder.joint_target_q[k0:] = builder.joint_q[k0:]
        if self.mimic_mode == "emulate":
            for f, lead, c in self.gears:
                builder.joint_target_q[qs[j0 + jidx[f]]] = c * builder.joint_q[qs[j0 + jidx[lead]]]
        self.add_visuals(builder, b0, j0)
        return actuated

    @staticmethod
    def add_visuals(builder: newton.ModelBuilder, b0: int, j0: int):
        """Visual only (no mass, no collision): a stick figure from each body origin to its joint anchors, a sphere
        at each joint, and the head as a box."""
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        tree = {j for j in range(j0, builder.joint_count) if builder.joint_articulation[j] >= 0}
        loop = set(range(j0, builder.joint_count)) - tree
        labels = [str(x).rsplit("/", 1)[-1] for x in builder.body_label]
        for j in range(j0, builder.joint_count):
            ends = [(builder.joint_parent[j], builder.joint_X_p[j])]
            if j in loop:
                ends.append((builder.joint_child[j], builder.joint_X_c[j]))
            color = LM.PALETTE["orange"] if j in loop else LM.PALETTE["grey"]
            for body, xf in ends:
                if body < b0:
                    continue
                p = np.array(wp.transform_get_translation(xf), dtype=float)
                length = float(np.linalg.norm(p))
                if length > 2e-3:
                    z = p / length
                    q = wp.quat_between_vectors(wp.vec3(0.0, 0.0, 1.0), wp.vec3(*z))
                    builder.add_shape_capsule(
                        body, xform=wp.transform(wp.vec3(*(0.5 * p)), q), radius=0.004, half_height=0.5 * length,
                        cfg=cfg, color=color,
                    )  # fmt: skip
                builder.add_shape_sphere(body, xform=wp.transform(wp.vec3(*p), wp.quat_identity()), radius=0.007,
                                         cfg=cfg, color=color)  # fmt: skip
        head = b0 + labels[b0:].index("head")
        builder.add_shape_box(
            head, xform=wp.transform(wp.vec3(*builder.body_com[head]), wp.quat_identity()), hx=0.03, hy=0.045,
            hz=0.035, cfg=cfg, color=LM.PALETTE["blue"],
        )  # fmt: skip

    def targets(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The study's 120 Hz command stream: every solver step of frame f gets the path at the frame midpoint
        t = (f + 0.5) / 120 s (rate by central difference, h = 1e-5 s), whatever the step count per frame."""
        phase = float(self.preset.sim.get("target_phase", 1.0))
        steps = np.rint(times / self.sim_dt - phase).astype(np.int64)
        h = 1e-5
        q, qd = [], []
        for f in steps // self.sim_substeps:
            t = (f + 0.5) / FPS
            q.append(neck_targets(t))
            qd.append((np.array(neck_targets(t + h)) - np.array(neck_targets(t - h))) / (2.0 * h))
        q, qd = np.array(q), np.array(qd)
        if self.mimic_mode == "emulate":  # the followers of a moving servo track c * its command
            cols = [NECK.index(lead) for f, lead, c in self.gears if lead in NECK]
            coef = np.array([c for _, c in self._driven])
            q = np.concatenate([q, coef * q[:, cols]], axis=1)
            qd = np.concatenate([qd, coef * qd[:, cols]], axis=1)
        return q, qd

    def extra_metrics(self, frames: np.ndarray, reference) -> dict[str, float]:
        """Information only: the worst gear-coupling error |q_f - c q_l| [deg] of the 9 couplings and of the neck yaw
        gear, joint angles from the relative body orientations."""
        joints = self.model.joint_count // self.world_count
        labels = [str(x).rsplit("/", 1)[-1] for x in self.model.joint_label[:joints]]
        parent, child = self.model.joint_parent.numpy(), self.model.joint_child.numpy()
        xp, xc = self.model.joint_X_p.numpy().astype(np.float64), self.model.joint_X_c.numpy().astype(np.float64)
        axis, ds = self.model.joint_axis.numpy().astype(np.float64), self.model.joint_qd_start.numpy()
        quat = frames[..., 3:7]
        err = []
        for f, lead, c in self.gears:
            ang = [joint_angle(quat, int(parent[j]), int(child[j]), xp[j, 3:7], xc[j, 3:7], axis[ds[j]])
                   for j in (labels.index(f), labels.index(lead))]  # fmt: skip
            err.append(math.degrees(float(np.abs(ang[0] - c * ang[1]).max())))
        return {"mimic_deg": max(err), "mimic_neck_deg": err[0]}


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
