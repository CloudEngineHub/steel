# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Stewart platform
#
# A 6-UPS hexapod carries a 5 kg block bolted off-centre on its 2 kg platform through a scripted heave, roll,
# pitch and yaw path. Each leg is a universal joint at the base, a driven prismatic joint and a ball joint at the
# platform; leg 0 is in the tree, the five other ball joints close the loops (15 rows). 6 DOF, fully actuated.
#
# The geometry is common/loop_mechanisms.py's stewart mechanism; the payload, the path and the gravity preload are
# the parallel-platform study's, and check scores the platform against its float64 reference (reference.npz, a
# maximal-coordinate DAE integrated with DOP853 at rtol 1e-9). reference.npz is a frozen output of the study's DAE;
# the generator is not included, so it cannot be regenerated from this repository.
#
# Command: python -m shelf run loop_stewart_platform --world-count 16
#
###########################################################################

import math
from typing import ClassVar

import numpy as np
import warp as wp

import newton
import newton.examples

from common import loop_mechanisms as LM
from common.platforms_loop import PlatformLoopExample

Z = np.array([0.0, 0.0, 1.0])
ZP = 0.42  # [m] platform origin height at the reference pose
PLAT_MASS = 2.0  # [kg]
PAYLOAD_MASS = 5.0  # [kg] steel block, 100 x 100 x 60 mm
PAYLOAD_HALF = np.array([0.05, 0.05, 0.03])  # [m]
PAYLOAD_POS = np.array([0.03, 0.02, 0.015 + 0.03])  # [m] block centre from the platform origin, resting on the plate


def bump(t: float, t0: float, period: float) -> float:
    """C2 out-and-back over [t0, t0 + period]: +1 at 1/3, -1 at 2/3; zero position, rate, acceleration at the ends."""
    u = (t - t0) / period
    if u <= 0.0 or u >= 1.0:
        return 0.0
    return (math.sin(2 * math.pi * u) - 0.5 * math.sin(4 * math.pi * u)) / 1.2990381056766578


def platform_path(t: float) -> tuple[float, float, float, float]:
    """Heave [m], roll, pitch, yaw [rad]: 0.5 s hold, one axis at a time (1.5 s each), 2 s of all four, 0.5 s hold."""
    d = math.radians
    z = 0.025 * bump(t, 0.5, 1.5) + 0.015 * bump(t, 6.5, 2.0)
    roll = d(8.0) * bump(t, 2.0, 1.5) + d(5.0) * sum(bump(t, 6.5 + i * 1.0, 1.0) for i in range(2))
    pitch = d(8.0) * bump(t, 3.5, 1.5) + d(4.0) * sum(bump(t, 6.5 + i * 2.0 / 3.0, 2.0 / 3.0) for i in range(3))
    yaw = d(10.0) * bump(t, 5.0, 1.5) - d(6.0) * bump(t, 6.5, 2.0)
    return z, roll, pitch, yaw


def shift_inertia(inertia: np.ndarray, mass: float, d: np.ndarray) -> np.ndarray:
    """Parallel-axis theorem: inertia about a point ``d`` away from the centre of mass."""
    return inertia + mass * (d @ d * np.eye(3) - np.outer(d, d))


class Example(PlatformLoopExample):
    file = __file__
    horizon = 9.0  # [s] the scripted path; it then repeats
    camera: ClassVar = {"eye": (0.62, -0.62, 0.52), "target": (0.0, 0.0, 0.25)}
    world_offset = (1.0, 1.0, 0.0)
    # tier H: loop gap, platform origin and orientation against the reference, every frame of the path
    limits: ClassVar = {"gap_mm": 0.1, "pos_mm": 1.0, "ori_deg": 0.1}
    tracked: ClassVar = [("pos_mm", "ori_deg", "platform", (0.0, 0.0, 0.0))]

    def build_world(self, builder: newton.ModelBuilder) -> list[int]:
        """The shelf's stewart mechanism with world-axis body frames and the payload merged into the platform."""
        mech = LM.get_mechanism("stewart")
        self.mech = mech
        ip = len(mech.bodies) - 1
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        ids = []
        for i, body in enumerate(mech.bodies):
            rot = LM.quat_to_mat(body.quat)
            mass, com, inertia = float(body.mass), np.zeros(3), rot @ body.inertia @ rot.T
            if i == ip:  # one rigid body of plate + block
                mass = PLAT_MASS + PAYLOAD_MASS
                com = PAYLOAD_MASS * PAYLOAD_POS / mass
                hx, hy, hz = PAYLOAD_HALF
                block = PAYLOAD_MASS / 3.0 * np.diag([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy])
                inertia = shift_inertia(body.inertia, PLAT_MASS, -com) + shift_inertia(
                    block, PAYLOAD_MASS, PAYLOAD_POS - com
                )
            bid = builder.add_link(
                xform=wp.transform(wp.vec3(*body.pos), wp.quat_identity()),
                mass=mass,
                inertia=wp.mat33(*inertia.ravel()),
                com=wp.vec3(*com),
                lock_inertia=True,
                label=body.name,
            )
            ids.append(bid)
            for s in body.shapes:  # visual only: the mechanism's shapes, re-expressed in the world-aligned body frame
                xf = wp.transform(wp.vec3(*(rot @ np.asarray(s.pos))), wp.quat(*LM.quat_mul(body.quat, s.quat)))
                if s.kind == "capsule":
                    builder.add_shape_capsule(
                        bid, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=cfg, color=s.color
                    )
                elif s.kind == "box":
                    builder.add_shape_box(
                        bid, xform=xf, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=cfg, color=s.color
                    )
                else:
                    builder.add_shape_sphere(bid, xform=xf, radius=s.size[0], cfg=cfg, color=s.color)
            if i == ip:
                builder.add_shape_box(
                    bid, xform=wp.transform(wp.vec3(*PAYLOAD_POS), wp.quat_identity()), hx=0.05, hy=0.05, hz=0.03,
                    cfg=cfg, color=LM.PALETTE["gold"],
                )  # fmt: skip
        # the tree joints in the mechanism's order, then the five loop-closing ball joints
        order = [i for i, j in enumerate(mech.joints) if not j.cut] + [i for i, j in enumerate(mech.joints) if j.cut]
        jid, tree = {}, []
        for i in order:
            j = mech.joints[i]
            parent_pos = np.zeros(3) if j.parent < 0 else mech.bodies[j.parent].pos
            kw = {
                "parent": ids[j.parent] if j.parent >= 0 else -1,
                "child": ids[j.child],
                "parent_xform": wp.transform(wp.vec3(*(j.anchor - parent_pos)), wp.quat_identity()),
                "child_xform": wp.transform(wp.vec3(*(j.anchor - mech.bodies[j.child].pos)), wp.quat_identity()),
                "label": j.name,
                "collision_filter_parent": True,
            }
            if j.kind == "fixed":
                jid[i] = builder.add_joint_fixed(**kw)
            elif j.kind == "ball":
                jid[i] = builder.add_joint_ball(armature=0.0, friction=0.0, **kw)
            else:
                if j.drive is not None:  # the legs: PD ke 2e4 N/m, kd 60 N s/m on position and rate targets
                    drive = {"target_ke": j.drive.ke, "target_kd": j.drive.kd, "effort_limit": 1.0e6,
                                 "actuator_mode": newton.JointTargetMode.POSITION_VELOCITY}  # fmt: skip
                else:
                    drive = {"target_ke": 0.0, "target_kd": 0.0, "actuator_mode": newton.JointTargetMode.NONE}
                add = builder.add_joint_revolute if j.kind == "revolute" else builder.add_joint_prismatic
                jid[i] = add(axis=wp.vec3(*j.axis), armature=0.0, friction=0.0, **drive, **kw)
            if not j.cut:
                tree.append(jid[i])
        builder.add_articulation(tree, label="stewart_platform")
        # inverse kinematics data: base and platform anchors, leg lengths at the reference pose
        legs = [mech.joints[i] for i in mech.actuated]
        self._base = [mech.joints[i - 2].anchor for i in mech.actuated]  # the universal joint at the base
        self._plat = [mech.joints[i + 1].anchor - np.array([0.0, 0.0, ZP]) for i in mech.actuated]
        self._len0 = np.array(
            [np.linalg.norm(p + [0.0, 0.0, ZP] - b) for p, b in zip(self._plat, self._base, strict=True)]
        )
        assert all(j.kind == "prismatic" for j in legs)
        return [jid[i] for i in mech.actuated]

    def leg_q(self, t: float) -> np.ndarray:
        """Leg length change [m] from the reference pose: inverse kinematics of the commanded platform pose."""
        z, roll, pitch, yaw = platform_path(t)
        q = LM.quat_mul(
            LM.quat_axis_angle(Z, yaw),
            LM.quat_mul(LM.quat_axis_angle([0, 1, 0], pitch), LM.quat_axis_angle([1, 0, 0], roll)),
        )
        rot, c = LM.quat_to_mat(q), np.array([0.0, 0.0, ZP + z])
        return (
            np.array([np.linalg.norm(c + rot @ p - b) for p, b in zip(self._plat, self._base, strict=True)])
            - self._len0
        )

    def targets(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = 1e-6  # central difference for the rate (one-sided at t = 0)
        q = np.array([self.leg_q(t) for t in times])
        qd = np.array([(self.leg_q(t + h) - self.leg_q(max(t - h, 0.0))) / (t + h - max(t - h, 0.0)) for t in times])
        return q, qd


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
