# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Dual arm
#
# Two planar 3R arms (shoulder, elbow, wrist about +y) on a base welded to the world hold a 1 kg box: the left hand
# is welded to it, the right hand is pinned to it by one revolute loop closure (5 rows, 2 independent in the plane).
# All six joints are PD-driven to the inverse kinematics of a box path (lift 6 cm and back, sway 4 cm, tilt 8 deg
# over 4 s), and a static feedforward on each arm's targets squeezes the box with 20 N. Six drives on a four-DOF
# closed chain: any loop drift sets the arms against each other.
#
# The geometry is common/loop_mechanisms.py's dual_arm mechanism; the path's minimum-jerk start-up ramp, the gravity
# and squeeze feedforward and the scoring are the parallel-platform study's. check scores the box against its
# float64 reference (reference.npz, a maximal-coordinate DAE integrated with DOP853 at rtol 1e-10), and the squeeze:
# the pin force along the box, rebuilt from the recorded body states by planar Newton-Euler inverse dynamics of the
# right arm, against the reference's exact constraint force. reference.npz is a frozen output of the study's DAE;
# the generator is not included, so it cannot be regenerated from this repository.
#
# Command: python -m shelf run loop_dual_arm --world-count 16
#
###########################################################################

import math
from typing import ClassVar

import numpy as np
import warp as wp

import newton
import newton.examples
from common import loop_mechanisms as LM
from common.platforms_loop import PlatformLoopExample, quat_rotate

G = 9.81  # [m/s^2]
SQUEEZE = 20.0  # [N] commanded internal force on the box
L1, L2, L3 = 0.32, 0.30, 0.08  # [m] upper arm, forearm, hand
SHOULDER = {-1: np.array([-0.45, 0.0, 0.15]), 1: np.array([0.45, 0.0, 0.15])}  # [m]
BOX0 = np.array([0.0, 0.0, 0.55])  # [m] box centre at rest
BOX_HALF_X = 0.15  # [m]
BASE, UL, FL, HL, UR, FR, HR, OBJ = range(8)  # body indices of one world (the mechanism's order)
ARM = {-1: (UL, FL, HL), 1: (UR, FR, HR)}
DRIVEN = ["shoulder_l", "elbow_l", "wrist_l", "shoulder_r", "elbow_r", "wrist_r"]


def ramp5(t: float, t_ramp: float = 1.0) -> float:
    """Minimum-jerk 0 -> 1 ramp (zero rate and acceleration at both ends; the mechanism's own 1 - cos ramp has an
    acceleration jump at t_ramp, which the hand's fast self-motion mode follows)."""
    if t >= t_ramp:
        return 1.0
    s = max(t, 0.0) / t_ramp
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def box_pose(t: float) -> tuple[np.ndarray, float]:
    """Commanded box centre [m] and pitch about +y [rad]: sway 4 cm at 0.4 Hz, lift 6 cm and back over 2 s, 8 deg
    tilt at 0.3 Hz."""
    r = ramp5(t)
    pos = BOX0 + np.array([0.04 * r * math.sin(2 * math.pi * 0.4 * t), 0.0, 0.06 * LM.smooth_step(t, 2.0)])
    return pos, math.radians(8.0) * r * math.sin(2 * math.pi * 0.3 * t)


def arm_points(pos: np.ndarray, phi: float, side: int) -> tuple[np.ndarray, ...]:
    """Shoulder, elbow, wrist and grip point [m] of one arm (side -1 left, +1 right) holding the box at a pose."""
    ox = np.array([math.cos(phi), 0.0, -math.sin(phi)])  # box x axis
    g = pos + side * BOX_HALF_X * ox
    wr = g + side * L3 * ox
    s = SHOULDER[side]
    return s, LM.circle_intersection_xz(s, L1, wr, L2, "high"), wr, g


def link_angles(pos: np.ndarray, phi: float) -> np.ndarray:
    out = []
    for side in (-1, 1):
        s, e, wr, g = arm_points(pos, phi, side)
        a1, a2, a3 = LM.planar_angle(e - s), LM.planar_angle(wr - e), LM.planar_angle(g - wr)
        out.append(-np.unwrap(np.array([a1, a2 - a1, a3 - a2])))
    return np.concatenate(out)


Q_REST = link_angles(BOX0, 0.0)


def q_ik(t: float) -> np.ndarray:
    """Joint angles [rad] (DRIVEN order) from the rest pose that put the box at its commanded pose."""
    d = link_angles(*box_pose(t)) - Q_REST
    return (d + math.pi) % (2 * math.pi) - math.pi


def moment_y(r: np.ndarray, f: np.ndarray) -> float:
    """y component of r x f for vectors in the x-z plane."""
    return r[2] * f[0] - r[0] * f[2]


class Example(PlatformLoopExample):
    file = __file__
    horizon = 4.0  # [s] the scripted path; it then repeats
    camera: ClassVar = {"eye": (0.35, -1.75, 0.75), "target": (0.0, 0.0, 0.4)}
    world_offset = (1.5, 0.6, 0.0)
    # tier H: loop gap, box origin and orientation against the reference, every frame of the path,
    # and the squeeze (pin force along the box) within 1 % of the commanded 20 N of the reference's
    limits: ClassVar = {"gap_mm": 0.1, "box_pos_mm": 1.0, "box_ang_deg": 0.1, "squeeze_pct": 1.0}
    tracked: ClassVar = [("box_pos_mm", "box_ang_deg", "object", (0.0, 0.0, 0.0))]

    def build_world(self, builder: newton.ModelBuilder) -> list[int]:
        """The shelf's dual_arm mechanism as the study built it: the mechanism's body frames, COM at the origin."""
        mech = LM.get_mechanism("dual_arm")
        self.mech = mech
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        ids = []
        for body in mech.bodies:
            bid = builder.add_link(
                xform=wp.transform(wp.vec3(*body.pos), wp.quat(*body.quat)),
                mass=float(body.mass),
                inertia=wp.mat33(*np.asarray(body.inertia, dtype=float).ravel()),
                com=wp.vec3(0.0, 0.0, 0.0),
                lock_inertia=True,
                label=body.name,
            )
            ids.append(bid)
            for s in body.shapes:  # visual only
                xf = wp.transform(wp.vec3(*s.pos), wp.quat(*s.quat))
                if s.kind == "capsule":
                    builder.add_shape_capsule(
                        bid, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=cfg, color=s.color
                    )
                else:
                    builder.add_shape_box(
                        bid, xform=xf, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=cfg, color=s.color
                    )
        # the tree joints breadth first from the world, then the pin of the right hand
        order = LM.tree_order(mech) + [i for i, j in enumerate(mech.joints) if j.cut]
        jid = {}
        for i in order:
            j = mech.joints[i]
            (pp, pq), (cp, cq) = LM.joint_frames(mech, j)
            kw = {
                "parent": ids[j.parent] if j.parent >= 0 else -1,
                "child": ids[j.child],
                "parent_xform": wp.transform(wp.vec3(*pp), wp.quat(*pq)),
                "child_xform": wp.transform(wp.vec3(*cp), wp.quat(*cq)),
                "label": j.name,
                "collision_filter_parent": True,
            }
            if j.kind == "fixed":
                jid[j.name] = builder.add_joint_fixed(**kw)
                continue
            if j.drive is not None and not j.cut:  # PD on position and rate targets
                drive = {"target_ke": j.drive.ke, "target_kd": j.drive.kd, "effort_limit": j.drive.effort,
                             "actuator_mode": newton.JointTargetMode.POSITION_VELOCITY}  # fmt: skip
            else:
                drive = {"target_ke": 0.0, "target_kd": 0.0, "actuator_mode": newton.JointTargetMode.NONE}
            jid[j.name] = builder.add_joint_revolute(axis=wp.vec3(*j.axis), armature=0.0, friction=0.0, **drive, **kw)
        builder.add_articulation([jid[mech.joints[i].name] for i in LM.tree_order(mech)], label=mech.name)

        named = {j.name: j for j in mech.joints}
        self._ke = np.array([named[n].drive.ke for n in DRIVEN])
        self._kd = np.array([named[n].drive.kd for n in DRIVEN])
        self._q0 = np.array([b.quat for b in mech.bodies], dtype=np.float64)
        self._anchor = {}  # joint anchors on the right arm: child side, the pin on the hand (parent) side
        for name in ("shoulder_r", "elbow_r", "wrist_r", "grip_r"):
            (pp, _), (cp, _) = LM.joint_frames(mech, named[name])
            self._anchor[name] = np.asarray(pp if name == "grip_r" else cp, dtype=np.float64)
        return [jid[n] for n in DRIVEN]

    # --- targets ---------------------------------------------------------------------------------------------------

    def tau_ff(self, t: float) -> np.ndarray:
        """Static joint torques [N m] (DRIVEN order) that hold the IK pose under gravity while the left hand pushes on
        the box with +S x_box + (m g / 2) z and the right hand with -S x_box + (m g / 2) z at its grip point: the two
        forces cancel on the box and have no moment about its centre, so the squeeze does not move it."""
        pos, phi = box_pose(t)
        xb = np.array([math.cos(phi), 0.0, -math.sin(phi)])
        grav = np.array([0.0, 0.0, -G])
        out = []
        for side in (-1, 1):
            s, e, wr, g = arm_points(pos, phi, side)
            f_box = -side * SQUEEZE * xb + np.array([0.0, 0.0, 0.5 * self.mech.bodies[OBJ].mass * G])
            coms = [0.5 * (s + e), 0.5 * (e + wr), 0.5 * (wr + g)]
            masses = [self.mech.bodies[i].mass for i in ARM[side]]
            for k, xj in enumerate((s, e, wr)):
                tq = 0.0
                for c, m in zip(coms[k:], masses[k:], strict=True):
                    tq -= moment_y(c - xj, m * grav)
                out.append(tq + moment_y(g - xj, f_box))
        return np.array(out)

    def target(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """The study's target at time t: IK + feedforward tau_ff / ke; the rate is the IK's (no feedforward rate)."""
        return q_ik(t) + self.tau_ff(t) / self._ke, LM.numeric_rate(q_ik, t)

    def targets(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Targets without the preload (the feedforward at rest, tau_ff(0) / ke, stored in reference.npz)."""
        q, qd = zip(*(self.target(float(t)) for t in times), strict=True)
        return np.array(q) - np.asarray(self.reference["preload"])[None, :], np.array(qd)

    # --- the squeeze metric ----------------------------------------------------------------------------------------

    def capture(self):
        if self.test_mode and not hasattr(self, "_qd_frames"):  # frame 0 (the initial pose, at rest) for the squeeze
            self._q_frame0 = self.state_0.body_q.numpy().reshape(self.world_count, -1, 7)[[0, -1]].astype(np.float64)
            self._qd_frames = [
                self.state_0.body_qd.numpy().reshape(self.world_count, -1, 6)[[0, -1]].astype(np.float64)
            ]
        super().capture()

    def step(self):
        super().step()
        if self.test_mode:
            self._qd_frames.append(
                self.state_0.body_qd.numpy().reshape(self.world_count, -1, 6)[[0, -1]].astype(np.float64)
            )

    def squeeze(self, bq: np.ndarray, bqd: np.ndarray, tq: np.ndarray, tqd: np.ndarray) -> np.ndarray:
        """Pin force on the box along -x_box [N] at frames 1 .. F-2, from body states bq (F, W, bodies, 7) and bqd
        (F, W, bodies, 6) and the targets (F, 6) at the frame times: planar Newton-Euler of the right arm (Fx, Fz, My
        of upper_r, fore_r, hand_r) in the in-plane reactions at shoulder, elbow, wrist and the pin, least squares.
        Accelerations are central differences of the velocities; drive torques ke (q* - q) + kd (qd* - qd) with q, qd
        from the relative body orientations and angular velocities. No solver-internal force is read."""
        pos, quat, vel, omega = bq[..., :3], bq[..., 3:7], bqd[..., :3], bqd[..., 3:6]
        rel = quat_mul(quat, np.broadcast_to(self._q0 * [-1.0, -1.0, -1.0, 1.0], quat.shape))
        theta = 2.0 * np.arctan2(rel[..., 1], rel[..., 3])  # rotation about +y from the rest pose
        q = np.stack(
            [theta[..., UR] - theta[..., BASE], theta[..., FR] - theta[..., UR], theta[..., HR] - theta[..., FR]], -1
        )
        qd = np.stack([omega[..., b, 1] - omega[..., a, 1] for a, b in ((BASE, UR), (UR, FR), (FR, HR))], -1)
        err = (tq[:, None, 3:6] - q + math.pi) % (2 * math.pi) - math.pi
        tau = (self._ke[3:6] * err + self._kd[3:6] * (tqd[:, None, 3:6] - qd))[1:-1]
        fps = float(self.reference["fps"])
        acc = (vel[2:] - vel[:-2]) * (0.5 * fps)
        alpha = (omega[2:, ..., 1] - omega[:-2, ..., 1]) * (0.5 * fps)
        pos, quat = pos[1:-1], quat[1:-1]
        a = self._anchor
        x_in = [
            pos[..., b, :] + quat_rotate(quat[..., b, :], a[n])
            for b, n in ((UR, "shoulder_r"), (FR, "elbow_r"), (HR, "wrist_r"))
        ]
        x_pin = pos[..., HR, :] + quat_rotate(quat[..., HR, :], a["grip_r"])
        A = np.zeros((*pos.shape[:2], 9, 8))
        rhs = np.zeros((*pos.shape[:2], 9))
        for k, b in enumerate(ARM[1]):
            body = self.mech.bodies[b]
            r_y = rot_mat(quat[..., b, :])[..., 1, :]
            i_yy = np.einsum("...i,ij,...j->...", r_y, np.asarray(body.inertia, dtype=float), r_y)
            r_in = x_in[k] - pos[..., b, :]
            r_out = (x_in[k + 1] if k < 2 else x_pin) - pos[..., b, :]
            ci, co, e = 2 * k, 2 * k + 2, 3 * k  # columns: reaction in (ci, ci + 1), reaction out / pin (co, co + 1)
            A[..., e, ci], A[..., e, co] = 1.0, -1.0
            A[..., e + 1, ci + 1], A[..., e + 1, co + 1] = 1.0, -1.0
            rhs[..., e] = body.mass * acc[..., b, 0]
            rhs[..., e + 1] = body.mass * (acc[..., b, 2] + G)
            A[..., e + 2, ci], A[..., e + 2, ci + 1] = r_in[..., 2], -r_in[..., 0]
            A[..., e + 2, co], A[..., e + 2, co + 1] = -r_out[..., 2], r_out[..., 0]
            rhs[..., e + 2] = i_yy * alpha[..., b] - tau[..., k] + (tau[..., k + 1] if k < 2 else 0.0)
        At = np.swapaxes(A, -1, -2)
        pin = np.linalg.solve(At @ A, At @ rhs[..., None])[..., 6:8, 0]
        xb = rot_mat(quat[..., OBJ, :])[..., :, 0]
        return -(pin[..., 0] * xb[..., 0] + pin[..., 1] * xb[..., 2])

    def extra_metrics(self, frames: np.ndarray, reference) -> dict[str, float]:
        n = len(frames)
        bq = np.concatenate([self._q_frame0[None], frames], axis=0)  # frames 0 .. n
        bqd = np.asarray(self._qd_frames[: n + 1])
        if len(bq) < 3:
            return {"squeeze_pct": float("nan")}
        fps = float(reference["fps"])
        tq, tqd = zip(*(self.target(k / fps) for k in range(n + 1)), strict=True)
        sq = self.squeeze(bq, bqd, np.array(tq), np.array(tqd))
        err = np.abs(sq - reference["squeeze"][1:n, None]).max()
        return {"squeeze_pct": 100.0 * float(err) / SQUEEZE}


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of quaternions (x, y, z, w); broadcasts."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
         aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz],
        axis=-1,
    )  # fmt: skip


def rot_mat(q: np.ndarray) -> np.ndarray:
    """Rotation matrices of quaternions (x, y, z, w); broadcasts."""
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack(
        [np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
         np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
         np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)],
        -2,
    )  # fmt: skip


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
