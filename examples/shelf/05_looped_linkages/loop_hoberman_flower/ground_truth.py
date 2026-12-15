# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Ground truth for the Hoberman flower (loop_hoberman_flower/example.py)
#
# The mounted flower has exactly two degrees of freedom: the bearing angle q_mount and the half-opening theta (the
# opening hinge reads 2 theta). In closed form, every pin moves along its rest ray from the sphere centre and every
# strut turns rigidly about its ring normal by sigma * theta (sigma = +1 on one side of a ring, -1 on the other); a
# strut's translation follows from keeping its pins on their rays (three pins, one 3-vector, solved exactly). The
# whole configuration is therefore a function of (q_mount, theta), with no solver in the loop.
#
# The motion is Lagrange's equations in those two coordinates: the mass matrix M(theta) (the kinetic energy does not
# depend on q_mount, a rigid turn about a fixed axis), its derivative and the centre of mass come from the closed
# form on a fine theta grid (cubic splines); gravity and the example's two PD drives (opening hinge ke 300 / kd 3,
# bearing ke 600 / kd 6, targets a(t) and a(t) / 2 with their rates) act on them. SciPy's DOP853 integrates them in
# float64 at rtol 1e-11. No loop rows and no constraint stabilization: the loops are closed by construction.
#
# Checks (``python ground_truth.py --check``): the closed form closes every joint (pins on their rays and joint gaps
# below 1e-9 m); energy is conserved with the drives off (|dE| / (m g r) ~ 1e-10); the splined mass matrix matches a
# direct sum off the grid; rtol 1e-9 and 1e-12 agree. Measured in the earlier flower study (2026-11-08): energy
# 6e-10, the tolerance study within 1e-10 deg.
#
# Usage:
#     python shelf/05_looped_linkages/loop_hoberman_flower/ground_truth.py            # write the reference
#     python shelf/05_looped_linkages/loop_hoberman_flower/ground_truth.py --check    # and validate it
#     from ground_truth import score; score(body_q_frames)                            # score a solver run
#     from ground_truth import exact_positions; exact_positions()                      # the exact body positions
#
# Frame k of the reference (t = k / 60 s) is the state after k calls of Example.step(); frame 0 is the build pose.
#
###########################################################################

from __future__ import annotations

import argparse
import math
import pathlib
import re
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
FPS = 60
RESOLUTION = 2
FRAMES = 360  # 6 s, one breath
REFERENCE = HERE / "reference_breath.npz"
DIAMETER, MASS, POLE_HEIGHT = 1.0, 0.18, 0.05  # as in example.py
GRAVITY = 9.81


def quat_xyzw_to_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def matrix_to_quat_xyzw(R):
    R = np.asarray(R, dtype=np.float64)
    flat = R.reshape(-1, 3, 3)
    out = np.empty((flat.shape[0], 4))
    for i, m in enumerate(flat):
        t = np.trace(m)
        if t > 0:
            s = math.sqrt(t + 1.0) * 2
            out[i] = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            out[i] = (0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s)
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            out[i] = ((m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s)
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            out[i] = ((m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out.reshape(R.shape[:-2] + (4,))


def axis_angle_matrix(axis, angle):
    """Rotation matrices for unit ``axis`` [..., 3] and ``angle`` [...] (broadcast) [rad]."""
    axis = np.asarray(axis, dtype=np.float64)
    angle = np.asarray(angle, dtype=np.float64)
    c, s = np.cos(angle)[..., None, None], np.sin(angle)[..., None, None]
    K = np.zeros(np.broadcast_shapes(axis.shape[:-1], angle.shape) + (3, 3))
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    K[..., 0, 1], K[..., 0, 2] = -z, y
    K[..., 1, 0], K[..., 1, 2] = z, -x
    K[..., 2, 0], K[..., 2, 1] = -y, x
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def tf(R, p):
    T = np.zeros(np.broadcast_shapes(R.shape[:-2], p.shape[:-1]) + (4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = p
    T[..., 3, 3] = 1.0
    return T


def tf_inv(T):
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    return tf(R, -np.einsum("...ij,...j->...i", R, T[..., :3, 3]))


def pose7_to_tf(pose, scale=1.0):
    pose = np.asarray(pose, dtype=np.float64)
    return tf(quat_xyzw_to_matrix(pose[..., 3:7]), pose[..., :3] * scale)


def flower_opening(t):
    """The example's opening hinge target [rad] and its time derivative [rad/s] (six-second breath)."""
    t = np.asarray(t, dtype=np.float64)
    w = 1.04719755
    ph = w * t
    env = 1.0 - np.exp(-0.35 * t * t)
    denv = 0.7 * t * np.exp(-0.35 * t * t)
    shape = 0.2 * (1.0 - np.cos(ph)) + 0.9 * np.sin(ph)
    dshape = w * (0.2 * np.sin(ph) + 0.9 * np.cos(ph))
    return env * shape, denv * shape + env * dshape


class Flower:
    """One mounted Hoberman flower: build data for Newton plus the closed-form configuration map."""

    def __init__(
        self,
        resolution: int = RESOLUTION,
        diameter: float = DIAMETER,
        mass: float = MASS,
        pole_height: float = POLE_HEIGHT,
    ):
        from newton.examples.kamino.utils.hoberman import generate_sphere  # noqa: PLC0415

        self.motion = flower_opening
        sp = generate_sphere(resolution)
        self.sphere = sp
        self.resolution = resolution
        self.scale = s = diameter / sp.diameter_rest
        self.mass_scale = mass / sum(b[4] for b in sp.bodies)
        nb = len(sp.bodies)
        self.body_count = nb
        self.body_mass = np.array([b[4] for b in sp.bodies]) * self.mass_scale
        # Generator body frames are axis-aligned in the sphere frame; inertia is about the COM in those axes.
        self.body_inertia = np.array([np.asarray(b[3], dtype=np.float64) for b in sp.bodies]) * self.mass_scale * s * s
        assert all(np.allclose(b[1][3:], (0, 0, 0, 1)) and np.allclose(b[2], 0) for b in sp.bodies)
        c0 = np.array([b[1][:3] for b in sp.bodies], dtype=np.float64) * s  # sphere frame, scaled
        self.center0 = c0
        lab = [re.search(r"circle(\d+)_rb(\d+)$", b[0]) for b in sp.bodies]
        self.ring = np.array([int(m.group(1)) for m in lab])
        self.side = np.array([int(m.group(2)) % 2 for m in lab])

        # Ring normals: the axes of the strut rotations (same construction as the generator).
        tilt = math.acos(1.0 / math.sqrt(5.0))
        normals = []
        for az, sign in ((0, 0), (18, 1), (-18, -1), (54, -1), (-54, 1), (90, 1)):
            c, sn = math.cos(sign * tilt), math.sin(sign * tilt)
            rz = np.array(
                (
                    (math.cos(math.radians(az)), -math.sin(math.radians(az)), 0),
                    (math.sin(math.radians(az)), math.cos(math.radians(az)), 0),
                    (0, 0, 1),
                )
            )
            normals.append((rz @ np.array(((c, 0, sn), (0, 1, 0), (-sn, 0, c))))[:, 2])
        self.ring_normal = np.array(normals)

        # Joints: (kind, label, parent, child, X_p, X_c) with frames relative to the bodies, scaled.
        self.joints = []
        for kind, label, parent, child, xp, xc, _axes, _coords in sp.joints:
            if kind == "FREE":
                continue
            self.joints.append((kind, label, parent, child, pose7_to_tf(xp, s), pose7_to_tf(xc, s)))
        self.tree_count = sp.tree_joint_count - 1  # leading tree joints (the FREE root is replaced by the mount)
        self.opening_index = next(i for i, j in enumerate(self.joints) if j[1] == sp.opening_label)
        assert self.opening_index < self.tree_count, "the driven hinge must be a tree joint"

        # Pins of every body (rest, sphere frame) -> per-body projector system for the strut translation.
        pins = [[] for _ in range(nb)]
        for _k, _l, p, c, Xp, _Xc in self.joints:
            x = c0[p] + Xp[:3, 3]
            pins[p].append(x)
            pins[c].append(x)
        self.pins = pins
        A = np.zeros((nb, 3, 3))
        self._pin_P, self._pin_x, self._pin_body = [], [], []
        for b in range(nb):
            for x in {tuple(np.round(v, 12)) for v in pins[b]}:
                x = np.array(x)
                u = x / np.linalg.norm(x)
                P = np.eye(3) - np.outer(u, u)
                A[b] += P
                self._pin_P.append(P)
                self._pin_x.append(x)
                self._pin_body.append(b)
        self._pin_P = np.array(self._pin_P)
        self._pin_x = np.array(self._pin_x)
        self._pin_body = np.array(self._pin_body)
        self._A_inv = np.linalg.inv(A)
        self.sigma = np.where(self.side == 0, 1.0, -1.0)
        if self.closure_residual(0.2)[0] > 1e-9:  # orientation convention of the generator's normals
            self.sigma = -self.sigma
        res = self.closure_residual(0.2)
        assert max(res) < 1e-9, f"closed form does not close the mechanism: {res}"

        # Placement: pole on the stem tip, sphere above it (the example's rotation maps -x to -z).
        self.R_place = self._between((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        pole = np.asarray(sp.pole, dtype=np.float64) * s
        self.p_place = np.array((0.0, 0.0, pole_height)) - self.R_place @ pole
        self.T_place = tf(self.R_place, self.p_place)
        self.mount_body = sp.mount_body
        self.mount_frame = pose7_to_tf(sp.mount_frame, s)  # on the mount body; its x axis is the bearing axis
        Y0 = self.sphere_poses(np.array([0.0]))[0]
        self.T_mount_world = Y0[self.mount_body] @ self.mount_frame  # fixed world frame of the bearing
        self.mount_axis = self.T_mount_world[:3, 0]
        self.mount_point = self.T_mount_world[:3, 3]
        self.build_poses = Y0  # world poses at theta = 0, q_mount = 0
        # Slope of the opening hinge coordinate in theta (Newton's revolute convention), measured from the map.
        h = 1e-6
        qo = self.joint_angles(self.world_poses(np.array([0.0, 0.0]), np.array([-h, h])), [self.opening_index])[:, 0]
        self.open_per_theta = float((qo[1] - qo[0]) / (2 * h))
        assert abs(abs(self.open_per_theta) - 2.0) < 1e-6, self.open_per_theta

    @staticmethod
    def _between(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        v, c = np.cross(a, b), float(np.dot(a, b))
        if np.linalg.norm(v) < 1e-12:
            return np.eye(3) if c > 0 else axis_angle_matrix(np.array([0.0, 0.0, 1.0]), math.pi)
        return axis_angle_matrix(v / np.linalg.norm(v), math.atan2(np.linalg.norm(v), c))

    # ---- closed form ------------------------------------------------------------------------------------------
    def strut_motion(self, theta):
        """Sphere-frame rotation [T, B, 3, 3] and translation [T, B, 3] of every strut at ``theta`` [T] (scaled)."""
        theta = np.atleast_1d(np.asarray(theta, dtype=np.float64))
        R = axis_angle_matrix(self.ring_normal[self.ring][None], self.sigma[None] * theta[:, None])  # [T,B,3,3]
        Rx = np.einsum("tkij,kj->tki", R[:, self._pin_body], self._pin_x)  # rotated rest pins [T,K,3]
        rhs = -np.einsum("kij,tkj->tki", self._pin_P, Rx)
        rhs_b = np.zeros((len(theta), self.body_count, 3))
        np.add.at(rhs_b, (slice(None), self._pin_body), rhs)
        t = np.einsum("bij,tbj->tbi", self._A_inv, rhs_b)
        return R, t

    def closure_residual(self, theta):
        """(max pin-off-ray distance, max joint gap) of the closed form at ``theta`` [m]."""
        R, t = self.strut_motion(np.array([theta]))
        Rx = np.einsum("kij,kj->ki", R[0, self._pin_body], self._pin_x) + t[0, self._pin_body]
        off = np.einsum("kij,kj->ki", self._pin_P, Rx)
        T = tf(R[0], np.einsum("bij,bj->bi", R[0], self.center0) + t[0])
        gap, _ = self.joint_errors(T)
        return float(np.linalg.norm(off, axis=1).max()), float(gap.max())

    def sphere_poses(self, theta):
        """World poses [T, B, 4, 4] with the sphere frame held at the placement (no bearing correction)."""
        R, t = self.strut_motion(theta)
        p = np.einsum("tbij,bj->tbi", R, self.center0) + t
        return self.T_place @ tf(R, p)

    def world_poses(self, q_mount, theta):
        """World poses [T, B, 4, 4] for bearing angle ``q_mount`` [T] and half-opening ``theta`` [T] [rad]."""
        q_mount = np.atleast_1d(np.asarray(q_mount, dtype=np.float64))
        theta = np.atleast_1d(np.asarray(theta, dtype=np.float64))
        Y = self.sphere_poses(theta)
        Rq = axis_angle_matrix(np.array([1.0, 0.0, 0.0]), q_mount)
        M = self.T_mount_world @ tf(Rq, np.zeros(3)) @ tf_inv(self.mount_frame)  # mount body world pose [T]
        return M[:, None] @ tf_inv(Y[:, self.mount_body])[:, None] @ Y

    # ---- measurements on any set of body poses -------------------------------------------------------------------
    def joint_errors(self, T):
        """Per joint position gap [m] and hinge-axis misalignment [rad] for body poses ``T`` [B, 4, 4]."""
        gaps, axes = [], []
        for kind, _l, p, c, Xp, Xc in self.joints:
            Fp, Fc = T[p] @ Xp, T[c] @ Xc
            gaps.append(np.linalg.norm(Fp[:3, 3] - Fc[:3, 3]))
            if kind == "REVOLUTE":
                # atan2 of |cross| and |dot|: acos near 1 turns the generator's float32 frames into a 0.03 deg floor
                a, b = Fp[:3, 0], Fc[:3, 0]
                axes.append(math.atan2(float(np.linalg.norm(np.cross(a, b))), abs(float(a @ b))))
        return np.array(gaps), np.array(axes)

    def joint_angles(self, T, indices):
        """Revolute coordinates (rotation of the child frame about the parent frame's x axis) [..., len(indices)]."""
        out = []
        for i in indices:
            _k, _l, p, c, Xp, Xc = self.joints[i]
            rel = tf_inv(T[..., p, :, :] @ Xp) @ (T[..., c, :, :] @ Xc)
            out.append(np.arctan2(rel[..., 2, 1] - rel[..., 1, 2], rel[..., 1, 1] + rel[..., 2, 2]))
        return np.stack(out, -1)

    def mount_angle(self, T):
        rel = tf_inv(self.T_mount_world) @ (T[..., self.mount_body, :, :] @ self.mount_frame)
        return np.arctan2(rel[..., 2, 1] - rel[..., 1, 2], rel[..., 1, 1] + rel[..., 2, 2])

    def fit(self, pos, q0=(0.0, 0.0), iters=8):
        """Gauss-Newton fit of (q_mount, theta) to body positions [B, 3]; returns (q, per-body error [m])."""
        q = np.array(q0, dtype=np.float64)
        h = 1e-7
        for _ in range(iters):
            qs = np.array([q, q + (h, 0), q + (0, h)])
            P = self.world_poses(qs[:, 0], qs[:, 1])[:, :, :3, 3]
            r = (P[0] - pos).ravel()
            J = np.stack([(P[1] - P[0]).ravel() / h, (P[2] - P[0]).ravel() / h], 1)
            dq = np.linalg.lstsq(J, -r, rcond=None)[0]
            q += dq
            if np.abs(dq).max() < 1e-12:
                break
        P = self.world_poses(q[:1], q[1:])[0, :, :3, 3]
        return q, np.linalg.norm(P - pos, axis=1)

    # ---- targets -----------------------------------------------------------------------------------------------
    def opening_target(self, t):
        """The example's (opening hinge, bearing) targets and rates at time ``t`` [s], with its resolution adapter."""
        a, da = self.motion(t)
        sp = self.sphere
        if sp.opening_slope > 1.001 * sp.reference_opening_slope:
            ref, slope = sp.reference_opening_slope, sp.opening_slope
            mag, rest = math.sqrt(1.0 + slope * slope), math.atan2(1.0, slope)
            g = np.cos(0.5 * a) + ref * np.sin(0.5 * a)
            dg = 0.5 * da * (-np.sin(0.5 * a) + ref * np.cos(0.5 * a))
            x = np.clip(g / mag, -1.0, 1.0)
            a2 = 2.0 * (np.arcsin(x) - rest)
            da = 2.0 * dg / mag / np.sqrt(np.maximum(1e-12, 1.0 - x * x))
            a = a2
        return a, da, 0.5 * a, 0.5 * da


def _vee(W):
    return 0.5 * np.stack([W[..., 2, 1] - W[..., 1, 2], W[..., 0, 2] - W[..., 2, 0], W[..., 1, 0] - W[..., 0, 1]], -1)


class FlowerDynamics:
    """Lagrange's equations of the flower in (q_mount, theta), with splined M(theta) and centre of mass."""

    def __init__(self, F: Flower, theta_range=(-0.9, 0.9), n=3601, h=1e-5, chunk=200):
        from scipy.interpolate import CubicSpline  # noqa: PLC0415

        self.F = F
        th = np.linspace(*theta_range, n)
        Ms, cs = [], []
        for i in range(0, n, chunk):
            t = th[i : i + chunk]
            z = np.zeros_like(t)
            P = [F.world_poses(z + dm, t + dt) for dm, dt in ((0, 0), (h, 0), (-h, 0), (0, h), (0, -h))]
            R0 = P[0][..., :3, :3]
            Iw = R0 @ F.body_inertia[None] @ np.swapaxes(R0, -1, -2)
            Jv = np.stack([(P[1] - P[2])[..., :3, 3], (P[3] - P[4])[..., :3, 3]], -1) / (2 * h)  # [T,B,3,2]
            Jw = np.stack(
                [
                    _vee((P[1] - P[2])[..., :3, :3] @ np.swapaxes(R0, -1, -2)),
                    _vee((P[3] - P[4])[..., :3, :3] @ np.swapaxes(R0, -1, -2)),
                ],
                -1,
            ) / (2 * h)
            m = F.body_mass[None, :, None, None]
            M = (m * np.swapaxes(Jv, -1, -2) @ Jv).sum(1) + (np.swapaxes(Jw, -1, -2) @ Iw @ Jw).sum(1)
            Ms.append(M)
            # Centre of mass in the bearing frame (rotates with q_mount): world = T_mw * Rx(q) * c_F.
            com = (F.body_mass[None, :, None] * P[0][..., :3, 3]).sum(1) / F.body_mass.sum()
            cs.append((com - F.T_mount_world[:3, 3]) @ F.T_mount_world[:3, :3])
        self.theta_grid = th
        M = np.concatenate(Ms)
        self.M = CubicSpline(th, M.reshape(n, 4))
        self.dM = self.M.derivative()
        self.cF = CubicSpline(th, np.concatenate(cs))
        self.dcF = self.cF.derivative()
        self.mass = float(F.body_mass.sum())
        self.ez_F = F.T_mount_world[:3, :3].T @ np.array([0.0, 0.0, 1.0])  # world up in the fixed bearing frame
        self.ke_open, self.kd_open, self.ke_mount, self.kd_mount = 300.0, 3.0, 600.0, 6.0
        self.gravity = GRAVITY

    def potential(self, q):
        Rq = axis_angle_matrix(np.array([1.0, 0.0, 0.0]), q[0])
        return self.mass * self.gravity * float(self.ez_F @ (Rq @ self.cF(q[1])))

    def rhs(self, t, y):
        qm, th, dqm, dth = y
        M = self.M(th).reshape(2, 2)
        dM = self.dM(th).reshape(2, 2)
        qd = np.array([dqm, dth])
        # Generalized gravity: -dV/dq.
        c, s = math.cos(qm), math.sin(qm)
        Rq = np.array(((1, 0, 0), (0, c, -s), (0, s, c)))
        dRq = np.array(((0, 0, 0), (0, -s, -c), (0, c, -s)))
        cF, dcF = self.cF(th), self.dcF(th)
        mg = self.mass * self.gravity
        Q = -mg * np.array([self.ez_F @ (dRq @ cF), self.ez_F @ (Rq @ dcF)])
        a, da, am, dam = self.F.opening_target(t)
        tau_open = self.ke_open * (a - 2.0 * th) + self.kd_open * (da - 2.0 * dth)
        Q[1] += 2.0 * tau_open
        Q[0] += self.ke_mount * (am - qm) + self.kd_mount * (dam - dqm)
        # Lagrange: M qdd + Mdot qd - 1/2 d/dq (qd' M qd) = Q; M depends on theta only.
        corr = dM @ qd * dth
        corr[1] -= 0.5 * qd @ dM @ qd
        qdd = np.linalg.solve(M, Q - corr)
        return np.array([dqm, dth, qdd[0], qdd[1]])

    def energy(self, y):
        M = self.M(y[1]).reshape(2, 2)
        qd = y[2:]
        return 0.5 * qd @ M @ qd + self.potential(y[:2])

    def integrate(self, duration, fps=60, rtol=1e-11, atol=1e-13, y0=None, t_eval=None):
        y0 = np.zeros(4) if y0 is None else y0
        t_eval = np.arange(round(duration * fps) + 1) / fps if t_eval is None else t_eval
        from scipy.integrate import solve_ivp  # noqa: PLC0415

        sol = solve_ivp(self.rhs, (0.0, t_eval[-1]), y0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
        assert sol.success, sol.message
        return sol.t, sol.y.T


def generate(path=REFERENCE, rtol: float = 1e-11, check: bool = False):
    """Integrate the reference breath and write it to ``path`` (t, q_mount, theta and their rates)."""
    F = Flower(RESOLUTION)
    t0 = time.perf_counter()
    D = FlowerDynamics(F)
    print(f"res {RESOLUTION}: tables built in {time.perf_counter() - t0:.1f} s; M(0) = {D.M(0.0).round(6)}")
    if check:
        res = F.closure_residual(0.2)
        print(f"  closed form at theta 0.2: pins off their rays {res[0]:.1e} m, worst joint gap {res[1]:.1e} m")
        # energy: drives off, gravity on, released from an off-balance pose -> total energy conserved
        gains = (D.ke_open, D.kd_open, D.ke_mount, D.kd_mount)
        D.ke_open = D.kd_open = D.ke_mount = D.kd_mount = 0.0
        target = F.opening_target
        F.opening_target = lambda t: (0.0, 0.0, 0.0, 0.0)
        _, Y = D.integrate(0.4, fps=200, y0=np.array([0.05, 0.1, 0.0, 0.0]))
        E = np.array([D.energy(y) for y in Y])
        print(f"  energy, drives off, 0.4 s: |dE| / (m g r) = {np.abs(E - E[0]).max() / (D.mass * GRAVITY * 0.5):.2e}")
        F.opening_target = target
        D.ke_open, D.kd_open, D.ke_mount, D.kd_mount = gains
        th = 0.123456
        Dd = FlowerDynamics(F, theta_range=(th - 1e-3, th + 1e-3), n=5)
        print(
            f"  M spline vs direct sum at theta {th}: {np.abs(D.M(th) - Dd.M(th)).max() / np.abs(Dd.M(th)).max():.2e}"
        )
        _, Ya = D.integrate(FRAMES / FPS, FPS, rtol=1e-9, atol=1e-11)
        _, Yb = D.integrate(FRAMES / FPS, FPS, rtol=1e-12, atol=1e-14)
        print(
            f"  rtol 1e-9 vs 1e-12: theta {np.degrees(np.abs(Ya[:, 1] - Yb[:, 1]).max()):.2e} deg, "
            f"q_mount {np.degrees(np.abs(Ya[:, 0] - Yb[:, 0]).max()):.2e} deg"
        )
    t, Y = D.integrate(FRAMES / FPS, FPS, rtol=rtol, atol=rtol * 1e-2)
    np.savez_compressed(path, t=t, q_mount=Y[:, 0], theta=Y[:, 1], dq_mount=Y[:, 2], dtheta=Y[:, 3])
    print(f"  wrote {path}: theta {math.degrees(Y[:, 1].min()):.2f} .. {math.degrees(Y[:, 1].max()):.2f} deg")


_FLOWER = None


def exact_positions(reference=REFERENCE) -> np.ndarray:
    """Body positions [frames + 1, bodies, 3] [m] of the reference; row k is the pose after k frames."""
    global _FLOWER
    if _FLOWER is None:
        _FLOWER = Flower(RESOLUTION)
    ref = np.load(reference)
    return _FLOWER.world_poses(ref["q_mount"], ref["theta"])[..., :3, 3]


def score(body_q_frames, reference=REFERENCE) -> dict:
    """Body-position error [mm] of a run (world 0's body_q after each step, [frames, bodies, 7]) against the reference."""
    exact = exact_positions(reference)
    n = min(len(body_q_frames), len(exact) - 1)
    err = np.linalg.norm(np.asarray(body_q_frames[:n], dtype=np.float64)[..., :3] - exact[1 : n + 1], axis=2)
    return dict(pos_max_mm=1e3 * float(err.max()), pos_mean_mm=1e3 * float(err.mean()), frames_scored=n)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="validate the closed form and the integration")
    ap.add_argument("--out", default=str(REFERENCE))
    args = ap.parse_args()
    generate(pathlib.Path(args.out), check=args.check)


if __name__ == "__main__":
    main()
