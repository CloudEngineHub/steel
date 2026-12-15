# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Float64 ground truth for loop_hoberman_throw: the Hoberman sphere integrated in its 7 true coordinates.

Writes reference_throw.npz / reference_drop.npz, the compact references example.py scores against. NumPy only.

The sphere has one internal degree of freedom, so its configuration is the mechanism frame (origin p, rotation R)
plus the scissor angle phi; every body pose is a closed-form function of phi. The reference needs no loop-closure
constraint: the 240 joints are exact by construction.

Dynamics (Kane's method). With nu = (v_o, omega, phi_dot), each body's COM velocity and angular velocity are
G_b(q) nu. Projecting every body's Newton-Euler equation onto the 7 directions gives M(q) nu_dot + b(q, nu) = Q,
M = sum G_b^T diag(m_b, I_b) G_b, b = sum G_b^T [m_b (kappa_v - g); I_b kappa_w + w_b x I_b w_b], kappa = G_dot nu.
Q holds the hub drives: a PD on each driven connector -> A joint, q_j = theta_A(phi), mapped by dq_j/dphi.

Contact. Hard unilateral contact with Coulomb friction (restitution 0) on the 30 connector spheres and both tips of
every bar arm, Moreau time stepping: nu_free = nu + h M^-1 (Q - b), then impulses solve the frictional contact NCP
on the Delassus matrix J M^-1 J^T, then a semi-implicit position update. Rigid multi-point frictional contact is
statically indeterminate (the drop lands on 10 tips against 7 coordinates), so every row gets the same relative
compliance R = c diag(W) (``--compliance``, stiffness growing as h shrinks), which makes the solution unique: an
exact stick solve, then semismooth Newton on the Alart-Curnier function, Jacobi and Gauss-Seidel as fallbacks.
Penetration is corrected with a small Baumgarte term; gaps below ``--margin`` enter speculatively.

Per frame the compact file keeps what the check reads: the mechanism COM [m], its velocity [m/s], the mean
scissor angle phi [rad] and the lowest contact-sphere clearance [m].

Both shipped files are this script's output at dt = 1.25e-5 s (converged: 12.5 vs 25 us agree to 0.07 mm at 1 s),
made with the two commands below. An earlier throw reference made with the plain (not equal-compliance) contact solve
differed from it by up to 13 mm/s in the first-bounce COM velocity (frames 20-25) and drifted apart in the later
rolling (a polyhedron rolling on a plane is sensitive to every impact); the check scores only the first bounce.

Usage (a few minutes each on one CPU core)::

    python ground_truth.py --scenario throw --dt 1.25e-5
    python ground_truth.py --scenario drop --fps 200 --duration 1.2 --dt 1.25e-5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

# ------------------------------------------------------------------------------------------------------------- geometry

KIND_CONNECTOR, KIND_A, KIND_B = 0, 1, 2


def ring_nodes(n: int, a: float, phi: float):
    """Hub, outer and inner node positions of one ring in its plane (2D), for scissor angle ``phi`` [rad]."""
    al = 2.0 * math.pi / n
    s, c = math.sin(al / 2), math.cos(al / 2)
    rho = a * math.cos(phi / 2) / s
    d = a * math.sin(phi / 2)  # half of the U-V diagonal
    k = np.arange(n)
    th = k * al
    H = rho * np.stack([np.cos(th), np.sin(th)], axis=1)
    dm = np.stack([np.cos(th + al / 2), np.sin(th + al / 2)], axis=1)
    U = (rho * c + d) * dm
    V = (rho * c - d) * dm
    return H, U, V, rho


def bar_rotation(n: int, a: float, phi: float) -> tuple[float, float]:
    """In-plane angle [rad] of the right arm of A_0 (towards U_0) and of B_0 (towards V_0)."""
    H, U, V, _ = ring_nodes(n, a, phi)
    return (
        math.atan2(U[0, 1] - H[0, 1], U[0, 0] - H[0, 0]),
        math.atan2(V[0, 1] - H[0, 1], V[0, 0] - H[0, 0]),
    )


def icosidodecahedron_rings():
    """Six great circles (unit normal, ordered unit hub directions, global vertex ids) of an icosidodecahedron."""
    g = (1 + 5**0.5) / 2
    ico = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            ico += [(0, s1, s2 * g), (s1, s2 * g, 0), (s2 * g, 0, s1)]
    ico = np.array(ico, dtype=float)
    ico /= np.linalg.norm(ico, axis=1, keepdims=True)
    verts = []
    for i in range(12):
        for j in range(i + 1, 12):
            if abs(np.dot(ico[i], ico[j]) - 1 / 5**0.5) < 1e-6:  # icosahedron edge
                m = ico[i] + ico[j]
                verts.append(m / np.linalg.norm(m))
    verts = np.array(verts)
    assert len(verts) == 30
    axes = [
        ico[i]
        for i in range(12)
        if all(np.dot(ico[i], x) < 1 - 1e-6 for x in ico[:i]) and all(np.dot(ico[i], -x) < 1 - 1e-6 for x in ico[:i])
    ]
    rings = []
    for nrm in axes[:6]:
        ids = [i for i in range(30) if abs(np.dot(verts[i], nrm)) < 1e-6]
        assert len(ids) == 10, len(ids)
        u = verts[ids[0]]
        v = np.cross(nrm, u)
        ids.sort(key=lambda i: (math.atan2(np.dot(verts[i], v), np.dot(verts[i], u)) + 1e-9) % (2 * math.pi))
        u = verts[ids[0]]  # the reference vertex must be hub 0 after sorting
        v = np.cross(nrm, u)
        rings.append((nrm, u, v, ids))
    return verts, rings


def skew(w: np.ndarray) -> np.ndarray:
    """Cross-product matrices of vectors ``w`` [..., 3] -> [..., 3, 3]."""
    z = np.zeros(w.shape[:-1])
    return np.stack(
        [
            np.stack([z, -w[..., 2], w[..., 1]], -1),
            np.stack([w[..., 2], z, -w[..., 0]], -1),
            np.stack([-w[..., 1], w[..., 0], z], -1),
        ],
        -2,
    )


def rotvec_to_matrix(w: np.ndarray) -> np.ndarray:
    """Rodrigues: rotation matrix of rotation vector ``w`` [3]."""
    t = float(np.linalg.norm(w))
    K = skew(w)
    if t < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + math.sin(t) / t * K + (1 - math.cos(t)) / t**2 * (K @ K)


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Rotation matrices [..., 3, 3] -> quaternions (x, y, z, w) [..., 4], w >= 0."""
    R = np.asarray(R, float)
    tr = np.trace(R, axis1=-2, axis2=-1)
    q = np.empty(R.shape[:-2] + (4,))
    w = np.sqrt(np.maximum(0.0, 1 + tr)) / 2
    x = np.sqrt(np.maximum(0.0, 1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2])) / 2
    y = np.sqrt(np.maximum(0.0, 1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2])) / 2
    z = np.sqrt(np.maximum(0.0, 1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2])) / 2
    q[..., 0] = np.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    q[..., 1] = np.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    q[..., 2] = np.copysign(z, R[..., 1, 0] - R[..., 0, 1])
    q[..., 3] = w
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


class HobermanSphere:
    """Bodies, joints and contact spheres of the sphere built at scissor angle ``phi0`` [rad]."""

    n = 10

    def __init__(self, arm: float = 0.05, phi0: float = math.radians(90.0), bar_radius=0.0025, connector_radius=0.005):
        self.a, self.phi0 = arm, phi0
        self.bar_radius, self.connector_radius = bar_radius, connector_radius
        n, a = self.n, arm
        al = 2 * math.pi / n
        verts, rings = icosidodecahedron_rings()
        self.verts = verts
        rho0 = a * math.cos(phi0 / 2) / math.sin(al / 2)
        H2, U2, V2, _ = ring_nodes(n, a, phi0)
        self.kind, self.pos0, self.R0, self.arms = [], [], [], []
        self.hub_k, self.ring_of, self.dir = [], [], []
        self.joints = []  # dict(p, c, point, R, kind) in the mechanism frame at phi0
        for i in range(30):
            self._body(KIND_CONNECTOR, rho0 * verts[i], np.eye(3), [], -1, -1, verts[i])
        self.ring_frames = []
        self.ring_bodies = []
        for r, (nrm, u, v, ids) in enumerate(rings):
            R = np.column_stack([u, v, nrm])
            self.ring_frames.append(R)
            to3 = lambda p2, u=u, v=v: p2[0] * u + p2[1] * v
            H = [to3(p) for p in H2]
            U = [to3(p) for p in U2]
            V = [to3(p) for p in V2]
            A, B = [], []
            for k in range(n):
                arms_a = [R.T @ (U[k] - H[k]), R.T @ (V[(k - 1) % n] - H[k])]
                arms_b = [R.T @ (V[k] - H[k]), R.T @ (U[(k - 1) % n] - H[k])]
                A.append(self._body(KIND_A, H[k], R, arms_a, k, r, None))
                B.append(self._body(KIND_B, H[k], R, arms_b, k, r, None))
            self.ring_bodies.append((A, B))
            for k in range(n):
                c = ids[k]
                self.joints.append({"p": c, "c": A[k], "point": H[k], "R": R, "kind": "hub"})
                self.joints.append({"p": c, "c": B[k], "point": H[k], "R": R, "kind": "hub"})
                self.joints.append({"p": A[k], "c": B[(k + 1) % n], "point": U[k], "R": R, "kind": "outer"})
                self.joints.append({"p": B[k], "c": A[(k + 1) % n], "point": V[k], "R": R, "kind": "inner"})
        self.kind = np.array(self.kind)
        self.pos0 = np.array(self.pos0)
        self.R0 = np.array(self.R0)
        self.hub_k = np.array(self.hub_k)
        self.ring_of = np.array(self.ring_of)
        self.body_count = len(self.kind)
        self._ring_R = np.array([self.ring_frames[r] if r >= 0 else np.eye(3) for r in self.ring_of])
        self._conn_dir = np.array([d if d is not None else np.zeros(3) for d in self.dir])
        # Scissor pairs (A_k, B_k) and the local right-arm vectors used to measure phi from body poses.
        self.scissors = [
            (A[k], B[k], self.arms[A[k]][0], self.arms[B[k]][0]) for A, B in self.ring_bodies for k in range(n)
        ]
        # Contact spheres (body, local centre, radius): the 30 connectors and both tips of every bar arm (each outer
        # and inner node is the tip of two capsules on different bars, as the simulators collide them). The arm ends
        # at the hub lie inside the larger connector sphere and never touch first.
        sph = [(i, np.zeros(3), connector_radius) for i in range(30)]
        for A, B in self.ring_bodies:
            for k in range(n):
                sph += [(A[k], self.arms[A[k]][0], bar_radius), (A[k], self.arms[A[k]][1], bar_radius)]
                sph += [(B[k], self.arms[B[k]][0], bar_radius), (B[k], self.arms[B[k]][1], bar_radius)]
        self.sphere_body = np.array([s[0] for s in sph])
        self.sphere_local = np.array([s[1] for s in sph])
        self.sphere_radius = np.array([s[2] for s in sph])
        # Drives: every connector -> A-bar hub joint (60), as P32 --drive all.
        self.driven = [j for j, J in enumerate(self.joints) if J["kind"] == "hub" and self.kind[J["c"]] == KIND_A]

    def _body(self, kind, pos, R, arms, k, r, d):
        self.kind.append(kind)
        self.pos0.append(np.asarray(pos, float))
        self.R0.append(np.asarray(R, float))
        self.arms.append([np.asarray(x, float) for x in arms])
        self.hub_k.append(k)
        self.ring_of.append(r)
        self.dir.append(d)
        return len(self.kind) - 1

    # ------------------------------------------------------------------ closed-form kinematics in phi

    def rho(self, phi):
        return self.a * math.cos(phi / 2) / math.sin(math.pi / self.n)

    def bar_angles(self, phi) -> tuple[float, float]:
        """Rotation [rad] of every A bar and every B bar about its ring normal relative to the build pose."""
        pa, pb = bar_rotation(self.n, self.a, phi)
        pa0, pb0 = bar_rotation(self.n, self.a, self.phi0)
        return pa - pa0, pb - pb0

    def body_pose(self, phi: float):
        """Body origins [B, 3] and rotations [B, 3, 3] in the mechanism frame at scissor angle ``phi`` [rad]."""
        rho = self.rho(phi)
        al = 2 * math.pi / self.n
        da, db = self.bar_angles(phi)
        k = np.maximum(self.hub_k, 0)
        Rr = self._ring_R
        hub = rho * (np.cos(k * al)[:, None] * Rr[:, :, 0] + np.sin(k * al)[:, None] * Rr[:, :, 1])
        pos = np.where((self.kind == KIND_CONNECTOR)[:, None], rho * self._conn_dir, hub)
        d = np.where(self.kind == KIND_A, da, np.where(self.kind == KIND_B, db, 0.0))
        c, s = np.cos(d), np.sin(d)
        Rz = np.zeros((self.body_count, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        R = Rr @ Rz
        return pos, R

    def driven_q(self, phi: float) -> float:
        """Coordinate [rad] of every driven connector -> A joint (all equal by symmetry), zero at phi0."""
        return self.bar_angles(phi)[0]

    def measure_phi(self, pos, R):
        """Scissor angle [rad] at every hub from body rotations (world or mechanism frame)."""
        sa = np.array([s[0] for s in self.scissors])
        sb = np.array([s[1] for s in self.scissors])
        va = np.einsum("bij,bj->bi", R[sa], np.array([s[2] for s in self.scissors]))
        vb = np.einsum("bij,bj->bi", R[sb], np.array([s[3] for s in self.scissors]))
        c = np.sum(va * vb, 1) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1))
        return np.arccos(np.clip(c, -1, 1))

    def joint_gaps(self, pos, R):
        """Anchor gap [m] and hinge-axis misalignment [rad] of every joint from body poses."""
        jp = np.array([J["p"] for J in self.joints])
        jc = np.array([J["c"] for J in self.joints])
        ap = np.einsum("bji,bj->bi", self.R0[jp], np.array([J["point"] for J in self.joints]) - self.pos0[jp])
        ac = np.einsum("bji,bj->bi", self.R0[jc], np.array([J["point"] for J in self.joints]) - self.pos0[jc])
        ax = np.array([J["R"][:, 2] for J in self.joints])
        xp = np.einsum("bji,bj->bi", self.R0[jp], ax)
        xc = np.einsum("bji,bj->bi", self.R0[jc], ax)
        pa = pos[jp] + np.einsum("bij,bj->bi", R[jp], ap)
        pb = pos[jc] + np.einsum("bij,bj->bi", R[jc], ac)
        wa = np.einsum("bij,bj->bi", R[jp], xp)
        wb = np.einsum("bij,bj->bi", R[jc], xc)
        return np.linalg.norm(pa - pb, axis=1), np.arccos(np.clip(np.sum(wa * wb, 1), -1, 1))

    def sphere_centres(self, pos, R):
        return pos[self.sphere_body] + np.einsum("bij,bj->bi", R[self.sphere_body], self.sphere_local)


def mass_properties(G: HobermanSphere, density: float):
    """Per-body mass [kg], local COM [m] and inertia about the COM in the body frame [kg m^2].

    Connectors are solid spheres; every bar arm is a solid capsule from the body origin to the arm tip (Newton's
    ``compute_inertia_capsule``: cylinder of the arm length plus two hemispherical caps).
    """
    B = G.body_count
    mass, com, inertia = np.zeros(B), np.zeros((B, 3)), np.zeros((B, 3, 3))
    for b in range(B):
        parts = []  # (m, centre, inertia about centre in body frame)
        if G.kind[b] == KIND_CONNECTOR:
            r = G.connector_radius
            m = density * 4.0 / 3.0 * math.pi * r**3
            parts.append((m, np.zeros(3), 0.4 * m * r * r * np.eye(3)))
        else:
            r = G.bar_radius
            for arm in G.arms[b]:
                L = float(np.linalg.norm(arm))
                ms = density * 4.0 / 3.0 * math.pi * r**3
                mc = density * math.pi * r * r * L
                Ia = mc * (0.25 * r * r + L * L / 12.0) + ms * (0.4 * r * r + 0.375 * r * L + 0.25 * L * L)
                Ib = (0.5 * mc + 0.4 * ms) * r * r
                z = arm / L
                Iloc = Ia * (np.eye(3) - np.outer(z, z)) + Ib * np.outer(z, z)
                parts.append((ms + mc, arm / 2, Iloc))
        m = sum(p[0] for p in parts)
        c = sum(p[0] * p[1] for p in parts) / m
        I = np.zeros((3, 3))
        for mp, cp, Ip in parts:
            d = cp - c
            I += Ip + mp * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        mass[b], com[b], inertia[b] = m, c, I
    return mass, com, inertia


def throw_state(G: HobermanSphere, mass, com, height, rotvec, v_com, omega):
    """Initial pose and velocity of a throw with the mechanism at its build angle phi0 and phi_dot = 0.

    Args:
        height: Clearance of the lowest contact sphere above the ground (z = 0) [m].
        rotvec: Initial orientation of the mechanism frame as a rotation vector [rad].
        v_com: Initial velocity of the mechanism's centre of mass [m/s].
        omega: Initial angular velocity [rad/s], world frame.

    Returns:
        dict with the mechanism frame origin ``p`` [m], rotation ``R``, origin velocity ``v_o`` [m/s], ``omega``, and
        per-body world origins, rotations, COM velocities and angular velocities (Newton's body twist convention).
    """
    R = rotvec_to_matrix(np.asarray(rotvec, float))
    pos0, R0 = G.body_pose(G.phi0)
    c = G.sphere_centres(pos0, R0) @ R.T
    p = np.array([0.0, 0.0, height - np.min(c[:, 2] - G.sphere_radius)])
    r_com = pos0 + np.einsum("bij,bj->bi", R0, com)  # body COMs in the mechanism frame
    c_mech = (mass[:, None] * r_com).sum(0) / mass.sum()
    omega = np.asarray(omega, float)
    v_o = np.asarray(v_com, float) - np.cross(omega, R @ c_mech)
    body_pos = p + pos0 @ R.T
    body_R = R @ R0
    body_v = v_o + np.cross(omega, r_com @ R.T)
    body_w = np.tile(omega, (G.body_count, 1))
    return {
        "p": p,
        "R": R,
        "v_o": v_o,
        "omega": omega,
        "body_pos": body_pos,
        "body_R": body_R,
        "body_v": body_v,
        "body_w": body_w,
    }


def face_down_rotvec(d: np.ndarray) -> np.ndarray:
    """Rotation vector [rad] that turns the unit direction ``d`` (mechanism frame) to point straight down (-z)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    down = np.array([0.0, 0.0, -1.0])
    ax = np.cross(d, down)
    s, c = np.linalg.norm(ax), float(np.dot(d, down))
    if s < 1e-12:
        return np.zeros(3) if c > 0 else np.array([math.pi, 0.0, 0.0])
    return ax / s * math.atan2(s, c)


# ----------------------------------------------------------------------------------------------------------- reference


def add_throw_args(ap: argparse.ArgumentParser):
    """Scenario arguments shared by the reference and the simulator runner."""
    ap.add_argument("--arm", type=float, default=0.05, help="arm length a [m] (hub to end of a bar)")
    ap.add_argument("--phi0", type=float, default=90.0, help="scissor angle held by the drives [deg]")
    ap.add_argument("--bar-radius", type=float, default=0.0025)
    ap.add_argument("--connector-radius", type=float, default=0.005)
    ap.add_argument("--density", type=float, default=1200.0, help="[kg/m^3]")
    ap.add_argument("--ke", type=float, default=0.5, help="drive stiffness per driven hub joint [N m/rad]")
    ap.add_argument("--kd", type=float, default=0.005, help="drive damping per driven hub joint [N m s/rad]")
    ap.add_argument("--mu", type=float, default=0.5, help="friction coefficient (bars, connectors and ground)")
    ap.add_argument(
        "--scenario",
        choices=["throw", "drop"],
        default="throw",
        help="throw: --rotvec/--v0/--w0 as given; drop: pentagon of outer nodes (5-fold axis) down, at rest",
    )
    ap.add_argument("--height", type=float, default=0.3, help="initial clearance of the lowest point [m]")
    ap.add_argument("--rotvec", type=float, nargs=3, default=[0.3, -0.5, 0.2], help="initial orientation [rad]")
    ap.add_argument("--v0", type=float, nargs=3, default=[1.5, 0.0, 1.0], help="initial COM velocity [m/s]")
    ap.add_argument("--w0", type=float, nargs=3, default=[0.0, 6.0, 2.0], help="initial angular velocity [rad/s]")
    ap.add_argument("--duration", type=float, default=3.0, help="[s]")
    ap.add_argument("--fps", type=int, default=50)


def resolve_scenario(args):
    """Apply the ``drop`` preset: a 5-fold axis straight down (five outer nodes land together), zero velocity."""
    if args.scenario == "drop":
        args.rotvec = face_down_rotvec(icosidodecahedron_rings()[1][0][0]).tolist()
        args.v0 = [0.0, 0.0, 0.0]
        args.w0 = [0.0, 0.0, 0.0]
    return args


def make_sphere(args) -> HobermanSphere:
    return HobermanSphere(
        arm=args.arm, phi0=math.radians(args.phi0), bar_radius=args.bar_radius, connector_radius=args.connector_radius
    )


class ReducedHoberman:
    """Equations of motion of the Hoberman sphere in (p, R, phi)."""

    def __init__(self, G: HobermanSphere, mass, com, inertia, ke, kd, mu, g=9.81):
        self.G, self.m, self.c, self.I = G, mass, com, inertia
        self.ke, self.kd, self.mu = ke, kd, mu
        self.g = np.array([0.0, 0.0, -g])
        pos0, _ = G.body_pose(G.phi0)
        self.e = pos0 / G.rho(G.phi0)  # body origin = rho(phi) * e_b
        self.nrm = np.where((G.kind == KIND_CONNECTOR)[:, None], 0.0, G._ring_R[:, :, 2])
        self.isA = (G.kind == KIND_A).astype(float)
        self.isB = (G.kind == KIND_B).astype(float)
        self.n_drive = len(G.driven)
        self.sin_n = math.sin(math.pi / G.n)

    def theta_derivs(self, phi):
        """theta_A, theta_B and their first two derivatives in phi (4th-order central differences)."""
        h = 1e-4
        f = np.array([self.G.bar_angles(phi + k * h) for k in (-2, -1, 0, 1, 2)])  # [5, 2]
        f = f - f[2]
        f = (f + math.pi) % (2 * math.pi) - math.pi + self.G.bar_angles(phi)
        d1 = (f[0] - 8 * f[1] + 8 * f[3] - f[4]) / (12 * h)
        d2 = (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * h * h)
        return f[2], d1, d2

    def kinematics(self, phi):
        G = self.G
        pos0, R0 = G.body_pose(phi)
        a = G.a
        rho1 = -a * math.sin(phi / 2) / (2 * self.sin_n)
        rho2 = -a * math.cos(phi / 2) / (4 * self.sin_n)
        th, th1, th2 = self.theta_derivs(phi)
        t1 = self.isA * th1[0] + self.isB * th1[1]
        t2 = self.isA * th2[0] + self.isB * th2[1]
        w = self.nrm * t1[:, None]
        w1 = self.nrm * t2[:, None]
        return {"pos0": pos0, "R0": R0, "rho1": rho1, "rho2": rho2, "w": w, "w1": w1, "thA": th[0], "thA1": th1[0]}

    def dynamics(self, R, phi, nu):
        """Mass matrix [7, 7], generalized force minus bias [7], and kinematics for the contact rows."""
        k = self.kinematics(phi)
        _v_o, om, phid = nu[:3], nu[3:6], nu[6]
        s = np.einsum("bij,bj->bi", k["R0"], self.c)
        r = k["pos0"] + s
        r1 = k["rho1"] * self.e + np.cross(k["w"], s)
        r2 = k["rho2"] * self.e + np.cross(k["w1"], s) + np.cross(k["w"], np.cross(k["w"], s))
        Rr, Rr1, Rr2 = r @ R.T, r1 @ R.T, r2 @ R.T
        Rw, Rw1 = k["w"] @ R.T, k["w1"] @ R.T
        B = len(self.m)
        Gv = np.zeros((B, 3, 7))
        Gv[:, :, 0:3] = np.eye(3)
        Gv[:, :, 3:6] = -skew(Rr)
        Gv[:, :, 6] = Rr1
        Gw = np.zeros((B, 3, 7))
        Gw[:, :, 3:6] = np.eye(3)
        Gw[:, :, 6] = Rw
        Rb = R @ k["R0"]
        Iw = Rb @ self.I @ np.transpose(Rb, (0, 2, 1))
        M = np.einsum("b,bik,bil->kl", self.m, Gv, Gv) + np.einsum("bik,bij,bjl->kl", Gw, Iw, Gw)
        wb = om + Rw * phid
        kv = np.cross(om, np.cross(om, Rr)) + 2 * np.cross(om, Rr1) * phid + Rr2 * phid**2
        kw = np.cross(om, Rw) * phid + Rw1 * phid**2
        fv = self.m[:, None] * (kv - self.g)
        fw = np.einsum("bij,bj->bi", Iw, kw) + np.cross(wb, np.einsum("bij,bj->bi", Iw, wb))
        rhs = -(np.einsum("bik,bi->k", Gv, fv) + np.einsum("bik,bi->k", Gw, fw))
        tau = -self.ke * k["thA"] - self.kd * k["thA1"] * phid  # every driven joint: q = theta_A(phi)
        rhs[6] += self.n_drive * tau * k["thA1"]
        return M, rhs, k

    def contact_rows(self, p, R, k, margin):
        """Gap [m] and 3x7 Jacobian (normal z, tangents x, y) of every contact sphere within ``margin``."""
        G = self.G
        b, loc, rad = G.sphere_body, G.sphere_local, G.sphere_radius
        Rl = np.einsum("bij,bj->bi", k["R0"][b], loc)
        y = k["pos0"][b] + Rl
        x = p + y @ R.T
        gap = x[:, 2] - rad
        idx = np.flatnonzero(gap < margin)
        if len(idx) == 0:
            return idx, gap[idx], None
        y1 = k["rho1"] * self.e[b[idx]] + np.cross(k["w"][b[idx]], Rl[idx])
        zr = np.zeros((len(idx), 3))
        zr[:, 2] = rad[idx]
        arm = y[idx] @ R.T - zr  # contact point relative to the frame origin
        Rw = k["w"][b[idx]] @ R.T
        J = np.zeros((len(idx), 3, 7))
        J[:, :, 0:3] = np.eye(3)
        J[:, :, 3:6] = -skew(arm)
        J[:, :, 6] = y1 @ R.T + np.cross(Rw, -zr)
        J = J[:, [2, 0, 1], :]  # rows: normal, tangent x, tangent y
        return idx, gap[idx], J


def stick_solve(W, b, target, mu, lam, max_drops=8):
    """Exact solve when the active contacts all stick: active-set linear solve of W lam = t - b.

    Contacts whose normal impulse comes out negative are dropped (they separate) and the solve repeated. Accepted
    only if every remaining contact is inside its friction cone; then the motion is the unique NCP solution.
    """
    n = len(target)
    active = np.ones(n, bool)
    for _ in range(max_drops):
        rows = np.flatnonzero(np.repeat(active, 3))
        if len(rows) == 0:
            break
        t3 = np.zeros(3 * n)
        t3[0::3] = target
        x = np.linalg.solve(W[np.ix_(rows, rows)], (t3 - b)[rows])  # W includes the compliance: nonsingular
        full = np.zeros(3 * n)
        full[rows] = x
        ln = full[0::3]
        neg = active & (ln < 0)
        if neg.any():
            active &= ~neg
            continue
        lt = np.hypot(full[1::3], full[2::3])
        if np.any(lt > mu * ln * (1 + 1e-9) + 1e-15):
            return False
        v = W @ full + b
        if np.any(v[0::3][~active] < target[~active] - 1e-12):  # a dropped contact would penetrate
            return False
        lam[:] = full
        return True
    if not active.any() and np.all(b[0::3] >= target):  # everything separates
        lam[:] = 0.0
        return True
    return False


def disk_solve(Wt: np.ndarray, c: np.ndarray, radius: float) -> np.ndarray:
    """argmin 1/2 x^T Wt x + c^T x over |x| <= radius (exact Coulomb friction for a fixed normal impulse).

    On the boundary the KKT condition is (Wt + kappa I) x = -c with kappa >= 0, so the tangential velocity
    Wt x + c = -kappa x opposes the impulse (maximal dissipation); kappa is found by bisection on |x(kappa)|.
    """
    x = -np.linalg.solve(Wt, c)
    if x @ x <= radius * radius:
        return x
    if radius <= 0.0:
        return np.zeros(2)
    ev, Q = np.linalg.eigh(Wt)
    cq = Q.T @ c
    norm = lambda k: math.hypot(cq[0] / (ev[0] + k), cq[1] / (ev[1] + k))
    lo, hi = 0.0, max(1e-30, float(np.linalg.norm(c)) / radius)
    while norm(hi) > radius:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if norm(mid) > radius:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    k = hi
    return -(Q @ (cq / (ev + k)))


def project_disks(lam: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Normal impulses onto [0, inf), tangential pairs onto disks of the given radii (Euclidean projection)."""
    out = lam.copy()
    out[0::3] = np.maximum(0.0, lam[0::3])
    t = np.stack([lam[1::3], lam[2::3]], 1)
    nt = np.linalg.norm(t, axis=1)
    scale = np.where(nt > radius, radius / np.maximum(nt, 1e-300), 1.0)
    out[1::3], out[2::3] = t[:, 0] * scale, t[:, 1] * scale
    return out


def jacobi_contacts(W, b, target, mu, lam, MinvJT, nu_scale, tol=1e-12, max_outer=400, max_inner=50000, reg=1e-6):
    """Permutation-invariant Coulomb solve: accelerated projected gradient on the fixed-normal (Tresca) problem
    min 1/2 lam^T W lam + lam^T (b - t) over {lam_n >= 0, |lam_t| <= mu lam_n_prev}, then an outer fixed point on
    the normal impulses. Every contact is treated alike, so a symmetric problem started from symmetric impulses
    keeps a symmetric solution; the fixed point satisfies the Coulomb conditions with maximal dissipation.
    """
    n = len(target)
    t3 = np.zeros(3 * n)
    t3[0::3] = target
    q = b - t3
    # a tiny Tikhonov term makes each fixed-normal problem strictly convex (unique impulses, the min-norm split)
    Wr = W + reg * float(np.mean(np.diag(W))) * np.eye(3 * n)
    L = float(np.linalg.eigvalsh(Wr).max())
    a = 1.0 / L
    sweeps = 0
    radius = mu * np.maximum(lam[0::3], 0.0)
    for _ in range(max_outer):
        x, y, tk = lam.copy(), lam.copy(), 1.0
        for _ in range(max_inner):
            g = Wr @ y + q
            x_new = project_disks(y - a * g, radius)
            if (x_new - x) @ g > 0:  # gradient restart
                y, tk = x.copy(), 1.0
                continue
            t_new = 0.5 * (1 + math.sqrt(1 + 4 * tk * tk))
            y = x_new + (tk - 1) / t_new * (x_new - x)
            sweeps += 1
            x, tk = x_new, t_new
            # optimality: projected-gradient (natural map) residual, in contact-velocity units
            res = L * np.abs(x - project_disks(x - a * (Wr @ x + q), radius)).max()
            if res <= tol * nu_scale:
                break
        lam[:] = x
        new_radius = mu * np.maximum(lam[0::3], 0.0)
        if np.abs(new_radius - radius).max() <= 1e-10 * max(1e-12, float(new_radius.max())):
            break
        radius = 0.5 * (radius + new_radius)  # damped outer fixed point on the friction radii
    return sweeps


def newton_contacts(W, b, target, mu, lam, tol=1e-13, max_iter=200):
    """Semismooth Newton on the Alart-Curnier function of the Coulomb contact NCP v = W lam + b (W nonsingular).

    Per contact, with rho = 1 / W_nn: tau_n = lam_n - rho (v_n - t), tau_t = lam_t - rho v_t,
    r_n = lam_n - max(0, tau_n), r_t = lam_t - proj_{|.| <= mu max(0, tau_n)}(tau_t). r = 0 is exactly Coulomb's
    law with maximal dissipation. Treats every contact alike (no ordering), converges quadratically.
    Returns the iteration count, or -1 if it did not converge.
    """
    n = len(target)
    rho = 1.0 / np.diag(W)[0::3]

    def residual(x):
        v = W @ x + b
        r = np.empty_like(x)
        Jr = np.zeros((3 * n, 3 * n))
        for i in range(n):
            i3 = 3 * i
            ri = rho[i]
            tn = x[i3] - ri * (v[i3] - target[i])
            tt = x[i3 + 1 : i3 + 3] - ri * v[i3 + 1 : i3 + 3]
            dtn = -ri * W[i3]
            dtn[i3] += 1.0
            dtt = -ri * W[i3 + 1 : i3 + 3]
            dtt[0, i3 + 1] += 1.0
            dtt[1, i3 + 2] += 1.0
            if tn > 0:
                r[i3] = x[i3] - tn
                Jr[i3] = -dtn
                Jr[i3, i3] += 1.0
            else:
                r[i3] = x[i3]
                Jr[i3, i3] = 1.0
            rad = mu * max(0.0, tn)
            nt = math.hypot(tt[0], tt[1])
            if nt <= rad:
                r[i3 + 1 : i3 + 3] = x[i3 + 1 : i3 + 3] - tt
                Jr[i3 + 1 : i3 + 3] = -dtt
            else:
                u = tt / nt
                r[i3 + 1 : i3 + 3] = x[i3 + 1 : i3 + 3] - rad * u
                Jr[i3 + 1 : i3 + 3] = -(rad / nt) * (np.eye(2) - np.outer(u, u)) @ dtt
                if tn > 0:
                    Jr[i3 + 1 : i3 + 3] -= mu * np.outer(u, dtn)
            Jr[i3 + 1, i3 + 1] += 1.0
            Jr[i3 + 2, i3 + 2] += 1.0
        return r, Jr

    x = lam.copy()
    r, Jr = residual(x)
    f = 0.5 * r @ r
    scale = max(1e-12, float(np.abs(rho * target).max()), float(np.abs(x).max()))
    for it in range(max_iter):
        if np.abs(r).max() <= tol * scale:
            lam[:] = x
            return it
        try:
            dx = -np.linalg.solve(Jr, r)
        except np.linalg.LinAlgError:
            dx = -np.linalg.lstsq(Jr, r, rcond=None)[0]
        step = 1.0
        while True:  # backtracking on the merit 1/2 |r|^2
            xn = x + step * dx
            rn, Jn = residual(xn)
            fn = 0.5 * rn @ rn
            if fn <= (1 - 1e-4 * step) * f or step < 1e-10:
                break
            step *= 0.5
        x, r, Jr, f = xn, rn, Jn, fn
    return -1


def solve_contacts(W, b, target, mu, lam, MinvJT, nu_scale, compliance=0.02, tol=1e-12, max_sweeps=20000):
    """Frictional contact NCP v = (W + R) lam + b, 3 rows per contact, solved in place.

    R = compliance * diag(W) is an equal relative compliance on every row. Rigid contact on several points is
    statically indeterminate (15 rows against 7 DOF), and with friction the motion then depends on the impulse
    split; R selects the equal-compliance split and makes the solution unique and independent of row order. Its
    stiffness ~ 1 / (compliance W h^2) grows as h shrinks, so the reference still converges to rigid contact.
    Exact stick solve first, then the permutation-invariant projected-gradient solve (several contacts) or
    Gauss-Seidel with the exact friction-disk step (one contact).
    """
    n = len(target)
    W = W + compliance * np.diag(np.diag(W))
    if stick_solve(W, b, target, mu, lam):
        return 0
    it = newton_contacts(W, b, target, mu, lam)
    if it >= 0:
        return it
    if n > 1:
        return jacobi_contacts(W, b, target, mu, lam, MinvJT, nu_scale, reg=0.0)
    v = W @ lam + b
    Wt = [W[3 * i + 1 : 3 * i + 3, 3 * i + 1 : 3 * i + 3] for i in range(n)]
    Wn = [W[3 * i, 3 * i] for i in range(n)]
    cols = [W[:, 3 * i : 3 * i + 3] for i in range(n)]
    for sweep in range(max_sweeps):
        lam_old = lam.copy()
        for i in range(n):
            i3 = 3 * i
            ln = max(0.0, lam[i3] - (v[i3] - target[i]) / Wn[i])
            # normal first, then the exact friction-disk subproblem for that normal impulse
            v[i3 + 1 : i3 + 3] += W[i3 + 1 : i3 + 3, i3] * (ln - lam[i3])
            lt = disk_solve(Wt[i], v[i3 + 1 : i3 + 3] - Wt[i] @ lam[i3 + 1 : i3 + 3], mu * ln)
            v[i3 + 1 : i3 + 3] -= W[i3 + 1 : i3 + 3, i3] * (ln - lam[i3])
            d = np.array([ln - lam[i3], lt[0] - lam[i3 + 1], lt[1] - lam[i3 + 2]])
            if d.any():
                lam[i3 : i3 + 3] += d
                v += cols[i] @ d
        if np.abs(MinvJT @ (lam - lam_old)).max() <= tol * nu_scale:
            return sweep + 1
    return max_sweeps


def main():
    ap = argparse.ArgumentParser(description="Float64 reference: thrown or dropped Hoberman sphere in reduced coordinates.")
    add_throw_args(ap)
    ap.add_argument("--dt", type=float, default=1e-4, help="time step [s]")
    ap.add_argument("--margin", type=float, default=0.005, help="speculative contact margin [m]")
    ap.add_argument("--baumgarte", type=float, default=0.1, help="penetration correction per step (fraction)")
    ap.add_argument(
        "--compliance",
        type=float,
        default=0.02,
        help="equal relative contact compliance R = c diag(W) that makes multi-point frictional contact unique",
    )
    ap.add_argument("--no-gravity", action="store_true", help="zero gravity (self-check: E and L conserved)")
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--label", default=None, help="output name (default reference_<scenario>)")
    args = ap.parse_args()
    args.label = args.label or f"reference_{args.scenario}"
    resolve_scenario(args)

    G = make_sphere(args)
    mass, com, inertia = mass_properties(G, args.density)
    sim = ReducedHoberman(G, mass, com, inertia, args.ke, args.kd, args.mu, g=0.0 if args.no_gravity else 9.81)
    st = throw_state(G, mass, com, args.height, args.rotvec, args.v0, args.w0)
    p, R, phi = st["p"].copy(), st["R"].copy(), G.phi0
    nu = np.concatenate([st["v_o"], st["omega"], [0.0]])
    h = args.dt
    steps_per_frame = round(1.0 / (args.fps * h))
    assert abs(steps_per_frame * h * args.fps - 1) < 1e-9, "dt must divide the frame period"
    frames = round(args.duration * args.fps)
    lam_prev = {}
    rec = {k: [] for k in ("t", "p", "R", "phi", "nu", "com", "vcom", "L", "E", "ke", "contacts", "min_gap", "sweeps")}
    M_total = mass.sum()
    t0 = time.perf_counter()
    max_sweeps_seen = 0

    def record(t, M, k):
        r_com = k["pos0"] + np.einsum("bij,bj->bi", k["R0"], com)
        xb = p + r_com @ R.T
        c = (mass[:, None] * xb).sum(0) / M_total
        # momentum and energy from the body twists G_b nu
        Rr1 = (k["rho1"] * sim.e + np.cross(k["w"], np.einsum("bij,bj->bi", k["R0"], com))) @ R.T
        vb = nu[:3] + np.cross(nu[3:6], r_com @ R.T) + Rr1 * nu[6]
        wb = nu[3:6] + (k["w"] @ R.T) * nu[6]
        Rb = R @ k["R0"]
        Iw = Rb @ inertia @ np.transpose(Rb, (0, 2, 1))
        L = (mass[:, None] * np.cross(xb - c, vb)).sum(0) + np.einsum("bij,bj->i", Iw, wb)
        kin = 0.5 * nu @ M @ nu
        pe = M_total * (-sim.g) @ c + 0.5 * sim.n_drive * args.ke * k["thA"] ** 2
        cen = p + (k["pos0"][G.sphere_body] + np.einsum("bij,bj->bi", k["R0"][G.sphere_body], G.sphere_local)) @ R.T
        rec["t"].append(t)
        rec["p"].append(p.copy())
        rec["R"].append(R.copy())
        rec["phi"].append(phi)
        rec["nu"].append(nu.copy())
        rec["com"].append(c)
        rec["vcom"].append((mass[:, None] * vb).sum(0) / M_total)
        rec["L"].append(L)
        rec["E"].append(kin + pe)
        rec["ke"].append(kin)
        rec["min_gap"].append(float(np.min(cen[:, 2] - G.sphere_radius)))

    M, rhs, k = sim.dynamics(R, phi, nu)
    record(0.0, M, k)
    rec["contacts"].append(0)
    rec["sweeps"].append(0)
    for f in range(frames):
        ncon_frame, sweeps_frame = 0, 0
        for _ in range(steps_per_frame):
            M, rhs, k = sim.dynamics(R, phi, nu)
            Minv = np.linalg.inv(M)
            nu_f = nu + h * (Minv @ rhs)
            idx, gap, J = sim.contact_rows(p, R, k, args.margin)
            if len(idx):
                Jf = J.reshape(-1, 7)
                W = Jf @ Minv @ Jf.T
                bvec = Jf @ nu_f
                target = np.where(gap > 0, -gap / h, -args.baumgarte * gap / h)
                lam = np.concatenate([lam_prev.get(int(i), np.zeros(3)) for i in idx])
                MinvJT = Minv @ Jf.T
                sw = solve_contacts(
                    W, bvec, target, args.mu, lam, MinvJT, max(1e-3, float(np.abs(nu_f).max())), args.compliance
                )
                max_sweeps_seen = max(max_sweeps_seen, sw)
                sweeps_frame = max(sweeps_frame, sw)
                nu = nu_f + MinvJT @ lam
                lam_prev = {int(i): lam[3 * j : 3 * j + 3].copy() for j, i in enumerate(idx)}
                ncon_frame = max(ncon_frame, int(np.sum(lam[0::3] > 0)))
            else:
                nu = nu_f
                lam_prev = {}
            p = p + h * nu[:3]
            R = rotvec_to_matrix(h * nu[3:6]) @ R
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt
            phi = phi + h * nu[6]
        M, rhs, k = sim.dynamics(R, phi, nu)
        record((f + 1) / args.fps, M, k)
        rec["contacts"].append(ncon_frame)
        rec["sweeps"].append(sweeps_frame)
        if (f + 1) % args.fps == 0 or f == frames - 1:
            print(
                f"  t {(f + 1) / args.fps:5.2f} s  com {np.round(rec['com'][-1], 4)}  phi {math.degrees(phi):7.3f}  "
                f"E {rec['E'][-1]:.5f} J  |L| {np.linalg.norm(rec['L'][-1]):.3e}  contacts {ncon_frame}  "
                f"min gap {1e3 * rec['min_gap'][-1]:.3f} mm  max sweeps {max_sweeps_seen}  wall {time.perf_counter() - t0:.0f} s",
                flush=True,
            )
    os.makedirs(args.out_dir, exist_ok=True)
    out = {k: np.asarray(v) for k, v in rec.items()}
    keep = {k: v for k, v in vars(args).items() if k not in ("out_dir", "label")}
    np.savez_compressed(
        os.path.join(args.out_dir, f"{args.label}.npz"),
        fps=np.int64(args.fps),
        com=out["com"].astype(np.float64),
        phi=out["phi"].astype(np.float64),
        min_gap=out["min_gap"].astype(np.float64),
        vcom=out["vcom"].astype(np.float64),
        args=json.dumps(keep),
        source=f"ground_truth.py (Kane's-method 7-coordinate float64 reference), dt {h} s",
    )
    print(
        "SUMMARY "
        + json.dumps({"dt": h, "frames": frames, "com_end": out["com"][-1].tolist(), "min_gap_mm": float(1e3 * out["min_gap"].min()),
                          "max_sweeps": max_sweeps_seen, "wall_s": time.perf_counter() - t0}),
        flush=True,
    )  # fmt: skip


if __name__ == "__main__":
    main()
