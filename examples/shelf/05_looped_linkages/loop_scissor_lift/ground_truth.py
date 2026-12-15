# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Ground truth for the scissor lift (loop_scissor_lift/example.py): writes reference.npz
#
# A float64 maximal-coordinate DAE of the same mechanism, sharing no code with the solvers under test: every body is a
# free Newton-Euler rigid body (position, quaternion, linear and angular velocity, 14 x 13 states), and every joint,
# tree or loop closure alike, is a set of constraint rows (a revolute pin: 3 point rows + 2 axis rows; a prismatic
# slide: 3 orientation rows + 2 lateral rows; the chassis weld: 3 point + 3 orientation rows). The multipliers come
# from a least-squares solve of J M^-1 J^T lambda = rhs each evaluation, with Baumgarte stabilization (omega 20 1/s,
# critically damped) against drift. The ram is the example's PD drive, f = ke (q* - q) + kd (qd* - qd) along its axis,
# with the example's minimum-jerk target sampled continuously. SciPy's DOP853 at rtol 1e-9, atol 1e-11; frames at
# 120 fps, frame k at t = k / 120 s (frame 0 is the build pose, frame k is after k calls of Example.step()).
#
# Body masses, COMs and inertias come from the example's shapes through Newton's builder (finalized on the CPU), the
# float32 values the simulated model has. The ram's preload makes the stowed pose a static equilibrium: the
# platform's initial vertical acceleration is linear in it, so two evaluations solve for it.
#
# Results (2026-12-09, many-closure scaling study, scissor lift scene): 8,111 right-hand-side evaluations (5.5 min);
# preload 3.839 mm; the reference's own loop gaps stay below 2e-9 mm; rtol 1e-10 agrees within 5e-8 mm in every body
# origin; MuJoCo C in float64 (reduced coordinates, CONNECT equalities) at 200 steps per frame within 0.07 mm. The
# ram holds 76.8 kN at rest (15.7x the payload's weight), 97.3 kN at most; the middle pins carry up to 116.7 kN.
# Run again in the shelf's environment (numpy 2.5.4, scipy 1.18.1; 8,426 evaluations, 18 s on one CPU core),
# this script reproduces the shipped reference.npz within 4e-8 mm in every body origin and 4e-12 in the platform
# quaternion (adaptive step choices differ in the last bits between numpy builds).
#
# Usage (CPU only; from examples/):
#     python shelf/05_looped_linkages/loop_scissor_lift/ground_truth.py            # write reference.npz
#     python shelf/05_looped_linkages/loop_scissor_lift/ground_truth.py --out FILE --rtol 1e-10
#
###########################################################################

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
GRAVITY = np.array([0.0, 0.0, -9.81])
FPS = 120


def quat_to_mat(q) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _perp_basis(axis):
    axis = axis / np.linalg.norm(axis)
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(axis, helper)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(axis, t1)


class ReferenceModel:
    """Constraint rows and the ram drive of the mechanism at its build pose (every body starts unrotated).

    ``coms`` are the bodies' centres of mass in world coordinates at the build pose (the reference integrates COMs),
    ``targets(t)`` gives the ram target position [m] and rate [m/s].
    """

    def __init__(self, mech, mass, inertia, coms, targets, omega=20.0, zeta=1.0):
        self.mech, self.targets = mech, targets
        self.n = len(mech.bodies)
        self.mass, self.inertia, self.coms = mass, inertia, coms
        self.w, self.z = omega, zeta
        self.rows = []  # (kind, parent, child, data); parent -1 is the world
        for j in mech.joints:
            a, b = j.parent, j.child
            pa0 = coms[a] if a >= 0 else np.zeros(3)
            sa, sb = j.anchor - pa0, j.anchor - coms[b]
            if j.kind in ("revolute", "fixed"):
                self.rows.append(("point", a, b, (sa, sb)))
            if j.kind == "revolute":
                t1, t2 = _perp_basis(j.axis)
                u = j.axis / np.linalg.norm(j.axis)
                for t in (t1, t2):
                    self.rows.append(("perp", a, b, (t, u)))
            if j.kind in ("fixed", "prismatic"):
                ex, ey, ez = np.eye(3)
                for e, u in ((ex, ey), (ey, ez), (ez, ex)):
                    self.rows.append(("perp", a, b, (e, u)))
            if j.kind == "prismatic":
                t1, t2 = _perp_basis(j.axis)
                for t in (t1, t2):
                    self.rows.append(("lateral", a, b, (sa, sb, t)))
        self.m = sum(3 if k == "point" else 1 for k, *_ in self.rows)
        ram = next(j for j in mech.joints if j.ke or j.kd)
        self.drive = dict(
            a=ram.parent,
            b=ram.child,
            ke=ram.ke,
            kd=ram.kd,
            axis=ram.axis / np.linalg.norm(ram.axis),
            sa=ram.anchor - coms[ram.parent],
            sb=ram.anchor - coms[ram.child],
        )

    # state layout: p (n,3) COM | q (n,4 xyzw) | v (n,3) | w (n,3), world frame
    def initial_state(self) -> np.ndarray:
        q = np.tile([0.0, 0.0, 0.0, 1.0], (self.n, 1))
        return np.concatenate([self.coms.ravel(), q.ravel(), np.zeros(3 * self.n), np.zeros(3 * self.n)])

    def unpack(self, y):
        n = self.n
        p = y[: 3 * n].reshape(n, 3)
        q = y[3 * n : 7 * n].reshape(n, 4)
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        v = y[7 * n : 10 * n].reshape(n, 3)
        w = y[10 * n :].reshape(n, 3)
        return p, q, v, w

    def _body(self, i, p, rot, v, w):
        if i < 0:
            return np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3)
        return p[i], rot[i], v[i], w[i]

    def constraints(self, p, rot, v, w):
        """Jacobian (m, 6n), position error phi (m), velocity-product term kappa (m)."""
        J = np.zeros((self.m, 6 * self.n))
        phi = np.zeros(self.m)
        kap = np.zeros(self.m)
        r = 0
        for kind, a, b, data in self.rows:
            pa, ra, va, wa = self._body(a, p, rot, v, w)
            pb, rb, vb, wb = self._body(b, p, rot, v, w)
            if kind == "point":
                sa, sb = data
                xa, xb = ra @ sa, rb @ sb
                phi[r : r + 3] = pa + xa - pb - xb
                kap[r : r + 3] = _cross(wa, _cross(wa, xa)) - _cross(wb, _cross(wb, xb))
                if a >= 0:
                    J[r : r + 3, 6 * a : 6 * a + 3] = np.eye(3)
                    J[r : r + 3, 6 * a + 3 : 6 * a + 6] = -_skew(xa)
                J[r : r + 3, 6 * b : 6 * b + 3] = -np.eye(3)
                J[r : r + 3, 6 * b + 3 : 6 * b + 6] = _skew(xb)
                r += 3
            elif kind == "perp":
                e0, u0 = data
                e, u = ra @ e0, rb @ u0
                exu = _cross(e, u)
                phi[r] = e @ u
                dexu = _cross(_cross(wa, e), u) + _cross(e, _cross(wb, u))
                kap[r] = dexu @ (wa - wb)
                if a >= 0:
                    J[r, 6 * a + 3 : 6 * a + 6] = exu
                J[r, 6 * b + 3 : 6 * b + 6] = -exu
                r += 1
            else:  # lateral
                sa, sb, t0 = data
                xa, xb, t = ra @ sa, rb @ sb, ra @ t0
                d = pb + xb - pa - xa
                dd = vb + _cross(wb, xb) - va - _cross(wa, xa)
                phi[r] = d @ t
                kap[r] = (
                    (_cross(wb, _cross(wb, xb)) - _cross(wa, _cross(wa, xa))) @ t
                    + 2.0 * dd @ _cross(wa, t)
                    + d @ _cross(wa, _cross(wa, t))
                )
                if a >= 0:
                    J[r, 6 * a : 6 * a + 3] = -t
                    J[r, 6 * a + 3 : 6 * a + 6] = -_cross(xa, t) + _cross(t, d)
                J[r, 6 * b : 6 * b + 3] = t
                J[r, 6 * b + 3 : 6 * b + 6] = _cross(xb, t)
                r += 1
        return J, phi, kap

    def ram_coord(self, p, rot, v, w):
        """Ram coordinate [m], rate [m/s], world axis and the child's anchor point."""
        d = self.drive
        pa, ra, va, wa = self._body(d["a"], p, rot, v, w)
        pb, rb, vb, wb = self._body(d["b"], p, rot, v, w)
        axis_w = ra @ d["axis"]
        xa, xb = ra @ d["sa"], rb @ d["sb"]
        dvec = pb + xb - pa - xa
        rate = (vb + _cross(wb, xb) - va - _cross(wa, xa)) @ axis_w + dvec @ _cross(wa, axis_w)
        return dvec @ axis_w, rate, axis_w, pb + xb

    def rhs(self, t, y):
        p, q, v, w = self.unpack(y)
        rot = np.array([quat_to_mat(qq) for qq in q])
        n = self.n
        f = np.zeros((n, 6))
        iw = np.einsum("nij,njk,nlk->nil", rot, self.inertia, rot)
        f[:, :3] = self.mass[:, None] * GRAVITY
        f[:, 3:] = -np.cross(w, np.einsum("nij,nj->ni", iw, w))
        q_star, qd_star = self.targets(t)
        d = self.drive
        qq, qr, axis_w, x_child = self.ram_coord(p, rot, v, w)
        u = d["ke"] * (q_star - qq) + d["kd"] * (qd_star - qr)
        f[d["b"], :3] += u * axis_w
        f[d["b"], 3:] += _cross(x_child - p[d["b"]], u * axis_w)
        if d["a"] >= 0:
            f[d["a"], :3] -= u * axis_w
            f[d["a"], 3:] -= _cross(x_child - p[d["a"]], u * axis_w)
        iw_inv = np.linalg.inv(iw)
        minv_f = np.concatenate(
            [f[:, :3] / self.mass[:, None], np.einsum("nij,nj->ni", iw_inv, f[:, 3:])], axis=1
        ).ravel()
        J, phi, kap = self.constraints(p, rot, v, w)
        vel = np.concatenate([v, w], axis=1).ravel()
        minv_diag = np.zeros((6 * n, 6 * n))
        for i in range(n):
            minv_diag[6 * i : 6 * i + 3, 6 * i : 6 * i + 3] = np.eye(3) / self.mass[i]
            minv_diag[6 * i + 3 : 6 * i + 6, 6 * i + 3 : 6 * i + 6] = iw_inv[i]
        a_mat = J @ minv_diag @ J.T
        b = -kap - 2.0 * self.z * self.w * (J @ vel) - self.w * self.w * phi - J @ minv_f
        lam = np.linalg.lstsq(a_mat, b, rcond=1e-12)[0]
        acc = (minv_f + minv_diag @ (J.T @ lam)).reshape(n, 6)
        qdot = np.zeros((n, 4))
        for i in range(n):
            wx, wy, wz = w[i]
            x, yq, z, s = q[i]
            # world-frame angular velocity: qdot = 1/2 [w, 0] (x) q
            qdot[i] = 0.5 * np.array(
                [
                    s * wx + wy * z - wz * yq,
                    s * wy + wz * x - wx * z,
                    s * wz + wx * yq - wy * x,
                    -(x * wx + yq * wy + z * wz),
                ]
            )
        return np.concatenate([v.ravel(), qdot.ravel(), acc[:, :3].ravel(), acc[:, 3:].ravel()])


def mass_properties(mech):
    """Mass [kg], COM in the body frame [m] and inertia about the COM [kg m^2] of every body, as the model has them."""
    import warp as wp  # noqa: PLC0415

    import example  # noqa: PLC0415

    wp.config.quiet = True
    with wp.ScopedDevice("cpu"):
        model, _, _ = example.build_model(mech, 1)
    return (
        model.body_mass.numpy().astype(np.float64),
        model.body_com.numpy().astype(np.float64),
        model.body_inertia.numpy().astype(np.float64),
    )


def main():
    ap = argparse.ArgumentParser(description="Write the scissor lift's float64 reference (reference.npz).")
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-11)
    ap.add_argument("--omega", type=float, default=20.0, help="Baumgarte omega of the DAE stabilization [1/s]")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "reference.npz")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parents[2]))  # examples/, for `common`
    import example  # noqa: PLC0415

    from scipy.integrate import solve_ivp  # noqa: PLC0415

    mech = example.build_mech()
    mass, com, inertia = mass_properties(mech)
    coms = np.array([b.pos for b in mech.bodies]) + com
    iplat = [b.name for b in mech.bodies].index("platform")

    def model_with(preload):
        def targets(t):
            s, ds = example.stroke(t)
            return preload + s, ds

        return ReferenceModel(mech, mass, inertia, coms, targets, omega=a.omega)

    def acc_z(preload):
        rm = model_with(preload)
        return rm.rhs(0.0, rm.initial_state())[7 * rm.n + 3 * iplat + 2]

    a0, a1 = acc_z(0.0), acc_z(1e-3)
    preload = -a0 * 1e-3 / (a1 - a0)
    rm = model_with(preload)
    nf = int(round(example.DURATION * FPS))
    t_eval = np.arange(nf + 1) / FPS
    t0 = time.perf_counter()
    sol = solve_ivp(
        rm.rhs, (0.0, example.DURATION), rm.initial_state(), method="DOP853", t_eval=t_eval, rtol=a.rtol, atol=a.atol
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    pos, plat_q = [], []
    for k in range(sol.y.shape[1]):
        p, q, _, _ = rm.unpack(sol.y[:, k])
        rot = np.array([quat_to_mat(qq) for qq in q])
        pos.append(p - np.einsum("nij,nj->ni", rot, com))  # body origins, as body_q reports them
        plat_q.append(q[iplat].copy())
    np.savez_compressed(
        a.out,
        t=t_eval,
        body_pos=np.array(pos),
        platform_quat=np.array(plat_q),
        body_names=np.array([b.name for b in mech.bodies]),
        preload=preload,
        fps=np.int64(FPS),
    )
    info = dict(preload_m=preload, nfev=int(sol.nfev), wall_s=round(time.perf_counter() - t0, 1), out=str(a.out))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
