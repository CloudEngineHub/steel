# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Tier-H reference for the Hoberman sphere's *_scale presets (loop_hoberman_sphere/example.py --tier-h)
#
# The many-closure scaling study scores the one-hub sphere against a one-coordinate model of the scissor angle
# phi: every body pose follows from phi in closed form (Graph.analytic_body_q), the kinetic energy is
# m(phi) phidot^2 / 2 with m(phi) summed from the closed-form body velocities (central differences of the analytic
# poses, a cubic spline over a fine grid) and the model's float32 mass properties, and the drive adds
# Q = sum_j (ke (q_target_j - q_j) - kd qdot_j) dq_j/dphi. Each solver step's target is held from the step's start time
# (the example's sim.clock = "counter"), so the reference depends on the substep count. Lagrange's equation is
# integrated in float64 with SciPy's DOP853 (rtol 1e-10). This reproduces the study's original reference
# bitwise.
#
# Usage:
#     python shelf/05_looped_linkages/loop_hoberman_sphere/reference_tier_h.py          # writes reference_tier_h.npz
#     python shelf/05_looped_linkages/loop_hoberman_sphere/reference_tier_h.py --compare OTHER.npy  # no write
#
###########################################################################

from __future__ import annotations

import argparse
import importlib.util
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FPS = 50


def load_example():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("hoberman_example", HERE / "example.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def quat_to_mat(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def generate(substeps: int = 2, frames: int = 200, drive: str = "one", n: int = 1201, h: float = 1e-6, rtol=1e-10):
    """phi [rad] at frames 0..``frames`` (50 Hz) with each step's drive target held from the step's start."""
    from scipy.integrate import solve_ivp
    from scipy.interpolate import CubicSpline

    ex = load_example()
    P = ex.PARAMS
    G = ex.Graph(P)
    model, info = ex.build_model(G, drive)
    mass = model.body_mass.numpy().astype(np.float64)
    com = model.body_com.numpy().astype(np.float64)
    inertia = model.body_inertia.numpy().astype(np.float64)
    lo = math.radians(min(P.phi_min, P.phi_max)) - 0.05
    hi = math.radians(max(P.phi_min, P.phi_max)) + 0.05
    grid = np.linspace(lo, hi, n)
    m = np.zeros(n)
    for i, phi in enumerate(grid):
        Pp, Pm = G.analytic_body_q(phi + h), G.analytic_body_q(phi - h)
        Rp, Rm = quat_to_mat(Pp[:, 3:]), quat_to_mat(Pm[:, 3:])
        v = ((Pp[:, :3] + np.einsum("bij,bj->bi", Rp, com)) - (Pm[:, :3] + np.einsum("bij,bj->bi", Rm, com))) / (2 * h)
        W = (Rp - Rm) / (2 * h) @ np.swapaxes(0.5 * (Rp + Rm), -1, -2)
        w = 0.5 * np.stack([W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0], W[:, 1, 0] - W[:, 0, 1]], -1)
        R0 = 0.5 * (Rp + Rm)
        Iw = R0 @ inertia @ np.swapaxes(R0, -1, -2)
        m[i] = (mass * (v * v).sum(1)).sum() + np.einsum("bi,bij,bj->", w, Iw, w)
    m_s = CubicSpline(grid, m)
    dm_s = m_s.derivative()
    drives = info["drive"]
    q_s = CubicSpline(grid, np.array([[info["sign"][j] * G.joint_q_of_phi(j, p) for j in drives] for p in grid]))
    dq_s = q_s.derivative()
    q_closed = np.array([info["sign"][j] * G.joint_q_of_phi(j, math.radians(P.phi_max)) for j in drives])
    q_open = np.array([info["sign"][j] * G.joint_q_of_phi(j, math.radians(P.phi_min)) for j in drives])
    dt = 1.0 / (FPS * substeps)

    def rhs(t, y):
        phi, dphi = y
        ts = math.floor(t / dt + 1e-9) * dt  # the target of the step that contains t, set at the step's start
        s = 0.5 - 0.5 * math.cos(2 * math.pi * ts / P.period)
        dq = dq_s(phi)
        tau = P.ke * (q_closed + s * (q_open - q_closed) - q_s(phi)) - P.kd * dq * dphi
        return [dphi, (float(tau @ dq) - 0.5 * dm_s(phi) * dphi * dphi) / m_s(phi)]

    t_eval = np.arange(frames + 1) / FPS
    y0 = [math.radians(P.phi_max if P.start == "closed" else P.phi_min), 0.0]
    sol = solve_ivp(rhs, (0, t_eval[-1]), y0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=rtol * 1e-2, max_step=dt)
    assert sol.success, sol.message
    return sol.y[0]


def main():
    ap = argparse.ArgumentParser(description="write reference_tier_h.npz (the scaling study's tier-H reference)")
    ap.add_argument("--substeps", type=int, default=2)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--out", help="where to write (default: the shipped reference_tier_h.npz, unless --compare)")
    ap.add_argument("--compare", help="a .npy of phi or a reference .npz to compare with; writes only with --out")
    args = ap.parse_args()
    phi = generate(args.substeps, args.frames)
    if args.compare:
        other = np.load(args.compare)
        other = other["phi"] if args.compare.endswith(".npz") else other
        print(f"max |phi - {args.compare}| = {np.abs(phi - other).max():.3e} rad")
        if args.out is None:
            return
    if args.out is None:
        args.out = str(HERE / "reference_tier_h.npz")
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        phi=phi,
        substeps=np.int64(args.substeps),
        clock=np.str_("counter"),
        drive=np.str_("one"),
        fps=np.int64(FPS),
        source=np.str_(
            "reference_tier_h.py: 1-coordinate Lagrange model of phi, DOP853 rtol 1e-10, step-start targets"
        ),
    )
    lo, hi = math.degrees(phi.min()), math.degrees(phi.max())
    print(f"wrote {args.out}: phi {lo:.2f}..{hi:.2f} deg over {len(phi)} frames")


if __name__ == "__main__":
    main()
