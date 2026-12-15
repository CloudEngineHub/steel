# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Make reference.npz: the suspension's 4 s drive in float64 MuJoCo C, the trajectory the example is checked against.

    python shelf/06_looped_linkages_contacts/loop_suspension/reference.py [--n 800] [--out FILE]

Runs on the CPU (no GPU needed), from examples/. The model is the one SolverMuJoCo builds from the example's
Newton model (same bodies, inertias, joints, the 6 BALL closures as CONNECT equalities, the same drives as
actuators, the same ellipsoid tyres on the same plane and capsule bumps), stepped with mujoco.mj_step in float64
with MuJoCo's own collision: contact active on penetration (margin 0, 5 mm detection gap), elliptic cone,
contacts and equalities stiff (solref time constant 2 dt, damping ratio 1, solimp 0.99-0.9999), Newton solver to a
tolerance of 1e-12, implicitfast. The drive targets are the example's, taken at the end of each step.

Contact here is MuJoCo's soft contact made very stiff (time constant 21 us at n = 800), not an exact rigid-contact
solution, so the contact-dependent metrics are measured against this converged run. Convergence (the study's
largest difference over the 481 frames, both wheels, against n = 800): dt x4 0.026 mm wheel centre, 0.0005 deg
camber, 0.0035 deg toe; dt / 2 0.013 mm, 0.0003 deg, 0.0048 deg; pyramidal cone (another friction law) 0.026 mm,
0.0003 deg, 0.0105 deg. The floor is set by the scrubbing tyre's stick / slip, not by dt, and lies far below the
check's bounds (1 mm, 0.05 deg, 0.05 deg). Its own closure gap peaks at 4e-5 mm, its penetration at 0.0004 mm.

Saved, float64 at 120 frames/s (frame 0 = the build pose): wheel_pos (481, 2, 3) wheel body origins [m] and
upright_quat (481, 2, 4) upright orientations (xyzw), left then right; info (JSON).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))  # examples/, for common.*

import example as E
import newton


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=800, help="steps per frame (dt = 1 / (120 n))")
    ap.add_argument("--out", type=Path, default=HERE / "reference.npz")
    args = ap.parse_args()
    import mujoco

    wp.config.quiet = True
    dt = 1.0 / (E.FPS * args.n)
    with wp.ScopedDevice("cpu"):
        # the example's model at the study's 10 mm gap; the reference sets its own contact gap below
        model, _, _, mech = E.build_model(1, 0.01, visuals=False, device="cpu")
        solver = newton.solvers.SolverMuJoCo(model, use_mujoco_cpu=True, njmax=200, nconmax=40)
        mm = solver.mj_model
        m2n = np.asarray(solver.mjc_body_to_newton.numpy()).reshape(-1)
    mm.opt.timestep = dt
    mm.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    mm.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    mm.opt.impratio = 1.0
    mm.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    mm.opt.iterations = 200
    mm.opt.ls_iterations = 100
    mm.opt.tolerance = 1e-12
    mm.opt.noslip_iterations = 0
    mm.eq_solref[:] = (2.0 * dt, 1.0)
    mm.eq_solimp[:, :3] = (0.99, 0.9999, 0.001)
    mm.geom_solref[:] = (2.0 * dt, 1.0)
    mm.geom_solimp[:, :3] = (0.99, 0.9999, 0.001)
    mm.geom_margin[:] = 0.0  # contact active when the shapes overlap
    mm.geom_gap[:] = 0.005  # detection buffer
    md = mujoco.MjData(mm)
    mujoco.mj_forward(mm, md)
    nb = len(mech.bodies)
    n2m = np.zeros(nb, dtype=int)
    for mb, nbi in enumerate(m2n):
        if nbi >= 0:
            n2m[nbi] = mb
    acts = []  # (joint name, "pos" | "vel") per actuator
    for i in range(mm.nu):
        name = mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, int(mm.actuator_trnid[i, 0]))
        acts.append((name, "pos" if mm.actuator_biasprm[i, 1] != 0 else "vel"))

    def ctrl_at(t):
        tg = {"chassis_x": E.chassis_x(t), "rack": E.rack_y(t)}
        c = np.zeros(mm.nu)
        for i, (name, kind) in enumerate(acts):
            if name in tg:
                c[i] = tg[name][0] if kind == "pos" else tg[name][1]
            elif name.endswith("_coil_slide"):
                c[i] = E.COIL_REST if kind == "pos" else 0.0
            else:
                raise KeyError(name)
        return c

    frames = round(E.DURATION * E.FPS)
    pos = np.zeros((frames + 1, nb, 3))
    quat = np.zeros((frames + 1, nb, 4))
    ncon = np.zeros(frames + 1, dtype=int)

    def record(f):
        pos[f] = md.xpos[n2m]
        q = md.xquat[n2m]
        quat[f] = np.concatenate([q[:, 1:], q[:, :1]], axis=1)  # wxyz -> xyzw
        ncon[f] = md.ncon

    record(0)
    start = time.perf_counter()
    for k in range(frames * args.n):
        md.ctrl[:] = ctrl_at((k + 1) * dt)
        mujoco.mj_step(mm, md)
        if (k + 1) % args.n == 0:
            record((k + 1) // args.n)
    assert np.isfinite(pos).all() and np.isfinite(quat).all(), "the reference went non-finite"
    wheels, ups = list(mech.wheels), list(mech.uprights)
    rec = np.concatenate([pos, quat], -1)[:, None]
    pen = np.stack([E.tyre_penetration(rec[:, :, w], c) for w, c in zip(wheels, E.tyre_centres(), strict=True)])
    gaps = []
    for j in (j for j in mech.joints if j.cut):
        pa = pos[:, j.parent] + E._qrot(quat[:, j.parent], j.anchor - mech.bodies[j.parent].pos)
        pc = pos[:, j.child] + E._qrot(quat[:, j.child], j.anchor - mech.bodies[j.child].pos)
        gaps.append(np.linalg.norm(pa - pc, axis=-1))
    info = {
        "source": "MuJoCo C float64, implicitfast, elliptic cone, Newton solver tol 1e-12, solref 2 dt, solimp 0.99-0.9999",
        "mujoco": mujoco.__version__,
        "n": args.n,
        "dt": dt,
        "fps": E.FPS,
        "frames": frames,
        "wall_s": round(time.perf_counter() - start, 2),
        "gap_max_mm": float(np.max(gaps) * 1e3),
        "pen_max_mm": float(pen.max() * 1e3),
        "contacts_min": int(ncon[1:].min()),
        "contacts_max": int(ncon.max()),
    }
    np.savez_compressed(args.out, wheel_pos=pos[:, wheels], upright_quat=quat[:, ups], info=json.dumps(info))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
