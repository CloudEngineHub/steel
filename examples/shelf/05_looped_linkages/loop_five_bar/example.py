# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Five-bar
#
# A planar five-bar arm: two driven cranks on a fixed base and two distal links that meet at the end-effector pin.
# The cranks sweep the end-effector into the symmetric stretched pose (both legs almost straight, the bottom of the
# workspace) and back, then into a one-sided stretch (leg 1 almost straight, the end-effector out to the right) and
# back. Near those poses the end-effector Jacobian collapses and the reflected inertia grows. Leg 1 and the pin are
# in the tree; the revolute knee of leg 2 closes the loop (5 rows, 3 of them redundant in the plane). 2 DOF.
#
# The geometry is common/loop_mechanisms.py's five_bar mechanism; the motion, the gravity preload and the 120 fps
# frame are the parallel-platform study's, and check scores the end-effector pin and every body against its float64
# reference (reference.npz, a maximal-coordinate DAE integrated with DOP853 at rtol 1e-10). reference.npz is a frozen
# output of the study's DAE; the generator is not included, so it cannot be regenerated from this repository.
#
# Command: python -m shelf run loop_five_bar --world-count 16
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

A1, A2 = np.array([-0.08, 0.0, 0.6]), np.array([0.08, 0.0, 0.6])  # [m] crank pivots on the base
L1, L2 = 0.15, 0.25  # [m] crank and distal link lengths
PHI0 = (math.radians(225.0), math.radians(-45.0))  # in-plane crank angles atan2(z, x) at the start pose A
STRETCH_DEG = 0.3  # the knee angle short of straight at the stretched crank targets [deg]
T_SIDE_DEG = -60.0  # direction a1 -> pin at the one-sided stretch, in-plane angle [deg]
SEGMENTS = [(0.25, 1.25, "A", "S"), (1.50, 2.50, "S", "A"), (2.50, 3.50, "A", "T"), (3.75, 4.75, "T", "A")]  # [s]


def unit_xz(phi: float) -> np.ndarray:
    return np.array([math.cos(phi), 0.0, math.sin(phi)])


def pin_position(phi1: float, phi2: float) -> tuple[np.ndarray, np.ndarray]:
    """Knee of leg 1 and the end-effector pin [m] for in-plane crank angles [rad] (the lower assembly mode)."""
    b1, b2 = A1 + L1 * unit_xz(phi1), A2 + L1 * unit_xz(phi2)
    return b1, LM.circle_intersection_xz(b1, L2, b2, L2, "low")


def knee_deg(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    """Angle [deg] between the crank (a -> b) and the distal link (b -> p): 0 = the leg is straight."""
    u, v = b - a, p - b
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))))))


def bisect(f, lo: float, hi: float) -> float:
    flo = f(lo)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm * flo > 0:
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def crank_poses() -> dict[str, tuple[float, float]]:
    """In-plane crank angles [rad] of the start pose A and the stretched poses S (symmetric) and T (one-sided)."""
    # S: both legs straight toward (0, 0, zs); back both cranks off (mirrored) until each knee is STRETCH_DEG bent
    zs = A1[2] - math.sqrt((L1 + L2) ** 2 - A1[0] ** 2)
    phi1s = math.atan2(zs - A1[2], -A1[0]) % (2 * math.pi)
    x = bisect(lambda x: knee_deg(A1, *pin_position(x, math.pi - x)) - STRETCH_DEG, PHI0[0], phi1s)
    # T: leg 1 straight toward T_SIDE_DEG; crank 2 from leg 2's inverse kinematics (working mode as at A), then back
    # crank 1 off until its knee is STRETCH_DEG bent with crank 2 held
    d = A1 + (L1 + L2) * unit_xz(math.radians(T_SIDE_DEG)) - A2
    r = float(np.linalg.norm(d))
    phi2t = math.atan2(d[2], d[0]) + math.acos((L1 * L1 + r * r - L2 * L2) / (2 * L1 * r))
    phi1t = bisect(
        lambda y: knee_deg(A1, *pin_position(y, phi2t)) - STRETCH_DEG, PHI0[0], math.radians(T_SIDE_DEG) % (2 * math.pi)
    )
    return {"A": PHI0, "S": (x, math.pi - x), "T": (phi1t, phi2t)}


POSES = crank_poses()
KNEE1_A, PIN_A = pin_position(*PHI0)
PIN_LOCAL = tuple(float(x) for x in 0.5 * (PIN_A - KNEE1_A))  # [m] the pin from the distal_1 COM (rod midpoint)


def crank_command(t: float) -> tuple[np.ndarray, np.ndarray]:
    """Crank joint positions [rad] and rates [rad/s] at ``t``: minimum-jerk segments in crank space between the
    poses; the joint axes are +y, so q = -(phi - phi0)."""
    cur = POSES["A"]
    for t0, t1, a, b in SEGMENTS:
        if t < t0:
            return -(np.array(cur) - PHI0), np.zeros(2)
        if t <= t1:
            s = min(max((t - t0) / (t1 - t0), 0.0), 1.0)
            pa, pb = np.array(POSES[a]), np.array(POSES[b])
            phi = pa + s**3 * (10 - 15 * s + 6 * s * s) * (pb - pa)
            return -(phi - PHI0), -30 * s * s * (1 - s) ** 2 / (t1 - t0) * (pb - pa)
        cur = POSES[b]
    return -(np.array(cur) - PHI0), np.zeros(2)


class Example(PlatformLoopExample):
    file = __file__
    horizon = 5.0  # [s] the scripted sweep; it then repeats
    camera: ClassVar = {"eye": (0.30, -0.95, 0.55), "target": (0.0, 0.0, 0.42)}
    world_offset = (0.5, 0.5, 0.0)
    # tier H: loop gap, the end-effector pin against the reference, the orientation of every body,
    # every frame of the sweep; no knee flips to the other branch
    limits: ClassVar = {"gap_mm": 0.1, "ee_mm": 1.0, "angle_deg": 0.5, "knee_flips": 0}
    tracked: ClassVar = [
        (None, "angle_deg", "base", (0.0, 0.0, 0.0)),
        (None, "angle_deg", "crank_1", (0.0, 0.0, 0.0)),
        (None, "angle_deg", "crank_2", (0.0, 0.0, 0.0)),
        (None, "angle_deg", "distal_1", (0.0, 0.0, 0.0)),
        (None, "angle_deg", "distal_2", (0.0, 0.0, 0.0)),
        ("ee_mm", None, "distal_1", PIN_LOCAL),  # the end-effector pin
    ]

    def build_world(self, builder: newton.ModelBuilder) -> list[int]:
        """The shelf's five_bar mechanism with world-aligned body frames at the COM (the study's model)."""
        mech = LM.get_mechanism("five_bar")
        self.mech = mech
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        ids = []
        for body in mech.bodies:
            rot = LM.quat_to_mat(body.quat)
            bid = builder.add_link(
                xform=wp.transform(wp.vec3(*body.pos), wp.quat_identity()),
                com=wp.vec3(0.0, 0.0, 0.0),
                inertia=wp.mat33(*(rot @ body.inertia @ rot.T).ravel()),
                mass=float(body.mass),
                label=body.name,
                lock_inertia=True,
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
        # the tree joints in the mechanism's order, then the loop-closing knee of leg 2
        order = [i for i, j in enumerate(mech.joints) if not j.cut] + [i for i, j in enumerate(mech.joints) if j.cut]
        jid, tree = {}, []
        for i in order:
            j = mech.joints[i]
            kw = {
                "parent": ids[j.parent] if j.parent >= 0 else -1,
                "child": ids[j.child],
                "parent_xform": wp.transform(
                    wp.vec3(*(j.anchor if j.parent < 0 else j.anchor - mech.bodies[j.parent].pos)), wp.quat_identity()
                ),
                "child_xform": wp.transform(wp.vec3(*(j.anchor - mech.bodies[j.child].pos)), wp.quat_identity()),
                "label": j.name,
                "collision_filter_parent": True,
            }
            if j.kind == "fixed":
                jid[i] = builder.add_joint_fixed(**kw)
            else:
                if j.drive is not None and not j.cut:  # the cranks: PD ke 30 N m/rad, kd 0.8 N m s/rad
                    mode = newton.JointTargetMode.POSITION_VELOCITY
                    drive = {"target_ke": j.drive.ke, "target_kd": j.drive.kd, "actuator_mode": mode}
                else:
                    drive = {"target_ke": 0.0, "target_kd": 0.0, "actuator_mode": newton.JointTargetMode.NONE}
                jid[i] = builder.add_joint_revolute(axis=wp.vec3(*j.axis), armature=0.0, friction=0.0, **drive, **kw)
            if not j.cut:
                tree.append(jid[i])
        builder.add_articulation(tree, label="five_bar")
        return [jid[i] for i in mech.actuated]

    def targets(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cmd = [crank_command(float(t)) for t in times]
        return np.array([c[0] for c in cmd]), np.array([c[1] for c in cmd])

    def signed_knees(self, pos: np.ndarray, quat: np.ndarray, index) -> np.ndarray:
        """Signed in-plane knee angles [deg] (crank direction to distal direction, about +y) of both legs."""
        out = []
        for crank, distal, a in (("crank_1", "distal_1", A1), ("crank_2", "distal_2", A2)):
            ic, idl = index(crank), index(distal)
            half = a - next(b.pos for b in self.mech.bodies if b.name == crank)  # crank root from its COM
            root = pos[..., ic, :] + quat_rotate(quat[..., ic, :], half)
            knee = pos[..., ic, :] + quat_rotate(quat[..., ic, :], -half)
            u, v = knee - root, pos[..., idl, :] - knee
            cy = u[..., 2] * v[..., 0] - u[..., 0] * v[..., 2]
            out.append(np.degrees(np.arctan2(cy, np.einsum("...k,...k->...", u, v))))
        return np.stack(out, axis=-1)

    def extra_metrics(self, frames: np.ndarray, reference) -> dict[str, float]:
        """knee_flips: frames x worlds x legs whose signed knee angle differs in sign from the reference's (a branch
        change); knee_min_deg (information): the smallest simulated knee angle."""
        names = [str(n) for n in reference["track_names"]]
        n = len(frames)
        knees = self.signed_knees(frames[..., :3], frames[..., 3:7], self.body_index)
        ref = self.signed_knees(reference["track_pos"][1 : n + 1], reference["track_quat"][1 : n + 1], names.index)
        flips = int(np.count_nonzero(np.sign(knees) != np.sign(ref)[:, None]))
        return {"knee_flips": float(flips), "knee_min_deg": float(np.abs(knees).min())}


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
