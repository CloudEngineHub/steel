# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Loop Suspension
#
# A car's front axle: a double-wishbone corner on each side with rack-and-pinion steering and coilovers, rolling
# over a strip of bumps while it steers. Per side: lower A-arm (revolute to the chassis), upright (BALL on the
# lower arm), upper A-arm (revolute to the chassis), wheel (revolute spindle on the upright, free rolling), tie rod
# (BALL on the rack end), coilover (barrel BALL on the chassis tower, rod sliding in it). 16 bodies, 22 joints. The
# upper ball joint, the outer tie-rod end and the coilover's lower eye are cut as BALL loop closures: 3 spatial loops
# per side, 6 closures, 18 rows.
#
# The chassis slides along x on a PD drive that follows a speed profile (0 -> 1.5 m/s over 0.5 s, then constant:
# 5.63 m in 4 s); the rack follows a steering schedule (15 mm, toe about +-5.5 deg); the coilover is a spring-damper
# (120 kN/m, 4 kN s/m, 6 kN preload) that presses each tyre onto the road. Each tyre is an ellipsoid on a road of a
# plane and six capsule bumps (15-30 mm, some under one wheel only), mu 0.3, contact gap 10 mm.
#
# Geometry from the loop gallery's suspension card, built with common/machines_mechlib.py; scene, drives and
# metrics from the driven-machines study (scene `suspension`). Every body carries the mass, centre of mass and
# inertia of its gallery shapes; the gallery shapes are drawn but do not collide. check compares the 4 s drive with
# a float64 MuJoCo C reference (reference.npz; reference.py next to this file regenerates it): closure gap, wheel
# centres, camber, toe and tyre penetration.
#
# Command: python -m shelf run loop_suspension --world-count 16
#
###########################################################################

import json
import math
from pathlib import Path

import newton
import newton.examples
import numpy as np
import warp as wp

from common import presets
from common.machines_mechlib import Mech, X, Y, Z

HERE = Path(__file__).resolve().parent

# drive schedule and loads (the study's)
FPS = 120  # [frame/s] the reference's frame rate
DURATION = 4.0  # [s] one drive over the bump strip; the scene starts again after it
SPEED = 1.5  # [m/s] chassis cruise speed
RAMP_T = 0.5  # [s] minimum-jerk ramp of the speed and of the steering amplitude
STEER_A = 0.015  # [m] rack amplitude (toe about +-5.5 deg)
STEER_T = 2.5  # [s] steering period
CH_KE, CH_KD = 1.0e7, 2.0e5  # [N/m, N s/m] chassis slide drive
RACK_KE, RACK_KD = 4.0e6, 4.0e4  # [N/m, N s/m] rack drive (10x the gallery card's, so toe follows the rack)
SPRING_K = 1.2e5  # [N/m] coil spring
DAMPER_C = 4.0e3  # [N s/m] damper
COIL_REST = 0.05  # [m] spring free length beyond the design length (6 kN preload)
MU = 0.3  # friction of every shape
ROAD_Z = 0.02  # [m] road height (tyre bottom at the design pose)
TYRE_AXES = (0.31, 0.10, 0.31)  # [m] tyre ellipsoid semi-axes
TYRE_OFFSET = 0.06  # [m] ellipsoid centre outboard of the wheel origin
# bump strip: (x of the crest [m], height [m], capsule radius [m], y_min [m], y_max [m])
BUMPS = [
    (1.00, 0.020, 0.25, -1.20, 1.20),  # full width (heave)
    (1.90, 0.030, 0.25, 0.45, 1.20),  # left only
    (2.80, 0.030, 0.25, -1.20, -0.45),  # right only
    (3.70, 0.025, 0.25, -1.20, 1.20),  # full width
    (4.40, 0.015, 0.15, 0.45, 1.20),  # left, short
    (4.65, 0.015, 0.15, -1.20, -0.45),  # right, short (staggered)
]
# tier H of the study (camber, toe and penetration limits are proposed values)
LIMITS = {"gap_mm": 0.1, "wheel_mm": 1.0, "camber_deg": 0.05, "toe_deg": 0.05, "pen_p99_mm": 1.0}
# MuJoCo Warp overflow bits that only report an iteration cap (ITERATIONS, LS_ITERATIONS), not a lost constraint
_MJW_ITER_BITS = (1 << 9) | (1 << 10)


# ----------------------------------------------------------------------------------------------- the machine
def _side(m, chassis, rack, s, rack_half):
    """One corner (the gallery's side()); s = +1 left, -1 right. Returns the wheel and upright body indices."""

    def p(x, y, z):
        return np.array([x, s * y, z])

    LIF, LIR, LB = p(0.17, 0.28, 0.17), p(-0.17, 0.28, 0.17), p(0.0, 0.66, 0.15)
    UIF, UIR, UB = p(0.13, 0.36, 0.50), p(-0.13, 0.36, 0.50), p(0.0, 0.62, 0.52)
    W = p(0.0, 0.76, 0.33)
    TO, TI = p(-0.15, 0.64, 0.25), p(-0.15, rack_half, 0.25)
    LS, CS = p(0.0, 0.54, 0.19), p(0.0, 0.46, 0.70)
    tag = "L" if s > 0 else "R"

    lower = m.body(f"{tag}_lower_arm", (LIF + LIR + LB) / 3, density=2500)
    m.rod(lower, LIF, LB, 0.018)
    m.rod(lower, LIR, LB, 0.018)
    m.rod(lower, LIF, LIR, 0.02)
    m.sphere(lower, LB, 0.032)
    m.box(lower, LS, (0.035, 0.03, 0.02))  # coilover mount
    upper = m.body(f"{tag}_upper_arm", (UIF + UIR + UB) / 3, density=2500)
    m.rod(upper, UIF, UB, 0.015)
    m.rod(upper, UIR, UB, 0.015)
    m.rod(upper, UIF, UIR, 0.017)
    m.sphere(upper, UB, 0.028)
    upr = m.body(f"{tag}_upright", (LB + UB + W) / 3, density=2500)
    m.rod(upr, LB, UB, 0.03)
    m.rod(upr, 0.5 * (LB + UB), W, 0.03)  # spindle
    m.bar(upr, 0.5 * (LB + UB) + p(0, 0, -0.06), TO, 0.03, 0.025, up=Z)  # steering arm
    m.sphere(upr, TO, 0.022)
    wheel = m.body(f"{tag}_wheel", W, density=600)
    m.cyl(wheel, W + p(0, 0.06, 0), Y, 0.31, 0.075)  # tyre (mass only: the ellipsoid is the drawn, colliding tyre)
    m.cyl(wheel, W + p(0, 0.14, 0), Y, 0.2, 0.012)  # rim face
    for k in range(5):  # spokes, so the spin is visible
        a = 2 * math.pi * k / 5
        d = np.array([math.cos(a), 0, math.sin(a)])
        m.bar(wheel, W + p(0, 0.152, 0), W + p(0, 0.152, 0) + 0.19 * d, 0.045, 0.02, up=Y)
    m.cyl(wheel, W + p(0, 0.16, 0), Y, 0.05, 0.02)  # hub cap
    tie = m.body(f"{tag}_tie_rod", 0.5 * (TI + TO), density=3000)
    m.rod(tie, TI, TO, 0.013)
    m.sphere(tie, TI, 0.022)
    u = (LS - CS) / np.linalg.norm(LS - CS)
    Ls = float(np.linalg.norm(LS - CS))
    barrel = m.body(f"{tag}_coil_barrel", CS + 0.3 * Ls * u, density=2000)
    m.tube(barrel, CS + 0.02 * u, CS + 0.58 * Ls * u, 0.03)
    m.tube(barrel, CS + 0.12 * Ls * u, CS + 0.15 * Ls * u, 0.06)  # spring perch
    rod = m.body(f"{tag}_coil_rod", CS + 0.75 * Ls * u, density=2000)
    m.rod(rod, CS + 0.5 * Ls * u, LS, 0.014)
    m.tube(rod, LS - 0.12 * u, LS - 0.09 * u, 0.06)  # lower perch
    for k in range(6):  # coil spring drawn on the rod (rides with the lower perch)
        z0 = 0.18 + 0.1 * k
        m.tube(rod, CS + z0 * Ls * u, CS + (z0 + 0.012) * Ls * u, 0.052)

    m.joint("revolute", chassis, lower, 0.5 * (LIF + LIR), X, label=f"{tag}_bump")  # passive
    m.joint("ball", lower, upr, LB, label=f"{tag}_lower_ball")
    m.joint("revolute", upr, wheel, W, s * Y, label=f"{tag}_spin")  # free rolling
    m.joint("revolute", chassis, upper, 0.5 * (UIF + UIR), X, label=f"{tag}_upper_pivot")
    m.joint("ball", rack, tie, TI, label=f"{tag}_inner_tie")
    m.joint("ball", chassis, barrel, CS, label=f"{tag}_coil_top")
    m.joint("prismatic", barrel, rod, CS, u, label=f"{tag}_coil_slide", ke=SPRING_K, kd=DAMPER_C)
    m.joint("ball", upper, upr, UB, cut=True, label=f"{tag}_upper_ball_cut")
    m.joint("ball", tie, upr, TO, cut=True, label=f"{tag}_outer_tie_cut")
    m.joint("ball", rod, lower, LS, cut=True, label=f"{tag}_coil_eye_cut")
    return wheel, upr


def build_mech() -> Mech:
    """The axle: the gallery card with the chassis on a driven x slide (instead of welded), passive lower arms
    and wheels, a spring-damper coilover and a stiffer rack drive (the study's changes)."""
    m = Mech("double_wishbone")
    ch = m.body("chassis", (0, 0, 0.45), density=1000.0)
    m.joint("prismatic", -1, ch, (0, 0, 0.45), X, label="chassis_x", ke=CH_KE, kd=CH_KD)
    for s in (1, -1):  # subframe: rails, crossmembers, shock towers
        m.rod(ch, (0.17, s * 0.28, 0.17), (-0.17, s * 0.28, 0.17), 0.025)
        m.rod(ch, (0.13, s * 0.36, 0.50), (-0.13, s * 0.36, 0.50), 0.022)
        m.box(ch, (0.0, s * 0.30, 0.34), (0.2, 0.03, 0.17))
        m.box(ch, (0.0, s * 0.43, 0.72), (0.08, 0.06, 0.02))  # tower top
        m.box(ch, (0.0, s * 0.37, 0.62), (0.03, 0.03, 0.1))
        m.box(ch, (0.0, s * 0.24, 0.45), (0.3, 0.04, 0.04))  # frame rail
    m.box(ch, (0.0, 0.0, 0.17), (0.05, 0.3, 0.03))
    m.box(ch, (-0.15, 0.0, 0.31), (0.04, 0.24, 0.02))  # rack housing mount
    rack_half = 0.3
    rack = m.body("rack", (-0.15, 0, 0.25), density=3000)
    m.rod(rack, (-0.15, -rack_half, 0.25), (-0.15, rack_half, 0.25), 0.016)
    m.joint("prismatic", ch, rack, (-0.15, 0, 0.25), Y, label="rack", ke=RACK_KE, kd=RACK_KD)
    m.tube(ch, (-0.15, -0.2, 0.25), (-0.15, 0.2, 0.25), 0.03)  # rack housing
    m.cyl(ch, (-0.15, 0.08, 0.31), Z, 0.03, 0.05)  # pinion housing
    wl, ul = _side(m, ch, rack, 1, rack_half)
    wr, ur = _side(m, ch, rack, -1, rack_half)
    m.wheels = (wl, wr)
    m.uprights = (ul, ur)
    return m


def mass_properties(mech: Mech):
    """Per body (mass [kg], COM in the body frame [m], inertia about the COM [kg m^2]) of its gallery shapes."""
    with wp.ScopedDevice("cpu"):
        model, _ = mech.build()
    return model.body_mass.numpy(), model.body_com.numpy(), model.body_inertia.numpy()


def tyre_centres():
    """Tyre ellipsoid centre in each wheel's body frame (left, right) [m]."""
    return [np.array([0.0, TYRE_OFFSET, 0.0]), np.array([0.0, -TYRE_OFFSET, 0.0])]


def _template(mech: Mech, gap: float, visuals: bool):
    """One axle: links with the gallery mass properties, the two tyre ellipsoids, tree joints, BALL closures."""
    mass, com, inertia = mass_properties(mech)
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    b.rigid_gap = gap
    ids = []
    for i, body in enumerate(mech.bodies):
        ids.append(
            b.add_link(
                xform=wp.transform(wp.vec3(*body.pos), wp.quat_identity()),
                com=wp.vec3(*com[i]),
                inertia=wp.mat33(*inertia[i].ravel()),
                mass=float(mass[i]),
                label=body.name,
                lock_inertia=True,
            )
        )
    tyre = newton.ModelBuilder.ShapeConfig(density=0.0, mu=MU, restitution=0.0, gap=gap, has_particle_collision=False)
    for wb, c in zip(mech.wheels, tyre_centres(), strict=True):
        b.add_shape_ellipsoid(
            ids[wb],
            xform=wp.transform(wp.vec3(*c), wp.quat_identity()),
            rx=TYRE_AXES[0],
            ry=TYRE_AXES[1],
            rz=TYRE_AXES[2],
            cfg=tyre,
            label=f"{mech.bodies[wb].name}_tyre",
        )
    if visuals:  # the gallery shapes, drawn only: no mass (the links hold it), no contact
        look = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        for i, body in enumerate(mech.bodies):
            for k, s in enumerate(body.shapes):
                if i in mech.wheels and k == 0:
                    continue  # the gallery's tyre cylinder: the ellipsoid stands for it
                xf = wp.transform(wp.vec3(*(s.pos - body.pos)), wp.quat(*s.quat))
                if s.kind == "capsule":
                    b.add_shape_capsule(ids[i], xform=xf, radius=s.size[0], half_height=s.size[1], cfg=look)
                elif s.kind == "cylinder":
                    b.add_shape_cylinder(ids[i], xform=xf, radius=s.size[0], half_height=s.size[1], cfg=look)
                elif s.kind == "box":
                    b.add_shape_box(ids[i], xform=xf, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=look)
                else:
                    b.add_shape_sphere(ids[i], xform=xf, radius=s.size[0], cfg=look)
    tree, jid = [], {}
    for j in [j for j in mech.joints if not j.cut] + [j for j in mech.joints if j.cut]:
        pp = j.anchor if j.parent < 0 else j.anchor - mech.bodies[j.parent].pos
        cp = j.anchor - mech.bodies[j.child].pos
        kw = {
            "parent": ids[j.parent] if j.parent >= 0 else -1,
            "child": ids[j.child],
            "parent_xform": wp.transform(wp.vec3(*pp), wp.quat_identity()),
            "child_xform": wp.transform(wp.vec3(*cp), wp.quat_identity()),
            "label": j.label,
            "collision_filter_parent": True,
        }
        if j.kind == "ball":
            k = b.add_joint_ball(armature=0.0, damping=0.0, friction=0.0, **kw)
        else:
            if j.cut or not (j.ke or j.kd):
                drive = {"target_ke": 0.0, "target_kd": 0.0, "actuator_mode": newton.JointTargetMode.NONE}
            else:
                drive = {
                    "target_ke": j.ke,
                    "target_kd": j.kd,
                    "actuator_mode": newton.JointTargetMode.POSITION_VELOCITY,
                }
            fn = b.add_joint_revolute if j.kind == "revolute" else b.add_joint_prismatic
            k = fn(axis=wp.vec3(*j.axis), armature=0.0, damping=0.0, friction=0.0, **drive, **kw)
        jid[j.label] = k
        if not j.cut:
            tree.append(k)
    b.add_articulation(tree, label=mech.name)
    return b, jid


def _add_road(b: newton.ModelBuilder, gap: float):
    """The road plane at ROAD_Z and the capsule bumps lying across it (world body)."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=MU, restitution=0.0, gap=gap, has_particle_collision=False)
    b.add_ground_plane(height=ROAD_Z, cfg=cfg, label="road")
    qy = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -0.5 * math.pi)  # capsule axis +Z -> +Y
    for i, (x, h, r, y0, y1) in enumerate(BUMPS):
        b.add_shape_capsule(
            -1,
            xform=wp.transform(wp.vec3(x, 0.5 * (y0 + y1), ROAD_Z + h - r), qy),
            radius=r,
            half_height=0.5 * (y1 - y0),
            cfg=cfg,
            label=f"bump{i}",
        )


def build_model(world_count: int, gap: float, kamino: bool = False, visuals: bool = True, device=None):
    """``world_count`` axles at the same pose (they collide only with the shared road); returns the model, the
    template builder, its joint index per label and the machine."""
    mech = build_mech()
    tmpl, jid = _template(mech, gap, visuals)
    main = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    main.rigid_gap = gap
    if kamino:
        newton.solvers.SolverKamino.register_custom_attributes(main)
    main.replicate(tmpl, world_count, spacing=(0.0, 0.0, 0.0))
    _add_road(main, gap)
    return main.finalize(device=device), tmpl, jid, mech


# ----------------------------------------------------------------------------------------------- the drive
def _minjerk(s):
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s)), 30.0 * s * s * (1.0 - s) ** 2


def _minjerk_int(s):
    """Integral of the minimum-jerk blend over [0, s] (s in [0, 1])."""
    s = min(max(s, 0.0), 1.0)
    return s**4 * (2.5 + s * (-3.0 + s))


def chassis_x(t):
    """Chassis displacement [m] and speed [m/s] at time t [s]."""
    if t <= 0:
        return 0.0, 0.0
    if t < RAMP_T:
        w, _ = _minjerk(t / RAMP_T)
        return SPEED * RAMP_T * _minjerk_int(t / RAMP_T), SPEED * w
    return SPEED * RAMP_T * 0.5 + SPEED * (t - RAMP_T), SPEED


def rack_y(t):
    """Rack displacement [m] and rate [m/s] at time t [s]."""
    e, de = _minjerk(t / RAMP_T)
    de /= RAMP_T
    w = 2 * math.pi / STEER_T
    sn, cs = math.sin(w * t), math.cos(w * t)
    return STEER_A * e * sn, STEER_A * (de * sn + e * w * cs)


def target_table(dt, n_steps):
    """(n_steps, 4) chassis q, qd, rack q, qd at the END of each solver step k (t = (k + 1) dt), in float64."""
    out = np.zeros((n_steps, 4))
    for k in range(n_steps):
        t = (k + 1) * dt
        out[k, :2] = chassis_x(t)
        out[k, 2:] = rack_y(t)
    return out


@wp.kernel(enable_backward=False)
def _set_targets(
    table: wp.array2d[wp.float32],
    step: wp.array[wp.int32],
    q0: int,
    q1: int,
    nq: int,
    d0: int,
    d1: int,
    nqd: int,
    tq: wp.array[wp.float32],
    tqd: wp.array[wp.float32],
):
    w = wp.tid()
    k = wp.min(step[0], table.shape[0] - 1)
    tq[w * nq + q0] = table[k, 0]
    tqd[w * nqd + d0] = table[k, 1]
    tq[w * nq + q1] = table[k, 2]
    tqd[w * nqd + d1] = table[k, 3]


@wp.kernel(enable_backward=False)
def _advance(counter: wp.array[wp.int32]):
    counter[0] = counter[0] + 1


@wp.kernel(enable_backward=False)
def _track_contacts(count: wp.array[wp.int32], peak: wp.array[wp.int32]):
    wp.atomic_max(peak, 0, count[0])


@wp.kernel(enable_backward=False)
def _track_mjw_overflow(overflow: wp.array[wp.int32], mask: int, acc: wp.array[wp.int32]):
    w = wp.tid()
    acc[w] = acc[w] | (overflow[w] & mask)


@wp.kernel(enable_backward=False)
def _gather(body_q: wp.array[wp.transform], idx: wp.array[wp.int32], out: wp.array[wp.transform]):
    i = wp.tid()
    out[i] = body_q[idx[i]]


# ----------------------------------------------------------------------------------------------- metrics
def _qrot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _qmat(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )
    return R.reshape(q.shape[:-1] + (3, 3))


def _point_ellipse_dist(px, pz, S2):
    """Distance from 2D points (px, pz) (relative to the ellipse centre) to the ellipses {L u : |u| <= 1} with
    S2 = L L^T (..., 2, 2); the points lie outside. Bisection on Eberly's secular equation."""
    ev, V = np.linalg.eigh(S2)  # semi-axis^2
    a2, b2 = ev[..., 1], ev[..., 0]
    loc = np.einsum("...ji,...j->...i", V, np.stack([px, pz], axis=-1))
    y1, y0 = np.abs(loc[..., 1]), np.abs(loc[..., 0])  # along the major / minor axis
    a, b = np.sqrt(a2), np.sqrt(b2)
    lo = np.maximum(-b2 + b * y0, -b2 + 1e-15)
    hi = -b2 + np.sqrt(a2 * y1 * y1 + b2 * y0 * y0) + 1e-12
    for _ in range(80):
        t = 0.5 * (lo + hi)
        f = (a * y1 / (t + a2)) ** 2 + (b * y0 / (t + b2)) ** 2 - 1.0
        lo = np.where(f > 0, t, lo)
        hi = np.where(f > 0, hi, t)
    t = 0.5 * (lo + hi)
    x1, x0 = a2 * y1 / (t + a2), b2 * y0 / (t + b2)
    return np.hypot(y1 - x1, y0 - x0)


def tyre_penetration(wheel_q, centre_body):
    """Penetration [m] (>= 0) of a tyre ellipsoid into the road plane or any bump, measured geometrically: the
    ellipsoid against the plane analytically, against a capsule through the ellipse it projects along the bump
    axis. wheel_q: (..., 7) wheel body poses (float64)."""
    c = wheel_q[..., :3] + _qrot(wheel_q[..., 3:7], np.broadcast_to(centre_body, wheel_q[..., :3].shape))
    R = _qmat(wheel_q[..., 3:7])
    S = R @ np.diag(np.asarray(TYRE_AXES) ** 2) @ np.swapaxes(R, -1, -2)
    pen = ROAD_Z - (c[..., 2] - np.sqrt(S[..., 2, 2]))
    S2 = S[..., [0, 2], :][..., :, [0, 2]]
    for x, h, r, y0, y1 in BUMPS:
        dx, dz = x - c[..., 0], ROAD_Z + h - r - c[..., 2]
        near = (np.abs(dx) < 1.0) & (c[..., 1] > y0) & (c[..., 1] < y1)
        if not near.any():
            continue
        pen = np.where(near, np.maximum(pen, r - _point_ellipse_dist(dx, dz, S2)), pen)
    return np.maximum(pen, 0.0)


def camber_toe_deg(upright_q, s):
    """Camber (top out positive) and toe (front in positive) [deg] of the spin axis of upright poses (..., 7)."""
    a = _qrot(upright_q[..., 3:7], np.broadcast_to(np.array([0.0, s, 0.0]), upright_q[..., :3].shape))
    camber = np.degrees(np.arcsin(np.clip(a[..., 2] * s, -1, 1)))
    toe = np.degrees(np.arctan2(-a[..., 0] * s, a[..., 1] * s))
    return camber, toe


def score(rec, mech: Mech, ref) -> dict:
    """Tier-H metrics of recorded frames rec (frames, sampled worlds, bodies, 7) against the reference npz."""
    P, Q = rec[..., :3], rec[..., 3:7]
    H = min(len(ref["wheel_pos"]), P.shape[0])
    wheels, ups = list(mech.wheels), list(mech.uprights)
    werr = np.linalg.norm(P[:H][:, :, wheels] - ref["wheel_pos"][:H, None], axis=-1)
    cam_e, toe_e = [], []
    for k, (u, s) in enumerate(zip(ups, (1, -1), strict=True)):
        c, t = camber_toe_deg(rec[:H, :, u], s)
        cr, tr = camber_toe_deg(np.concatenate([np.zeros((H, 3)), ref["upright_quat"][:H, k]], -1), s)
        cam_e.append(np.abs(c - cr[:, None]))
        toe_e.append(np.abs(t - tr[:, None]))
    pen = np.stack([tyre_penetration(rec[:H, :, w], c) for w, c in zip(wheels, tyre_centres(), strict=True)], -1)
    gaps = []
    for j in (j for j in mech.joints if j.cut):
        pa = P[:H, :, j.parent] + _qrot(Q[:H, :, j.parent], j.anchor - mech.bodies[j.parent].pos)
        pc = P[:H, :, j.child] + _qrot(Q[:H, :, j.child], j.anchor - mech.bodies[j.child].pos)
        gaps.append(np.linalg.norm(pa - pc, axis=-1))
    return {
        "frames": H,
        "gap_mm": float(np.max(gaps) * 1e3),
        "wheel_mm": float(werr.max() * 1e3),
        "camber_deg": float(np.max(cam_e)),
        "toe_deg": float(np.max(toe_e)),
        "pen_p99_mm": float(np.percentile(pen, 99) * 1e3),
        "pen_max_mm": float(pen.max() * 1e3),
        "pen_mean_mm": float(pen.mean() * 1e3),
    }


# ----------------------------------------------------------------------------------------------- the example
class Example:
    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.world_count = getattr(args, "world_count", None) or 1
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        # run Newton's collision pipeline before every collide_every-th solver step (1 = every substep)
        self.collide_every = int(self.preset.sim.need("collide_every"))
        self.kind = self.preset.kind
        gap = float(self.preset.model.need("rigid_gap"))  # contact detection gap of every shape [m]

        self.model, tmpl, jid, self.mech = build_model(
            self.world_count, gap, kamino=self.kind == "kamino", visuals=getattr(args, "visuals", True)
        )
        self.model.rigid_contact_max = int(self.preset.collision.need("rigid_contact_max_per_world")) * self.world_count
        nq = self.model.joint_coord_count // self.world_count
        nqd = self.model.joint_dof_count // self.world_count
        self.nb = self.model.body_count // self.world_count
        q = [int(tmpl.joint_q_start[jid[k]]) for k in ("chassis_x", "rack")]
        d = [int(tmpl.joint_qd_start[jid[k]]) for k in ("chassis_x", "rack")]
        self._drive = (q[0], q[1], nq, d[0], d[1], nqd)
        self.horizon = round(DURATION * self.fps)  # frames of one drive
        table = target_table(self.sim_dt, self.horizon * self.sim_substeps)
        self._table = wp.array(table.astype(np.float32), dtype=wp.float32)
        self._step = wp.zeros(1, dtype=wp.int32)

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        # the coilover targets stay at the spring's free length
        tq = self.control.joint_target_q.numpy()
        for w in range(self.world_count):
            for tag in ("L", "R"):
                tq[w * nq + int(tmpl.joint_q_start[jid[f"{tag}_coil_slide"]])] = COIL_REST
        self.control.joint_target_q.assign(tq)
        self._initial = {k: v.numpy().copy() for k, v in vars(self.state_0).items() if isinstance(v, wp.array)}

        # test mode: contact-buffer and MuJoCo Warp capacity watch, and the sampled worlds' poses every frame
        # (world 0, nine spread, the last), scored against the reference in test_final
        self._contacts_peak = wp.zeros(1, dtype=wp.int32)
        self._mjw_overflow = wp.zeros(self.world_count, dtype=wp.int32)
        W = self.world_count
        spread = np.linspace(1, W - 2, 9).round().astype(int) if W > 2 else []
        self.sampled = [0] if W == 1 else sorted({0, W - 1, *[int(x) for x in spread if 0 < x < W - 1]})
        self._sample_idx = wp.array([w * self.nb + b for w in self.sampled for b in range(self.nb)], dtype=wp.int32)
        self._sample_buf = wp.zeros(len(self.sampled) * self.nb, dtype=wp.transform)
        self.frames = []
        self._frame = 0

        self.build_solver()
        self.viewer.set_model(self.model)
        if hasattr(self.viewer, "set_camera"):
            # beside the road, looking along +y at the whole strip (yaw 90 deg: +y with z up)
            self.viewer.set_camera(pos=wp.vec3(2.8, -4.2, 1.1), pitch=-10.0, yaw=90.0)
        if self.test_mode:
            self._record()
        self.capture()

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        self.solver = self.preset.make_solver(self.model)
        if self.kind == "mujoco":
            self._tune_mujoco()
        if self.kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

    def _tune_mujoco(self):
        """The study's MuJoCo Warp model settings, which SolverMuJoCo has no arguments for: the CONNECT
        equalities' solref / solimp, every geom's contact solref, and option disable flags."""
        import mujoco_warp as mjw

        m = self.solver.mjw_model
        cfg = self.preset.model
        v = m.eq_solref.numpy()
        v[..., 0], v[..., 1] = cfg.need("eq_solref")
        m.eq_solref.assign(v)
        solimp = cfg.need("eq_solimp")
        v = m.eq_solimp.numpy()
        v[..., : len(solimp)] = solimp
        m.eq_solimp.assign(v)
        v = m.geom_solref.numpy()
        v[...] = np.asarray(cfg.need("geom_solref"), dtype=v.dtype)
        m.geom_solref.assign(v)
        for name in cfg.need("disableflags"):
            m.opt.disableflags |= int(getattr(mjw.DisableBit, name.upper()))
        # do not print a warning per world when an iteration cap is reached (the study's probe did the same);
        # capacity overflows still warn
        m.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~_MJW_ITER_BITS

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for substep in range(self.sim_substeps):
            wp.launch(
                _set_targets,
                dim=self.world_count,
                inputs=[self._table, self._step, *self._drive],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
            )
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            if substep % self.collide_every == 0:
                self.collision_pipeline.collide(self.state_0, self.contacts)
                if self.test_mode:
                    wp.launch(_track_contacts, dim=1, inputs=[self.contacts.rigid_contact_count, self._contacts_peak])
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self.test_mode and self.kind == "mujoco":
                wp.launch(
                    _track_mjw_overflow,
                    dim=self.world_count,
                    inputs=[self.solver.mjw_data.overflow, ~_MJW_ITER_BITS],
                    outputs=[self._mjw_overflow],
                )
            wp.launch(_advance, dim=1, inputs=[self._step])
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # the graph starts from state_0 every frame: with an odd count, copy the last result back
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def _restart(self):
        """Put every axle back at the start of the road and the drive (after each pass over the bumps)."""
        for state in (self.state_0, self.state_1):
            for k, v in self._initial.items():
                getattr(state, k).assign(v)
        self._step.zero_()
        if self.kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)
        if self.kind == "mujoco":
            self.solver.mjw_data.qacc_warmstart.zero_()

    def step(self):
        if self._frame > 0 and self._frame % self.horizon == 0:
            self._restart()
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self._frame += 1
        if self.test_mode and self._frame <= self.horizon:
            self._record()

    def _record(self):
        wp.launch(_gather, dim=self._sample_idx.shape[0], inputs=[self.state_0.body_q, self._sample_idx],
                  outputs=[self._sample_buf])  # fmt: skip
        self.frames.append(self._sample_buf.numpy().reshape(len(self.sampled), self.nb, 7))

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def metrics(self) -> dict | None:
        """The tier-H metrics of the recorded drive against reference.npz; None at another frame rate."""
        if not self.frames or self.fps != FPS:
            return None
        with np.load(HERE / "reference.npz") as ref:
            return score(np.array(self.frames, dtype=np.float64), self.mech, ref)

    def test_final(self):
        """Finite in every world, no contact or capacity overflow; over the drive, the tier-H bounds of the study
        against the float64 reference: closure gap, wheel centres, camber, toe and tyre penetration (p99)."""
        for name in ("body_q", "body_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        peak, capacity = int(self._contacts_peak.numpy()[0]), int(self.contacts.rigid_contact_max)
        assert peak < capacity, f"rigid contact buffer full: {peak} of {capacity}"
        if self.kind == "mujoco":
            bits = int(np.bitwise_or.reduce(self._mjw_overflow.numpy()))
            assert bits == 0, f"MuJoCo Warp capacity overflow (bits {bits:#x})"
        m = self.metrics()
        assert m is not None, f"the reference is at {FPS} frames/s; the preset runs at {self.fps}"
        assert m["frames"] == self.horizon + 1, (
            f"scored {m['frames']} frames; run the whole drive (--num-frames {self.horizon})"
        )
        print("loop_suspension metrics: " + json.dumps({**m, "contacts_peak": peak, "worlds": self.world_count}))
        for key, limit in LIMITS.items():
            assert m[key] <= limit, f"{key} {m[key]:.4g} above tier H {limit}"

    @staticmethod
    def create_parser():
        import argparse

        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--visuals",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="draw the gallery shapes (no mass, no contact); off leaves the tyres and the road",
        )
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
