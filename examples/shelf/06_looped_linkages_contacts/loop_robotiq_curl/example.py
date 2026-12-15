# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Robotiq 2F-85 curl grasp
#
# A Robotiq 2F-85 (MuJoCo Menagerie 2f85.xml: per finger a driver, coupler, spring link and follower, a four-bar closed
# by a BALL loop joint, the two drivers mirrored by a joint equality) hovers fingers down, gravity compensated, over
# a 66 mm, 0.15 kg ball. From t = 1 s the drivers close on a ramp; the proximal links stop on the ball and the
# followers curl the pads around it (the spring link's preloaded spring keeps the coupler on its stop). At t = 2 s
# the ball's support goes and the wrist lifts the gripper 100 mm, then shakes it +-15 mm at 3 Hz along the closing
# direction (0.54 g). The physical answer is that nothing moves: the pads hold a 13.5 deg pitch and the ball sits
# 4.0 mm toward the palm from where it spawned, through the lift and the shake.
#
# The scene is the one of the tuning study (row robotiq_curl_tuned; README.md lists every scene choice). The same
# for every solver: convex-hull collision meshes, gripper self-collision filtered (only the ball touches the
# gripper), 5 mm rigid gap, ball mu 0.5 against pads 0.7 / 0.6 with max combine (MuJoCo's priority-1 pads), a
# floating gravity-compensated base with hold damping -3 m v until the transport, drivers PD ke 20 / kd 1 clipped at
# 5 N m with the close ramp 1.403509 rad/s evaluated at substep midpoints, follower damping 0.01 N m s/rad, every
# world at the same pose (worlds do not interact). The transport is pure feed-forward: a world force on the base
# F = M_tot a(t) + m_ball g z_up, whose M_tot a part acts through the system COM and whose m_ball g part acts through
# the ball (the arm carries the gripper and the ball without turning them).
#
# Per solver (the preset's model / collision tables): Steel's sparse direct loop-closure solve needs one
# articulation per world, so there the ball is a FREE joint child of the base (same physics) and the collision
# pipeline is built before the solver (it then sizes its contact scratch from the pipeline's budget). MuJoCo runs
# its own contacts. Kamino on this Newton has no joint springs and no mimic / joint equalities; its preset applies
# the spring link's spring, a penalty mimic and the driver PD as explicit joint forces (control.joint_f).
#
# check (360 frames, the whole script) scores the run from body poses, as the study did, against reference.json, a
# float64 reference from an independent integrator (a frozen study output: make_reference.py needs the study's
# float64 series, which is not shipped): pad penetration, loop-closure gap, pad pitch and ball-in-palm in
# the grasp / lifted / after-shake windows, settle time, mimic, base tilt, ball held, finite, no overflow (tier H of
# the study), on world 0, nine worlds spread over the rest and the last, plus an all-world pass.
#
# Command: python -m shelf run loop_robotiq_curl --world-count 16
#
###########################################################################

import dataclasses
import json
import os
import re
import shutil
import tempfile

import newton
import newton.examples
import numpy as np
import warp as wp

from common import presets
from common.steel_scenes import camera_from_eye

HERE = os.path.dirname(os.path.abspath(__file__))
MJCF = os.path.join(HERE, "2f85.xml")

# scene (the tuning study's defaults)
HOVER_Z = 0.30  # [m] base height, fingers down
BALL_RADIUS = 0.033  # [m]
BALL_DENSITY = 1000.0  # [kg/m^3] (0.1505 kg)
BALL_DZ = 0.0072  # [m] ball centre 127.0 mm below the base (0.145 m pinch site minus 7.2 mm)
BALL_MU = 0.5
DRIVER_KE, DRIVER_KD, DRIVER_EFFORT = 20.0, 1.0, 5.0  # [N m/rad], [N m s/rad], [N m]
CLOSE_RANGE = (0.0, 0.8)  # [rad] driver open / closed
CLOSE_RATE = 1.403509  # [rad/s]
FOLLOWER_DAMPING = 0.01  # [N m s/rad]
HOLD_DAMPING = 3.0  # [1/s] -c m v_com on every body until the transport

# script (the study's): close from T_CLOSE, transport from T_TR (lift, then shake along world x)
FPS = 60
FRAMES = 360
T_CLOSE = wp.constant(1.0)
T_TR = wp.constant(2.0)
LIFT_T0 = wp.constant(2.0)
LIFT_T1 = wp.constant(2.8)
LIFT_DZ = wp.constant(0.10)  # [m]
SHAKE_T0 = wp.constant(3.2)
SHAKE_F = wp.constant(3.0)  # [Hz]
SHAKE_N = 5
SHAKE_T1 = wp.constant(3.2 + 5 / 3.0)
SHAKE_A = wp.constant(0.015)  # [m]
GRAV = 9.81
WINDOWS = {"grasp": (1.6, 2.0), "lifted": (2.9, 3.2), "after_shake": (5.5, 6.0)}

# tier H of the study; slip is proposed there (reported, not gated)
TIERS_H = {
    "pad_pen_mean_mm": 0.1, "pad_pen_p99_mm": 0.35, "pad_pen_peak_mm": 0.5,
    "gap_mean_mm": 0.05, "gap_peak_mm": 0.15,
    "pitch_err_deg": 0.3, "ball_err_mm": 0.1, "settle_s": 0.3,
    "mimic_peak_mrad": 5.0, "tilt_max_deg": 2.0,
    "slip_mm": 0.1,
}  # fmt: skip
PROPOSED = ("slip_mm",)
ACTIVE_MM = 0.5  # a pad-box sample counts as a contact from -0.5 mm
SETTLE_PITCH_DEG, SETTLE_BALL_MM = 0.2, 0.2
HELD_DIST = 0.025  # [m] ball centre to the pad midpoint at the end
SAMPLE_K = 9  # sampled worlds: 0, nine spread over the rest, the last
MJ_ITERATION_BITS = (1 << 9) | (1 << 10)  # MJWarp ITERATIONS / LS_ITERATIONS: not capacity overflows


# ----------------------------------------------------------------------------------------------------------- kernels
@wp.func
def script_acc(t: float):
    """World acceleration (ax, 0, az) [m/s^2] of the wrist script at time t: quintic lift, then a sin^2-enveloped shake."""
    ax = float(0.0)  # noqa: UP018 (a dynamic Warp variable)
    az = float(0.0)  # noqa: UP018 (a dynamic Warp variable)
    if t >= LIFT_T0 and t <= LIFT_T1:
        T = float(LIFT_T1 - LIFT_T0)
        u = (t - float(LIFT_T0)) / T
        az = float(LIFT_DZ) * (60.0 * u - 180.0 * u * u + 120.0 * u * u * u) / (T * T)
    if t >= SHAKE_T0 and t <= SHAKE_T1:
        tau = t - float(SHAKE_T0)
        Ts = float(SHAKE_T1 - SHAKE_T0)
        R = 1.0 / float(SHAKE_F)
        w = 2.0 * wp.pi * float(SHAKE_F)
        e = float(1.0)  # noqa: UP018 (a dynamic Warp variable)
        de = float(0.0)  # noqa: UP018 (a dynamic Warp variable)
        dde = float(0.0)  # noqa: UP018 (a dynamic Warp variable)
        if tau < R:
            e = wp.sin(0.5 * wp.pi * tau / R) * wp.sin(0.5 * wp.pi * tau / R)
            de = wp.sin(wp.pi * tau / R) * 0.5 * wp.pi / R
            dde = wp.cos(wp.pi * tau / R) * 0.5 * wp.pi * wp.pi / (R * R)
        elif tau > Ts - R:
            s = Ts - tau
            e = wp.sin(0.5 * wp.pi * s / R) * wp.sin(0.5 * wp.pi * s / R)
            de = -wp.sin(wp.pi * s / R) * 0.5 * wp.pi / R
            dde = wp.cos(wp.pi * s / R) * 0.5 * wp.pi * wp.pi / (R * R)
        sn = wp.sin(w * tau)
        cs = wp.cos(w * tau)
        ax = float(SHAKE_A) * (dde * sn + 2.0 * de * w * cs - e * w * w * sn)
    return wp.vec3(ax, 0.0, az)


@wp.kernel(enable_backward=False)
def hold_forces(
    body_mass: wp.array[wp.float32],
    body_qd: wp.array[wp.spatial_vector],
    gravity: wp.vec3,
    damping: wp.float32,
    nb: int,
    ball_local: int,
    step: wp.array[int],
    dt: float,
    body_f: wp.array[wp.spatial_vector],
):
    """Before T_TR: gravity compensation and -c m v_com on every body. From T_TR: the gripper keeps its gravity
    compensation (the arm carries it), the ball gets nothing (gravity acts on it)."""
    b = wp.tid()
    t = (float(step[0]) + 0.5) * dt
    m = body_mass[b]
    v = wp.spatial_top(body_qd[b])
    force = wp.vec3(0.0, 0.0, 0.0)
    if t < T_TR:
        force = -m * gravity - damping * m * v
    elif b % nb != ball_local:
        force = -m * gravity
    body_f[b] = body_f[b] + wp.spatial_vector(force, wp.vec3(0.0, 0.0, 0.0))


@wp.kernel(enable_backward=False)
def wrist_force(
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[wp.float32],
    nb: int,
    base_local: int,
    ball_local: int,
    m_tot: float,
    grav: float,
    step: wp.array[int],
    dt: float,
    body_f: wp.array[wp.spatial_vector],
):
    """From T_TR: F = M_tot a(t) + m_ball g z_up on the base COM, with the torque that puts M_tot a through the system
    COM and the ball-weight part through the ball COM."""
    w = wp.tid()
    t = (float(step[0]) + 0.5) * dt
    if t < T_TR:
        return
    a = script_acc(t)
    b0 = w * nb
    cs = wp.vec3(0.0, 0.0, 0.0)
    for i in range(nb):
        cs = cs + float(body_mass[b0 + i]) * wp.transform_point(body_q[b0 + i], body_com[b0 + i])
    cs = cs / m_tot
    cb = wp.transform_point(body_q[b0 + base_local], body_com[b0 + base_local])
    cball = wp.transform_point(body_q[b0 + ball_local], body_com[b0 + ball_local])
    f1 = m_tot * a
    f2 = wp.vec3(0.0, 0.0, float(body_mass[b0 + ball_local]) * grav)
    tq = wp.cross(cs - cb, f1) + wp.cross(cball - cb, f2)
    body_f[b0 + base_local] = body_f[b0 + base_local] + wp.spatial_vector(f1 + f2, tq)


@wp.kernel(enable_backward=False)
def ramp_targets(
    step: wp.array[int],
    dt: float,
    rate: float,
    q_open: float,
    q_close: float,
    idx: wp.array[int],
    target_q: wp.array[float],
):
    """Driver target for the substep t_n -> t_n + dt, at its midpoint."""
    t = (float(step[0]) + 0.5) * dt
    q = wp.clamp(q_open + rate * (t - float(T_CLOSE)), q_open, q_close)
    target_q[idx[wp.tid()]] = q


@wp.func
def rel_angle_x(q0rel: wp.quat, qb: wp.quat, qc: wp.quat):
    """Signed rotation of a child relative to the base about the child's local x since spawn (q0rel: spawn rotation)."""
    d = wp.mul(wp.quat_inverse(q0rel), wp.mul(wp.quat_inverse(qb), qc))
    s = float(1.0)  # noqa: UP018 (a dynamic Warp variable)
    if d[3] < 0.0:
        s = -1.0
    return 2.0 * wp.atan2(s * d[0], s * d[3])


@wp.kernel(enable_backward=False)
def joint_f_forces(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    nb: int,
    nd: int,
    base_l: int,
    spr_body: wp.array[int],
    spr_dof: wp.array[int],
    spr_rel0: wp.array[wp.quat],
    spr_q0: wp.array[float],
    spr_k: float,
    spr_ref: float,
    drv_body: wp.array[int],
    drv_dof: wp.array[int],
    drv_rel0: wp.array[wp.quat],
    mim_k: float,
    mim_d: float,
    joint_f: wp.array[float],
):
    """Explicit spring k (ref - q) on the spring-link joints and an optional penalty mimic on the two drivers."""
    w = wp.tid()
    b0 = w * nb
    qb = wp.transform_get_rotation(body_q[b0 + base_l])
    wb = wp.spatial_bottom(body_qd[b0 + base_l])
    for i in range(spr_body.shape[0]):
        qc = wp.transform_get_rotation(body_q[b0 + spr_body[i]])
        q = spr_q0[i] + rel_angle_x(spr_rel0[i], qb, qc)
        joint_f[w * nd + spr_dof[i]] = spr_k * (spr_ref - q)
    if mim_k > 0.0:
        qr = wp.transform_get_rotation(body_q[b0 + drv_body[0]])
        ql = wp.transform_get_rotation(body_q[b0 + drv_body[1]])
        er = rel_angle_x(drv_rel0[0], qb, qr) - rel_angle_x(drv_rel0[1], qb, ql)
        ax_r = wp.quat_rotate(qr, wp.vec3(1.0, 0.0, 0.0))
        ax_l = wp.quat_rotate(ql, wp.vec3(1.0, 0.0, 0.0))
        vr = wp.dot(wp.spatial_bottom(body_qd[b0 + drv_body[0]]) - wb, ax_r)
        vl = wp.dot(wp.spatial_bottom(body_qd[b0 + drv_body[1]]) - wb, ax_l)
        tq = mim_k * er + mim_d * (vr - vl)
        joint_f[w * nd + drv_dof[0]] = -tq
        joint_f[w * nd + drv_dof[1]] = tq


@wp.kernel(enable_backward=False)
def drive_joint_f(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    nb: int,
    nd: int,
    base_l: int,
    drv_body: wp.array[int],
    drv_dof: wp.array[int],
    drv_rel0: wp.array[wp.quat],
    step: wp.array[int],
    dt: float,
    rate: float,
    q_open: float,
    q_close: float,
    ke: float,
    kd: float,
    cap: float,
    joint_f: wp.array[float],
):
    """Explicit clipped driver PD (target ramp at the substep midpoint), added to joint_f."""
    w = wp.tid()
    b0 = w * nb
    t = (float(step[0]) + 0.5) * dt
    tgt = wp.clamp(q_open + rate * (t - float(T_CLOSE)), q_open, q_close)
    qb = wp.transform_get_rotation(body_q[b0 + base_l])
    wb = wp.spatial_bottom(body_qd[b0 + base_l])
    for i in range(2):
        qc = wp.transform_get_rotation(body_q[b0 + drv_body[i]])
        q = rel_angle_x(drv_rel0[i], qb, qc)
        ax = wp.quat_rotate(qc, wp.vec3(1.0, 0.0, 0.0))
        v = wp.dot(wp.spatial_bottom(body_qd[b0 + drv_body[i]]) - wb, ax)
        tq = wp.clamp(ke * (tgt - q) - kd * v, -cap, cap)
        joint_f[w * nd + drv_dof[i]] = joint_f[w * nd + drv_dof[i]] + tq


@wp.kernel(enable_backward=False)
def advance_step(step: wp.array[int]):
    step[0] = step[0] + 1


@wp.kernel(enable_backward=False)
def track_mujoco(
    nacon: wp.array[wp.int32],
    nefc: wp.array[wp.int32],
    ovf: wp.array[wp.int32],
    max_nacon: wp.array[wp.int32],
    max_nefc: wp.array[wp.int32],
    ovf_acc: wp.array[wp.int32],
):
    """Test mode: per-step maxima of MJWarp's contact / constraint counts and the OR of its overflow bits."""
    w = wp.tid()
    if w == 0:
        wp.atomic_max(max_nacon, 0, nacon[0])
    wp.atomic_max(max_nefc, 0, nefc[w])
    ovf_acc[w] = ovf_acc[w] | ovf[w]


@wp.func
def box_sdf(c: wp.vec3, h: wp.vec3):
    q = wp.vec3(wp.abs(c[0]) - h[0], wp.abs(c[1]) - h[1], wp.abs(c[2]) - h[2])
    o = wp.vec3(wp.max(q[0], 0.0), wp.max(q[1], 0.0), wp.max(q[2], 0.0))
    return wp.length(o) + wp.min(wp.max(q[0], wp.max(q[1], q[2])), 0.0)


@wp.func
def signed_x_angle(q: wp.quat):
    s = float(1.0)  # noqa: UP018 (a dynamic Warp variable)
    if q[3] < 0.0:
        s = -1.0
    return 2.0 * wp.atan2(s * q[0], s * q[3])


@wp.kernel(enable_backward=False)
def allworld_acc(
    body_q: wp.array[wp.transform],
    nb: int,
    base_l: int,
    ball_l: int,
    radius: float,
    pad_body: wp.array[int],
    pad_xf: wp.array[wp.transform],
    pad_half: wp.array[wp.vec3],
    cl_par: wp.array[int],
    cl_chd: wp.array[int],
    cl_pp: wp.array[wp.vec3],
    cl_pc: wp.array[wp.vec3],
    drv_r: int,
    drv_l: int,
    rel0_r: wp.quat,
    rel0_l: wp.quat,
    q0_base: wp.quat,
    after_close: int,
    frame: int,
    last: int,
    padb_r: int,
    padb_l: int,
    prel0_r: wp.quat,
    prel0_l: wp.quat,
    ball_b0: wp.vec3,
    bad: wp.array[int],
    bad_frame: wp.array[int],
    pen_peak: wp.array[float],
    pen_sum: wp.array[float],
    pen_n: wp.array[int],
    gap_peak: wp.array[float],
    gap_sum: wp.array[float],
    tilt_max: wp.array[float],
    mimic_peak: wp.array[float],
    end_pitch: wp.array[float],
    end_ball_b: wp.array[wp.vec3],
    end_mid_mm: wp.array[float],
):
    """Test mode, once per frame: every world's finiteness, pad penetration, loop gap, tilt, mimic and end state."""
    w = wp.tid()
    b0 = w * nb
    ok = int(1)  # noqa: UP018, RUF046 (a dynamic Warp variable)
    for i in range(nb):
        T = body_q[b0 + i]
        p = wp.transform_get_translation(T)
        r = wp.transform_get_rotation(T)
        if not (wp.isfinite(p) and wp.isfinite(r[0]) and wp.isfinite(r[1]) and wp.isfinite(r[2]) and wp.isfinite(r[3])):
            ok = 0
    if ok == 0:
        if bad[w] == 0:
            bad_frame[w] = frame
        bad[w] = 1
        return
    Tb = body_q[b0 + base_l]
    qb = wp.transform_get_rotation(Tb)
    dq = wp.mul(wp.quat_inverse(q0_base), qb)
    tilt = 2.0 * wp.atan2(wp.length(wp.vec3(dq[0], dq[1], dq[2])), wp.abs(dq[3]))
    tilt_max[w] = wp.max(tilt_max[w], tilt)
    c = wp.transform_get_translation(body_q[b0 + ball_l])
    if after_close != 0:
        for k in range(pad_body.shape[0]):
            T = wp.transform_multiply(body_q[b0 + pad_body[k]], pad_xf[k])
            cl = wp.transform_point(wp.transform_inverse(T), c)
            d = radius - box_sdf(cl, pad_half[k])
            if d >= -5.0e-4:
                pen_peak[w] = wp.max(pen_peak[w], d)
                pen_sum[w] = pen_sum[w] + d
                pen_n[w] = pen_n[w] + 1
        g = float(0.0)  # noqa: UP018 (a dynamic Warp variable)
        for k in range(cl_par.shape[0]):
            a = wp.transform_point(body_q[b0 + cl_par[k]], cl_pp[k])
            bpt = wp.transform_point(body_q[b0 + cl_chd[k]], cl_pc[k])
            g = wp.max(g, wp.length(a - bpt))
        gap_peak[w] = wp.max(gap_peak[w], g)
        gap_sum[w] = gap_sum[w] + g
        rr = wp.mul(wp.quat_inverse(rel0_r), wp.mul(wp.quat_inverse(qb), wp.transform_get_rotation(body_q[b0 + drv_r])))
        rl = wp.mul(wp.quat_inverse(rel0_l), wp.mul(wp.quat_inverse(qb), wp.transform_get_rotation(body_q[b0 + drv_l])))
        mimic_peak[w] = wp.max(mimic_peak[w], wp.abs(signed_x_angle(rr) - signed_x_angle(rl)))
    if last != 0:
        pr = wp.mul(
            wp.quat_inverse(prel0_r), wp.mul(wp.quat_inverse(qb), wp.transform_get_rotation(body_q[b0 + padb_r]))
        )
        pl = wp.mul(
            wp.quat_inverse(prel0_l), wp.mul(wp.quat_inverse(qb), wp.transform_get_rotation(body_q[b0 + padb_l]))
        )
        end_pitch[w] = 0.5 * (signed_x_angle(pr) + signed_x_angle(pl))
        end_ball_b[w] = wp.transform_point(wp.transform_inverse(Tb), c) - ball_b0
        mid = 0.5 * (
            wp.transform_get_translation(body_q[b0 + padb_r]) + wp.transform_get_translation(body_q[b0 + padb_l])
        )
        end_mid_mm[w] = 1000.0 * wp.length(c - mid)


# ------------------------------------------------------------------------------------------------------------- model
_DOFS = {
    int(newton.JointType.FREE): (6, 7),
    int(newton.JointType.FIXED): (0, 0),
    int(newton.JointType.REVOLUTE): (1, 1),
    int(newton.JointType.PRISMATIC): (1, 1),
    int(newton.JointType.BALL): (3, 4),
}


def _register(builder, kind):
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    if kind == "kamino":
        newton.solvers.SolverKamino.register_custom_attributes(builder)


def build_model(preset, world_count: int):
    """The 2F-85 and the ball, replicated ``world_count`` times at the same pose, with the preset's scene options:
    model.ball_joint ("separate": a free ball body; "child_free": the ball on a FREE joint below the base, one
    articulation per world), model.no_mimic (drop the finger-mirror joint equality), model.spring_mode ("model", or
    "joint_f": the spring link's spring as an explicit joint force), model.drive_mode ("model", or "joint_f": the driver
    PD as an explicit joint force)."""
    m, kind = preset.model, preset.kind
    gap = float(m.need("rigid_gap"))
    ball_joint = m.get("ball_joint", "separate")
    down = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi)
    xform = wp.transform(wp.vec3(0.0, 0.0, HOVER_Z), down)
    gb = newton.ModelBuilder()
    _register(gb, kind)
    gb.rigid_gap = gap
    gb.default_shape_cfg.gap = gap
    xml, loops, tmp = MJCF, [], None
    if ball_joint == "child_free":
        # import without the two connects, add the ball on a FREE joint below the base (extending the articulation),
        # then the two BALL loop joints with the frames a full import gives them
        ref = newton.ModelBuilder()
        _register(ref, kind)
        ref.add_mjcf(MJCF, xform=xform, floating=True)
        for j in range(ref.joint_count):
            if ref.joint_articulation[j] < 0:
                loops.append((int(ref.joint_parent[j]), int(ref.joint_child[j]), ref.joint_X_p[j], ref.joint_X_c[j]))
        assert len(loops) == 2, loops
        with open(MJCF) as f:
            text, n = re.subn(r"<connect\b[^>]*/>", "", f.read())
        assert n == 2, n
        tmp = tempfile.TemporaryDirectory(prefix="robotiq_2f85_")
        shutil.copytree(os.path.join(HERE, "assets"), os.path.join(tmp.name, "assets"))
        xml = os.path.join(tmp.name, "2f85.xml")
        with open(xml, "w") as f:
            f.write(text)
    gb.add_mjcf(xml, xform=xform, floating=True)
    if tmp is not None:
        tmp.cleanup()
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    grip_col = [i for i in range(gb.shape_count) if int(gb.shape_flags[i]) & collide]
    # convex-hull collision meshes; the gripper does not collide with itself (only the ball touches it)
    gb.approximate_meshes(
        "convex_hull", shape_indices=[i for i in grip_col if int(gb.shape_type[i]) == int(newton.GeoType.MESH)]
    )
    grip_col = [i for i in range(gb.shape_count) if int(gb.shape_flags[i]) & collide]
    for a in grip_col:
        for b in grip_col:
            if a < b:
                gb.add_shape_collision_filter_pair(a, b)
    if m.get("no_mimic", False):
        et = gb.custom_attributes["mujoco:equality_constraint_type"].values
        en = gb.custom_attributes["mujoco:equality_constraint_enabled"].values
        for k in list(et.keys() if isinstance(et, dict) else range(len(et))):
            if int(et[k]) == 2:  # mjEQ_JOINT: the finger mirror
                en[k] = False
    n_act = len(gb.custom_attributes["mujoco:ctrl_source"].values)
    gb.custom_attributes["mujoco:ctrl_source"].values[:n_act] = [
        newton.solvers.SolverMuJoCo.CtrlSource.JOINT_TARGET
    ] * n_act
    dof_start, q_start = [], []
    d = c = 0
    for jt in gb.joint_type:
        dof_start.append(d)
        q_start.append(c)
        dd, cc = _DOFS[int(jt)]
        d += dd
        c += cc

    def joint(name):
        hit = [i for i, lbl in enumerate(gb.joint_label) if lbl.endswith("/" + name) or lbl == name]
        assert len(hit) == 1, (name, hit)
        return hit[0]

    info = {}
    model_drive = m.get("drive_mode", "model") == "model"
    drivers = [joint("right_driver_joint"), joint("left_driver_joint")]
    for j in drivers:
        dof = dof_start[j]
        gb.joint_target_ke[dof] = DRIVER_KE if model_drive else 0.0
        gb.joint_target_kd[dof] = DRIVER_KD if model_drive else 0.0
        gb.joint_effort_limit[dof] = DRIVER_EFFORT
        gb.joint_target_q[q_start[j]] = CLOSE_RANGE[0]
        gb.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION if model_drive else newton.JointTargetMode.NONE)
    info["driver_joints"] = drivers
    springs = [joint("right_spring_link_joint"), joint("left_spring_link_joint")]
    info["spring_dofs"] = [dof_start[j] for j in springs]
    info["driver_dofs"] = [dof_start[j] for j in drivers]
    info["spring_k"] = float(gb.joint_stiffness[dof_start[springs[0]]])  # 0.05 N m/rad (MJCF)
    info["spring_ref"] = float(gb.joint_rest_q[q_start[springs[0]]])  # 2.62 rad (MJCF springref)
    info["spring_q0"] = [float(gb.joint_q[q_start[j]]) for j in springs]
    if m.get("spring_mode", "model") != "model":
        for j in springs:
            gb.joint_stiffness[dof_start[j]] = 0.0
    for j, lbl in enumerate(gb.joint_label):
        if "follower_joint" in lbl.split("/")[-1] and int(gb.joint_type[j]) == int(newton.JointType.REVOLUTE):
            gb.joint_damping[dof_start[j]] = FOLLOWER_DAMPING
    n_grip_bodies = gb.body_count
    ball_cfg = newton.ModelBuilder.ShapeConfig(mu=BALL_MU, gap=gap, density=BALL_DENSITY)
    bx = wp.transform(wp.vec3(0.0, 0.0, HOVER_Z - 0.145 + BALL_DZ), wp.quat_identity())
    if ball_joint == "child_free":
        assert gb.articulation_count == 1 and gb.articulation_end[0] == gb.joint_count
        base_body = next(i for i, lbl in enumerate(gb.body_label) if str(lbl).endswith("/base"))
        ob = gb.add_link(xform=bx, label="ball")
        gb.add_shape_sphere(ob, radius=BALL_RADIUS, cfg=ball_cfg, label="ball")
        jball = gb.add_joint_free(parent=base_body, child=ob, collision_filter_parent=False, label="ball_free_joint")
        assert jball == gb.articulation_end[0]
        gb.articulation_end[0] = jball + 1
        gb.joint_articulation[jball] = 0
        for parent, child, Xp, Xc in loops:
            gb.add_joint_ball(parent, child, parent_xform=Xp, child_xform=Xc)
    else:
        ob = gb.add_body(xform=bx, label="ball")
        gb.add_shape_sphere(ob, radius=BALL_RADIUS, cfg=ball_cfg, label="ball")
    labels = list(gb.body_label)
    info.update(ball_body=ob, n_grip_bodies=n_grip_bodies, bodies_per_world=gb.body_count,
                joints_per_world=gb.joint_count, qd_per_world=len(gb.joint_qd))  # fmt: skip
    info["base_body"] = next(i for i, s in enumerate(labels) if s.endswith("/base"))
    info["pad_bodies"] = [next(i for i, s in enumerate(labels) if s.endswith(f"/{sd}_pad")) for sd in ("right", "left")]
    info["driver_bodies"] = [
        next(i for i, s in enumerate(labels) if s.endswith(f"/{sd}_driver")) for sd in ("right", "left")
    ]
    info["spring_bodies"] = [
        next(i for i, s in enumerate(labels) if s.endswith(f"/{sd}_spring_link")) for sd in ("right", "left")
    ]

    scene = newton.ModelBuilder()
    _register(scene, kind)
    scene.rigid_gap = gap
    scene.default_shape_cfg.gap = gap
    scene.replicate(gb, world_count, spacing=(0.0, 0.0, 0.0))  # every world at the same pose; worlds do not interact
    return scene.finalize(), info


def geometry(model, info):
    """World 0's four pad boxes and two loop closures, for the pose-based metrics."""
    sb, st, sf = model.shape_body.numpy(), model.shape_type.numpy(), model.shape_flags.numpy()
    sx = model.shape_transform.numpy().astype(np.float64)
    ss = model.shape_scale.numpy().astype(np.float64)
    collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
    pads = []
    for i in range(model.shape_count):
        b = int(sb[i])
        if 0 <= b < info["n_grip_bodies"] and int(sf[i]) & collide and int(st[i]) == int(newton.GeoType.BOX):
            pads.append({"body": b, "xform": sx[i], "half": ss[i]})
    assert len(pads) == 4, pads
    jp, jc, ja, jt = (
        getattr(model, n).numpy() for n in ("joint_parent", "joint_child", "joint_articulation", "joint_type")
    )
    Xp, Xc = model.joint_X_p.numpy().astype(np.float64), model.joint_X_c.numpy().astype(np.float64)
    closures = [
        {"parent": int(jp[j]), "child": int(jc[j]), "p_parent": Xp[j, :3], "p_child": Xc[j, :3]}
        for j in range(info["joints_per_world"])
        if ja[j] < 0 and int(jt[j]) == int(newton.JointType.BALL)
    ]
    assert len(closures) == 2, closures
    return {"pads": pads, "closures": closures, "ball_body": info["ball_body"], "base_body": info["base_body"],
            "pad_bodies": info["pad_bodies"], "driver_bodies": info["driver_bodies"]}  # fmt: skip


# ----------------------------------------------------------------------------- pose-based metrics (as the study scored)
def qconj(q):
    return np.concatenate([-q[..., :3], q[..., 3:4]], axis=-1)


def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
         aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], axis=-1)  # fmt: skip


def qrot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def tinv_point(T, x):
    """Body-frame coordinates of world point x for poses T [..., 7]."""
    return qrot(qconj(T[..., 3:]), x - T[..., :3])


def rel_angle_deg(bq, base, body):
    """Signed rotation of ``body`` relative to ``base`` about the body's own x axis since frame 0 [deg]."""
    rel = qmul(qconj(bq[:, base, 3:]), bq[:, body, 3:])
    d = qmul(qconj(rel[0])[None, :], rel)
    sgn = np.where(d[..., 3] < 0.0, -1.0, 1.0)
    return np.degrees(2.0 * np.arctan2(sgn * d[..., 0], sgn * d[..., 3]))


def sphere_box_dist(c_local, half):
    q = np.abs(c_local) - half
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


def signals(t, bq, geom):
    """Pose-derived signals of one world: bq [frames, bodies, 7] float64 (frame 0 = spawn)."""
    base, ball = geom["base_body"], geom["ball_body"]
    pr = rel_angle_deg(bq, base, geom["pad_bodies"][0])
    pl = rel_angle_deg(bq, base, geom["pad_bodies"][1])
    bb = tinv_point(bq[:, base], bq[:, ball, :3])
    dq = qmul(qconj(bq[0, base, 3:])[None, :], bq[:, base, 3:])
    out = {
        "t": t,
        "pitch": 0.5 * (pr + pl),
        "ball_b": 1e3 * (bb - bb[0]),
        "tilt": np.degrees(2.0 * np.arctan2(np.linalg.norm(dq[..., :3], axis=-1), np.abs(dq[..., 3]))),
    }
    dr = rel_angle_deg(bq, base, geom["driver_bodies"][0])
    dl = rel_angle_deg(bq, base, geom["driver_bodies"][1])
    out["mimic_mrad"] = 1e3 * np.radians(np.abs(dr - dl))
    gaps = []
    for cl in geom["closures"]:
        pa = bq[:, cl["parent"], :3] + qrot(bq[:, cl["parent"], 3:], cl["p_parent"])
        pb = bq[:, cl["child"], :3] + qrot(bq[:, cl["child"], 3:], cl["p_child"])
        gaps.append(np.linalg.norm(pa - pb, axis=-1))
    out["gap_mm"] = 1e3 * np.stack(gaps, axis=1)
    pen = []
    for s in geom["pads"]:
        cl = tinv_point(bq[:, s["body"]], bq[:, ball, :3])
        cl = qrot(qconj(s["xform"][3:])[None, :], cl - s["xform"][None, :3])
        pen.append(BALL_RADIUS - sphere_box_dist(cl, s["half"]))
    out["pad_pen_mm"] = 1e3 * np.stack(pen, axis=1)
    mid = 0.5 * (bq[:, geom["pad_bodies"][0], :3] + bq[:, geom["pad_bodies"][1], :3])
    out["ball_mid_mm"] = 1e3 * np.linalg.norm(bq[:, ball, :3] - mid, axis=1)
    out["ball_speed_mm_s"] = 1e3 * np.linalg.norm(np.gradient(bq[:, ball, :3], t, axis=0), axis=1)
    return out


def window_means(sig):
    res = {}
    for name, (a, b) in WINDOWS.items():
        m = (sig["t"] >= a - 1e-9) & (sig["t"] <= b + 1e-9)
        res[name] = {"pitch": float(sig["pitch"][m].mean()), "ball_b": sig["ball_b"][m].mean(axis=0)}
    return res


def score_world(sig, ref):
    """Tier metrics of one world against the reference (reference.json)."""
    t = sig["t"]
    out = {"finite": bool(np.isfinite(sig["pitch"]).all() and np.isfinite(sig["ball_b"]).all())}
    if not out["finite"]:
        return out
    after = t > float(T_CLOSE) + 1e-9
    pen = sig["pad_pen_mm"][after]
    act = pen >= -ACTIVE_MM
    t_c = None
    if act.any():
        v = pen[act]
        out.update(
            pad_pen_mean_mm=float(v.mean()), pad_pen_p99_mm=float(np.percentile(v, 99)), pad_pen_peak_mm=float(v.max())
        )
        t_c = float(t[after][np.flatnonzero(act.any(axis=1))[0]])
    out["t_contact"] = t_c
    g = sig["gap_mm"][after]
    out["gap_mean_mm"], out["gap_peak_mm"] = float(g.mean()), float(g.max())
    out["mimic_peak_mrad"] = float(sig["mimic_mrad"][after].max())
    out["tilt_max_deg"] = float(sig["tilt"].max())
    wr, wf = window_means(sig), ref["windows"]
    out["pitch_err_deg"] = max(abs(wr[k]["pitch"] - wf[k]["pitch"]) for k in WINDOWS)
    out["ball_err_mm"] = max(float(np.linalg.norm(wr[k]["ball_b"] - np.asarray(wf[k]["ball_b"]))) for k in WINDOWS)
    d_run = wr["after_shake"]["ball_b"] - wr["grasp"]["ball_b"]
    d_ref = np.asarray(wf["after_shake"]["ball_b"]) - np.asarray(wf["grasp"]["ball_b"])
    out["slip_mm"] = float(np.linalg.norm(d_run - d_ref))
    if t_c is not None:  # settle: last time after first contact (before the transport) outside the grasp-window band
        m = (t >= t_c) & (t < float(T_TR) - 1e-9)
        outside = (np.abs(sig["pitch"][m] - wr["grasp"]["pitch"]) > SETTLE_PITCH_DEG) | (
            np.linalg.norm(sig["ball_b"][m] - wr["grasp"]["ball_b"], axis=1) > SETTLE_BALL_MM
        )
        out["settle_s"] = float(t[m][np.flatnonzero(outside)[-1]] - t_c) if outside.any() else 0.0
    # information: largest error against the reference during the transport (its 60 Hz frames)
    rs = ref["series"]
    tr = t >= float(T_TR)
    rp = np.interp(t[tr], rs["t"], rs["pitch"])
    rb = np.stack([np.interp(t[tr], rs["t"], np.asarray(rs["ball_b"])[:, i]) for i in range(3)], axis=1)
    out["transport_pitch_err_max_deg"] = float(np.abs(sig["pitch"][tr] - rp).max())
    out["transport_ball_err_max_mm"] = float(np.linalg.norm(sig["ball_b"][tr] - rb, axis=1).max())
    out["held"] = bool(sig["ball_mid_mm"][-1] < 1e3 * HELD_DIST and sig["ball_speed_mm_s"][-1] < 20.0)
    out["pitch_end_deg"] = float(sig["pitch"][-1])
    return out


def sample_worlds(n: int, k: int = SAMPLE_K) -> list[int]:
    """World 0, ``k`` worlds spread over the interior and the last world."""
    if n <= 1:
        return [0]
    inner = np.linspace(1, n - 2, k).round().astype(int) if n > 2 else np.array([], dtype=int)
    return sorted({0, n - 1, *[int(x) for x in inner if 0 < x < n - 1]})


# ----------------------------------------------------------------------------------------------------------- example
class Example:
    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.world_count = int(getattr(args, "world_count", 1) or 1)
        self.fps = self.preset.fps
        assert self.fps == FPS, "the script and the reference are at 60 fps"
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.model, self.info = build_model(self.preset, self.world_count)
        info, model, device = self.info, self.model, self.model.device
        self.nb = info["bodies_per_world"]
        self.build_solver()
        self.state_0 = model.state()
        self.state_1 = model.state()
        self.control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        if self.preset.kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)

        W, nj = self.world_count, info["joints_per_world"]
        tstart = (
            model.joint_target_q_start if hasattr(model, "joint_target_q_start") else model.joint_qd_start
        ).numpy()
        self._driver_idx = wp.array(
            [int(tstart[w * nj + j]) for w in range(W) for j in info["driver_joints"]], dtype=int, device=device
        )
        self._step = wp.zeros(1, dtype=int, device=device)
        self._gravity = wp.vec3(0.0, 0.0, -GRAV)
        bm = model.body_mass.numpy()[: self.nb].astype(np.float64)
        self._m_tot = float(bm.sum())
        self._bq_spawn = self.state_0.body_q.numpy()[: self.nb].astype(np.float64)
        self._joint_f_inputs = self._make_joint_f_inputs()

        self.geom = geometry(model, info)
        self._frame = 0
        if self.test_mode:
            self._init_test()

        self.viewer.set_model(model)
        pos, pitch, yaw = camera_from_eye((0.06, -0.40, 0.31), (0.0, 0.0, 0.28))
        self.viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
        self.capture()

    def _make_solver(self):
        """The preset's solver; Steel's ``deterministic`` is a warp.DeterministicMode, written by name in presets.toml."""
        settings = dict(self.preset.solver)
        mode = settings.get("deterministic")
        if not isinstance(mode, str):
            return self.preset.make_solver(self.model)
        del settings["deterministic"]
        preset = dataclasses.replace(
            self.preset, solver=presets.Settings(settings, f"{self.preset.path} [{self.preset.name}.solver]")
        )
        return preset.make_solver(self.model, deterministic=getattr(wp.DeterministicMode, mode))

    def _make_pipeline(self):
        """The Newton collision pipeline with the preset's contact budget per world (None: the solver collides)."""
        col = self.preset.collision
        if "rigid_contact_max_per_world" not in col:
            return None
        kw = {"rigid_contact_max": int(col.need("rigid_contact_max_per_world")) * self.world_count}
        if isinstance(col.get("deterministic"), bool):  # TOML has no enums: true means RUN_TO_RUN
            kw["deterministic"] = (
                wp.DeterministicMode.RUN_TO_RUN if col["deterministic"] else wp.DeterministicMode.NOT_GUARANTEED
            )
        return newton.CollisionPipeline(self.model, **kw)

    def build_solver(self):
        """Build the solver, its collision pipeline and contacts; the tuner calls this again to swap it."""
        col = self.preset.collision
        self.pipeline = None
        if col.get("build_before_solver", False):
            # the pipeline publishes rigid_contact_max to the model, and Steel sizes its contact scratch from it
            self.pipeline = self._make_pipeline()
        self.solver = self._make_solver()
        if self.pipeline is None:
            self.pipeline = self._make_pipeline()
        self.contacts = self.pipeline.contacts() if self.pipeline is not None else None
        kind = self.preset.kind
        if kind == "steel":
            # no free-body damping: MuJoCo and Kamino have none, and the ball and the floating base are free bodies
            st = getattr(self.model, "steel", None)
            for name in ("rigid_body_angular_damping", "rigid_body_linear_damping"):
                arr = getattr(st, name, None) if st is not None else None
                if arr is not None:
                    arr.fill_(0.0)
            if hasattr(self.solver, "_default_angular_damping"):
                self.solver._default_angular_damping.fill_(0.0)
        self._mj_track = None
        if kind == "mujoco":
            self._apply_mujoco_params()
            if self.test_mode:
                nw = int(self.solver.mjw_data.nefc.shape[0])
                self._mj_track = [
                    wp.zeros(1, dtype=wp.int32),
                    wp.zeros(1, dtype=wp.int32),
                    wp.zeros(nw, dtype=wp.int32),
                ]

    def _apply_mujoco_params(self):
        """model.eq_solref / eq_solimp on the two connects and the finger mirror, geom_solref / geom_solimp on every
        geom (contacts), written into the MJWarp model after it is built (as the study did)."""
        import mujoco_warp as mjw

        mm = self.solver.mjw_model
        mm.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~MJ_ITERATION_BITS
        for key in ("eq_solref", "eq_solimp", "geom_solref", "geom_solimp"):
            if key not in self.preset.model:
                continue
            arr = getattr(mm, key)
            a = arr.numpy()
            val = np.asarray(self.preset.model[key], dtype=a.dtype)
            if key.startswith("eq_"):
                a[:, :3, : len(val)] = val
            else:
                a[..., : len(val)] = val
            arr.assign(a)

    def _make_joint_f_inputs(self):
        """Kernel inputs for model.spring_mode / mimic_penalty / drive_mode = "joint_f" (None when the preset uses none)."""
        m, info = self.preset.model, self.info
        spring_jf = m.get("spring_mode", "model") == "joint_f"
        mk, md = (float(x) for x in m.get("mimic_penalty", (0.0, 0.0)))
        self._drive_jf = m.get("drive_mode", "model") == "joint_f"
        if not (spring_jf or mk > 0.0 or self._drive_jf):
            return None
        base = info["base_body"]
        bq = self._bq_spawn

        def rel0(body):
            return wp.quat(*[float(x) for x in qmul(qconj(bq[base, 3:]), bq[body, 3:])])

        sb = info["spring_bodies"] if spring_jf else []
        return [
            self.nb, info["qd_per_world"], base,
            wp.array(sb, dtype=int), wp.array(info["spring_dofs"][: len(sb)], dtype=int),
            wp.array([rel0(b) for b in sb], dtype=wp.quat), wp.array(info["spring_q0"][: len(sb)], dtype=float),
            info["spring_k"], info["spring_ref"],
            wp.array(info["driver_bodies"], dtype=int), wp.array(info["driver_dofs"], dtype=int),
            wp.array([rel0(b) for b in info["driver_bodies"]], dtype=wp.quat), mk, md,
        ]  # fmt: skip

    def _warm_up(self):
        """One eager frame, then the states, targets, forces and step counter back as they were (the study's protocol):
        anything a solver sets up lazily on its first step runs outside the graph."""
        arrays = [a for st in (self.state_0, self.state_1) for a in vars(st).values() if isinstance(a, wp.array)]
        arrays += [self.control.joint_target_q, self.control.joint_f, self._step]
        saved = [a.numpy().copy() for a in arrays]
        self.simulate()
        wp.synchronize()
        for a, v in zip(arrays, saved, strict=True):
            a.assign(v)
        if self.preset.kind == "mujoco":
            self.solver.mjw_data.qacc_warmstart.zero_()
        if self.preset.kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)
        for a in self._mj_track or []:
            a.zero_()

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            self._warm_up()
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        model, info, W = self.model, self.info, self.world_count
        for substep in range(self.sim_substeps):
            wp.launch(
                ramp_targets,
                dim=len(self._driver_idx),
                inputs=[self._step, self.sim_dt, CLOSE_RATE, CLOSE_RANGE[0], CLOSE_RANGE[1], self._driver_idx],
                outputs=[self.control.joint_target_q],
            )
            if self.pipeline is not None:
                self.pipeline.collide(self.state_0, self.contacts)
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            jf = self._joint_f_inputs
            if jf is not None:
                self.control.joint_f.zero_()
                wp.launch(
                    joint_f_forces,
                    dim=W,
                    inputs=[self.state_0.body_q, self.state_0.body_qd, *jf],
                    outputs=[self.control.joint_f],
                )
                if self._drive_jf:
                    wp.launch(
                        drive_joint_f,
                        dim=W,
                        inputs=[self.state_0.body_q, self.state_0.body_qd, *jf[:3], *jf[9:12], self._step, self.sim_dt,
                                CLOSE_RATE, CLOSE_RANGE[0], CLOSE_RANGE[1], DRIVER_KE, DRIVER_KD, DRIVER_EFFORT],
                        outputs=[self.control.joint_f],
                    )  # fmt: skip
            wp.launch(
                hold_forces,
                dim=model.body_count,
                inputs=[model.body_mass, self.state_0.body_qd, self._gravity, wp.float32(HOLD_DAMPING), self.nb,
                        info["ball_body"], self._step, self.sim_dt],
                outputs=[self.state_0.body_f],
            )  # fmt: skip
            wp.launch(
                wrist_force,
                dim=W,
                inputs=[self.state_0.body_q, model.body_com, model.body_mass, self.nb, info["base_body"],
                        info["ball_body"], self._m_tot, GRAV, self._step, self.sim_dt],
                outputs=[self.state_0.body_f],
            )  # fmt: skip
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self._mj_track is not None:
                d = self.solver.mjw_data
                wp.launch(
                    track_mujoco,
                    dim=self._mj_track[2].shape[0],
                    inputs=[d.nacon, d.nefc, d.overflow],
                    outputs=self._mj_track,
                )
            wp.launch(advance_step, dim=1, inputs=[self._step])
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # the graph starts from state_0 every frame: with an odd count, copy the last result back
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        if self.test_mode and self._frame < FRAMES:
            self._record(self._frame)
        self._frame += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    # ------------------------------------------------------------------------------------------------------- check
    def _init_test(self):
        W, dev, g, info = self.world_count, self.model.device, self.geom, self.info
        self._sample = sample_worlds(W)
        self._frames = {w: [] for w in self._sample}
        self._acc = {
            "bad": wp.zeros(W, dtype=int, device=dev), "bad_frame": wp.full(W, -1, dtype=int, device=dev),
            "pen_peak": wp.full(W, -1.0, dtype=float, device=dev), "pen_sum": wp.zeros(W, dtype=float, device=dev),
            "pen_n": wp.zeros(W, dtype=int, device=dev), "gap_peak": wp.zeros(W, dtype=float, device=dev),
            "gap_sum": wp.zeros(W, dtype=float, device=dev), "tilt_max": wp.zeros(W, dtype=float, device=dev),
            "mimic_peak": wp.zeros(W, dtype=float, device=dev), "end_pitch": wp.zeros(W, dtype=float, device=dev),
            "end_ball_b": wp.zeros(W, dtype=wp.vec3, device=dev), "end_mid_mm": wp.zeros(W, dtype=float, device=dev),
        }  # fmt: skip
        bq0 = self._bq_spawn
        base, ball = info["base_body"], info["ball_body"]

        def rel0(body):
            return wp.quat(*[float(x) for x in qmul(qconj(bq0[base, 3:]), bq0[body, 3:])])

        pads, cls = g["pads"], g["closures"]
        dr, dl = info["driver_bodies"]
        pr, pl = info["pad_bodies"]
        self._acc_inputs = [
            self.nb, base, ball, BALL_RADIUS,
            wp.array([p["body"] for p in pads], dtype=int),
            wp.array([wp.transform(wp.vec3(*p["xform"][:3]), wp.quat(*p["xform"][3:])) for p in pads], dtype=wp.transform),
            wp.array([wp.vec3(*p["half"]) for p in pads], dtype=wp.vec3),
            wp.array([c["parent"] for c in cls], dtype=int), wp.array([c["child"] for c in cls], dtype=int),
            wp.array([wp.vec3(*c["p_parent"]) for c in cls], dtype=wp.vec3),
            wp.array([wp.vec3(*c["p_child"]) for c in cls], dtype=wp.vec3),
            dr, dl, rel0(dr), rel0(dl), wp.quat(*[float(x) for x in bq0[base, 3:]]),
        ]  # fmt: skip
        self._acc_tail = [
            pr,
            pl,
            rel0(pr),
            rel0(pl),
            wp.vec3(*[float(x) for x in tinv_point(bq0[base], bq0[ball, :3])]),
        ]
        self._contacts_max = 0

    def _record(self, f):
        """After frame f: the all-world accumulator, the sampled worlds' poses and the contact count."""
        tt = (f + 1) / FPS
        names = ("bad", "bad_frame", "pen_peak", "pen_sum", "pen_n", "gap_peak", "gap_sum", "tilt_max", "mimic_peak",
                 "end_pitch", "end_ball_b", "end_mid_mm")  # fmt: skip
        wp.launch(
            allworld_acc,
            dim=self.world_count,
            inputs=[self.state_0.body_q, *self._acc_inputs, int(tt > float(T_CLOSE) + 1e-9), f, int(f == FRAMES - 1),
                    *self._acc_tail],
            outputs=[self._acc[k] for k in names],
        )  # fmt: skip
        bq = self.state_0.body_q.numpy()
        for w in self._sample:
            self._frames[w].append(bq[w * self.nb : (w + 1) * self.nb].astype(np.float64))
        if self.contacts is not None:
            self._contacts_max = max(self._contacts_max, int(self.contacts.rigid_contact_count.numpy()[0]))

    def metrics(self) -> dict:
        """Tier metrics: worst over the sampled worlds, plus the all-world pass."""
        with open(os.path.join(HERE, "reference.json")) as f:
            ref = json.load(f)
        n = len(next(iter(self._frames.values())))
        t = np.arange(n + 1, dtype=np.float64) / FPS
        per_world = []
        for w in self._sample:
            bq = np.concatenate([self._bq_spawn[None], np.stack(self._frames[w])], axis=0)
            per_world.append(score_world(signals(t, bq, self.geom), ref))
        fin = [s for s in per_world if s.get("finite")]
        worst = {
            "finite_sampled": len(fin) == len(per_world),
            "held_sampled": len(fin) == len(per_world) and all(s["held"] for s in fin),
        }
        for k in (*TIERS_H, "transport_pitch_err_max_deg", "transport_ball_err_max_mm"):
            vals = [s.get(k) for s in fin if s.get(k) is not None]
            worst[k] = float(max(vals)) if vals and len(fin) == len(per_world) else None
        a = {k: v.numpy() for k, v in self._acc.items()}
        ok = a["bad"] == 0
        touched = ok & (a["pen_n"] > 0)
        aw = {"worlds": self.world_count, "nonfinite": int((~ok).sum()),
              "held": int(((a["end_mid_mm"] < 1e3 * HELD_DIST) & ok).sum())}  # fmt: skip
        if ok.any():
            aw.update(
                gap_peak_mm=float(1e3 * a["gap_peak"][ok].max()),
                gap_mean_mm_max=float(1e3 * (a["gap_sum"][ok] / max(1, round(FRAMES - FPS * float(T_CLOSE)))).max()),
                tilt_max_deg=float(np.degrees(a["tilt_max"][ok].max())),
                mimic_peak_mrad=float(1e3 * a["mimic_peak"][ok].max()),
                end_pitch_err_deg=float(np.abs(np.degrees(a["end_pitch"][ok].astype(np.float64)) - ref["end"]["pitch"]).max()),
                end_ball_err_mm=float(np.linalg.norm(1e3 * a["end_ball_b"][ok].astype(np.float64) - np.asarray(ref["end"]["ball_b"])[None], axis=1).max()),
            )  # fmt: skip
        if touched.any():
            aw["pad_pen_peak_mm"] = float(1e3 * a["pen_peak"][touched].max())
        health = {"contacts_max": self._contacts_max}
        if self.contacts is not None:
            health["contact_capacity"] = int(self.contacts.rigid_contact_max)
        if self._mj_track is not None:
            ovf = int(np.bitwise_or.reduce(self._mj_track[2].numpy()))
            health.update(mj_max_nacon=int(self._mj_track[0].numpy()[0]), mj_max_nefc=int(self._mj_track[1].numpy()[0]),
                          mj_overflow_bits=ovf)  # fmt: skip
        return {"preset": self.preset.name, "worlds": self.world_count, "frames": n, "sampled_worlds": self._sample,
                "worst": worst, "all_worlds": aw, "health": health}  # fmt: skip

    def test_final(self):
        """Tier H of the study over the whole script, on the sampled worlds and on every world."""
        for name in ("body_q", "body_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        assert self._frame >= FRAMES, (
            f"check needs the whole script ({FRAMES} frames, --num-frames {FRAMES}); ran {self._frame}"
        )
        if self.preset.kind == "steel":
            self.solver.check_constraint_capacity()  # dropped contact or loop rows invalidate the run
        r = self.metrics()
        print("loop_robotiq_curl metrics: " + json.dumps(r))
        worst, aw, h = r["worst"], r["all_worlds"], r["health"]
        fails = []
        if not (worst["finite_sampled"] and aw["nonfinite"] == 0):
            fails.append(f"non-finite worlds ({aw['nonfinite']})")
        if not (worst["held_sampled"] and aw["held"] == self.world_count):
            fails.append(f"ball dropped ({self.world_count - aw['held']} worlds)")
        for k, lim in TIERS_H.items():
            v = worst.get(k)
            if k not in PROPOSED and (v is None or not np.isfinite(v) or v > lim):
                fails.append(f"{k} {v if v is None else round(v, 4)} > {lim}")
        for k, lim in (("pad_pen_peak_mm", TIERS_H["pad_pen_peak_mm"]), ("gap_peak_mm", TIERS_H["gap_peak_mm"]),
                       ("tilt_max_deg", TIERS_H["tilt_max_deg"]), ("mimic_peak_mrad", TIERS_H["mimic_peak_mrad"]),
                       ("end_pitch_err_deg", TIERS_H["pitch_err_deg"]), ("end_ball_err_mm", TIERS_H["ball_err_mm"])):  # fmt: skip
            v = aw.get(k)
            if v is None or v > lim:
                fails.append(f"all-world {k} {v if v is None else round(v, 4)} > {lim}")
        if "contact_capacity" in h and h["contacts_max"] >= h["contact_capacity"]:
            fails.append(f"contact buffer full ({h['contacts_max']} of {h['contact_capacity']})")
        if h.get("mj_overflow_bits", 0) & ~MJ_ITERATION_BITS:
            fails.append(f"MJWarp capacity overflow (bits {h['mj_overflow_bits']})")
        assert not fails, "tier H missed: " + "; ".join(fails)

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
