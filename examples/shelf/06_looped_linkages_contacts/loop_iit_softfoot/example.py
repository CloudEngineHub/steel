# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example IIT SoftFoot on a load rig
#
# The IIT SoftFoot (MuJoCo Menagerie, softfoot.xml in this folder) pressed onto a bar, a step and a rock by the
# Menagerie test rig. The foot is five chains of nine phalanges on rolling joints, closed onto the frontal arch by
# five ball joints, with joint springs: under load the chains wrap around whatever is under the sole.
#
# Each rolling joint is two parallel hinges 13 mm apart coupled q1 = q2. Newton's MJCF importer merges two offset
# hinges in one body into one joint, so the model is built here from MuJoCo's compile of the vendor file: a light
# virtual body (0.1 g) sits between the two hinges, which keeps the vendor's kinematics exactly. That gives 95 bodies
# (rig carriage, attachment cube, posterior arch, heel, frontal arch, 45 phalanges, 45 virtual bodies), 94 DOFs, the
# 45 couplings as mimic joints and the five <connect> loops as BALL loop joints. Vendor inertias, armature, damping,
# springs and hinge ranges; the 46 collision boxes (heel and phalanges); no self-collision. Contact is frictionless
# (friction_mode NONE): with friction the pose under load depends on where each phalanx first sticks, so even
# converged references disagree by up to a degree. The three collision meshes (cube and arches) never come within
# 16 mm of an obstacle and are left out. When drawn, the viewer shows the vendor meshes (softfoot_visual_meshes.npz,
# decimated, visual only) in place of the collision boxes; headless runs build the model without them.
#
# The rig: a 1 kg carriage on a horizontal slide (PD, its scripted velocity as the velocity target) carries the
# vertical load slide of the Menagerie scene.xml (position drive 1000 N/m, damping 100 N s/m) holding the foot's
# cube. Obstacles are shared by all worlds (world spacing 0): ground, the rig's bar (capsule r 25 mm), a 20 mm step
# under the forefoot and a rock (sphere r 30 mm, buried to its centre, 25 mm off the centre line). At each obstacle
# the foot comes down to 3 mm above first touch, is loaded to 110 N above touch, held 0.6 s, loaded to 235 N, held
# 0.6 s, released and lifted, then carried 0.5 m to the next: 10.5 s, 630 frames at 60 fps. The targets come from a
# table indexed by a device step counter inside the CUDA graph, each the target at the end of its solver step.
#
# check scores the whole run against a float64 MuJoCo C reference (reference.json): a frozen external study output.
# make_reference.py next to this file reduces the study's float64 series to it, but that series is not shipped, so
# reference.json cannot be regenerated from this repo. The tier H metrics:
# penetration into the analytic obstacles, loop-closure gap, rolling-joint (mimic) error, the 45 phalanx angles in
# the six load holds, the settle time after each load ramp and the vendor tendon lengths. See README.md.
#
# Command: python -m shelf run loop_iit_softfoot --world-count 16
#
###########################################################################

from __future__ import annotations

import json
import math
import os
import types
from typing import ClassVar

import newton
import newton.examples
import numpy as np
import warp as wp

from common import presets
from common.steel_scenes import camera_from_eye

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "softfoot.xml")

GRAV = 9.81
MV, IV = 1.0e-4, 1.0e-9  # virtual body mass [kg] and isotropic inertia [kg m^2]
RIG_Z = 0.2  # height of the rig's load slide origin (scene.xml sf_origin) [m]
CART_MASS, CART_I = 1.0, 0.01  # carriage mass [kg] and inertia [kg m^2]
X_KE, X_KD = 2.0e4, 1.0e3  # carriage PD [N/m], [N s/m]
Z_KE, Z_DAMP = 1000.0, 100.0  # load slide drive [N/m] and joint damping [N s/m] (scene.xml)

# obstacles (world frame) [m]
BAR = dict(x=0.0, r=0.025, half=0.1)
STATIONS = [0.0, 0.5, 1.0]  # carriage x at the three presses
STEP = dict(x0=0.55, x1=0.85, h=0.02, half_y=0.12)  # box top at z = h; its rear edge 50 mm in front of the cube axis
ROCK = dict(x=1.0, y=0.025, z=0.0, r=0.03)

# load script [s]
L1, L2 = 110.0, 235.0  # drive preload above first touch [N] (+ the foot's ~9 N weight on the obstacle)
T_HANG = 0.3
PH = dict(approach=0.5, ramp1=0.3, hold1=0.6, ramp2=0.3, hold2=0.6, release=0.5)
T_TRAVEL = 0.8
T_TAIL = 0.2
APPROACH_GAP = 0.003  # the approach ends this far above first touch [m]
Z_TOUCH = [0.0746, 0.0788, 0.0697]  # load-slide travel at first touch per obstacle (quasi-static, on the reference) [m]

# tier H of the showcase row (check bounds)
LIMITS = dict(
    pen_mean_mm=0.1,
    pen_p99_mm=0.35,
    pen_peak_mm=0.5,
    gap_mean_mm=0.05,
    gap_peak_mm=0.15,
    angle_hold_deg=0.3,
    settle_s=0.3,
    mimic_peak_mrad=5.0,
    tendon_max_m=0.286,
)
ACTIVE_MM = -0.5  # a box-obstacle pair counts for penetration from 0.5 mm apart
SETTLE_BAND_DEG = 0.1
HOLD_AVG_S = 0.2
END_AVG_S = 0.1
IGNORED_MJW_OVERFLOW = (1 << 9) | (1 << 10)  # MJWarp ITERATIONS, LS_ITERATIONS: iteration caps, not capacity


# ------------------------------------------------------------------------------------------------- load script
def _smooth(t, t0, t1):
    if t <= t0:
        return 0.0, 0.0
    if t >= t1:
        return 1.0, 0.0
    x = (t - t0) / (t1 - t0)
    return x * x * (3 - 2 * x), 6 * x * (1 - x) / (t1 - t0)


def station_starts():
    starts, s = [], T_HANG
    for _ in STATIONS:
        starts.append(s)
        s += sum(PH.values()) + T_TRAVEL
    return starts


DURATION = station_starts()[-1] + sum(PH.values()) + T_TAIL  # 10.5 s


def phase_times(s):
    """Absolute phase boundaries [s] of a press starting at s."""
    out, t = {}, s
    for k, v in PH.items():
        out[k] = (t, t + v)
        t += v
    return out


def hold_windows():
    """[(station, level, t_ramp_end, t_hold_end)] of the six load holds."""
    w = []
    for i, s in enumerate(station_starts()):
        p = phase_times(s)
        w.append((i, 1, p["hold1"][0], p["hold1"][1]))
        w.append((i, 2, p["hold2"][0], p["hold2"][1]))
    return w


def targets(t):
    """Rig targets (x, z, xd, zd) [m, m, m/s, m/s] at time t (z = load slide travel, positive down)."""
    starts = station_starts()
    x, xd = STATIONS[0], 0.0
    for i in range(1, len(STATIONS)):
        p = phase_times(starts[i - 1])
        a, da = _smooth(t, p["release"][1], p["release"][1] + T_TRAVEL)
        x += (STATIONS[i] - STATIONS[i - 1]) * a
        xd += (STATIONS[i] - STATIONS[i - 1]) * da
    z, zd = 0.0, 0.0
    for i, s in enumerate(starts):
        p = phase_times(s)
        if t < p["approach"][0] or t > p["release"][1] + 1e-12:
            continue
        zt = Z_TOUCH[i]
        za = zt - APPROACH_GAP
        z1 = zt + L1 / Z_KE
        z2 = zt + L2 / Z_KE
        a0, d0 = _smooth(t, *p["approach"])
        a1, d1 = _smooth(t, *p["ramp1"])
        a2, d2 = _smooth(t, *p["ramp2"])
        a3, d3 = _smooth(t, *p["release"])
        z = za * a0 + (z1 - za) * a1 + (z2 - z1) * a2 - z2 * a3
        zd = za * d0 + (z1 - za) * d1 + (z2 - z1) * d2 - z2 * d3
    return x, z, xd, zd


# ------------------------------------------------------------------------------------------- the vendor model
def _quat_mat(q):  # wxyz -> R
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _f(v):
    return " ".join(repr(float(x)) for x in np.ravel(v))


_VENDOR_CACHE = {}


def vendor_model():
    """softfoot.xml compiled by MuJoCo, without its mesh geoms (meshes are not shipped; every body has an explicit
    <inertial>, so they carry no mass)."""
    if "m" not in _VENDOR_CACHE:
        import mujoco

        spec = mujoco.MjSpec.from_file(VENDOR)
        for g in [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            spec.delete(g)
        for m in list(spec.meshes):
            spec.delete(m)
        _VENDOR_CACHE["m"] = spec.compile()
    return _VENDOR_CACHE["m"]


def rig_mjcf(vm):
    """MJCF of the rig and the foot with a virtual body between the two hinges of each rolling joint."""
    import mujoco

    name = lambda b: vm.body(b).name
    kids = {b: [c for c in range(1, vm.nbody) if vm.body_parentid[c] == b and c != b] for b in range(vm.nbody)}
    jnts = {b: [j for j in range(vm.njnt) if vm.jnt_bodyid[j] == b] for b in range(vm.nbody)}
    lines = []

    def inertial(b):
        return (
            f'<inertial pos="{_f(vm.body_ipos[b])}" quat="{_f(vm.body_iquat[b])}" mass="{float(vm.body_mass[b])!r}" '
            f'diaginertia="{_f(vm.body_inertia[b])}"/>'
        )

    def joint(j, pos):
        a = f'<joint name="{vm.joint(j).name}" type="hinge" pos="{_f(pos)}" axis="{_f(vm.jnt_axis[j])}" '
        a += f'armature="{float(vm.dof_armature[vm.jnt_dofadr[j]])!r}" '
        a += f'damping="{float(vm.dof_damping[vm.jnt_dofadr[j]])!r}" '
        a += f'stiffness="{float(vm.jnt_stiffness[j])!r}" springref="0" '
        a += f'limited="true" range="{_f(vm.jnt_range[j])}" ' if vm.jnt_limited[j] else 'limited="false" '
        return a + "/>"

    def geoms(b):
        out = []
        for g in range(vm.ngeom):
            if vm.geom_bodyid[g] != b or not (vm.geom_contype[g] or vm.geom_conaffinity[g]):
                continue
            if vm.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
                continue
            out.append(
                f'<geom name="{vm.geom(g).name}" type="box" size="{_f(vm.geom_size[g])}" pos="{_f(vm.geom_pos[g])}" '
                f'quat="{_f(vm.geom_quat[g])}" contype="2" conaffinity="1"/>'
            )
        return out

    def body(b, ind):
        pad = "  " * ind
        js = jnts[b]
        if len(js) == 2:  # rolling joint: first hinge on a virtual body, second on the phalanx
            j1, j2 = js
            p1, p2 = vm.jnt_pos[j1], vm.jnt_pos[j2]
            R = _quat_mat(vm.body_quat[b])
            lines.append(
                f'{pad}<body name="virt_{name(b)}" pos="{_f(vm.body_pos[b] + R @ p1)}" quat="{_f(vm.body_quat[b])}">'
            )
            lines.append(f"{pad}  {joint(j1, np.zeros(3))}")
            lines.append(f'{pad}  <inertial pos="0 0 0" mass="{MV!r}" diaginertia="{IV!r} {IV!r} {IV!r}"/>')
            lines.append(f'{pad}  <body name="{name(b)}" pos="{_f(-p1)}" quat="1 0 0 0">')
            lines.append(f"{pad}    {joint(j2, p2)}")
            inner = ind + 2
        else:
            lines.append(f'{pad}<body name="{name(b)}" pos="{_f(vm.body_pos[b])}" quat="{_f(vm.body_quat[b])}">')
            for j in js:
                lines.append(f"{pad}  {joint(j, vm.jnt_pos[j])}")
            inner = ind + 1
        ip = "  " * inner
        lines.append(ip + inertial(b))
        lines.extend(ip + g for g in geoms(b))
        for c in kids[b]:
            body(c, inner)
        if len(js) == 2:
            lines.append(f"{pad}  </body>")
        lines.append(f"{pad}</body>")

    cube = 1
    assert name(cube) == "attachment_cube" and not jnts[cube]
    qc = np.array([-0.7071068, 0.7071068, 0.0, 0.0])
    qc = qc / np.linalg.norm(qc)
    zax = _quat_mat(qc).T @ np.array([0.0, 0.0, -1.0])
    lines += [
        '<mujoco model="iit_softfoot_rig">',
        '  <compiler angle="radian" autolimits="true"/>',
        "  <worldbody>",
        f'    <body name="carriage" pos="0 0 {RIG_Z!r}">',
        '      <joint name="rig_x" type="slide" axis="1 0 0" limited="false" damping="0"/>',
        f'      <inertial pos="0 0 0" mass="{CART_MASS!r}" diaginertia="{CART_I!r} {CART_I!r} {CART_I!r}"/>',
        f'      <body name="attachment_cube" pos="0 0 0" quat="{_f(qc)}">',
        f'        <joint name="load" type="slide" axis="{_f(zax)}" limited="false" damping="{Z_DAMP!r}"/>',
        "        " + inertial(cube),
    ]
    for c in kids[cube]:
        body(c, 4)
    lines += ["      </body>", "    </body>", "  </worldbody>", "  <equality>"]
    for e in range(vm.neq):
        if vm.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            lines.append(
                f'    <joint name="{vm.equality(e).name}" joint1="{vm.joint(vm.eq_obj1id[e]).name}" '
                f'joint2="{vm.joint(vm.eq_obj2id[e]).name}" polycoef="{_f(vm.eq_data[e][:5])}"/>'
            )
        elif vm.eq_type[e] == mujoco.mjtEq.mjEQ_CONNECT:
            lines.append(
                f'    <connect name="{vm.equality(e).name}" body1="{name(vm.eq_obj1id[e])}" '
                f'body2="{name(vm.eq_obj2id[e])}" anchor="{_f(vm.eq_data[e][:3])}"/>'
            )
        else:
            raise ValueError("unexpected equality type")
    lines += ["  </equality>", "</mujoco>"]
    return "\n".join(lines)


def build_mech():
    """Bodies, joints, couplings, loops and foot boxes of the rig at q = 0 (world frame), from MuJoCo's compile."""
    import mujoco

    m = mujoco.MjModel.from_xml_string(rig_mjcf(vendor_model()))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    nb = m.nbody - 1
    mech = types.SimpleNamespace()
    mech.names = [m.body(b).name for b in range(1, m.nbody)]
    mech.nb = nb
    mech.pos = d.xpos[1:].copy()
    mech.quat = np.concatenate([d.xquat[1:, 1:], d.xquat[1:, :1]], axis=1)  # xyzw
    mech.parent = np.array([m.body_parentid[b] - 1 for b in range(1, m.nbody)])
    mech.mass = m.body_mass[1:].copy()
    mech.com = m.body_ipos[1:].copy()
    mech.inertia = np.zeros((nb, 3, 3))
    for i, b in enumerate(range(1, m.nbody)):
        R = _quat_mat(m.body_iquat[b])
        mech.inertia[i] = R @ np.diag(m.body_inertia[b]) @ R.T
    jn, jk, jp, jc, janc, jax, lim, arm, damp, stiff = ([] for _ in range(10))
    has_joint = set()
    for j in range(m.njnt):
        b = m.jnt_bodyid[j]
        has_joint.add(b)
        jn.append(m.joint(j).name)
        jk.append("prismatic" if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE else "revolute")
        jp.append(m.body_parentid[b] - 1)
        jc.append(b - 1)
        janc.append(d.xanchor[j].copy())
        jax.append(d.xaxis[j].copy())
        lim.append(m.jnt_range[j].copy() if m.jnt_limited[j] else np.array([-np.inf, np.inf]))
        arm.append(m.dof_armature[m.jnt_dofadr[j]])
        damp.append(m.dof_damping[m.jnt_dofadr[j]])
        stiff.append(m.jnt_stiffness[j])
    mech.jn, mech.jk = jn, jk
    mech.jp, mech.jc, mech.janc, mech.jax = np.array(jp), np.array(jc), np.array(janc), np.array(jax)
    mech.lim, mech.arm, mech.damp, mech.stiff = np.array(lim), np.array(arm), np.array(damp), np.array(stiff)
    mech.fixed = [b - 1 for b in range(1, m.nbody) if b not in has_joint]
    mimic, loops = [], []
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            mimic.append((m.eq_obj1id[e], m.eq_obj2id[e], *m.eq_data[e][:2]))  # joint1 = c0 + c1 joint2
        else:
            b1, b2 = m.eq_obj1id[e] - 1, m.eq_obj2id[e] - 1
            a1 = d.xpos[b1 + 1] + d.xmat[b1 + 1].reshape(3, 3) @ m.eq_data[e][:3]
            a2 = d.xpos[b2 + 1] + d.xmat[b2 + 1].reshape(3, 3) @ m.eq_data[e][3:6]
            loops.append((b1, b2, a1, a2, m.equality(e).name))
    mech.mimic = [(int(a), int(b), float(c0), float(c1)) for a, b, c0, c1 in mimic]
    mech.loop_b1 = np.array([x[0] for x in loops])
    mech.loop_b2 = np.array([x[1] for x in loops])
    mech.loop_a1 = np.array([x[2] for x in loops])
    mech.loop_a2 = np.array([x[3] for x in loops])
    mech.loop_names = [x[4] for x in loops]
    boxes = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    mech.box_body = np.array([m.geom_bodyid[g] - 1 for g in boxes])
    mech.box_pos = np.array([m.geom_pos[g] for g in boxes])
    mech.box_quat = np.array([[*m.geom_quat[g][1:], m.geom_quat[g][0]] for g in boxes])  # xyzw
    mech.box_half = np.array([m.geom_size[g] for g in boxes])
    mech.box_names = [m.geom(g).name for g in boxes]
    mech.bid = {n: i for i, n in enumerate(mech.names)}
    mech.jid = {n: i for i, n in enumerate(mech.jn)}
    mech.phalanges = [i for i, n in enumerate(mech.names) if "phalanx" in n and not n.startswith("virt_")]
    mech.cube = mech.bid["attachment_cube"]
    return mech


# ------------------------------------------------------------------------------------------------ Newton model
def _xyzw_mat(q):
    x, y, z, w = q
    return _quat_mat(np.array([w, x, y, z]))


def build_template(mech, gap, visuals=False):
    """One world: explicit mass properties, joint frames world-aligned at q = 0, the foot boxes (and, with visuals,
    the vendor meshes: drawing only)."""
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -GRAV))
    ids = []
    for i, n in enumerate(mech.names):
        ids.append(
            b.add_link(
                xform=wp.transform(wp.vec3(*mech.pos[i]), wp.quat(*mech.quat[i])),
                com=wp.vec3(*mech.com[i]),
                inertia=wp.mat33(*mech.inertia[i].ravel()),
                mass=float(mech.mass[i]),
                label=n,
                lock_inertia=True,
            )
        )
    Rb = [_xyzw_mat(q) for q in mech.quat]

    def frames(p, c, anc):
        if p >= 0:
            pxf = wp.transform(wp.vec3(*(Rb[p].T @ (anc - mech.pos[p]))), wp.quat_inverse(wp.quat(*mech.quat[p])))
        else:
            pxf = wp.transform(wp.vec3(*anc), wp.quat_identity())
        cxf = wp.transform(wp.vec3(*(Rb[c].T @ (anc - mech.pos[c]))), wp.quat_inverse(wp.quat(*mech.quat[c])))
        return pxf, cxf

    jid, tree = {}, []
    by_child = {int(mech.jc[k]): k for k in range(len(mech.jn))}
    for c in range(mech.nb):  # parents come first; one tree joint per body (slide, hinge or the arch's fixed joint)
        p = int(mech.parent[c])
        if c in by_child:
            k = by_child[c]
            pxf, cxf = frames(p, c, mech.janc[k])
            kw = dict(
                parent=ids[p] if p >= 0 else -1,
                child=ids[c],
                parent_xform=pxf,
                child_xform=cxf,
                label=mech.jn[k],
                collision_filter_parent=True,
            )
            lo, hi = mech.lim[k]
            lim = {} if not np.isfinite(lo) else dict(limit_lower=float(lo), limit_upper=float(hi))
            axis = wp.vec3(*mech.jax[k])
            if mech.jn[k] == "rig_x":
                j = b.add_joint_prismatic(
                    axis=axis, armature=0.0, friction=0.0, target_ke=X_KE, target_kd=X_KD,
                    actuator_mode=newton.JointTargetMode.POSITION_VELOCITY, **kw,
                )  # fmt: skip
            elif mech.jk[k] == "prismatic":
                j = b.add_joint_prismatic(
                    axis=axis, armature=0.0, friction=0.0, target_ke=Z_KE, target_kd=0.0,
                    actuator_mode=newton.JointTargetMode.POSITION, **kw,
                )  # fmt: skip
                b.joint_damping[b.joint_qd_start[j]] = Z_DAMP
            else:
                j = b.add_joint_revolute(axis=axis, armature=float(mech.arm[k]), friction=0.0, **lim, **kw)
                d0 = b.joint_qd_start[j]
                b.joint_damping[d0] = float(mech.damp[k])
                b.joint_stiffness[d0] = float(mech.stiff[k])
                b.joint_rest_q[b.joint_q_start[j]] = 0.0
            jid[mech.jn[k]] = j
        else:
            assert c in mech.fixed
            pxf, cxf = frames(p, c, mech.pos[c])
            j = b.add_joint_fixed(
                parent=ids[p], child=ids[c], parent_xform=pxf, child_xform=cxf, label="fixed_" + mech.names[c],
                collision_filter_parent=True,
            )  # fmt: skip
        tree.append(j)
    # the rolling-joint couplings: first hinge (on the virtual body) = c0 + c1 * second hinge
    for a, ref, c0, c1 in mech.mimic:
        b.set_joint_mimic(jid[mech.jn[a]], jid[mech.jn[ref]], coeffs=(c0, c1))
    b.add_articulation(tree, label="softfoot")
    for i in range(len(mech.loop_b1)):
        p, c = int(mech.loop_b1[i]), int(mech.loop_b2[i])
        assert np.linalg.norm(mech.loop_a1[i] - mech.loop_a2[i]) < 1e-9
        pxf, cxf = frames(p, c, mech.loop_a1[i])
        b.add_joint_ball(
            parent=ids[p], child=ids[c], parent_xform=pxf, child_xform=cxf, label=mech.loop_names[i],
            collision_filter_parent=True,
        )  # fmt: skip
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, density=0.0, friction_mode=newton.ShapeFrictionMode.NONE, gap=gap)
    shapes = []
    for i in range(len(mech.box_body)):
        h = mech.box_half[i]
        shapes.append(
            b.add_shape_box(
                ids[int(mech.box_body[i])],
                xform=wp.transform(wp.vec3(*mech.box_pos[i]), wp.quat(*mech.box_quat[i])),
                hx=float(h[0]),
                hy=float(h[1]),
                hz=float(h[2]),
                cfg=cfg,
                label=mech.box_names[i],
            )  # fmt: skip
        )
    for i in range(len(shapes)):  # no self-collision (the vendor's contype / conaffinity)
        for k in range(i + 1, len(shapes)):
            b.add_shape_collision_filter_pair(shapes[i], shapes[k])
    if visuals:
        add_visuals(b)
    return b, jid


def add_visuals(robot):
    """Decimated vendor meshes (softfoot_visual_meshes.npz), visual only (no collision, no mass); the collision boxes
    are hidden from the default view."""
    data = np.load(os.path.join(HERE, "softfoot_visual_meshes.npz"))
    meta = json.loads(str(data["meta"]))
    body = {str(lab).split("/")[-1]: i for i, lab in enumerate(robot.body_label)}
    for s in range(robot.shape_count):  # the stand-in shapes stay in the model, drawn only under Show Collision
        robot.shape_flags[s] &= ~int(newton.ShapeFlags.VISIBLE)
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
    for k, m in enumerate(meta["meshes"]):
        lo, hi = data[f"m{k}_box"].astype(np.float64)
        verts = lo + data[f"m{k}_v"].astype(np.float64) / 65535.0 * (hi - lo)
        faces = data[f"m{k}_f"].astype(np.int32).ravel()
        mesh = newton.Mesh(verts.astype(np.float32), faces, compute_inertia=False)
        w, x, y, z = m["quat_wxyz"]
        robot.add_shape_mesh(
            body[m["body"]], xform=wp.transform(m["pos"], wp.quat(x, y, z, w)), mesh=mesh, cfg=cfg,
            color=tuple(m["rgb"]),
        )  # fmt: skip


def add_obstacles(b, gap):
    """Ground, bar, step and rock: static shapes in world -1, shared by every world."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, friction_mode=newton.ShapeFrictionMode.NONE, gap=gap)
    b.add_ground_plane(cfg=cfg, label="floor")
    b.add_shape_capsule(
        -1,
        xform=wp.transform(wp.vec3(BAR["x"], 0.0, 0.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -math.pi / 2)),
        radius=BAR["r"], half_height=BAR["half"], cfg=cfg, label="bar",
    )  # fmt: skip
    b.add_shape_box(
        -1,
        xform=wp.transform(wp.vec3(0.5 * (STEP["x0"] + STEP["x1"]), 0.0, 0.5 * STEP["h"]), wp.quat_identity()),
        hx=0.5 * (STEP["x1"] - STEP["x0"]), hy=STEP["half_y"], hz=0.5 * STEP["h"], cfg=cfg, label="step",
    )  # fmt: skip
    b.add_shape_sphere(
        -1, xform=wp.transform(wp.vec3(ROCK["x"], ROCK["y"], ROCK["z"]), wp.quat_identity()), radius=ROCK["r"],
        cfg=cfg, label="rock",
    )  # fmt: skip


# ----------------------------------------------------------------------------------------------------- metrics
def qmul(a, b):  # xyzw, broadcast
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        axis=-1,
    )


def qconj(q):
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def qmat(q):  # xyzw -> [..., 3, 3]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )  # fmt: skip
    return R.reshape(q.shape[:-1] + (3, 3))


def axis_angle(q, a):
    """Signed rotation angle [rad] of q about the unit axis a (q is a rotation about a)."""
    ang = 2.0 * np.arctan2(np.einsum("...i,i->...", q[..., :3], a), q[..., 3])
    return (ang + np.pi) % (2 * np.pi) - np.pi


class Geometry:
    """Everything the metrics need, from recorded body poses only (xyz + quat xyzw per body, float64)."""

    def __init__(self, mech):
        self.m = mech
        self.q0 = mech.quat.astype(np.float64)
        self.p0 = mech.pos.astype(np.float64)
        R0 = qmat(self.q0)
        self.rev = [k for k, kind in enumerate(mech.jk) if kind == "revolute"]
        self.axis = mech.jax[self.rev[0]] / np.linalg.norm(mech.jax[self.rev[0]])  # every hinge is parallel
        b1, b2 = mech.loop_b1.astype(int), mech.loop_b2.astype(int)
        self.lb1, self.lb2 = b1, b2
        self.la1 = np.einsum("nji,nj->ni", R0[b1], mech.loop_a1 - self.p0[b1])
        self.la2 = np.einsum("nji,nj->ni", R0[b2], mech.loop_a2 - self.p0[b2])
        self.box_body = mech.box_body.astype(int)

    def joint_angles(self, bq):
        """[..., nb, 7] -> [..., hinges] hinge angles [rad], in the order of ``self.rev``."""
        m, out = self.m, []
        for k in self.rev:
            p, c = int(m.jp[k]), int(m.jc[k])
            rel = qmul(qmul(self.q0[p], qconj(bq[..., p, 3:])), qmul(bq[..., c, 3:], qconj(self.q0[c])))
            out.append(axis_angle(rel, m.jax[k] / np.linalg.norm(m.jax[k])))
        return np.stack(out, axis=-1)

    def phalanx_angles(self, bq):
        """[..., nb, 7] -> [..., 45] rotation [rad] of each phalanx relative to the attachment cube."""
        c, ph = self.m.cube, self.m.phalanges
        rel = qmul(qmul(self.q0[c], qconj(bq[..., c : c + 1, 3:])), qmul(bq[..., ph, 3:], qconj(self.q0[ph])))
        return axis_angle(rel, self.axis)

    def gaps(self, bq):
        """[..., nb, 7] -> [..., 5] distance [m] between the two anchors of each BALL loop closure."""
        R1, R2 = qmat(bq[..., self.lb1, 3:]), qmat(bq[..., self.lb2, 3:])
        w1 = bq[..., self.lb1, :3] + np.einsum("...ij,...j->...i", R1, np.broadcast_to(self.la1, R1.shape[:-1]))
        w2 = bq[..., self.lb2, :3] + np.einsum("...ij,...j->...i", R2, np.broadcast_to(self.la2, R2.shape[:-1]))
        return np.linalg.norm(w1 - w2, axis=-1)

    @staticmethod
    def _sdf_box(pw, c, R, h):
        ql = np.abs(np.einsum("...ji,...j->...i", R, pw - c)) - h
        return np.linalg.norm(np.maximum(ql, 0.0), axis=-1) + np.minimum(ql.max(axis=-1), 0.0)

    def penetration(self, bq):
        """[..., nb, 7] -> [..., 46, 4] signed overlap [m] of each foot box with (floor, bar, step, rock)."""
        m = self.m
        Rb = qmat(bq[..., self.box_body, 3:])
        c = bq[..., self.box_body, :3] + np.einsum("...ij,...j->...i", Rb, np.broadcast_to(m.box_pos, Rb.shape[:-1]))
        R = Rb @ qmat(m.box_quat)
        h = np.broadcast_to(m.box_half, c.shape)
        # floor: depth of the lowest corner
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
        corners_z = c[..., None, 2] + np.einsum("...ij,kj->...ki", R * h[..., None, :], signs)[..., 2]
        d_floor = -corners_z.min(axis=-1)
        # bar: the box SDF minimised along the capsule's segment (convex in the segment parameter)
        lo, hi = np.full(c.shape[:-1], -BAR["half"]), np.full(c.shape[:-1], BAR["half"])

        def f(t):
            pw = np.stack([np.full_like(t, BAR["x"]), t, np.zeros_like(t)], axis=-1)
            return self._sdf_box(pw, c, R, h)

        for _ in range(60):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            left = f(m1) < f(m2)
            hi, lo = np.where(left, m2, hi), np.where(left, lo, m1)
        d_bar = BAR["r"] - f(0.5 * (lo + hi))
        # rock: the box SDF at the sphere's centre
        rc = np.broadcast_to(np.array([ROCK["x"], ROCK["y"], ROCK["z"]]), c.shape)
        d_rock = ROCK["r"] - self._sdf_box(rc, c, R, h)
        # step: separating-axis overlap of two boxes
        sc = np.array([0.5 * (STEP["x0"] + STEP["x1"]), 0.0, 0.5 * STEP["h"]])
        sh = np.array([0.5 * (STEP["x1"] - STEP["x0"]), STEP["half_y"], 0.5 * STEP["h"]])
        A = np.moveaxis(R, -1, -2)
        E = np.eye(3)
        axes = [np.broadcast_to(E[i], A[..., 0, :].shape) for i in range(3)] + [A[..., i, :] for i in range(3)]
        axes += [np.cross(E[i], A[..., j, :]) for i in range(3) for j in range(3)]
        depth = np.full(c.shape[:-1], np.inf)
        dcen = c - sc
        for L in axes:
            n = np.linalg.norm(L, axis=-1)
            ok = n > 1e-9
            Ln = L / np.where(ok, n, 1.0)[..., None]
            ra = np.abs(np.einsum("...kj,...j->...k", A, Ln) * h).sum(axis=-1)
            rb = (np.abs(Ln) * sh).sum(axis=-1)
            ov = ra + rb - np.abs(np.einsum("...j,...j->...", dcen, Ln))
            depth = np.where(ok, np.minimum(depth, ov), depth)
        return np.stack([d_floor, d_bar, depth, d_rock], axis=-1)

    def tendon_lengths(self, bq_flat):
        """[N, nb, 7] -> [N, 5] lengths [m] of the vendor's five spatial tendons (MuJoCo kinematics of
        softfoot.xml at the recorded hinge angles; the tendons are not simulated)."""
        import mujoco

        vm = vendor_model()
        vd = mujoco.MjData(vm)
        adr = [vm.joint(self.m.jn[k]).qposadr[0] for k in self.rev]
        q = self.joint_angles(bq_flat)
        out = np.zeros((len(bq_flat), vm.ntendon))
        for i in range(len(bq_flat)):
            vd.qpos[:] = 0.0
            vd.qpos[adr] = q[i]
            mujoco.mj_kinematics(vm, vd)
            mujoco.mj_tendon(vm, vd)
            out[i] = vd.ten_length
        return out


def hold_means(geo, bq, fps):
    """Per load hold: the 45 phalanx angles [rad] averaged over the hold's last 0.2 s, for bq [frames, ..., nb, 7]
    (frame k = t k / fps); holds past the recording are left out."""
    th = geo.phalanx_angles(bq)
    nh = round(HOLD_AVG_S * fps)
    out = []
    for _st, _lv, t0, t1 in hold_windows():
        f1 = round(t1 * fps)
        if f1 > len(th) - 1 or f1 - round(t0 * fps) < nh:
            break
        out.append(th[f1 - nh + 1 : f1 + 1].mean(axis=0))
    return out


def score(rec, ref_holds, mech, fps):
    """Tier-H metrics of rec [frames, worlds, nb, 7] (float64, frame 0 = t 0) against the reference hold means."""
    geo = Geometry(mech)
    out = {}
    d = geo.penetration(rec) * 1e3
    act = d[d >= ACTIVE_MM]
    out["pen_mean_mm"] = float(act.mean()) if act.size else 0.0
    out["pen_p99_mm"] = float(np.percentile(act, 99)) if act.size else 0.0
    out["pen_peak_mm"] = float(act.max()) if act.size else 0.0
    g = geo.gaps(rec) * 1e3
    out["gap_mean_mm"], out["gap_peak_mm"] = float(g.mean()), float(g.max())
    q = geo.joint_angles(rec)
    pos = {k: i for i, k in enumerate(geo.rev)}
    me = np.abs(np.stack([q[..., pos[a]] - c0 - c1 * q[..., pos[b]] for a, b, c0, c1 in mech.mimic], axis=-1))
    out["mimic_peak_mrad"] = float(me.max()) * 1e3
    # phalanx angles in the holds against the reference, and the settle time after each load ramp
    th = geo.phalanx_angles(rec)
    held = hold_means(geo, rec, fps)
    n = min(len(held), len(ref_holds))
    out["holds_scored"] = n
    out["angle_hold_deg"] = (
        float(np.degrees(max(np.abs(held[i] - np.asarray(ref_holds[i])[None]).max() for i in range(n))))
        if n
        else math.nan
    )
    ne, settle = round(END_AVG_S * fps), []
    for _st, _lv, t0, t1 in hold_windows()[:n]:
        f0, f1 = round(t0 * fps), round(t1 * fps)
        end = th[f1 - ne + 1 : f1 + 1].mean(axis=0)
        outside = np.degrees(np.abs(th[f0 : f1 + 1] - end[None]).max(axis=-1)) > SETTLE_BAND_DEG  # [frames, worlds]
        for w in range(outside.shape[1]):
            idx = np.nonzero(outside[:, w])[0]
            settle.append(
                0.0 if idx.size == 0 else math.inf if idx[-1] >= outside.shape[0] - ne else (idx[-1] + 1) / fps
            )
    out["settle_s"] = float(max(settle)) if settle else math.nan
    out["tendon_max_m"] = float(geo.tendon_lengths(rec.reshape(-1, rec.shape[2], 7)).max())
    return out


# ------------------------------------------------------------------------------------------------------ kernels
@wp.kernel(enable_backward=False)
def _set_targets(
    table: wp.array2d[float],
    step: wp.array[int],
    rows: int,
    coords: wp.array[int],
    q_per_world: int,
    dofs: wp.array[int],
    qd_per_world: int,
    target_q: wp.array[float],
    target_qd: wp.array[float],
):
    w, i = wp.tid()
    k = wp.min(step[0], rows - 1)  # after the script the rig holds its last target
    target_q[w * q_per_world + coords[i]] = table[k, i]
    target_qd[w * qd_per_world + dofs[i]] = table[k, 2 + i]


@wp.kernel(enable_backward=False)
def _advance(step: wp.array[int]):
    step[0] = step[0] + 1


@wp.kernel(enable_backward=False)
def _track_max(count: wp.array[int], peak: wp.array[int]):
    wp.atomic_max(peak, 0, count[0])


@wp.kernel(enable_backward=False)
def _or_bits(bits: wp.array[int], acc: wp.array[int]):
    w = wp.tid()
    acc[w] = acc[w] | bits[w]


@wp.kernel(enable_backward=False)
def _gather(body_q: wp.array[wp.transform], idx: wp.array[int], frame: int, rec: wp.array2d[wp.transform]):
    i = wp.tid()
    rec[frame, i] = body_q[idx[i]]


@wp.kernel(enable_backward=False)
def _check_finite(body_q: wp.array[wp.transform], bad: wp.array[int]):
    x = body_q[wp.tid()]
    p = wp.transform_get_translation(x)
    r = wp.transform_get_rotation(x)
    if not wp.isfinite((p[0] + p[1] + p[2] + r[0] + r[1] + r[2] + r[3]) * 0.0):
        wp.atomic_max(bad, 0, 1)


class Example:
    # a three-quarter view of all three obstacles (bar at x = 0, step at 0.5 m, rock at 1 m)
    camera: ClassVar = {"eye": (0.12, -0.78, 0.34), "target": (0.5, 0.0, 0.03)}

    def __init__(self, viewer, args):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.world_count = int(getattr(args, "world_count", 1) or 1)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.frames = round(DURATION * self.fps)  # the whole script, 630 frames at 60 fps

        self.mech = build_mech()
        gap = self.preset.model.need("rigid_gap")
        # vendor meshes only when the viewer draws: headless runs (check, bench) build the same model without them
        template, jid = build_template(self.mech, gap, visuals=not isinstance(viewer, newton.viewer.ViewerNull))
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -GRAV))
        add_obstacles(builder, gap)
        builder.replicate(template, self.world_count, spacing=(0.0, 0.0, 0.0))
        self.model = builder.finalize()
        W = self.world_count
        self.nb = self.model.body_count // W

        # rig targets, one row per solver step: (x, z, xd, zd) at the end of the step
        rows = self.frames * self.sim_substeps
        table = np.array([targets((k + 1) * self.sim_dt) for k in range(rows)])
        device = self.model.device
        self._table = wp.array(table.astype(np.float32), dtype=float, device=device)
        self._rows = rows
        self._coords = wp.array([template.joint_q_start[jid[n]] for n in ("rig_x", "load")], dtype=int, device=device)
        self._dofs = wp.array([template.joint_qd_start[jid[n]] for n in ("rig_x", "load")], dtype=int, device=device)
        self._per_world = (self.model.joint_coord_count // W, self.model.joint_dof_count // W)
        self._step = wp.zeros(1, dtype=int, device=device)
        self._contact_peak = wp.zeros(1, dtype=int, device=device)

        self.build_solver()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)

        # test mode: record the body poses of sampled worlds (0, 9 spread, last) every frame and check all worlds
        if self.test_mode:
            spread = np.linspace(1, W - 2, 9).round().astype(int) if W > 2 else []
            self._sample = [0] if W == 1 else sorted({0, W - 1, *[int(x) for x in spread if 0 < x < W - 1]})
            idx = [w * self.nb + b for w in self._sample for b in range(self.nb)]
            self._idx = wp.array(idx, dtype=int, device=device)
            self._rec = wp.zeros((self.frames + 1, len(idx)), dtype=wp.transform, device=device)
            self._bad = wp.zeros(1, dtype=int, device=device)
            wp.launch(_gather, dim=len(idx), inputs=[self.state_0.body_q, self._idx, 0, self._rec], device=device)
        self._frame = 0

        self.viewer.set_model(self.model)
        pos, pitch, yaw = camera_from_eye(self.camera["eye"], self.camera["target"])
        self.viewer.set_camera(pos=pos, pitch=pitch, yaw=yaw)
        self.capture()

    def build_solver(self):
        """Build the solver and the collision pipeline it is paired with; the tuner calls this again to swap it."""
        self.solver = self.preset.make_solver(self.model)
        if self.preset.kind == "mujoco":
            self._set_mujoco_softness()
        # contacts per world sizes the shared contact buffer; the other keys are CollisionPipeline arguments
        collision = dict(self.preset.collision)
        per_world = collision.pop("rigid_contact_max_per_world")
        self.pipeline = newton.CollisionPipeline(
            self.model, rigid_contact_max=per_world * self.world_count, **collision
        )
        self.contacts = self.pipeline.contacts()
        self._mjw_overflow = None
        if self.preset.kind == "mujoco" and self.test_mode:
            self._mjw_overflow = wp.zeros(self.world_count, dtype=int, device=self.model.device)

    def _set_mujoco_softness(self):
        """Contacts, loop and coupling equalities and joint limits all get solref (k dt, damping ratio) and one
        solimp (model.solref_steps, model.solimp), set on the MJWarp model after the solver is built."""
        import mujoco_warp as mjw

        m = self.solver.mjw_model
        steps, ratio = self.preset.model.need("solref_steps")
        solref = (steps * self.sim_dt, ratio)
        solimp = self.preset.model.need("solimp")
        for name, value in (
            ("geom_solref", solref), ("geom_solimp", solimp), ("jnt_solref", solref), ("jnt_solimp", solimp),
            ("eq_solref", solref), ("eq_solimp", solimp),
        ):  # fmt: skip
            arr = getattr(m, name)
            a = arr.numpy()
            a[..., : len(value)] = np.asarray(value, dtype=a.dtype)
            arr.assign(a)
        # the iteration cap is hit by design; MJWarp's per-world warning print for it would cost milliseconds per
        # frame. Capacity overflow warnings stay on.
        m.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~IGNORED_MJW_OVERFLOW

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        W, device = self.world_count, self.model.device
        for substep in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            wp.launch(
                _set_targets,
                dim=(W, 2),
                inputs=[
                    self._table,
                    self._step,
                    self._rows,
                    self._coords,
                    self._per_world[0],
                    self._dofs,
                    self._per_world[1],
                ],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
                device=device,
            )
            self.pipeline.collide(self.state_0, self.contacts)
            wp.launch(_track_max, dim=1, inputs=[self.contacts.rigid_contact_count, self._contact_peak], device=device)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            if self._mjw_overflow is not None:
                wp.launch(_or_bits, dim=W, inputs=[self.solver.mjw_data.overflow, self._mjw_overflow], device=device)
            wp.launch(_advance, dim=1, inputs=[self._step], device=device)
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
        self._frame += 1
        if self.test_mode:
            device = self.model.device
            if self._frame <= self.frames:
                wp.launch(_gather, dim=self._idx.shape[0], inputs=[self.state_0.body_q, self._idx, self._frame, self._rec], device=device)  # fmt: skip
            wp.launch(_check_finite, dim=self.model.body_count, inputs=[self.state_0.body_q, self._bad], device=device)

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        """Finite in every world, no buffer overflow, and tier H of the showcase row against reference.json."""
        assert int(self._bad.numpy()[0]) == 0, "non-finite body pose in some world"
        for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        peak, capacity = int(self._contact_peak.numpy()[0]), int(self.contacts.rigid_contact_max)
        assert peak < capacity, f"contact buffer full ({peak} of {capacity}): contacts were dropped"
        if self.preset.kind == "steel":
            self.solver.check_constraint_capacity()  # dropped rows invalidate the run
        if self._mjw_overflow is not None:
            bits = int(np.bitwise_or.reduce(self._mjw_overflow.numpy())) & ~IGNORED_MJW_OVERFLOW
            assert bits == 0, f"MJWarp capacity overflow (bits {bits:#x}): raise nconmax / njmax"
        frames = min(self._frame, self.frames)
        rec = self._rec.numpy()[: frames + 1].astype(np.float64)
        rec = rec.reshape(frames + 1, len(self._sample), self.nb, 7)
        with open(os.path.join(HERE, "reference.json")) as f:
            ref = json.load(f)
        m = score(rec, ref["hold_phalanx_angles_rad"], self.mech, self.fps)
        print("loop_iit_softfoot metrics: " + json.dumps({k: round(v, 6) for k, v in m.items()}))
        assert m["holds_scored"] > 0, "the run ended before the first load hold (check runs 630 frames)"
        fails = [f"{k} {m[k]:.4g} > {v}" for k, v in LIMITS.items() if not m[k] <= v]
        assert not fails, "tier H missed: " + ", ".join(fails)

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
