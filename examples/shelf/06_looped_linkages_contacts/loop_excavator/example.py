# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Loop Excavator
#
# A hydraulic excavator front digs through a pile. Boom, stick and bucket are moved by three hydraulic cylinders,
# and the bucket cylinder works through the usual four-bar (side link + dogbone). Each cylinder is a barrel on a
# revolute trunnion plus a rod on a position-driven prismatic joint (ke 4e6 N/m, kd 8e4 N s/m); its rod eye is a
# REVOLUTE loop closure, so the ram force reaches the boom, stick and bucket only through closure rows. 13 bodies,
# 17 joints, 4 revolute closures (20 rows), 4 degrees of freedom: swing (PD) and the three rams. The undercarriage
# is welded to the world and stands on a bench; the bucket's 9 boxes (shell, side plates, teeth) are its only
# collision shapes. The machine is our own procedural build (common/machines_mechlib.py), every body with the
# mass, centre of mass and inertia of its shapes (8,007 kg in all; boom 284 kg, stick 128 kg, bucket 47 kg).
#
# The pile: 4 x 3 light blocks (12 cm cubes, 200 kg/m^3) on the trench floor (a ground plane 0.17 m below the
# bench), one pebble (1.5 cm radius, 2,000 kg/m^3) on each block: 24 free bodies, mu 0.6 everywhere, contact gap
# 5 mm. The scripted 8 s front-shovel cycle (cycle.json: C1 Hermite targets for the swing and the three rams, plus
# a static preload per ram) reaches down, crowds along the floor 4.5 cm above it, cutting and pushing the blocks,
# curls, lifts, swings 1 rad, dumps and swings back. Nothing is scooped: with this bucket and rigid blocks the
# cycle cuts and pushes the pile. Worlds are copies at the same pose; they meet only the shared floor.
#
# Tier H over the whole cycle (480 frames), worst of the sampled worlds (world 0, 9 spread, the last), checked by
# test_final: closure gap <= 0.1 mm, bucket tip within 1 mm of the reference, ram force within 1 % (per ram, the
# frame-mean PD force smoothed over 0.1 s against the reference's peak), bucket-soil penetration p99 <= 1 mm (a
# shared 0.5 mm-gap checker on the recorded poses), every body finite. The reference (reference.npz) is a converged
# Steel run at 256 substeps per frame, not an independent solver: no exact contact reference is practical for a
# pushed pile, and without contact that Steel run differs from the exact float64 machine DAE by 1.5 % in the
# bucket-ram force during the dump transient, so the ram-force metric favours Steel. reference.npz is therefore a
# Steel self-reference (SolverSteel, 256 substeps per frame at 60 fps, dt 65 us; its info field has the rest), a
# frozen study output that this repo cannot regenerate. cycle.json is an input (the scripted cycle), not a reference.
#
# Command: python -m shelf run loop_excavator --world-count 16
#
###########################################################################

import dataclasses
import json
import os

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets
from common.machines_mechlib import Mech, Y, Z

HERE = os.path.dirname(os.path.abspath(__file__))

DURATION = 8.0  # [s] the dig cycle
DRIVES = ("swing", "boom_cyl_ram", "stick_cyl_ram", "bucket_cyl_ram")
RAMS = ("boom_cyl", "stick_cyl", "bucket_cyl")
SOIL_MU = 0.6
# Static-equilibrium target offsets (swing [rad], boom, stick, bucket ram [m]): with them the t = 0 pose is at rest
# (from the float64 machine DAE; residual acceleration 9e-10).
PRELOAD = (0.0, 0.006540568651460466, -0.00017184579789546902, -8.497239119326523e-05)
FLOOR_Z = -0.17  # [m] trench floor (ground plane): the teeth pass 4.5-5.5 cm above it during the crowd
# The pile: blocks on a grid in the crowd path, a pebble on each block.
PILE = dict(
    x0=2.75, block_half=0.06, block_rho=200.0, block_n=(4, 3), block_pitch=0.14, pebble_r=0.015, pebble_rho=2000.0
)
FORCE_SMOOTH_FRAMES = 6  # 0.1 s at 60 fps
TIER_H = dict(gap_mm=0.1, tip_mm=1.0, ram_pct=1.0, pen_p99_mm=1.0)
PEN_CHECK_GAP = 5.0e-4  # [m] the penetration checker's contact gap: a contact sample counts within 0.5 mm

BENCH = 0.62  # [m] the machine stands on a bench and digs below it
MACHINE_COLOR = (0.93, 0.66, 0.12)
STEEL_COLOR = (0.30, 0.31, 0.33)
BLOCK_COLOR = (0.62, 0.45, 0.28)
PEBBLE_COLOR = (0.55, 0.55, 0.53)
EARTH_COLOR = (0.45, 0.38, 0.30)


# ----------------------------------------------------------------------------------------------- the machine


def P(x, z):
    return np.array([x, 0.0, z + BENCH])


def cylinder(m, name, base_body, rod_body_target, A, B, barrel_frac=0.62, r=0.065):
    """Barrel pinned to ``base_body`` at A, rod pinned (loop closure) to ``rod_body_target`` at B; returns the drive."""
    u = (B - A) / np.linalg.norm(B - A)
    Ln = float(np.linalg.norm(B - A))
    barrel = m.body(f"{name}_barrel", A + 0.3 * Ln * u, density=3000)
    m.tube(barrel, A + 0.04 * u, A + barrel_frac * Ln * u, r)
    m.cyl(barrel, A, Y, 0.045, 0.06)  # trunnion eye
    rod = m.body(f"{name}_rod", A + 0.7 * Ln * u, density=3000)
    m.rod(rod, A + 0.3 * Ln * u, B - 0.02 * u, 0.42 * r)
    m.cyl(rod, B, Y, 0.042, 0.055)  # rod eye
    m.joint("revolute", base_body, barrel, A, Y, label=f"{name}_trunnion")
    lab = m.joint("prismatic", barrel, rod, A, u, label=f"{name}_ram", ke=4.0e6, kd=8.0e4)
    m.joint("revolute", rod, rod_body_target, B, Y, cut=True, label=f"{name}_eye_cut")
    return lab


def bucket_points():
    """The bucket's outline points b0..b3 at the reference pose (world)."""
    Sp = P(3.0, 0.55)
    return Sp, Sp + np.array([-0.12, 0, -0.30]), Sp + np.array([0.08, 0, -0.52]), Sp + np.array([0.45, 0, -0.45])


def build_machine():
    """The excavator front of the loop-linkage gallery: planar x-z working plane on a slewing house."""
    m = Mech("excavator")
    g = m.ground("undercarriage", (0, 0, BENCH))
    m.box(g, (-0.2, 0, 0.5 * BENCH), (1.45, 1.1, 0.5 * BENCH))  # the bench of earth
    for sy in (-0.62, 0.62):  # tracks
        m.box(g, (0, sy, BENCH + 0.2), (1.05, 0.2, 0.2))
        for x in (-0.95, 0.95):
            m.cyl(g, (x, sy, BENCH + 0.2), Y, 0.2, 0.2)
    m.box(g, (0, 0, BENCH + 0.33), (0.6, 0.45, 0.1))
    house = m.body("house", (0, 0, BENCH + 0.75), density=1200)
    m.cyl(house, (0, 0, BENCH + 0.47), Z, 0.5, 0.04)  # slew ring
    m.box(house, (-0.35, 0, BENCH + 0.75), (0.75, 0.72, 0.25))
    m.box(house, (-1.0, 0, BENCH + 0.85), (0.18, 0.7, 0.33))  # counterweight
    m.box(house, (-0.15, 0.42, BENCH + 1.4), (0.42, 0.3, 0.42))  # cab
    m.box(house, (0.55, 0, BENCH + 0.85), (0.22, 0.2, 0.2))  # boom bracket
    swing = m.joint("revolute", g, house, (0, 0, BENCH + 0.5), Z, label="swing", ke=6.0e5, kd=6.0e4)

    F, Kb, Bt = P(0.6, 1.05), P(1.5, 2.35), P(2.75, 2.05)
    St, Sp = P(2.62, 2.55), P(3.0, 0.55)
    A1, B1 = P(0.78, 0.72), P(1.42, 1.95)
    A2 = P(1.42, 2.62)
    A3 = P(2.87, 2.32)
    ds = (Sp - Bt) / np.linalg.norm(Sp - Bt)
    Ph = Sp - 0.32 * ds
    K, J = P(3.22, 0.60), P(3.2, 0.93)

    boom = m.body("boom", (F + Kb + Bt) / 3, density=2200)
    m.bar(boom, F, Kb, 0.18, 0.26, up=Y)
    m.bar(boom, Kb, Bt, 0.16, 0.22, up=Y)
    m.bar(boom, B1, (F + 2 * Kb) / 3, 0.12, 0.08, up=Y)  # cylinder lug
    m.bar(boom, A2, Kb, 0.12, 0.08, up=Y)
    m.cyl(boom, Bt, Y, 0.09, 0.1)
    stick = m.body("stick", (St + Sp) / 2, density=2200)
    m.bar(stick, St, Sp, 0.14, 0.2, up=Y)
    m.bar(stick, A3, St + 0.4 * (Bt - St), 0.1, 0.07, up=Y)
    bucket = m.body("bucket", Sp + np.array([0.12, 0, -0.25]), density=1800)
    b0, b1, b2, b3 = bucket_points()
    for p, q in ((b0, b1), (b1, b2), (b2, b3)):  # shell plates
        m.bar(bucket, p, q, 0.56, 0.03, up=Y)
    for sy in (-0.28, 0.28):  # side plates
        c = (b0 + b1 + b2 + b3) / 4
        m.box(bucket, (c[0], sy, c[2]), (0.2, 0.012, 0.2))
    for ty in (-0.21, -0.07, 0.07, 0.21):  # teeth
        m.box(bucket, b3 + 0.12 * (b3 - b2) + np.array([0, ty, 0]), (0.05, 0.025, 0.015))
    m.bar(bucket, Sp, K, 0.12, 0.05, up=Y)  # link bar to the dogbone pin (not a collider)
    hlink = m.body("side_link", (Ph + J) / 2, density=3000)
    for sy in (-0.1, 0.1):
        m.rod(hlink, Ph + np.array([0, sy, 0]), J + np.array([0, sy, 0]), 0.03)
    dog = m.body("dogbone", (J + K) / 2, density=3000)
    m.bar(dog, J, K, 0.1, 0.06, up=Y)

    m.joint("revolute", house, boom, F, Y, label="boom_foot")
    m.joint("revolute", boom, stick, Bt, Y, label="stick_pin")
    m.joint("revolute", stick, bucket, Sp, Y, label="bucket_pin")
    m.joint("revolute", stick, hlink, Ph, Y, label="side_link_pin")
    m.joint("revolute", hlink, dog, J, Y, label="dogbone_pin")
    m.joint("revolute", dog, bucket, K, Y, cut=True, label="bucket_link_cut")
    boom_ram = cylinder(m, "boom_cyl", house, boom, A1, B1, r=0.075)
    stick_ram = cylinder(m, "stick_cyl", boom, stick, A2, St, r=0.065)
    bucket_ram = cylinder(m, "bucket_cyl", stick, hlink, A3, J, r=0.055)
    assert (swing, boom_ram, stick_ram, bucket_ram) == DRIVES
    return m


def body_index(mech, name):
    return [b.name for b in mech.bodies].index(name)


def bucket_tip_local(mech):
    """Leading edge of the teeth (y = 0) in the bucket body frame."""
    _, _, b2, b3 = bucket_points()
    tip = b3 + 0.12 * (b3 - b2) + np.array([0.05, 0.0, 0.0])
    return tip - mech.bodies[body_index(mech, "bucket")].pos


def is_bucket_collider(shape):
    """The bucket's 9 collision boxes: shell and side plates and teeth (the 12 cm link bar is not one)."""
    h = shape.size
    return shape.kind == "box" and not (abs(h[1] - 0.06) < 1e-9 and abs(h[2] - 0.025) < 1e-9)


def mass_properties(mech):
    """Per machine body: mass [kg], centre of mass [m] (body frame) and inertia [kg m^2] of its shapes."""
    model, _ = mech.build()
    return model.body_mass.numpy(), model.body_com.numpy(), model.body_inertia.numpy()


def pile_bodies():
    """[(kind, centre, size)]: 12 blocks resting on the floor, then a pebble on each block."""
    h, (nx, ny), pitch = PILE["block_half"], PILE["block_n"], PILE["block_pitch"]
    xs = PILE["x0"] + h + pitch * np.arange(nx)
    ys = pitch * (np.arange(ny) - 0.5 * (ny - 1))
    out = [("box", np.array([x, y, FLOOR_Z + h]), (h, h, h)) for x in xs for y in ys]
    r = PILE["pebble_r"]
    out += [("sphere", np.array([x, y, FLOOR_Z + 2 * h + r]), (r,)) for x in xs for y in ys]
    return out


def shape_cfg(density=0.0, gap=0.005):
    cfg = newton.ModelBuilder.ShapeConfig(
        density=density, mu=SOIL_MU, restitution=0.0, mu_torsional=0.0, mu_rolling=0.0, margin=0.0, gap=gap
    )
    cfg.collision_group = 1
    cfg.has_particle_collision = False
    return cfg


def visual_cfg():
    """A shape that only draws: no mass (the bodies carry explicit mass properties) and no contact."""
    cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
    return cfg


def add_visual(b, body_id, body, s, color):
    xf = wp.transform(wp.vec3(*(s.pos - body.pos)), wp.quat(*s.quat))
    if s.kind == "capsule":
        b.add_shape_capsule(body_id, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=visual_cfg(), color=color)
    elif s.kind == "cylinder":
        b.add_shape_cylinder(body_id, xform=xf, radius=s.size[0], half_height=s.size[1], cfg=visual_cfg(), color=color)
    elif s.kind == "box":
        b.add_shape_box(body_id, xform=xf, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=visual_cfg(), color=color)
    else:
        b.add_shape_sphere(body_id, xform=xf, radius=s.size[0], cfg=visual_cfg(), color=color)


def template_builder(mech, mprops, gap, solver_cls=None, visuals=True):
    """One world: the machine (explicit mass properties, the bucket's collision boxes) and the pile.

    Every pile body is a free rigid body. Bodies: the 13 machine bodies, then the 24 pile bodies. Shapes: the
    colliders first (bucket boxes, then the pile), then the draw-only shapes, so the contact order is that of the
    collider-only scene the presets were tuned on.
    """
    mass, com, inertia = mprops
    b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    if solver_cls is not None:
        solver_cls.register_custom_attributes(b)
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
    ib = body_index(mech, "bucket")
    bucket = mech.bodies[ib]
    for n, s in enumerate(s for s in bucket.shapes if is_bucket_collider(s)):
        xf = wp.transform(wp.vec3(*(s.pos - bucket.pos)), wp.quat(*s.quat))
        b.add_shape_box(
            ids[ib], xform=xf, hx=s.size[0], hy=s.size[1], hz=s.size[2], cfg=shape_cfg(0.0, gap),
            label=f"bucket_box{n}", color=STEEL_COLOR if s.size[2] < 0.02 else MACHINE_COLOR,
        )  # fmt: skip
    for n, (kind, c, size) in enumerate(pile_bodies()):
        bid = b.add_body(xform=wp.transform(wp.vec3(*c), wp.quat_identity()), label=f"pile{n}_{kind}")
        if kind == "box":
            cfg = shape_cfg(PILE["block_rho"], gap)
            b.add_shape_box(bid, hx=size[0], hy=size[1], hz=size[2], cfg=cfg, color=BLOCK_COLOR)
        else:
            b.add_shape_sphere(bid, radius=size[0], cfg=shape_cfg(PILE["pebble_rho"], gap), color=PEBBLE_COLOR)
    if visuals:
        for i, body in enumerate(mech.bodies):
            for s in body.shapes:
                if i == ib and is_bucket_collider(s):
                    continue
                color = MACHINE_COLOR
                if body.name == "undercarriage":
                    color = EARTH_COLOR if s.pos[2] < BENCH else STEEL_COLOR
                elif body.name.endswith("_rod") or body.name.endswith("_barrel"):
                    color = (0.78, 0.79, 0.80) if body.name.endswith("_rod") else STEEL_COLOR
                add_visual(b, ids[i], body, s, color)
        # draw the bench down to the trench floor (the gallery's bench box ends at z = 0)
        g = mech.bodies[0]
        xf = wp.transform(wp.vec3(-0.2 - g.pos[0], -g.pos[1], 0.5 * FLOOR_Z - g.pos[2]), wp.quat_identity())
        b.add_shape_box(ids[0], xform=xf, hx=1.45, hy=1.1, hz=-0.5 * FLOOR_Z, cfg=visual_cfg(), color=EARTH_COLOR)

    jid = {}

    def add(j):
        pp = j.anchor if j.parent < 0 else j.anchor - mech.bodies[j.parent].pos
        cp = j.anchor - mech.bodies[j.child].pos
        kw = dict(
            parent=ids[j.parent] if j.parent >= 0 else -1,
            child=ids[j.child],
            parent_xform=wp.transform(wp.vec3(*pp), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*cp), wp.quat_identity()),
            label=j.label,
            collision_filter_parent=True,
        )
        if j.kind == "fixed":
            k = b.add_joint_fixed(**kw)
        else:
            if j.cut or not (j.ke or j.kd):
                drive = dict(target_ke=0.0, target_kd=0.0, actuator_mode=newton.JointTargetMode.NONE)
            else:
                drive = dict(target_ke=j.ke, target_kd=j.kd, actuator_mode=newton.JointTargetMode.POSITION_VELOCITY)
            fn = b.add_joint_revolute if j.kind == "revolute" else b.add_joint_prismatic
            k = fn(axis=wp.vec3(*j.axis), armature=0.0, friction=0.0, **drive, **kw)
        jid[j.label] = k
        return k

    # tree joints in depth-first order (MuJoCo's conversion expects it), then the loop closures
    tree_joints = [j for j in mech.joints if not j.cut]
    kids = {}
    for j in tree_joints:
        kids.setdefault(j.parent, []).append(j)
    dfs, stack = [], list(reversed(kids.get(-1, [])))
    while stack:
        j = stack.pop()
        dfs.append(j)
        stack.extend(reversed(kids.get(j.child, [])))
    tree = [add(j) for j in dfs]
    for j in mech.joints:
        if j.cut:
            add(j)
    b.add_articulation(tree, label=mech.name)
    return b, jid


def make_model(world_count, mech, mprops, gap, solver_cls=None, visuals=True):
    """``world_count`` copies at the same pose plus one shared ground plane (the trench floor)."""
    tmpl, jid = template_builder(mech, mprops, gap, solver_cls, visuals)
    main = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    if solver_cls is not None:
        solver_cls.register_custom_attributes(main)
    main.replicate(tmpl, world_count, spacing=(0.0, 0.0, 0.0))
    main.add_ground_plane(height=FLOOR_Z, cfg=shape_cfg(0.0, gap), color=EARTH_COLOR)
    return main.finalize(), tmpl, jid


# ----------------------------------------------------------------------------------------------- the dig cycle


def load_cycle():
    """Knot times, values and rates of the dig cycle (zero rate at stop knots, central differences elsewhere)."""
    with open(os.path.join(HERE, "cycle.json")) as f:
        knots = json.load(f)["knots"]
    ts = np.array([k[0] for k in knots])
    qs = np.array([k[1] for k in knots])
    stop = np.array([k[2] for k in knots])
    vs = np.zeros_like(qs)
    for i in range(1, len(ts) - 1):
        if not stop[i]:
            vs[i] = (qs[i + 1] - qs[i - 1]) / (ts[i + 1] - ts[i - 1])
    return ts, qs, vs


def cycle_at(t, ts, qs, vs):
    """C1 cubic Hermite targets (swing, boom, stick, bucket ram) and their rates at time t."""
    if t <= ts[0]:
        return qs[0].copy(), np.zeros(4)
    if t >= ts[-1]:
        return qs[-1].copy(), np.zeros(4)
    i = int(np.searchsorted(ts, t, side="right") - 1)
    h = ts[i + 1] - ts[i]
    s = (t - ts[i]) / h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    q = h00 * qs[i] + h10 * h * vs[i] + h01 * qs[i + 1] + h11 * h * vs[i + 1]
    qd = (d00 * qs[i] + d10 * h * vs[i] + d01 * qs[i + 1] + d11 * h * vs[i + 1]) / h
    return q, qd


def target_table(dt, n_steps):
    """(n_steps, 8): drive targets (4) and target rates (4) at the END of each solver step, preload included."""
    cyc = load_cycle()
    out = np.zeros((n_steps, 8))
    for k in range(n_steps):
        q, qd = cycle_at((k + 1) * dt, *cyc)
        out[k, :4], out[k, 4:] = q + np.asarray(PRELOAD), qd
    return out


def smooth_force(f):
    """Centred 0.1 s moving average of a (frames, 3) ram-force series (zero-padded ends, as in the reference)."""
    k = np.ones(FORCE_SMOOTH_FRAMES) / FORCE_SMOOTH_FRAMES
    return np.stack([np.convolve(f[:, j], k, mode="same") for j in range(f.shape[1])], axis=1)


def qrot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


# ----------------------------------------------------------------------------------------------- kernels


@wp.kernel(enable_backward=False)
def _set_targets(
    table: wp.array2d[wp.float32],
    step: wp.array[wp.int32],
    n_steps: int,
    coord: wp.array[wp.int32],
    coords_per_world: int,
    dof: wp.array[wp.int32],
    dofs_per_world: int,
    target_q: wp.array[wp.float32],
    target_qd: wp.array[wp.float32],
):
    w, i = wp.tid()
    k = wp.min(step[0], n_steps - 1)
    target_q[w * coords_per_world + coord[i]] = table[k, i]
    target_qd[w * dofs_per_world + dof[i]] = table[k, 4 + i]


@wp.kernel(enable_backward=False)
def _advance(counter: wp.array[wp.int32]):
    counter[0] = counter[0] + 1


@wp.kernel(enable_backward=False)
def _ram_force(
    body_q: wp.array[wp.transform],
    sampled: wp.array[wp.int32],
    bodies_per_world: int,
    barrel: wp.array[wp.int32],
    rod: wp.array[wp.int32],
    axis: wp.array[wp.vec3],
    q0: wp.array[wp.float32],
    ke: wp.array[wp.float32],
    kd: wp.array[wp.float32],
    table: wp.array2d[wp.float32],
    step: wp.array[wp.int32],
    n_steps: int,
    inv_dt: float,
    q_prev: wp.array2d[wp.float32],
    acc: wp.array2d[wp.float32],
):
    """PD ram force after a solver step, from body poses: ke (q* - q) + kd (qd* - (q - q_prev) / dt), summed."""
    s, r = wp.tid()
    w = sampled[s]
    xb = body_q[w * bodies_per_world + barrel[r]]
    xr = body_q[w * bodies_per_world + rod[r]]
    u = wp.quat_rotate(wp.transform_get_rotation(xb), axis[r])
    q = wp.dot(wp.transform_get_translation(xr) - wp.transform_get_translation(xb), u) - q0[r]
    k = wp.min(step[0], n_steps - 1)
    f = ke[r] * (table[k, 1 + r] - q) + kd[r] * (table[k, 5 + r] - (q - q_prev[s, r]) * inv_dt)
    acc[s, r] = acc[s, r] + f
    q_prev[s, r] = q


@wp.kernel(enable_backward=False)
def _store_force(
    acc: wp.array2d[wp.float32], frame: wp.array[wp.int32], last: int, inv_n: float, out: wp.array3d[wp.float32]
):
    s, r = wp.tid()
    out[wp.min(frame[0], last), s, r] = acc[s, r] * inv_n
    acc[s, r] = 0.0


@wp.kernel(enable_backward=False)
def _gather(
    body_q: wp.array[wp.transform],
    index: wp.array[wp.int32],
    frame: wp.array[wp.int32],
    bodies_per_world: int,
    last: int,
    out: wp.array3d[wp.transform],
):
    i = wp.tid()
    out[wp.min(frame[0], last), i // bodies_per_world, i % bodies_per_world] = body_q[index[i]]


@wp.kernel(enable_backward=False)
def _check_finite(body_q: wp.array[wp.transform], bad: wp.array[wp.int32]):
    i = wp.tid()
    x = body_q[i]
    p = wp.transform_get_translation(x)
    r = wp.transform_get_rotation(x)
    if not wp.isfinite((p[0] + p[1] + p[2] + r[0] + r[1] + r[2] + r[3]) * 0.0):
        bad[0] = 1


# ----------------------------------------------------------------------------------------------- the example


class Example:
    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.world_count = int(getattr(args, "world_count", 1) or 1)
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.device = wp.get_device()

        self.mech = build_machine()
        self.mprops = mass_properties(self.mech)
        self.gap = float(self.preset.model.need("rigid_gap"))
        self.solver_cls = {"steel": newton.solvers.SolverSteel, "kamino": newton.solvers.SolverKamino}.get(
            self.preset.kind
        )
        W = self.world_count
        self.model, tmpl, jid = make_model(W, self.mech, self.mprops, self.gap, self.solver_cls)
        self.bodies_per_world = self.model.body_count // W
        # Steel sizes its contact scratch from the model's capacity, so set it before building the solver
        self.model.rigid_contact_max = int(self.preset.collision.need("rigid_contact_max_per_world")) * W

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        self.init_state = self.model.state()
        self.init_state.assign(self.state_0)
        self.build_solver()

        # the dig cycle as a device table of targets per solver step, indexed by a device step counter
        self.cycle_frames = round(DURATION * self.fps)
        self.n_steps = self.cycle_frames * self.sim_substeps
        self.table = wp.array(target_table(self.sim_dt, self.n_steps).astype(np.float32), dtype=wp.float32, ndim=2)
        self.step_counter = wp.zeros(1, dtype=wp.int32)
        self.frame_counter = wp.zeros(1, dtype=wp.int32)
        q_start, qd_start = tmpl.joint_q_start, tmpl.joint_qd_start
        self.drive_coord = wp.array([int(q_start[jid[d]]) for d in DRIVES], dtype=wp.int32)
        self.drive_dof = wp.array([int(qd_start[jid[d]]) for d in DRIVES], dtype=wp.int32)
        self.coords_per_world = self.model.joint_coord_count // W
        self.dofs_per_world = self.model.joint_dof_count // W

        # recording of the sampled worlds (world 0, 9 spread, the last): poses per frame and the frame-mean ram force
        self.sampled = (
            [0]
            if W == 1
            else sorted({0, W - 1, *[int(x) for x in np.linspace(1, W - 2, 9).round().astype(int) if 0 < x < W - 1]})
        )
        ns, nb = len(self.sampled), self.bodies_per_world
        self.record = wp.zeros((self.cycle_frames + 1, ns, nb), dtype=wp.transform)
        self.record_force = wp.zeros((self.cycle_frames + 1, ns, 3), dtype=wp.float32)
        self.sampled_bodies = wp.array([w * nb + i for w in self.sampled for i in range(nb)], dtype=wp.int32)
        self.sampled_worlds = wp.array(self.sampled, dtype=wp.int32)
        rams = []
        for r in RAMS:
            j = next(j for j in self.mech.joints if j.label == f"{r}_ram")
            u = j.axis / np.linalg.norm(j.axis)
            q0 = float(np.dot(self.mech.bodies[j.child].pos - self.mech.bodies[j.parent].pos, u))
            rams.append((j.parent, j.child, u, q0, j.ke, j.kd))
        self.ram_barrel = wp.array([r[0] for r in rams], dtype=wp.int32)
        self.ram_rod = wp.array([r[1] for r in rams], dtype=wp.int32)
        self.ram_axis = wp.array([r[2] for r in rams], dtype=wp.vec3)
        self.ram_q0 = wp.array([r[3] for r in rams], dtype=wp.float32)
        self.ram_ke = wp.array([r[4] for r in rams], dtype=wp.float32)
        self.ram_kd = wp.array([r[5] for r in rams], dtype=wp.float32)
        self.ram_q_prev = wp.zeros((ns, 3), dtype=wp.float32)
        self.ram_acc = wp.zeros((ns, 3), dtype=wp.float32)
        self.bad = wp.zeros(1, dtype=wp.int32)
        self._frame = 0
        self.contacts_peak = 0
        self.reset()

        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(5.6, -5.2, 2.6), pitch=-12.0, yaw=128.0)
        self.capture()

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        mode = self._deterministic(self.preset.collision.get("deterministic"))
        self.collision_pipeline = newton.CollisionPipeline(
            self.model, rigid_contact_max=self.model.rigid_contact_max, **({"deterministic": mode} if mode else {})
        )
        self.contacts = self.collision_pipeline.contacts()
        kwargs = {}
        if self.preset.kind == "steel" and "deterministic" in self.preset.solver:
            kwargs["deterministic"] = self._deterministic(self.preset.solver["deterministic"])
        preset = self.preset
        if kwargs:  # the solver table names the mode; SolverSteel takes a wp.DeterministicMode
            solver = {k: v for k, v in preset.solver.items() if k not in kwargs}
            preset = dataclasses.replace(preset, solver=presets.Settings(solver, preset.solver._where))
        self.solver = preset.make_solver(self.model, **kwargs)
        if self.preset.kind == "mujoco":
            self._mujoco_softness()
        if self.preset.kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)

    @staticmethod
    def _deterministic(name):
        """A preset's ``deterministic`` string ("run_to_run", "gpu_to_gpu") as a wp.DeterministicMode, or None."""
        return None if name in (None, False, "") else getattr(wp.DeterministicMode, str(name).upper())

    def _mujoco_softness(self):
        """MJWarp: the loop-closure equalities (SolverMuJoCo makes them from the closures) and every geom take the
        preset's solref / solimp (the MuJoCo model is built by the solver, so they are set on it afterwards)."""
        m = self.solver.mjw_model
        for name, key in (("eq_solref", "eq_solref"), ("eq_solimp", "eq_solimp"), ("geom_solref", "geom_solref"),
                          ("geom_solimp", "geom_solimp")):  # fmt: skip
            value = self.preset.model.get(key)
            if value is None:
                continue
            arr = getattr(m, name)
            a = arr.numpy()
            a[..., : len(value)] = np.asarray(value, dtype=a.dtype)
            arr.assign(a)

    def reset(self):
        """Back to the initial pose and the start of the cycle (the pile restored)."""
        self.state_0.assign(self.init_state)
        self.state_1.assign(self.init_state)
        if self.preset.kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)
        if self.preset.kind == "mujoco" and hasattr(self.solver.mjw_data, "qacc_warmstart"):
            self.solver.mjw_data.qacc_warmstart.zero_()
        for a in (self.step_counter, self.frame_counter, self.ram_q_prev, self.ram_acc):
            a.zero_()
        self._frame = 0
        wp.launch(
            _gather,
            dim=self.sampled_bodies.shape[0],
            inputs=[self.state_0.body_q, self.sampled_bodies, self.frame_counter, self.bodies_per_world,
                    self.cycle_frames],
            outputs=[self.record],
        )  # fmt: skip

    def capture(self):
        self.graph = None
        if self.device.is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        W, ns = self.world_count, len(self.sampled)
        for substep in range(self.sim_substeps):
            wp.launch(
                _set_targets,
                dim=(W, 4),
                inputs=[self.table, self.step_counter, self.n_steps, self.drive_coord, self.coords_per_world,
                        self.drive_dof, self.dofs_per_world],
                outputs=[self.control.joint_target_q, self.control.joint_target_qd],
            )  # fmt: skip
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            wp.launch(
                _ram_force,
                dim=(ns, 3),
                inputs=[self.state_1.body_q, self.sampled_worlds, self.bodies_per_world, self.ram_barrel,
                        self.ram_rod, self.ram_axis, self.ram_q0, self.ram_ke, self.ram_kd, self.table,
                        self.step_counter, self.n_steps, 1.0 / self.sim_dt],
                outputs=[self.ram_q_prev, self.ram_acc],
            )  # fmt: skip
            wp.launch(_advance, dim=1, inputs=[self.step_counter])
            if self.sim_substeps % 2 == 1 and substep == self.sim_substeps - 1:
                # the graph starts from state_0 every frame: with an odd count, copy the last result back
                self.state_0.assign(self.state_1)
            else:
                self.state_0, self.state_1 = self.state_1, self.state_0
        wp.launch(_advance, dim=1, inputs=[self.frame_counter])
        wp.launch(
            _store_force,
            dim=(ns, 3),
            inputs=[self.ram_acc, self.frame_counter, self.cycle_frames, 1.0 / self.sim_substeps],
            outputs=[self.record_force],
        )
        wp.launch(
            _gather,
            dim=self.sampled_bodies.shape[0],
            inputs=[self.state_0.body_q, self.sampled_bodies, self.frame_counter, self.bodies_per_world,
                    self.cycle_frames],
            outputs=[self.record],
        )  # fmt: skip
        wp.launch(_check_finite, dim=self.model.body_count, inputs=[self.state_0.body_q], outputs=[self.bad])

    def step(self):
        if not self.test_mode and self._frame >= self.cycle_frames:
            self.reset()  # play the cycle again from the start
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        self._frame += 1
        if self.test_mode:
            self.contacts_peak = max(self.contacts_peak, int(self.contacts.rigid_contact_count.numpy()[0]))

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    # ------------------------------------------------------------------------------------------- scoring

    def metrics(self):
        """Tier-H metrics of the recorded frames: closure gap, bucket tip and ram force against reference.npz, and
        bucket-soil penetration (mean, peak, p99) through a shared 0.5 mm-gap checker; worst sampled world."""
        n = min(self._frame, self.cycle_frames) + 1
        rec = self.record.numpy()[:n].astype(np.float64)  # (frames, sampled worlds, bodies, 7)
        force = self.record_force.numpy()[:n].astype(np.float64)
        ref = np.load(os.path.join(HERE, "reference.npz"))
        assert int(ref["fps"]) == int(self.fps), "the reference is at 60 fps"
        mech, ib = self.mech, body_index(self.mech, "bucket")
        pos, quat = rec[..., :3], rec[..., 3:7]
        out = dict(finite=bool(np.isfinite(rec).all()) and int(self.bad.numpy()[0]) == 0)

        gaps = []
        for j in mech.joints:
            if j.cut:
                a, c = j.parent, j.child
                pa, pc = j.anchor - mech.bodies[a].pos, j.anchor - mech.bodies[c].pos
                gaps.append(
                    np.linalg.norm(
                        pos[:, :, a] + qrot(quat[:, :, a], pa) - pos[:, :, c] - qrot(quat[:, :, c], pc), axis=-1
                    )
                )
        out["gap_mm"] = 1e3 * float(np.nanmax(gaps))

        tip_local = bucket_tip_local(mech)
        tip = pos[:, :, ib] + qrot(quat[:, :, ib], np.broadcast_to(tip_local, pos[:, :, ib].shape))
        out["tip_mm"] = 1e3 * float(np.nanmax(np.linalg.norm(tip - ref["tip"][:n, None], axis=-1)))

        ref_f = smooth_force(ref["ram_f"][1:n])  # frame 0 has no force sample
        scale = np.abs(ref_f).max(axis=0)
        err = [np.abs(smooth_force(force[1:, s]) - ref_f) / scale for s in range(len(self.sampled))]
        out["ram_pct"] = 100.0 * float(np.nanmax(err))

        out.update(self._penetration(rec, ib))
        return out

    def _penetration(self, rec, ib):
        """Bucket-soil penetration [mm] of every active contact sample (distance <= 0.5 mm) of the recorded frames,
        from one checker model (1 world, colliders only, gap 0.5 mm): the same measurement for every solver."""
        chk, _, _ = make_model(1, self.mech, self.mprops, PEN_CHECK_GAP, visuals=False)
        state = chk.state()
        pipe = newton.CollisionPipeline(chk, broad_phase="nxn", rigid_contact_max=4096)
        contacts = pipe.contacts()
        shape_body = chk.shape_body.numpy()
        machine = len(self.mech.bodies)
        worst = dict(pen_p99_mm=-np.inf, pen_peak_mm=-np.inf, pen_mean_mm=-np.inf)
        for s in range(rec.shape[1]):
            samples = []
            for f in range(rec.shape[0]):
                bq = rec[f, s]
                if not np.isfinite(bq).all():
                    break
                state.body_q.assign(bq.astype(np.float32))
                pipe.collide(state, contacts)
                n = int(contacts.rigid_contact_count.numpy()[0])
                if not n:
                    continue
                s0 = contacts.rigid_contact_shape0.numpy()[:n]
                s1 = contacts.rigid_contact_shape1.numpy()[:n]
                b0, b1 = shape_body[s0], shape_body[s1]

                def world(b, p, bq=bq):
                    p = p.astype(np.float64)
                    h = b >= 0
                    p[h] = qrot(bq[b[h], 3:7], p[h]) + bq[b[h], :3]
                    return p

                p0 = world(b0, contacts.rigid_contact_point0.numpy()[:n])
                p1 = world(b1, contacts.rigid_contact_point1.numpy()[:n])
                nrm = contacts.rigid_contact_normal.numpy()[:n].astype(np.float64)
                m0 = contacts.rigid_contact_margin0.numpy()[:n]
                m1 = contacts.rigid_contact_margin1.numpy()[:n]
                pen = -(np.einsum("ij,ij->i", p1 - p0, nrm) - m0 - m1)
                other = np.where(b0 == ib, b1, b0)
                soil = ((b0 == ib) | (b1 == ib)) & ((other < 0) | (other >= machine))
                samples.append(pen[soil & (pen >= -PEN_CHECK_GAP)])
            v = np.concatenate(samples) if samples else np.zeros(0)
            if v.size:
                worst["pen_p99_mm"] = max(worst["pen_p99_mm"], 1e3 * float(np.percentile(v, 99)))
                worst["pen_peak_mm"] = max(worst["pen_peak_mm"], 1e3 * float(v.max()))
                worst["pen_mean_mm"] = max(worst["pen_mean_mm"], 1e3 * float(v.mean()))
        return {k: (v if np.isfinite(v) else 0.0) for k, v in worst.items()}  # no bucket-soil contact: 0

    def test_final(self):
        """Tier H over the recorded frames for every sampled world; the contact buffer never full."""
        for name in ("body_q", "body_qd"):
            assert np.isfinite(getattr(self.state_0, name).numpy()).all(), f"{name} has non-finite entries"
        m = self.metrics()
        print("tier H: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
        assert m["finite"], "a body pose went non-finite during the run"
        assert self.contacts_peak < self.model.rigid_contact_max, "the rigid contact buffer filled (contacts dropped)"
        fails = [f"{k} {m[k]:.3g} > {lim}" for k, lim in TIER_H.items() if not m[k] <= lim]
        assert not fails, "misses tier H: " + "; ".join(fails)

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
