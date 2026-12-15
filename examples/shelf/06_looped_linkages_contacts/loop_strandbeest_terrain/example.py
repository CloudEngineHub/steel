# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Strandbeest on terrain
#
# Theo Jansen's eight-legged Strandbeest walker (50 bodies, 55 tree DOFs, 24 revolute loop closures; see
# common/walkers_strandbeest.py) crosses rough terrain in a side wind while boxes are thrown at it for 10 s.
#
# - Terrain, shared by every world (static shapes of world -1): a strip of 102 half-buried capsule "gravel" stones,
#   a 1 deg slope up 2 cm, then two 1 cm steps with rounded (bullnose) edges, and a level top to x = -8 m.
# - Wind: a COM force m_b a(t) on every walker body: a steady 7.8 % of g toward -y and +x, ramped in over 1 s, plus
#   six seeded gusts of 0.5-1 s peaking at 4.8-9.6 % of g.
# - Blocks: three box slots (0.7 / 1.1 / 1.5 kg) take turns: nine throws between 1.5 and 8.5 s at 3.4-4.8 m/s with
#   up to 6 rad/s of spin, aimed at the legs and the frame in the walker's heading frame (and raised with the walker
#   when it stands on the steps); 1.2 s after its launch a block is parked 5 m up again.
# - Crank motor: the PD drive is limited to 250 N m, and its target never leads or trails the crank by more than
#   250 N m / ke (anti-windup), so a block or a step edge can stall the legs without winding the drive up.
#
# Every world runs at the same place (worlds never touch each other) with its own seeded jitter of the throws and the
# wind (launch time, aim, speed, spin, gust times and strengths; world 0 runs the base schedule), so a batch of worlds
# is an ensemble. All walker shapes collide with the terrain (a leg can catch a step edge); blocks hit everything.
# This is the scene of the "Jansen walkers under impacts" Strandbeest study, ported unchanged.
#
# check runs 160 worlds for the 10 s and holds the study's tier H: in the sampled worlds (0, 9 spread, the last)
# the worst closure gap below 0.1 mm, block-walker and block-terrain penetration p99 below 1 mm, foot-terrain
# penetration p99 below 0.5 mm, settled-block speed p99 below 5 mm/s; over worlds 0-159 the mean walk within 5 % of
# reference.json, tip-over and stalled-crank fractions within 0.2 of it, no block gaining more than 20 J in a frame;
# every world finite, no contact buffer or MuJoCo capacity overflow.
#
# reference.json is a frozen study output that this repo cannot regenerate: the ensemble means of the study's stiff
# solver runs (160 worlds each of Steel and MuJoCo-Warp at 96 and 128 substeps), so a Steel-and-MJWarp
# self-reference rather than an independent one. schedule.json is an input (the throw schedule), not a reference.
#
# Command: python -m shelf run loop_strandbeest_terrain --world-count 16
#
###########################################################################

import json
import math
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets
from common import walkers_strandbeest as sb

HERE = Path(__file__).resolve().parent
SECONDS = 10.0  # [s] the run check scores
SLOTS = 3
BLOCK_MASS = (0.7, 1.1, 1.5)  # [kg]
BLOCK_HALF = ((0.050, 0.040, 0.034), (0.056, 0.046, 0.040), (0.062, 0.050, 0.045))  # [m]
PARK = (0.0, 0.0, 5.0)  # [m] where slot 0 waits; slot k waits 0.6 k m further along +y
PARK_DY = 0.6
# contact detection gaps [m]; a pair's gap is the sum of its two shapes'
GAP_TERRAIN, GAP_FOOT, GAP_LINK, GAP_BLOCK = 0.01, 0.02, 0.005, 0.075
ROOT_Z = 0.95  # [m] the frame's nominal height; throws are raised by the walker's rise above it
RISE_MAX = 0.25  # [m]
CRANK_EFFORT = 250.0  # [N m]
PERIOD = 4096  # the world jitter repeats every PERIOD worlds
ENSEMBLE = 160  # worlds of the ensemble statistics
TILT_TIP = 40.0  # [deg] roll or pitch counted as tipped over
JAM = 1.0  # [rad] a crank this far behind its schedule at the end counts as jammed


# --------------------------------------------------------------------------------------------- terrain (T5a)
def terrain_boxes() -> np.ndarray:
    """Static boxes [cx, cy, cz, hx, hy, hz, yaw, pitch] [m, rad]: the slope slab, then the three level treads."""
    y0, y1, hz = -4.5, 2.0, 0.05
    ycen, yh = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
    x0, length, rise = -2.6, 1.15, 0.02  # slope: up 2 cm over 1.15 m toward -x
    ang = math.atan2(rise, length)
    top_mid = np.array([x0 - 0.5 * length, 0.5 * rise])
    c = top_mid - hz * np.array([math.sin(ang), math.cos(ang)])
    out = [[c[0], ycen, c[1], 0.5 * math.hypot(rise, length), yh, hz, 0.0, ang]]
    edges = [x0 - length, -4.3, -4.65, -8.0]  # treads end at the two steps (1 cm each) and at x = -8 m
    for i in range(3):
        xa, xb = edges[i], edges[i + 1]
        top = rise + i * 0.01
        out.append([0.5 * (xa + xb), ycen, 0.5 * (top - hz), 0.5 * (xa - xb), yh, 0.5 * (top + hz), 0.0, 0.0])
    return np.array(out)


def terrain_capsules() -> np.ndarray:
    """Static capsules [cx, cy, cz, radius, half height, yaw] lying flat: the gravel stones (seeded) and the
    bullnose rounding of the two step edges (axis along y)."""
    rng = np.random.default_rng([5, 7])
    out = []
    for x in np.arange(-0.95 - 0.1, -2.15, -0.2):
        for y in np.arange(-2.5 + 0.1, 1.0, 0.2):
            cx = x + rng.uniform(-0.3, 0.3) * 0.2
            cy = y + rng.uniform(-0.3, 0.3) * 0.2
            r = rng.uniform(0.012, 0.02)
            hh = rng.uniform(0.015, 0.03)
            h = rng.uniform(0.005, 0.012)  # crown height above the ground
            out.append([cx, cy, h - r, r, hh, rng.uniform(0, math.pi)])
    for i, xe in enumerate((-4.3, -4.65)):
        top, nose = 0.02 + (i + 1) * 0.01, 0.1
        out.append([xe, -1.25, top - nose, nose, 3.25, 0.5 * math.pi])
    return np.array(out)


def _yaw_pitch(yaw, pitch):
    return wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(yaw)) * wp.quat_from_axis_angle(
        wp.vec3(0.0, 1.0, 0.0), float(pitch)
    )


def add_terrain(b: newton.ModelBuilder) -> int:
    """Ground plane, boxes and capsules as static shapes of world -1; returns how many."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=sb.MU, collision_group=-1, gap=GAP_TERRAIN, has_particle_collision=False)
    n = 1
    b.add_ground_plane(cfg=cfg)
    for cx, cy, cz, hx, hy, hz, yaw, pitch in terrain_boxes():
        xf = wp.transform(wp.vec3(float(cx), float(cy), float(cz)), _yaw_pitch(yaw, pitch))
        b.add_shape_box(-1, xform=xf, hx=float(hx), hy=float(hy), hz=float(hz), cfg=cfg)
        n += 1
    for cx, cy, cz, r, hh, yaw in terrain_capsules():
        # a capsule's axis is its local z: pitch it onto x, then yaw it about world z
        xf = wp.transform(wp.vec3(float(cx), float(cy), float(cz)), _yaw_pitch(yaw, 0.5 * math.pi))
        b.add_shape_capsule(-1, xform=xf, radius=float(r), half_height=float(hh), cfg=cfg)
        n += 1
    return n


def park_pos(k: int) -> np.ndarray:
    return np.array([PARK[0], PARK[1] + PARK_DY * k, PARK[2]])


# --------------------------------------------------------------------------------------------- throws
@wp.kernel(enable_backward=False)
def _blocks(
    step: wp.array[wp.int32],
    nbw: int,
    nwb: int,
    K: int,
    NL: int,
    life: int,
    launch_step: wp.array[wp.int32],
    lp: wp.array[wp.vec3],
    lq: wp.array[wp.quat],
    lv: wp.array[wp.vec3],
    lw: wp.array[wp.vec3],
    park: wp.array[wp.vec3],
    root_z: float,
    rise_max: float,
    q_start: wp.array[wp.int32],
    qd_start: wp.array[wp.int32],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    """Before each substep: launch slot k on the step of its current throw (pose and velocity given in the walker's
    heading frame: the frame's yaw and ground position; height absolute plus the walker's rise, clamped), leave it
    alone while it flies, and park it (pose reset, zero velocity) when idle."""
    tid = wp.tid()
    w = tid // K
    k = tid - w * K
    s = step[0]
    cur = int(-1)
    i = k
    while i < NL:  # slot k takes throws k, k + K, ...
        if launch_step[w * NL + i] <= s:
            cur = i
        i += K
    p = park[k]
    q = wp.quat_identity()
    v = wp.vec3(0.0)
    om = wp.vec3(0.0)
    if cur >= 0 and s < launch_step[w * NL + cur] + life:
        if s != launch_step[w * NL + cur]:
            return
        root = body_q[w * nbw]
        rr = wp.transform_get_rotation(root)
        rt = wp.transform_get_translation(root)
        yaw = wp.atan2(2.0 * (rr[3] * rr[2] + rr[0] * rr[1]), 1.0 - 2.0 * (rr[1] * rr[1] + rr[2] * rr[2]))
        qy = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
        pl = lp[w * NL + cur]
        rise = wp.clamp(rt[2] - root_z, 0.0, rise_max)
        p = wp.quat_rotate(qy, wp.vec3(pl[0], pl[1], 0.0)) + wp.vec3(rt[0], rt[1], pl[2] + rise)
        q = qy * lq[w * NL + cur]
        v = wp.quat_rotate(qy, lv[w * NL + cur])
        om = wp.quat_rotate(qy, lw[w * NL + cur])
    qs = q_start[tid]
    qds = qd_start[tid]
    for d in range(3):
        joint_q[qs + d] = p[d]
        joint_qd[qds + d] = v[d]
        joint_qd[qds + 3 + d] = om[d]
    joint_q[qs + 3] = q[0]
    joint_q[qs + 4] = q[1]
    joint_q[qs + 5] = q[2]
    joint_q[qs + 6] = q[3]
    b = w * nbw + nwb + k
    body_q[b] = wp.transform(p, q)
    body_qd[b] = wp.spatial_vector(v, om)


@wp.kernel(enable_backward=False)
def _mujoco_capacity(overflow: wp.array[wp.int32], ignored: int, acc: wp.array[wp.int32]):
    """OR of MJWarp's per-world overflow bits, without the iteration-limit bits (those are not capacity)."""
    w = wp.tid()
    acc[w] = acc[w] | (overflow[w] & ~ignored)


# --------------------------------------------------------------------------------------------- example
class Example:
    def __init__(self, viewer, args=None):
        self.preset = presets.load(__file__)
        self.viewer = viewer
        self.test_mode = bool(getattr(args, "test", False))
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.world_count = W = int(getattr(args, "world_count", 1) or 1)
        self.walker = sb.Walker()
        self.schedule = json.loads((HERE / "schedule.json").read_text())

        self.model, self.ids = self._build(W, self.preset.kind)
        m = self.model
        self.nbw = m.body_count // W
        self.nwb = len(self.walker.bodies)
        nj, nq, nqd = m.joint_count // W, m.joint_coord_count // W, m.joint_dof_count // W
        q_start, qd_start = m.joint_q_start.numpy(), m.joint_qd_start.numpy()
        crank = self.ids["crank"]
        effort = m.joint_effort_limit.numpy()
        effort[qd_start[crank] + nqd * np.arange(W)] = CRANK_EFFORT
        m.joint_effort_limit.assign(effort)
        if self.preset.kind == "steel":
            for key, value in self.preset.model.items():  # per-body Steel attributes, e.g. the depenetration cap
                getattr(m.steel, key).fill_(float(value))

        # crank motor: the target follows the schedule but stays within CRANK_EFFORT / ke of the crank angle
        self._lead = CRANK_EFFORT / sb.CRANK_KE
        self._crank_q = q_start[crank] + nq * np.arange(W)
        self._q_index = wp.array(self._crank_q.astype(np.int32), dtype=wp.int32)
        self._qd_index = wp.array((qd_start[crank] + nqd * np.arange(W)).astype(np.int32), dtype=wp.int32)
        self._target = wp.zeros(W, dtype=float)
        self._step = wp.zeros(1, dtype=wp.int32)
        self._frame = wp.zeros(1, dtype=wp.int32)
        self._bad = wp.zeros(2, dtype=wp.int32)

        # throws and wind: world w runs jitter w mod 4,096 of the base schedule (world 0: the base)
        sched = self.schedule
        jitter = sb.jitter_schedules(sched, np.arange(W) % min(W, PERIOD), spin=6.0)
        self._jitter = jitter
        self._nl, self._ng = jitter["K"], jitter["NG"]
        launch_step = (jitter["lframe"] * self.sim_substeps).reshape(-1).astype(np.int32)

        def vec(a, dtype):
            return wp.array(np.ascontiguousarray(a, dtype=np.float32), dtype=dtype)

        self._launch = dict(
            step=wp.array(launch_step, dtype=wp.int32),
            p=vec(jitter["p"].reshape(-1, 3), wp.vec3),
            q=vec(jitter["q"].reshape(-1, 4), wp.quat),
            v=vec(jitter["v"].reshape(-1, 3), wp.vec3),
            w=vec(jitter["w"].reshape(-1, 3), wp.vec3),
            park=vec(np.array([park_pos(k) for k in range(SLOTS)]), wp.vec3),
            qs=wp.array(np.array([q_start[w * nj + j] for w in range(W) for j in self.ids["blocks"]], np.int32)),
            qds=wp.array(np.array([qd_start[w * nj + j] for w in range(W) for j in self.ids["blocks"]], np.int32)),
        )
        self._life = round(sched["life"] * sb.FPS) * self.sim_substeps
        self._wind = dict(
            steady=vec(jitter["steady"] * sb.G, wp.vec3),
            t0=vec(jitter["g_t0"].reshape(-1), float),
            dur=vec(jitter["g_dur"].reshape(-1), float),
            a=vec(jitter["g_a"].reshape(-1, 3) * sb.G, wp.vec3),
        )

        self.state_0 = m.state()
        self.state_1 = m.state()
        self.control = m.control()
        newton.eval_fk(m, m.joint_q, m.joint_qd, self.state_0)
        self.state_1.assign(self.state_0)
        self._contact_peak = wp.zeros(1, dtype=wp.int32)
        self.build_solver()

        self._frames = 0
        self.measure = None
        if self.test_mode:
            self._setup_measurement()

        self.viewer.set_model(m)
        self.viewer.set_world_offsets((0.0, 0.0, 0.0))  # every world on the one terrain: a batch shows as a crowd
        self.viewer.set_camera(pos=wp.vec3(-2.6, -6.2, 2.0), pitch=-14.0, yaw=95.0)
        self.capture()

    # ----------------------------------------------------------------------------------------- scene
    def _build(self, worlds: int, kind: str | None):
        """The scene with ``worlds`` worlds (also the measurement model's, with ``kind`` None)."""
        tmpl = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -sb.G))

        def shape_cfg(body, shape):
            # walker shapes: group -2 (never with each other), every one may touch the terrain
            return newton.ModelBuilder.ShapeConfig(
                density=body.density, mu=sb.MU, collision_group=-2, gap=GAP_FOOT if shape.foot else GAP_LINK,
                has_shape_collision=True, has_particle_collision=False,
            )  # fmt: skip

        walker = self.walker.add_bodies(tmpl, shape_cfg)
        bodies, shapes = [], []
        for k in range(SLOTS):
            hx, hy, hz = BLOCK_HALF[k]
            bid = tmpl.add_link(xform=wp.transform(wp.vec3(*park_pos(k)), wp.quat_identity()), label=f"block{k}")
            cfg = newton.ModelBuilder.ShapeConfig(
                density=BLOCK_MASS[k] / (8.0 * hx * hy * hz), mu=sb.MU, collision_group=1, gap=GAP_BLOCK,
                has_shape_collision=True, has_particle_collision=False,
            )  # fmt: skip
            shapes.append(tmpl.add_shape_box(bid, hx=hx, hy=hy, hz=hz, cfg=cfg))
            bodies.append(bid)
        tree, by_label = self.walker.add_tree_joints(tmpl, walker["ids"], filter_parent=False)
        blocks = []
        for k, bid in enumerate(bodies):  # each block a free joint, an extra root of the walker's articulation
            j = tmpl.add_joint_free(child=bid, label=f"block{k}_free", collision_filter_parent=False)
            q0 = tmpl.joint_q_start[j]
            tmpl.joint_q[q0 : q0 + 7] = [*[float(x) for x in park_pos(k)], 0.0, 0.0, 0.0, 1.0]
            blocks.append(j)
        tree += blocks
        self.walker.add_closures(tmpl, walker["ids"], filter_parent=False)
        tmpl.add_articulation(tree, label="jansen_walker")

        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -sb.G))
        if kind == "kamino":
            newton.solvers.SolverKamino.register_custom_attributes(b)
        elif kind == "steel":
            newton.solvers.SolverSteel.register_custom_attributes(b)
        b.replicate(tmpl, worlds, spacing=(0.0, 0.0, 0.0))
        add_terrain(b)
        kinds = np.full(tmpl.shape_count, 1, np.int32)  # 0 foot, 1 other walker shape, 2 block
        kinds[walker["foot_shapes"]] = 0
        kinds[shapes] = 2
        ids = dict(crank=by_label["crank"], blocks=blocks, kinds=kinds)
        return b.finalize(), ids

    def build_solver(self):
        """Build the solver and everything bound to its instance; the tuner calls this again to swap it."""
        kind, W, m = self.preset.kind, self.world_count, self.model
        col = self.preset.collision
        m.rigid_contact_max = int(col.need("rigid_contact_max_per_world")) * W
        if kind == "kamino":
            config = self.preset.make_config(m)
            config.use_collision_detector = False  # every solver takes the Newton pipeline's contacts
            # Config.from_model takes rotation_correction from the model's kamino attributes over the keyword; the
            # crank turns past 2 pi, so the preset's "continuous" has to win
            config.rotation_correction = self.preset.solver.need("rotation_correction")
            self.solver = newton.solvers.SolverKamino(m, config=config)
        else:
            self.solver = self.preset.make_solver(m)
        if kind == "mujoco":
            self._apply_mujoco_model()
        spec = col.get("speculative_contact_gap_max")
        self.pipeline = newton.CollisionPipeline(
            m,
            broad_phase=col.need("broad_phase"),
            rigid_contact_max=m.rigid_contact_max,
            shape_pairs_max=int(col.need("shape_pairs_max_per_world")) * W,
            speculative_contact_gap_max=spec,
        )
        self._collide_kw = {} if spec is None else {"dt": self.sim_dt}
        self.contacts = self.pipeline.contacts()
        if kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)
        self._mj_overflow = wp.zeros(W, dtype=wp.int32) if kind == "mujoco" else None

    def _apply_mujoco_model(self):
        """The preset's contact and loop-closure impedances and disabled MuJoCo terms."""
        import mujoco_warp as mjw  # noqa: PLC0415

        mm = self.solver.mjw_model
        model = self.preset.model
        for key, attr in (("geom_solref", "geom_solref"), ("geom_solimp", "geom_solimp")):
            if key in model:
                a = getattr(mm, attr).numpy()
                a[...] = np.asarray(model[key], dtype=a.dtype)
                getattr(mm, attr).assign(a)
        for key in ("eq_solref", "eq_solimp"):
            if key in model:
                a = getattr(mm, key).numpy()
                a[..., : len(model[key])] = model[key]
                getattr(mm, key).assign(a)
        for name in model.get("disableflags", []):
            mm.opt.disableflags |= int(getattr(mjw.DisableBit, name.upper()))
        # warn only about capacity: hitting the (small) iteration caps is expected
        self._mj_ignored = int(mjw.OverflowType.ITERATIONS) | int(mjw.OverflowType.LS_ITERATIONS)
        mm.opt.warn_overflow = int(mjw.OverflowType.ALL) & ~self._mj_ignored

    def capture(self):
        if wp.get_device().is_cuda and not wp.config.verify_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

    def simulate(self):
        W, m, L = self.world_count, self.model, self._launch
        states = (self.state_0, self.state_1)
        for sub in range(self.sim_substeps):
            x, y = states[sub % 2], states[(sub + 1) % 2]
            wp.launch(sb.crank_targets, dim=W,
                      inputs=[self._step, self.sim_dt, sb.OMEGA, sb.RAMP, self._lead, x.joint_q, self._q_index,
                              self._q_index, self._qd_index, self._target],
                      outputs=[self.control.joint_target_q, self.control.joint_target_qd])  # fmt: skip
            x.clear_forces()
            wp.launch(sb.wind_forces, dim=W * self.nwb,
                      inputs=[self._step, self.sim_dt, self.nbw, self.nwb, m.body_mass, self._wind["steady"],
                              float(self.schedule["ramp"]), self._ng, self._wind["t0"], self._wind["dur"],
                              self._wind["a"]],
                      outputs=[x.body_f])  # fmt: skip
            self.viewer.apply_forces(x)
            wp.launch(_blocks, dim=W * SLOTS,
                      inputs=[self._step, self.nbw, self.nwb, SLOTS, self._nl, self._life, L["step"], L["p"], L["q"],
                              L["v"], L["w"], L["park"], ROOT_Z, RISE_MAX, L["qs"], L["qds"]],
                      outputs=[x.joint_q, x.joint_qd, x.body_q, x.body_qd])  # fmt: skip
            self.pipeline.collide(x, self.contacts, **self._collide_kw)
            if self.test_mode:
                wp.launch(sb.track_peak, dim=1, inputs=[self.contacts.rigid_contact_count, self._contact_peak])
            self.solver.step(x, y, self.control, self.contacts, self.sim_dt)
            if self.test_mode and self._mj_overflow is not None:
                wp.launch(_mujoco_capacity, dim=W, inputs=[self.solver.mjw_data.overflow, self._mj_ignored],
                          outputs=[self._mj_overflow])  # fmt: skip
            wp.launch(sb.advance, dim=1, inputs=[self._step])
        if self.sim_substeps % 2:
            self.state_0.assign(self.state_1)  # the graph starts from state_0 every frame
        wp.launch(sb.advance, dim=1, inputs=[self._frame])
        wp.launch(sb.check_finite, dim=m.body_count, inputs=[self.state_0.body_q, self._frame], outputs=[self._bad])

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt
        if self.measure is not None and self._frames < self.measure.F:
            self.measure(self._frames, self.state_0.body_q, self.state_0.body_qd)
        self._frames += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    # ----------------------------------------------------------------------------------------- check
    def _setup_measurement(self):
        W = self.world_count
        if W == 1:
            sample = [0]
        else:
            spread = np.linspace(1, W - 2, 9).round().astype(int)
            sample = sorted({0, W - 1, *[int(x) for x in spread if 0 < x < W - 1]})
        self._sample = sample
        self._ens = list(range(min(W, ENSEMBLE)))
        self._scored = sorted(set(sample) | set(self._ens))
        self._frames_scored = round(SECONDS * self.fps)
        self.measure = sb.Measurement(
            lambda n: self._build(n, None)[0], self.walker, self._scored, [w in sample for w in self._scored],
            self.nbw, SLOTS, self._frames_scored, self.ids["kinds"], contacts_per_world=256, broad_phase="sap",
        )  # fmt: skip
        self._root0 = self.state_0.body_q.numpy()[0].astype(np.float64)

    def _block_stats(self, pos, quat, v, om, near, lframe):
        """Energy jumps and settled-block speeds of n worlds: pos/quat/v/om (F, n, K, .), near (BW, BG, BB) each
        (F, n, K), lframe (n, launches): the study's block statistics."""
        F, n, K = pos.shape[0], pos.shape[1], SLOTS
        mass = np.array(BLOCK_MASS)
        inertia = sb.box_inertia(mass, np.array(BLOCK_HALF))
        omb = sb.qrot_inv(quat, om)
        energy = 0.5 * mass * (v**2).sum(-1) + 0.5 * (inertia * omb**2).sum(-1) + mass * sb.G * pos[..., 2]
        speed = np.linalg.norm(v, axis=-1)
        life = round(self.schedule["life"] * sb.FPS)
        live = np.zeros((F, n, K), bool)  # recorded frame f = the state after frame f + 1
        for i in range(n):
            for t in range(self._nl):
                f0 = int(lframe[i, t])
                if f0 < F:
                    live[f0 : min(F, f0 + life), i, t % K] = True
        jumps = []
        for i in range(n):
            for k in range(K):
                d = np.diff(energy[:, i, k])
                ok = live[1:, i, k] & live[:-1, i, k] & np.isfinite(d)
                if ok.any():
                    jumps.append(float(d[ok].max()))
        bw, bg, bb = near
        # settled: live, on the terrain or a block (< 1 mm), no walker shape within 5 mm and every position within
        # 2 mm of the current one over +-0.25 s (a block at rest; its velocity is then the solver's jitter)
        hw = round(0.25 * sb.FPS)
        settled = live & ((bg < 1e-3) | (bb < 1e-3))
        settled[:hw] = False
        settled[F - hw :] = False
        for o in range(-hw, hw + 1):
            if o == 0:
                continue
            lo, hi = max(0, -o), min(F, F - o)
            dpos = np.full((F, n, K), np.inf)
            dpos[lo:hi] = np.linalg.norm(pos[lo + o : hi + o] - pos[lo:hi], axis=-1)
            ok = np.zeros_like(settled)
            ok[lo:hi] = live[lo + o : hi + o] & (bw[lo + o : hi + o] >= 5e-3)
            settled &= ok & (dpos < 2e-3)
        s = speed[settled]
        return max(jumps) if jumps else 0.0, 1e3 * float(np.percentile(s, 99)) if s.size else 0.0, int(s.size)

    def metrics(self) -> dict:
        """Tier-H metrics of the run so far (the scored 10 s when it is over)."""
        R = self.measure.results()
        F = min(self._frames, self.measure.F)
        sc = self._scored
        si = [sc.index(w) for w in self._sample]
        ei = [sc.index(w) for w in self._ens]
        hist = R["hist"]
        out = dict(
            worlds=self.world_count,
            frames=F,
            finite=bool(self._bad.numpy()[0] == 0),
            gap_mm=1e3 * float(np.max(R["gap"][:F][:, si])),
            block_walker_p99_mm=sb.hist_p99(hist[2]),
            block_terrain_p99_mm=sb.hist_p99(hist[1]),
            foot_terrain_p99_mm=sb.hist_p99(hist[0]),
        )
        q, qd = R["q"][:F].astype(np.float64), R["qd"][:F].astype(np.float64)
        near = (R["BW"][:F], R["BG"][:F], R["BB"][:F])
        lframe = self._jitter["lframe"]
        _, settled, n_settled = self._block_stats(
            q[:, si, 1:, :3], q[:, si, 1:, 3:], qd[:, si, 1:, :3], qd[:, si, 1:, 3:],
            tuple(a[:, si] for a in near), lframe[self._sample],
        )  # fmt: skip
        out.update(settled_speed_p99_mm_s=settled, settled_samples=n_settled)
        if len(self._ens) >= ENSEMBLE:
            jump, _, _ = self._block_stats(
                q[:, ei, 1:, :3], q[:, ei, 1:, 3:], qd[:, ei, 1:, :3], qd[:, ei, 1:, 3:],
                tuple(a[:, ei] for a in near), lframe[self._ens],
            )  # fmt: skip
            root = q[:, ei, 0]  # (F, E, 7)
            dist = np.linalg.norm(root[-1, :, :2] - self._root0[None, :2], axis=1)
            tilt = np.degrees(np.arccos(np.clip(sb.qrot(root[..., 3:], np.array([0.0, 0.0, 1.0]))[..., 2], -1, 1)))
            t_end = F / self.fps
            nominal = sb.OMEGA * (t_end - 0.5 * sb.RAMP)
            crank = self.state_0.joint_q.numpy()[self._crank_q[self._ens]].astype(np.float64)
            lost = sb.DIRECTION * (nominal - crank)  # > 0: the crank is behind its schedule [rad]
            out.update(
                walk_mean_m=float(dist.mean()),
                tip_frac=float((tilt > TILT_TIP).any(axis=0).mean()),
                jam_frac=float((lost > JAM).mean()),
                energy_jump_J=jump,
            )
        out.update(
            contacts_peak=int(self._contact_peak.numpy()[0]),
            contacts_max=int(self.contacts.rigid_contact_max),
            measurement_contacts_peak=R["contacts_peak"],
            measurement_contacts_max=R["contacts_max"],
        )
        if self._mj_overflow is not None:
            out["mujoco_overflow_bits"] = int(np.bitwise_or.reduce(self._mj_overflow.numpy()))
        return out

    def test_final(self):
        """The study's tier H over the 10 s (see the header)."""
        assert self._frames >= self.measure.F, f"check needs {self.measure.F} frames ({SECONDS} s), ran {self._frames}"
        ref = json.loads((HERE / "reference.json").read_text())
        H, r = ref["tier_h"], ref["reference"]
        s = self.metrics()
        print(
            "loop_strandbeest_terrain: "
            + json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()})
        )
        assert s["finite"], "a world went non-finite"
        assert s["contacts_peak"] < s["contacts_max"], f"contact buffer full ({s['contacts_peak']} contacts)"
        assert s["measurement_contacts_peak"] < s["measurement_contacts_max"], "measurement contact buffer full"
        assert s.get("mujoco_overflow_bits", 0) == 0, f"MuJoCo capacity overflow (bits {s.get('mujoco_overflow_bits')})"
        for key in ("gap_mm", "block_walker_p99_mm", "block_terrain_p99_mm", "foot_terrain_p99_mm",
                    "settled_speed_p99_mm_s"):  # fmt: skip
            assert s[key] <= H[key], f"{key} {s[key]:.4g} above {H[key]}"
        if "walk_mean_m" in s:
            err = 100.0 * abs(s["walk_mean_m"] / r["walk_mean_m"] - 1.0)
            assert err <= H["walk_err_pct"], (
                f"mean walk {s['walk_mean_m']:.3f} m, {err:.2f} % from {r['walk_mean_m']:.3f}"
            )
            for key in ("tip_frac", "jam_frac"):
                diff = abs(s[key] - r[key])
                assert diff <= H[f"{key}_diff"], f"{key} {s[key]:.4f} vs reference {r[key]:.4f}"
            assert s["energy_jump_J"] <= H["energy_jump_J"], f"a block gained {s['energy_jump_J']:.2f} J in one frame"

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
