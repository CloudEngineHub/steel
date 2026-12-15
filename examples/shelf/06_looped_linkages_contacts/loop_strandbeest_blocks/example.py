# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Strandbeest under heavy blocks
#
# Theo Jansen's eight-legged Strandbeest walker (50 bodies, 55 tree DOFs, 24 revolute loop closures; see
# common/walkers_strandbeest.py) walks on flat ground in a side wind for 30 s while 20 slabs are thrown at it.
#
# - Slabs: 0.30-0.40 x 0.25-0.32 x 0.10-0.16 m, one per throw, and every one stays: they hit the legs and the frame
#   from the sides and the front, land on the deck, or are lobbed onto the walker's path 1.4-2.2 m ahead so it walks
#   into them and pushes them, and they pile up. Two weights (--variant): "light" (foam to balsa, 0.6-2.6 kg) and
#   "dense" (pine to light hardwood, 5.1-13.7 kg), with the same sizes, throw times, aims and spins.
# - Wind: half the terrain example's: a steady 3.9 % of g toward -y and +x plus 18 seeded gusts.
# - Crank motor: the PD drive is limited to 250 N m with an anti-windup target, so a slab can stall the legs.
# - Ground contact: the feet, the frame and the crank touch the ground (a tipped walker lands on its deck); the leg
#   links do not. Every block is a free body (mass m, with its inertia), the same for every solver.
#
# Every world runs at the same place with its own seeded jitter of the throws and the wind (world 0 runs the base
# schedule). This is the scene of the "Jansen walkers under impacts" heavy-block study, ported unchanged.
# schedule_light.json and schedule_dense.json are inputs (the throw schedules), not references: there is no reference
# trajectory, and test_final gates physical invariants only.
#
# check runs 16 worlds of the light variant for the 30 s and holds the study's tier H in every world: worst closure
# gap below 0.1 mm, block-walker and block-ground penetration p99 below 1 mm, settled-block speed p99 below 5 mm/s,
# no block gaining more than 21.3 J in one frame (46.9 J for "dense"), every world finite, no contact buffer or
# MuJoCo capacity overflow.
#
# Command: python -m shelf run loop_strandbeest_blocks --world-count 4 --variant dense
#
###########################################################################

import json
from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets
from common import walkers_strandbeest as sb

HERE = Path(__file__).resolve().parent
SECONDS = 30.0  # [s] the run check scores
PARK_Z = 6.0  # [m] a slab waits here, at (0.7 (k % 5), 0.7 (k // 5)), until its throw
PARK_PITCH = 0.7
LINK_GAP = 0.04  # [m] contact detection gap of the walker's shapes other than the feet
BLOCK_GAP = 0.04  # [m]
SLIDER_MASS = 0.01  # [kg] the studies' block carrier: the slab's inertia is that of its mass minus this
WIND_SCALE = 0.5
CRANK_EFFORT = 250.0  # [N m]
ENSEMBLE = 160  # sampled worlds: the first 160, 9 spread over the rest and the last
ENERGY_LIMIT = {"light": 21.34, "dense": 46.92}  # [J] the study's tier H per variant


def park_pos(k: int) -> np.ndarray:
    return np.array([PARK_PITCH * (k % 5), PARK_PITCH * (k // 5), PARK_Z])


@wp.kernel(enable_backward=False)
def _blocks(
    step: wp.array[wp.int32],
    nbw: int,
    nwb: int,
    K: int,
    launch_step: wp.array[wp.int32],
    lp: wp.array[wp.vec3],
    lq: wp.array[wp.quat],
    lv: wp.array[wp.vec3],
    lw: wp.array[wp.vec3],
    park: wp.array[wp.vec3],
    q_start: wp.array[wp.int32],
    qd_start: wp.array[wp.int32],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
):
    """Before each substep: park slab k (pose reset, zero velocity) until its launch step, then launch it from the
    walker's heading frame (the frame's yaw and ground position; absolute height), then leave it alone."""
    tid = wp.tid()
    w = tid // K
    k = tid - w * K
    s = step[0]
    ls = launch_step[tid]
    if s > ls:
        return
    p = park[k]
    q = wp.quat_identity()
    v = wp.vec3(0.0)
    om = wp.vec3(0.0)
    if s == ls:
        root = body_q[w * nbw]
        rr = wp.transform_get_rotation(root)
        rt = wp.transform_get_translation(root)
        yaw = wp.atan2(2.0 * (rr[3] * rr[2] + rr[0] * rr[1]), 1.0 - 2.0 * (rr[1] * rr[1] + rr[2] * rr[2]))
        qy = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
        pl = lp[tid]
        p = wp.quat_rotate(qy, wp.vec3(pl[0], pl[1], 0.0)) + wp.vec3(rt[0], rt[1], pl[2])
        q = qy * lq[tid]
        v = wp.quat_rotate(qy, lv[tid])
        om = wp.quat_rotate(qy, lw[tid])
    a = q_start[tid]
    ad = qd_start[tid]
    for d in range(3):
        joint_q[a + d] = p[d]
        joint_qd[ad + d] = v[d]
        joint_qd[ad + 3 + d] = om[d]
    joint_q[a + 3] = q[0]
    joint_q[a + 4] = q[1]
    joint_q[a + 5] = q[2]
    joint_q[a + 6] = q[3]
    b = w * nbw + nwb + k
    body_q[b] = wp.transform(p, q)
    body_qd[b] = wp.spatial_vector(v, om)


@wp.kernel(enable_backward=False)
def _mujoco_capacity(overflow: wp.array[wp.int32], ignored: int, acc: wp.array[wp.int32]):
    """OR of MJWarp's per-world overflow bits, without the iteration-limit bits (those are not capacity)."""
    w = wp.tid()
    acc[w] = acc[w] | (overflow[w] & ~ignored)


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
        self.variant = getattr(args, "variant", "light") or "light"
        self.walker = sb.Walker()
        self.schedule = json.loads((HERE / f"schedule_{self.variant}.json").read_text())
        self.K = K = len(self.schedule["blocks"])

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
        shape_gap = self.preset.collision.get("shape_gap")
        if shape_gap is not None:  # one detection gap for every shape of the simulated model (not the measurement's)
            m.shape_gap.fill_(float(shape_gap))

        # crank motor: the angle from the frame and crank poses (every solver alike), the target within 250 N m / ke
        self._lead = CRANK_EFFORT / sb.CRANK_KE
        self._angle_prev = wp.zeros(W, dtype=float)
        self._angle = wp.zeros(W, dtype=float)
        self._angle_index = wp.array(np.arange(W, dtype=np.int32), dtype=wp.int32)
        self._q_index = wp.array((q_start[crank] + nq * np.arange(W)).astype(np.int32), dtype=wp.int32)
        self._qd_index = wp.array((qd_start[crank] + nqd * np.arange(W)).astype(np.int32), dtype=wp.int32)
        self._target = wp.zeros(W, dtype=float)
        self._step = wp.zeros(1, dtype=wp.int32)
        self._frame = wp.zeros(1, dtype=wp.int32)
        self._bad = wp.zeros(2, dtype=wp.int32)

        # throws and wind: world w runs jitter w of the base schedule (world 0: the base)
        jitter = sb.jitter_schedules(self.schedule, np.arange(W), spin=4.0)
        self._jitter = jitter
        self._ng = jitter["NG"]

        def vec(a, dtype):
            return wp.array(np.ascontiguousarray(a, dtype=np.float32), dtype=dtype)

        self._launch = dict(
            step=wp.array((jitter["lframe"] * self.sim_substeps).reshape(-1).astype(np.int32), dtype=wp.int32),
            p=vec(jitter["p"].reshape(-1, 3), wp.vec3),
            q=vec(jitter["q"].reshape(-1, 4), wp.quat),
            v=vec(jitter["v"].reshape(-1, 3), wp.vec3),
            w=vec(jitter["w"].reshape(-1, 3), wp.vec3),
            park=vec(np.array([park_pos(k) for k in range(K)]), wp.vec3),
            qs=wp.array(np.array([q_start[w * nj + j] for w in range(W) for j in self.ids["blocks"]], np.int32)),
            qds=wp.array(np.array([qd_start[w * nj + j] for w in range(W) for j in self.ids["blocks"]], np.int32)),
        )
        self._wind = dict(
            steady=vec(jitter["steady"] * sb.G * WIND_SCALE, wp.vec3),
            t0=vec(jitter["g_t0"].reshape(-1), float),
            dur=vec(jitter["g_dur"].reshape(-1), float),
            a=vec(jitter["g_a"].reshape(-1, 3) * sb.G * WIND_SCALE, wp.vec3),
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
        if W > 1:
            self.viewer.set_world_offsets((0.0, 3.0, 0.0))
        self.viewer.set_camera(pos=wp.vec3(-1.5, -5.5, 2.4), pitch=-18.0, yaw=95.0)
        self.capture()

    # ----------------------------------------------------------------------------------------- scene
    def _build(self, worlds: int, kind: str | None):
        """The scene with ``worlds`` worlds (also the measurement model's, with ``kind`` None)."""
        tmpl = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -sb.G))
        ground = tmpl.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=sb.MU))

        def shape_cfg(body, shape):
            # walker shapes: group -2 (never with each other); the feet keep the default detection gap
            return newton.ModelBuilder.ShapeConfig(
                density=body.density, mu=sb.MU, collision_group=-2, gap=None if shape.foot else LINK_GAP,
                has_shape_collision=True, has_particle_collision=False,
            )  # fmt: skip

        walker = self.walker.add_bodies(tmpl, shape_cfg)
        bodies, shapes = [], []
        for k, blk in enumerate(self.schedule["blocks"]):
            hx, hy, hz = blk["half"]
            # mass m; the inertia of a solid box of m - 0.01 kg (the studies' box on its 0.01 kg carrier)
            m_box = blk["mass"] - SLIDER_MASS
            inertia = (m_box / 3.0) * np.diag([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy])
            bid = tmpl.add_link(
                xform=wp.transform(wp.vec3(*park_pos(k)), wp.quat_identity()), label=f"block{k}",
                mass=float(blk["mass"]), inertia=wp.mat33(inertia),
            )  # fmt: skip
            cfg = newton.ModelBuilder.ShapeConfig(
                density=0.0, mu=sb.MU, collision_group=1, gap=BLOCK_GAP, has_shape_collision=True,
                has_particle_collision=False,
            )  # fmt: skip
            shapes.append(tmpl.add_shape_box(bid, hx=hx, hy=hy, hz=hz, cfg=cfg))
            bodies.append(bid)
        # the leg links never touch the ground; the frame and the crank do
        frame_bodies = {walker["ids"][self.walker.frame], walker["ids"][self.walker.crank]}
        for s in walker["link_shapes"]:
            if tmpl.shape_body[s] not in frame_bodies:
                tmpl.add_shape_collision_filter_pair(s, ground)
        tree, by_label = self.walker.add_tree_joints(tmpl, walker["ids"], filter_parent=True)
        blocks = []
        for k, bid in enumerate(bodies):  # every slab a free body, its own articulation
            j = tmpl.add_joint_free(child=bid, label=f"block{k}_free")
            q0 = tmpl.joint_q_start[j]
            tmpl.joint_q[q0 : q0 + 7] = [*[float(x) for x in park_pos(k)], 0.0, 0.0, 0.0, 1.0]
            blocks.append(j)
        self.walker.add_closures(tmpl, walker["ids"], filter_parent=True)
        tmpl.add_articulation(tree, label="jansen_walker")
        for k, j in enumerate(blocks):
            tmpl.add_articulation([j], label=f"block{k}")

        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -sb.G))
        b.replicate(tmpl, worlds, spacing=(0.0, 0.0, 0.0))
        if kind == "steel":
            newton.solvers.SolverSteel.register_custom_attributes(b)
        kinds = np.full(tmpl.shape_count, 1, np.int32)  # 0 foot, 1 other walker shape, 2 block, 3 ground
        kinds[walker["foot_shapes"]] = 0
        kinds[shapes] = 2
        kinds[ground] = 3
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
            # the crank turns past 2 pi: keep the preset's "continuous" over any model attribute
            config.rotation_correction = self.preset.solver.need("rotation_correction")
            self.solver = newton.solvers.SolverKamino(m, config=config)
        else:
            self.solver = self.preset.make_solver(m)
        if kind == "mujoco":
            self._apply_mujoco_model()
        spec = col.get("speculative_contact_gap_max")
        kw = dict(broad_phase=col.need("broad_phase"), rigid_contact_max=m.rigid_contact_max)
        if spec is not None:
            kw["speculative_contact_gap_max"] = spec
        if col.get("contact_matching") is not None:
            kw.update(
                contact_matching=col.need("contact_matching"), contact_matching_sort=col.need("contact_matching_sort")
            )
        self.pipeline = newton.CollisionPipeline(m, **kw)
        self._collide_kw = {} if spec is None else {"dt": self.sim_dt}
        self.contacts = self.pipeline.contacts()
        if kind == "kamino":
            keep = newton.solvers.SolverKamino.ResetConfig.preserve()
            self.solver.reset(state=self.state_0, config=keep)
            self.solver.reset(state=self.state_1, config=keep)
        self._mj_overflow = wp.zeros(W, dtype=wp.int32) if kind == "mujoco" else None

    def _apply_mujoco_model(self):
        """The preset's contact and loop-closure impedances."""
        import mujoco_warp as mjw  # noqa: PLC0415

        mm = self.solver.mjw_model
        model = self.preset.model
        for key in ("geom_solref", "geom_solimp"):
            if key in model:
                a = getattr(mm, key).numpy()
                a[...] = np.asarray(model[key], dtype=a.dtype)
                getattr(mm, key).assign(a)
        for key in ("eq_solref", "eq_solimp"):
            if key in model:
                a = getattr(mm, key).numpy()
                a[..., : len(model[key])] = model[key]
                getattr(mm, key).assign(a)
        # warn only about capacity: hitting the iteration caps is expected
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
            wp.launch(sb.crank_track, dim=W,
                      inputs=[self.nbw, self.walker.frame, self.walker.crank, x.body_q, self._angle_prev],
                      outputs=[self._angle])  # fmt: skip
            wp.launch(sb.crank_targets, dim=W,
                      inputs=[self._step, self.sim_dt, sb.OMEGA, sb.RAMP, self._lead, self._angle, self._angle_index,
                              self._q_index, self._qd_index, self._target],
                      outputs=[self.control.joint_target_q, self.control.joint_target_qd])  # fmt: skip
            x.clear_forces()
            wp.launch(sb.wind_forces, dim=W * self.nwb,
                      inputs=[self._step, self.sim_dt, self.nbw, self.nwb, m.body_mass, self._wind["steady"],
                              float(self.schedule["ramp"]), self._ng, self._wind["t0"], self._wind["dur"],
                              self._wind["a"]],
                      outputs=[x.body_f])  # fmt: skip
            self.viewer.apply_forces(x)
            wp.launch(_blocks, dim=W * self.K,
                      inputs=[self._step, self.nbw, self.nwb, self.K, L["step"], L["p"], L["q"], L["v"], L["w"],
                              L["park"], L["qs"], L["qds"]],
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
        n = min(W, ENSEMBLE)
        spread = [int(x) for x in np.linspace(0, W - 1, 11).round().astype(int)[1:-1]] if W > n else []
        self._sample = sorted(set(range(n)) | set(spread) | {W - 1})
        self.measure = sb.Measurement(
            lambda k: self._build(k, None)[0], self.walker, self._sample, [True] * len(self._sample), self.nbw, self.K,
            round(SECONDS * self.fps), self.ids["kinds"], contacts_per_world=1024, broad_phase="explicit",
        )  # fmt: skip

    def metrics(self) -> dict:
        """Tier-H metrics of the run so far (the scored 30 s when it is over): the study's per-world statistics."""
        R = self.measure.results()
        F = min(self._frames, self.measure.F)
        S, K = len(self._sample), self.K
        hist = R["hist"]
        pos = R["q"][:F, :, 1:, :3].astype(np.float64)
        quat = R["q"][:F, :, 1:, 3:].astype(np.float64)
        v = R["qd"][:F, :, 1:, :3].astype(np.float64)
        om = R["qd"][:F, :, 1:, 3:].astype(np.float64)
        blocks = self.schedule["blocks"]
        mass = np.array([b["mass"] for b in blocks])
        inertia = sb.box_inertia(mass - SLIDER_MASS, np.array([b["half"] for b in blocks]))
        energy = (0.5 * mass * (v**2).sum(-1) + 0.5 * (inertia * sb.qrot_inv(quat, om) ** 2).sum(-1)
                  + mass * sb.G * pos[..., 2])  # fmt: skip
        lf = self._jitter["lframe"][self._sample]  # (S, K) launch frames
        jump = 0.0
        for i in range(S):
            for k in range(K):
                i0 = int(lf[i, k])
                if i0 < F - 1:
                    jump = max(jump, float(np.max(np.diff(energy[i0:, i, k]))))
        # settled: launched over 2.5 s ago, no walker shape within 5 mm for 1.5 s, on the ground or a block (< 1 mm),
        # moved less than 2 mm in the last 0.5 s
        BW, BG, BB = R["BW"][:F], R["BG"][:F], R["BB"][:F]
        win = round(1.5 * self.fps)
        cs = np.concatenate([np.zeros((1, S, K), np.int64), np.cumsum(BW < 5e-3, axis=0)])
        idx = np.arange(F)
        recent = cs[idx + 1] - cs[np.maximum(idx + 1 - win, 0)]
        old = idx[:, None, None] >= lf[None] + round(2.5 * self.fps)
        rest = old & (recent == 0) & ((BG < 1e-3) | (BB < 1e-3)) & (idx[:, None, None] >= win)
        w2 = round(0.5 * self.fps)
        drift = np.full((F, S, K), np.inf)
        drift[w2:] = np.linalg.norm(pos[w2:] - pos[:-w2], axis=-1)
        speed = np.linalg.norm(v, axis=-1)[rest & (drift < 2e-3)]
        root = R["q"][F - 1, :, 0, :2].astype(np.float64)
        out = dict(
            worlds=self.world_count,
            variant=self.variant,
            frames=F,
            finite=bool(self._bad.numpy()[0] == 0) and bool(np.isfinite(pos).all()),
            gap_mm=1e3 * float(np.max(R["gap"][:F])),
            block_walker_p99_mm=sb.hist_p99(hist[2]),
            block_ground_p99_mm=sb.hist_p99(hist[1]),
            settled_speed_p99_mm_s=1e3 * float(np.percentile(speed, 99)) if speed.size else 0.0,
            settled_samples=int(speed.size),
            energy_jump_J=jump,
            walk_mean_m=float(np.linalg.norm(root, axis=1).mean()),  # report only
            contacts_peak=int(self._contact_peak.numpy()[0]),
            contacts_max=int(self.contacts.rigid_contact_max),
            measurement_contacts_peak=R["contacts_peak"],
            measurement_contacts_max=R["contacts_max"],
        )
        if self._mj_overflow is not None:
            out["mujoco_overflow_bits"] = int(np.bitwise_or.reduce(self._mj_overflow.numpy()))
        return out

    def test_final(self):
        """The study's per-world tier H over the 30 s (see the header)."""
        assert self._frames >= self.measure.F, f"check needs {self.measure.F} frames ({SECONDS} s), ran {self._frames}"
        s = self.metrics()
        print(
            "loop_strandbeest_blocks: "
            + json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in s.items()})
        )
        assert s["finite"], "a world went non-finite"
        assert s["contacts_peak"] < s["contacts_max"], f"contact buffer full ({s['contacts_peak']} contacts)"
        assert s["measurement_contacts_peak"] < s["measurement_contacts_max"], "measurement contact buffer full"
        assert s.get("mujoco_overflow_bits", 0) == 0, f"MuJoCo capacity overflow (bits {s.get('mujoco_overflow_bits')})"
        assert s["gap_mm"] <= 0.1, f"worst closure gap {s['gap_mm']:.4f} mm"
        assert s["block_walker_p99_mm"] <= 1.0, f"block-walker penetration p99 {s['block_walker_p99_mm']:.3f} mm"
        assert s["block_ground_p99_mm"] <= 1.0, f"block-ground penetration p99 {s['block_ground_p99_mm']:.3f} mm"
        assert s["settled_speed_p99_mm_s"] <= 5.0, (
            f"settled blocks move at {s['settled_speed_p99_mm_s']:.2f} mm/s (p99)"
        )
        limit = ENERGY_LIMIT[self.variant]
        assert s["energy_jump_J"] <= limit, f"a block gained {s['energy_jump_J']:.2f} J in one frame (limit {limit})"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.add_argument("--variant", choices=("light", "dense"), default="light", help="slab weights")
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
