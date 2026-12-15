# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Tactile Gear Grasp
#
# A parallel gripper with two GelSight-style gel pads grasps a gear by its
# hub, lifts it and holds it while the gear is pushed up, twisted and pushed
# sideways. Four lanes see the same friction and the same loads:
#
#   lane 0  fixed grip, 6 N per pad   (light: the gear slips)
#   lane 1  fixed grip, 20 N per pad  (safe, but squeezes hard all the time)
#   lane 2  tactile slip reflex       (squeezes only as hard as the touch says)
#   lane 3  learned tactile policy    (a small network that reads the pads)
#
# The pads are rigid boxes in ordinary contact, so the physics runs at RL
# scale. common/tactile.py is a Warp port of HydroShear's marker model
# (MMintLab, MIT): after every frame it reads each pad's indentation, the
# marker dilation and the stick/slip shear of points on the gear's surface,
# and renders GelSight Mini RGB images (Taxim method, shaded by three
# coloured lights). The reflex tightens the grip when the share of the contact
# at its friction limit (the slip fraction) rises above a small set point,
# and relaxes it slowly otherwise. The left pads of lanes 0, 2 and 3 are
# shown as tactile images, marker motion magnified 10x.
#
# The learned policy (grip_policy.npz, 8.4k weights) maps the last three
# tactile frames to a grip target at 30 Hz. It was distilled, with DAgger in
# this scene (friction 0.25-1.0), from an ensemble of six policies trained
# without demonstrations through a learned world model on a randomized version
# of this task (random pushes and twists); see grip_policy.md.
#
# Command: python -m shelf play tactile_gear_grasp
#          python -m shelf bench tactile_gear_grasp --world-count 4096
#
###########################################################################

from pathlib import Path

import numpy as np
import warp as wp

import newton
import newton.examples
from common import presets
from common.tactile import GelPadTactile

# gear (POM): hub annulus r 5-15 mm, 10 mm tall; toothed ring below it (visual only)
DENSITY = 1410.0
R_BORE, R_HUB, HUB_H = 0.005, 0.015, 0.010
R_RING, RING_H, TEETH = 0.024, 0.010, 24
# gel field (GelSight Mini) and pad slab; the slab runs 6 mm past the field along the gear axis
GEL_W, GEL_H, GEL_T, GEL_EXTEND = 0.0186, 0.0143, 0.004, 0.006
Z0 = 0.015
GRASP_DZ = -0.005 + 0.002 + GEL_W / 2
LIFT = 0.008
KE_XY, KE_Z, KE_RZ = 3000.0, 5000.0, 1.0
LINK_M, PAD_M = 0.01, 0.05
MU = 0.35                      # gel-gear friction: low enough that a light grip slips
LANE_GRIP = (6.0, 20.0, None, None)  # per pad [N]; None = tactile control
LANE_NAMES = ("fixed 6 N", "fixed 20 N", "tactile reflex", "learned policy")
# reflex: integral control of the slip fraction
SLIP_REF, GAIN_UP, GAIN_DOWN, G_MIN, G_MAX, G_START = 0.08, 600.0, 30.0, 1.0, 25.0, 4.0
# (start [s], force [N] world, torque [N m] world, label): ramp 0.3 s, hold 0.9 s, release 0.3 s
LOADS = ((3.0, (0.0, 0.0, 4.0), (0.0, 0.0, 0.0), "push up 4 N"),
         (4.8, (0.0, 0.0, 0.0), (0.0, 0.0, 0.06), "twist 0.06 N m"),
         (6.6, (0.0, 4.0, 0.0), (0.0, 0.0, 0.0), "side 4 N"))
T_RAMP, T_HOLD = 0.3, 0.9
DROP_MM, DROP_DEG = 3.0, 10.0
POLICY_RATE = 200.0  # grip slew of the learned policy [N/s], as in training
POLICY_SMOOTHING = 0.5  # each decision moves the target halfway: stops a 2 N chatter under the twist


class GripPolicy:
    """The learned grip policy: normalized 3-frame tactile history -> MLP (Linear, LayerNorm, GELU) -> tanh."""

    def __init__(self, path):
        w = np.load(path)
        self.mean, self.std = w["obs_norm_mean"], np.sqrt(w["obs_norm_var"] + 1e-4)
        self.hidden = [(w[f"net_{i}_weight"], w[f"net_{i}_bias"], w[f"net_{i + 1}_weight"], w[f"net_{i + 1}_bias"])
                       for i in (0, 3)]
        self.out = (w["net_6_weight"], w["net_6_bias"])

    def __call__(self, x):
        h = np.clip((x - self.mean) / self.std, -8.0, 8.0)
        for W, b, g, beta in self.hidden:
            h = h @ W.T + b
            h = (h - h.mean(-1, keepdims=True)) / np.sqrt(h.var(-1, keepdims=True) + 1e-5) * g + beta
            h = 0.5 * h * (1.0 + np.tanh(0.7978845608 * (h + 0.044715 * h**3)))
        return np.tanh(h @ self.out[0].T + self.out[1])[:, 0]

    @staticmethod
    def frame(features, grip):
        """One observation frame per world from the pads' features (W, 2, N_FEAT) and the grip [N]."""
        f = features
        tactile = np.concatenate([f[:, :, 1:2] / 100.0, f[:, :, 2:4] / 5.0, f[:, :, 5:7] / 5.0, f[:, :, 8:10] / 0.01,
                                  f[:, :, 10:11]], 2)
        return np.concatenate([(grip / G_MAX)[:, None], (f[:, 0, 5:7] + f[:, 1, 5:7]) / 5.0,
                               ((f[:, 0, 7] + f[:, 1, 7]) / 0.1)[:, None], tactile.reshape(len(f), -1)], 1)


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return 3 * u * u - 2 * u**3


def load_at(t):
    """External force and torque on the gear at time t."""
    F, tau = np.zeros(3), np.zeros(3)
    for t0, f, m, _ in LOADS:
        u = t - t0
        if 0 <= u < 2 * T_RAMP + T_HOLD:
            s = smooth(u / T_RAMP) if u < T_RAMP else (1.0 if u < T_RAMP + T_HOLD else 1 - smooth((u - T_RAMP - T_HOLD) / T_RAMP))
            F += s * np.array(f)
            tau += s * np.array(m)
    return F, tau


def carriage_target(t):
    """Carriage height above the grasp pose and grip fraction during the scripted grasp and lift."""
    if t < 0.4:
        return 0.0, 0.0
    if t < 0.9:
        return 0.0, smooth((t - 0.4) / 0.5)
    if t < 1.9:
        return LIFT * smooth((t - 0.9) / 1.0), 1.0
    return LIFT, 1.0


def build_world(b):
    """One gripper and gear into builder b; returns local indices."""
    sc = newton.ModelBuilder.ShapeConfig
    b.add_shape_box(-1, xform=wp.transform(wp.vec3(0, 0, -0.005), wp.quat_identity()), hx=0.04, hy=0.04, hz=0.005,
                    color=(0.30, 0.33, 0.37), label="base")
    gear = b.add_body(xform=wp.transform(wp.vec3(0, 0, Z0), wp.quat_identity()), label="gear")
    gcol = (0.93, 0.92, 0.86)
    hub = b.add_shape_cylinder(gear, radius=R_HUB, half_height=HUB_H / 2,
                               cfg=sc(density=DENSITY * (1 - (R_BORE / R_HUB) ** 2), mu=MU), color=gcol, label="gear_hub")
    ring_z = -HUB_H / 2 - RING_H / 2
    b.add_shape_cylinder(gear, xform=wp.transform(wp.vec3(0, 0, ring_z), wp.quat_identity()), radius=R_RING - 0.002,
                         half_height=RING_H / 2, cfg=sc(density=DENSITY, has_shape_collision=False), color=gcol,
                         label="gear_ring")
    for k in range(TEETH):
        a = 2 * np.pi * k / TEETH
        q = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), float(a))
        b.add_shape_box(gear, xform=wp.transform(wp.vec3(R_RING * np.cos(a), R_RING * np.sin(a), ring_z), q),
                        hx=0.0025, hy=0.0012, hz=RING_H / 2, cfg=sc(density=0.0, has_shape_collision=False),
                        color=gcol, label=f"gear_tooth{k}")
    for k in range(6):
        a = k * np.pi / 3
        b.add_shape_box(gear, xform=wp.transform(wp.vec3(0.014 * np.cos(a), 0.014 * np.sin(a), -0.015 + 0.0008),
                                                 wp.quat_identity()), hx=0.002, hy=0.002, hz=0.0008,
                        cfg=sc(density=0.0, mu=0.4), color=gcol, label=f"gear_foot{k}")
    zc = Z0 + GRASP_DZ
    home = wp.transform(wp.vec3(0, 0, zc), wp.quat_identity())
    joints, parent = [], -1
    for name, kind, axis, ke in (("cx", "p", (1, 0, 0), KE_XY), ("cy", "p", (0, 1, 0), KE_XY),
                                 ("cz", "p", (0, 0, 1), KE_Z), ("crz", "r", (0, 0, 1), KE_RZ)):
        link = b.add_link(xform=home, mass=LINK_M, label=name)
        pxf = home if parent == -1 else wp.transform_identity()
        if kind == "p":
            j = b.add_joint_prismatic(parent=parent, child=link, axis=axis, parent_xform=pxf, target_ke=ke,
                                      target_kd=2.0 * np.sqrt(ke * 0.3), armature=0.01)
        else:
            j = b.add_joint_revolute(parent=parent, child=link, axis=axis, parent_xform=pxf, target_ke=ke,
                                     target_kd=0.05, armature=1e-4)
        joints.append(j)
        parent = link
    carriage = parent
    pads, pad_joints = [], []
    for name, sign in (("L", -1.0), ("R", 1.0)):
        q = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(-sign * np.pi / 2))
        rel = wp.transform(wp.vec3(sign * (R_HUB + 0.0015), 0.0, 0.0), wp.quat_identity())
        pad = b.add_link(xform=wp.transform(wp.vec3(sign * (R_HUB + 0.0015), 0, zc), wp.quat_identity()), mass=PAD_M,
                         label=f"pad{name}")
        j = b.add_joint_prismatic(parent=carriage, child=pad, axis=(-sign, 0.0, 0.0), parent_xform=rel,
                                  target_ke=0.0, target_kd=20.0, limit_lower=-0.003, limit_upper=0.004, armature=0.01)
        gxf = wp.transform(wp.vec3(sign * GEL_T, 0, 0), q)
        pads.append(b.add_shape_box(pad, xform=gxf, hx=GEL_W / 2 + GEL_EXTEND, hy=GEL_H / 2, hz=GEL_T,
                                    cfg=sc(density=0.0, mu=MU), color=(0.80, 0.84, 0.88), label=f"gel{name}"))
        pad_joints.append(j)
    b.add_articulation(joints + pad_joints, label="gripper")
    return dict(gear=gear, hub=hub, pads=pads, joints=joints, pad_joints=pad_joints)


class Example:
    def __init__(self, viewer, args):
        self.preset = presets.load(__file__)
        self.solver_type = self.preset.name
        self.fps = self.preset.fps
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = self.preset.substeps
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.world_count = max(4, 4 * (args.world_count // 4))

        world = newton.ModelBuilder()
        if self.solver_type == "mujoco":
            newton.solvers.SolverMuJoCo.register_custom_attributes(world)
        L = build_world(world)
        builder = newton.ModelBuilder()
        builder.replicate(world, self.world_count, spacing=(0.09, 0.0, 0.0))
        self.model = builder.finalize()
        self.preset.apply_model(self.model)

        W, nb, ns, nj = self.world_count, world.body_count, world.shape_count, world.joint_count
        self.lane = np.arange(W) % 4
        self.policy = GripPolicy(Path(__file__).with_name("grip_policy.npz"))
        self.policy_history = None
        self.policy_target = np.full(W, G_START)
        self.gear = L["gear"] + nb * np.arange(W)
        jc = self.model.joint_child.numpy()
        self.carriage = np.array([jc[L["joints"][3] + w * nj] for w in range(W)])
        q0, qd0 = self.model.joint_q_start.numpy(), self.model.joint_qd_start.numpy()
        self.cq = np.array([[q0[j + w * nj] for j in L["joints"]] for w in range(W)])
        self.cdof = np.array([[qd0[j + w * nj] for j in L["joints"]] for w in range(W)])
        self.pdof = np.array([[qd0[j + w * nj] for j in L["pad_joints"]] for w in range(W)])
        pads = [L["pads"][k] + w * ns for w in range(W) for k in range(2)]
        self.tactile = GelPadTactile(self.model, pads, [[L["hub"] + (p // 2) * ns] for p in range(len(pads))],
                                     width=GEL_W, height=GEL_H, mu=MU)

        self.collision_pipeline = newton.CollisionPipeline(self.model, rigid_contact_max=1024 * W, broad_phase="explicit")
        self.contacts = self.collision_pipeline.contacts()
        self.solver = self.preset.make_solver(self.model)
        self.observables = self.solver.observables(kinds={self.solver.ObservableKind.CONTACT_F}, contacts=self.contacts)

        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        self.target_q = self.model.joint_target_q.numpy().copy()
        self.joint_f = np.zeros(self.model.joint_dof_count, np.float32)
        self.body_f = np.zeros((self.model.body_count, 6), np.float32)
        self.body_f_dev = wp.zeros(self.model.body_count, dtype=wp.spatial_vector)
        self.carried_mass = 2 * PAD_M + 2 * LINK_M

        self.grip = np.array([LANE_GRIP[k] if LANE_GRIP[k] is not None else G_START for k in self.lane], np.float64)
        self.hold_ref = None
        self.dropped = np.zeros(W, bool)
        self.grip_time = np.zeros(W)
        self.hold_time = 0.0

        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.09, -0.16, 0.07), -12.0, 90.0)

    def _relative_pose(self):
        bq = self.state_0.body_q.numpy()
        g, c = bq[self.gear], bq[self.carriage]
        Rc, Rg = _quat_mat(c[:, 3:]), _quat_mat(g[:, 3:])
        return np.einsum("wji,wj->wi", Rc, g[:, :3] - c[:, :3]), np.einsum("wji,wjk->wik", Rc, Rg)

    def simulate(self):
        for _ in range(self.sim_substeps):
            wp.copy(self.state_0.body_f, self.body_f_dev)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt,
                             observables=self.observables)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        t = self.sim_time
        dz, grip_frac = carriage_target(t)
        self.target_q[self.cq[:, 2]] = dz
        self.control.joint_target_q.assign(self.target_q)
        holding = t >= 2.5
        if holding:
            if self.hold_ref is None:
                self.hold_ref = self._relative_pose()
            features = self.tactile.features.numpy().reshape(self.world_count, 2, -1)
            slip = features[:, :, 10].max(1)
            err = slip - SLIP_REF
            step = self.frame_dt * np.where(err > 0, GAIN_UP * err, GAIN_DOWN * err)
            reflex = self.lane == 2
            self.grip[reflex] = np.clip(self.grip[reflex] + step[reflex], G_MIN, G_MAX)
            if round(t / self.frame_dt) % 2 == 0:  # the policy decides at 30 Hz, as in training
                f = GripPolicy.frame(features, self.grip)
                h = self.policy_history
                self.policy_history = [f] * 3 if h is None else h[1:] + [f]
                action = self.policy(np.concatenate(self.policy_history, 1))
                target = G_MIN + (G_MAX - G_MIN) * 0.5 * (action + 1.0)
                self.policy_target += POLICY_SMOOTHING * (target - self.policy_target)
            learned = self.lane == 3
            limit = POLICY_RATE * self.frame_dt
            self.grip[learned] += np.clip(self.policy_target[learned] - self.grip[learned], -limit, limit)
            grip = self.grip
        else:
            grip = np.full(self.world_count, 10.0 * grip_frac)
        self.joint_f[:] = 0.0
        self.joint_f[self.cdof[:, 2]] = self.carried_mass * 9.81
        self.joint_f[self.pdof.ravel()] = np.repeat(grip, 2)
        self.control.joint_f.assign(self.joint_f)
        F, tau = load_at(t)
        self.body_f[:] = 0.0
        self.body_f[self.gear, :3] = F
        self.body_f[self.gear, 3:] = tau
        self.body_f_dev.assign(self.body_f)
        self.simulate()
        self.tactile.update(self.state_0, self.contacts, self.observables.contact_f)
        self.sim_time += self.frame_dt
        if holding:
            self.hold_time += self.frame_dt
            self.grip_time += grip * self.frame_dt
            p, R = self._relative_pose()
            slip_mm = np.linalg.norm((p - self.hold_ref[0])[:, 1:], axis=1) * 1e3
            ang = np.degrees(np.arccos(np.clip((np.einsum("wij,wij->w", self.hold_ref[1], R) - 1) / 2, -1, 1)))
            self.dropped |= (slip_mm > DROP_MM) | (ang > DROP_DEG)

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        F, tau = load_at(self.sim_time)
        if np.linalg.norm(F) > 0.05:
            starts = self.state_0.body_q.numpy()[self.gear[:3], :3].astype(np.float32)
            self.viewer.log_arrows("load", wp.array(starts, dtype=wp.vec3),
                                   wp.array(np.tile((F * 0.006).astype(np.float32), (3, 1)), dtype=wp.vec3),
                                   wp.array(np.tile([1.0, 0.25, 0.2], (3, 1)).astype(np.float32), dtype=wp.vec3))
        else:
            self.viewer.log_arrows("load", None, None, None)
        lanes = (0, 2, 3)
        for lane, img in zip(lanes, self.tactile.render_rgb([2 * k for k in lanes], marker_gain=10.0), strict=True):
            self.viewer.log_image(f"tactile: {LANE_NAMES[lane]}", img)
        for lane in range(4):
            self.viewer.log_scalar(f"grip [N]: {LANE_NAMES[lane]}", float(self.grip[lane]))
        self.viewer.end_frame()

    def test_final(self):
        assert np.all(np.isfinite(self.state_0.body_q.numpy())), "non-finite body pose"
        assert self.hold_time > LOADS[-1][0] + 2 * T_RAMP + T_HOLD - 2.5, "run too short to apply every load"
        lanes = [self.lane == k for k in range(4)]
        mean_grip = [float((self.grip_time[m] / self.hold_time).mean()) for m in lanes]
        dropped = [float(self.dropped[m].mean()) for m in lanes]
        print(f"tactile_gear_grasp: dropped {dropped}, mean grip {np.round(mean_grip, 2)} N per pad "
              f"({', '.join(LANE_NAMES)})")
        assert dropped[0] > 0.5, f"the light fixed grip should slip under these loads: dropped {dropped[0]:.2f}"
        assert dropped[1] == 0.0, "the 20 N fixed grip dropped the gear"
        assert dropped[2] == 0.0, "the tactile reflex dropped the gear"
        assert mean_grip[2] < 0.7 * mean_grip[1], f"the reflex squeezed {mean_grip[2]:.1f} N, not much below 20 N"
        assert dropped[3] == 0.0, "the learned policy dropped the gear"
        assert mean_grip[3] < mean_grip[2], f"the learned policy squeezed {mean_grip[3]:.1f} N, no less than the reflex"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=4)
        return parser


def _quat_mat(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
