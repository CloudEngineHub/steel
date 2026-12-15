# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Delta robot
#
# Three driven upper arms carry a 0.3 kg platform through parallelogram forearms (ball joints at the
# elbows, universal joints at the platform). Five ball closures, nearly redundant rows; 3 DOF.
#
# The mechanism comes from common/loop_mechanisms.py and runs through common/loop_linkage.py. check compares
# the tracked bodies with reference.json, an exact-constraint reference integration (SciPy DOP853, rtol 1e-9). It
# is a frozen output of that integrator; the generator is not included, so it cannot be regenerated from this
# repository.
#
# --scenario pnp runs the parallel-platform study's pick-and-place cell on the same mechanism instead (presets
# steel_pnp, mujoco_pnp, kamino_pnp): a 0.5 kg part held 4 cm under the platform, stiff shoulder servos
# (300 N m/rad, 3 N m s/rad) on inverse-kinematics position and rate targets, five pick-and-place cycles to three
# bins 0.10 m out (25 mm lift, 0.2 s moves, 0.1 s dwells, 3.8 g peak). It runs through common/platforms_loop.py, and
# check scores it against reference_pnp.npz, a float64 maximal-coordinate DAE (DOP853, rtol 1e-10). It is a frozen
# output of the parallel-platform study; the generator is not included, so it cannot be regenerated from this
# repository.
#
# Command: python -m shelf run loop_delta_robot
#          python -m shelf run loop_delta_robot --solver steel_pnp --scenario pnp --world-count 16
#
###########################################################################

import math
from typing import ClassVar

import numpy as np
import warp as wp

import newton
import newton.examples

from common import loop_mechanisms as LM
from common import presets
from common.loop_linkage import LoopLinkageExample
from common.platforms_loop import PlatformLoopExample


class Example(LoopLinkageExample):
    file = __file__
    mechanism = "delta"
    period = 10.0  # [s] the trajectory repeats with this period once its one-second ramp is over
    camera: ClassVar = {"eye": (-0.248, -0.681, 0.814), "target": (0.0, 0.0, 0.62)}

    @staticmethod
    def create_parser():
        parser = LoopLinkageExample.create_parser()
        parser.add_argument(
            "--scenario", choices=["sine", "pnp"], default="sine",
            help="sine: phase-shifted shoulder sines; pnp: the pick-and-place cell (presets *_pnp)",
        )  # fmt: skip
        newton.examples.add_world_count_arg(parser)  # --scenario pnp only
        return parser


# --- the pick-and-place cell (the parallel-platform study's scene for row shelf_loop_delta_robot) --------------------

PAYLOAD_KG = 0.5  # [kg] a 6 cm cube held rigidly, its centre 4 cm below the platform centre
PAYLOAD_SIDE = 0.06  # [m]
PAYLOAD_DROP = 0.04  # [m]
SERVO_KE, SERVO_KD = 300.0, 3.0  # [N m/rad], [N m s/rad]
HOLD0, MOVE, DWELL, HOLD1 = 0.2, 0.2, 0.1, 0.2  # [s] rest, one move, gripper dwell, final rest
LIFT, REACH = 0.025, 0.10  # [m]
BINS = [math.radians(a) for a in (30.0, 150.0, 270.0, 30.0, 150.0)]  # five pick-and-place cycles
DURATION = HOLD0 + len(BINS) * 2 * (MOVE + DWELL) - DWELL + HOLD1  # 3.3 s

# common/loop_mechanisms.delta_robot's geometry: base height, base radius, upper arm, forearm, platform radius, arm tilt
ZB, RB, LA, LF, RP, ALPHA = 0.80, 0.14, 0.12, 0.30, 0.05, math.radians(30.0)
PHIS = [math.radians(90.0 + 120.0 * i) for i in range(3)]
HOME = np.array([0.0, 0.0, ZB - LA * math.sin(ALPHA) - math.sqrt(LF**2 - (RB + LA * math.cos(ALPHA) - RP) ** 2)])


def minjerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * s * (10.0 + s * (-15.0 + 6.0 * s))


def ik(c: np.ndarray) -> np.ndarray:
    """Shoulder coordinates [rad] (0 at the reference pose, + lowers the arm) that put the level platform at c."""
    q = np.zeros(3)
    for i, phi in enumerate(PHIS):
        r = np.array([math.cos(phi), math.sin(phi), 0.0])
        dv = c + RP * r - (np.array([0.0, 0.0, ZB]) + RB * r)
        dr, dz = dv @ r, dv[2]
        k = (LA**2 + dv @ dv - LF**2) / (2.0 * LA)
        gam = math.atan2(dz, dr)  # dr cos(b) - dz sin(b) = R cos(b + gam)
        x = k / math.hypot(dr, dz)
        if abs(x) > 1.0:
            raise ValueError("unreachable")
        cands = [-gam + math.acos(x), -gam - math.acos(x)]
        b = min(cands, key=lambda bb: abs(((bb - ALPHA) + math.pi) % (2 * math.pi) - math.pi))
        q[i] = ((b - ALPHA) + math.pi) % (2 * math.pi) - math.pi
    return q


def move(t: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One move from a to b at local time t in [0, MOVE]: lift over the first 40 %, horizontal minimum-jerk travel over
    the middle 70 %, lower over the last 40 % (blended corners; it starts and ends at rest)."""
    tau = t / MOVE
    p = a + (b - a) * minjerk((tau - 0.15) / 0.7)
    p[2] += LIFT * (minjerk(tau / 0.4) - minjerk((tau - 0.6) / 0.4))
    return p


def platform_path(t: float) -> np.ndarray:
    """Platform-centre target [m]: rest at the pick point, then pick -> bin -> pick for every bin, then rest."""
    if t <= HOLD0:
        return HOME.copy()
    s = t - HOLD0
    for ang in BINS:
        p = HOME + REACH * np.array([math.cos(ang), math.sin(ang), 0.0])
        for a, b in ((HOME, p), (p, HOME)):
            if s < MOVE:
                return move(s, a, b)
            s -= MOVE
            if s < DWELL:
                return b.copy()
            s -= DWELL
    return HOME.copy()


class PickAndPlace(PlatformLoopExample):
    file = __file__
    reference_file = "reference_pnp.npz"
    default_preset = "steel_pnp"
    horizon = DURATION
    camera: ClassVar = {"eye": (-0.248, -0.681, 0.814), "target": (0.0, 0.0, 0.58)}
    world_offset = (0.6, 0.6, 0.0)
    # tier H: loop gap, platform centre and orientation against the reference, every frame
    limits: ClassVar = {"gap_mm": 0.1, "plat_pos_mm": 1.0, "plat_ang_deg": 0.1}
    tracked: ClassVar = [("plat_pos_mm", "plat_ang_deg", "platform", (0.0, 0.0, 0.0))]

    def build_world(self, builder: newton.ModelBuilder) -> list[int]:
        """The delta mechanism with the payload merged into the platform and the stiff servos; tree depth first."""
        mech = LM.delta_robot()
        ip = [b.name for b in mech.bodies].index("platform")
        plat = mech.bodies[ip]
        d = np.array([0.0, 0.0, -PAYLOAD_DROP])
        mass = plat.mass + PAYLOAD_KG
        com = PAYLOAD_KG * d / mass  # the platform's own centre of mass is its origin

        def shift(inertia, m, r):
            return inertia + m * (r @ r * np.eye(3) - np.outer(r, r))

        cube = np.eye(3) * PAYLOAD_KG * PAYLOAD_SIDE**2 / 6.0
        plat.inertia = shift(plat.inertia, plat.mass, -com) + shift(cube, PAYLOAD_KG, d - com)
        plat.mass = mass
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        for i, body in enumerate(mech.bodies):
            bid = builder.add_link(
                xform=wp.transform(wp.vec3(*body.pos), wp.quat(*body.quat)),
                mass=float(body.mass),
                inertia=wp.mat33(*body.inertia.ravel()),
                com=wp.vec3(*(com if i == ip else np.zeros(3))),
                lock_inertia=True,
                label=body.name,
            )
            for s in body.shapes:  # visual only
                xf = wp.transform(wp.vec3(*s.pos), wp.quat(*s.quat))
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
            if i == ip:
                h = 0.5 * PAYLOAD_SIDE
                xf = wp.transform(wp.vec3(*d), wp.quat_identity())
                builder.add_shape_box(bid, xform=xf, hx=h, hy=h, hz=h, cfg=cfg, color=LM.PALETTE["gold"])
        tree = [i for i, j in enumerate(mech.joints) if not j.cut]
        order = []

        def visit(body):  # depth first from the world, as the study built it
            for i in tree:
                if mech.joints[i].parent == body:
                    order.append(i)
                    visit(mech.joints[i].child)

        visit(-1)
        jid = {}
        for i in order + [i for i, j in enumerate(mech.joints) if j.cut]:
            j = mech.joints[i]
            (pp, pq), (cp, cq) = LM.joint_frames(mech, j)
            kw = {
                "parent": j.parent,
                "child": j.child,
                "parent_xform": wp.transform(wp.vec3(*pp), wp.quat(*pq)),
                "child_xform": wp.transform(wp.vec3(*cp), wp.quat(*cq)),
                "label": j.name,
                "collision_filter_parent": True,
            }
            if j.kind in ("revolute", "prismatic"):
                kw.update(axis=wp.vec3(*j.axis), armature=0.0, friction=0.0)
                if j.drive is not None:
                    kw.update(target_ke=SERVO_KE, target_kd=SERVO_KD, effort_limit=j.drive.effort,
                              actuator_mode=newton.JointTargetMode.POSITION_VELOCITY)  # fmt: skip
                else:
                    kw.update(target_ke=0.0, target_kd=0.0, actuator_mode=newton.JointTargetMode.NONE)
                jid[i] = (builder.add_joint_revolute if j.kind == "revolute" else builder.add_joint_prismatic)(**kw)
            elif j.kind == "ball":
                jid[i] = builder.add_joint_ball(armature=0.0, friction=0.0, **kw)
            else:
                jid[i] = builder.add_joint_fixed(**kw)
        builder.add_articulation([jid[i] for i in order], label="delta_pnp")
        return [jid[i] for i in mech.actuated]

    def targets(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = 1e-6  # central difference for the rate (one-sided at t = 0)
        q = np.array([ik(platform_path(t)) for t in times])
        qd = np.array(
            [(ik(platform_path(t + h)) - ik(platform_path(max(t - h, 0.0)))) / (t + h - max(t - h, 0.0)) for t in times]
        )
        return q, qd


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    if args.scenario == "sine" and args.world_count != 1:
        parser.error("--world-count needs --scenario pnp")
    if args.scenario != "pnp" and (presets.selected() or "").endswith("_pnp"):
        parser.error(f"preset {presets.selected()} is the pick-and-place cell's: add --scenario pnp")
    newton.examples.run((PickAndPlace if args.scenario == "pnp" else Example)(viewer, args), args)
