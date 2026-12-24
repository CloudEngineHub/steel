# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Reindeer
#
# Steel for Kids, a Christmas build: a reindeer that walks on eight Jansen legs, the legs of Theo Jansen's
# strandbeest, and pulls a sleigh with three presents in it. It has a head, antlers and a red nose on the front of its
# frame. Each present carries the Skild mark on the two sides its ribbon leaves clear (drawn only, from the site's logo).
#
# Each leg is the strandbeest's, in holes apart: crank 4, b 10, c 8, d 10, e 12, f 10, g 10, h 14, i 12, j 14, k 12, its
# top pivot 9 holes to the side and 1 down. On each face of the frame a crankshaft turns two crank pins half a turn
# apart, and each pin carries a left and a right leg. The crankshaft is built as real parts need it: a 5-hole arm on the
# motor axle to the first pin, then a 9-hole web from that pin across to the second, so the axle stops at the arm and
# the first pin's links swing across its line in front of it. The kit stacks the 84 beams in up to 12 layers a face so
# that no beam, pin or axle passes through another over the whole turn. The back crank is a quarter turn ahead of the
# front one, so the feet come down one after another all the way round. Every leg is described as it looks with its
# crank pin pointing up (kit.turned), so all eight are the same leg. The frame is free: it carries the motor and a
# battery box between its two plates, and only the eight feet touch the floor.
#
# The sleigh is built from Technic parts too, by hand rather than by the kit (it has no moving parts): two runners of
# 15-hole beams that slide over the floor (friction 0.1, like on snow), a floor of beams laid flat, walls two beams
# high, and a cross axle at the front. Its tow bar is two 15-hole beams pinned together, on a ball joint at a hitch on
# the reindeer's frame and hung on the sleigh's front axle. The bar and the sleigh hang from the frame in the
# reindeer's articulation, so they add no loops. Three presents sit loose in the tray, as free bodies.
#
# This is where Steel is needed, not just the kinematics: nothing but the solver says where the reindeer goes. The kit
# makes each leg's two triangles one part each, so Steel sees 49 parts on a free frame: 48 pins form its articulation
# tree and 24 close loops (REVOLUTE closures, 120 rows), and eight feet press on the floor and scrub over it as they
# walk, while the bar pulls, the runners slide and the presents ride.
#
# check walks it for 10 s and scores every frame: every hole of every part within 0.5 mm of where the kinematics put
# it on the frame (the frame's own motion taken out), every loop shut to 0.1 mm, the motor on its command, the frame
# within 20 degrees of upright, no foot more than 2 mm into the floor, a walk of at least min_walk, the sleigh pulled at
# least min_pull, and every present still in the sleigh. The viewer follows the reindeer.
#
# Command: python -m shelf play technic_reindeer
#
###########################################################################

import functools
import math
import re
from typing import ClassVar

import newton
import newton.examples
import numpy as np
import warp as wp

from common.technic_example import TechnicExample
from common.technic_kit import BEAM, COLORS, HOLE, LAYER, Hole, Kit, Parts, _quat_z_to, quat_rotate

RED = (0.79, 0.10, 0.12)
PRESENTS = ((0.14, 0.48, 0.25), (0.00, 0.34, 0.66), (0.96, 0.96, 0.95))  # [rgb] one colour per present

# The sleigh, in holes from the middle of its floor. Its runners stand on the floor, a post of 5 holes on each side
# joins a runner to the two beams of the side wall above it, and the floor is a row of beams laid flat between.
HITCH = (10, -1)  # [holes] on the frame: behind the rear pivots, in the middle between the frame plates
BAR = 24  # [holes] from the hitch to the sleigh's front axle: two 15-hole beams that overlap by 5
RUNNER_Z = 0.5 * BEAM  # [m] a runner's middle: it stands on the floor
FLOOR_Z = RUNNER_Z + 2 * HOLE  # [m] the floor beams' middle
WALL_Z = (RUNNER_Z + 3 * HOLE, RUNNER_Z + 4 * HOLE)  # [m] the two beams of every wall
LONG, WIDE = 6, 7  # [holes] the floor reaches +-LONG along the sleigh and +-WIDE across (a 15-hole front axle)
SLEIGH_MASS = 0.08  # [kg] about 400 holes of beam, at 0.2 g a hole
BAR_MASS = 0.006  # [kg] two 15-hole beams
PRESENT = 0.021  # [m] half a present's side: three 42 mm presents fill the tray (89 by 105 mm inside the walls)
PRESENT_MASS = 0.02  # [kg]
MARK_HEIGHT = 0.034  # [m] the Skild mark on a present's sides, four fifths of the side
# the mark in white on the green and blue presents, in the site's #111111 on the white one, so it shows on each
MARK_COLORS = ((1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (0.067, 0.067, 0.067))
RUNNER_MU = 0.1  # runners on snow
PRESENT_MU = 0.6


def box_inertia(m, hx, hy, hz):
    return np.diag([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy]) * m / 3.0


def add_leg(kit: Kit, crank_pin: Hole, frame_pin: Hole, colors: tuple[str, str], tag: str) -> Hole:
    """One Jansen leg from ``crank_pin`` and ``frame_pin``; returns its foot. A leg on the right frame pin is the
    mirror of one on the left."""
    knee = kit.join(crank_pin, 14, frame_pin, 10, side="up", name=f"{tag}_knee")
    hip = kit.join(knee, 12, frame_pin, 10, side="down", name=f"{tag}_hip")
    shin = kit.join(crank_pin, 12, frame_pin, 8, side="down", name=f"{tag}_shin")
    ankle = kit.join(hip, 10, shin, 10, side="down", name=f"{tag}_ankle")
    foot = kit.join(ankle, 14, shin, 12, side="down", name=f"{tag}_foot")
    link, tri = colors
    kit.beam(crank_pin, knee, color=link, name=f"{tag}_j")
    kit.beam(crank_pin, shin, color=link, name=f"{tag}_k")
    kit.beam(frame_pin, shin, color=link, name=f"{tag}_c")
    kit.beam(hip, ankle, color=link, name=f"{tag}_f")
    for a, b, n in ((frame_pin, knee, "b"), (frame_pin, hip, "d"), (knee, hip, "e")):  # the upper triangle
        kit.beam(a, b, color=tri, name=f"{tag}_{n}")
    for a, b, n in ((shin, ankle, "g"), (ankle, foot, "h"), (shin, foot, "i")):  # the foot triangle
        kit.beam(a, b, color=tri, name=f"{tag}_{n}")
    return foot


def add_crank_and_legs(kit: Kit, motor, pivots: dict, angle: float, colors: tuple[str, str], tag: str):
    """A crankshaft with a pin at ``angle`` and one half a turn on, each pin with a left and a right leg standing on
    its own foot. As on a real crankshaft, a red 5-hole arm on the motor axle holds the first pin and a red 9-hole web
    from that pin across to the second holds the second pin, one layer further out: the axle stops at the arm, so the
    first pin's links swing across the axle's line without hitting it, and the web sits between the two pins' links."""
    pins = [motor.hole(4, angle=angle + turn, name=f"{tag}_pin{turn}") for turn in (0, 180)]
    kit.beam(motor.center, pins[0], color="red", name=f"{tag}_crank")
    kit.beam(pins[0], pins[1], color="red", name=f"{tag}_web")
    for pin, turn in zip(pins, (0, 180), strict=True):
        # every leg is the same leg: described as it looks when its crank pin points straight up
        with kit.turned(angle + turn - 90):
            for side, name in ((-1, "left"), (1, "right")):
                kit.foot(add_leg(kit, pin, pivots[side], colors, f"{tag}{turn}_{name}"))


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (0.45, -0.55, 0.3), "target": (0.12, 0.04, 0.08)}  # the viewer follows the reindeer
    world_spacing = (0.0, 0.5, 0.0)
    motor_ke = 20.0  # [N m/rad] a walker's motor works against the floor
    motor_kd = 0.2  # [N m s/rad]
    min_walk = 0.3  # [m] in the check's 10 s
    min_pull = 0.3  # [m] the sleigh too

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("reindeer")
        motor = kit.motor(0, 0, rpm=30)
        pivots = {side: kit.pivot(9 * side, -1, name=f"pivot_{'left' if side < 0 else 'right'}") for side in (-1, 1)}
        add_crank_and_legs(kit, motor, pivots, 90, ("reddish_brown", "tan"), "front")
        with kit.back():
            add_crank_and_legs(kit, motor, pivots, 0, ("reddish_brown", "dark_tan"), "back")
        return kit

    # ------------------------------------------------------------------------------------------------ the sleigh
    def attach(self, builder, frame_body, frame_centre) -> list:
        """The tow bar on a ball joint at the hitch and the sleigh on a hinge at the bar's end: both hang from the
        reindeer's frame, in its articulation. The sleigh is drawn with Technic parts; under them, plain boxes and
        two capsules are what the presents and the floor touch."""
        kit, c0, H = self.kit, frame_centre, HOLE
        mid = 0.5 * sum(kit._plates())  # the middle between the frame plates [m, y]
        hitch = kit.world(np.array(HITCH, float), mid)
        # the front axle sits BAR holes from the hitch, behind it, a whole number of holes: the bar is real beams
        dz = float(hitch[2]) - WALL_Z[0]
        axle = np.array([hitch[0] + math.sqrt((BAR * H) ** 2 - dz * dz), hitch[1], WALL_Z[0]])
        centre = np.array([axle[0] + (LONG + 1) * H, hitch[1], FLOOR_Z])  # the floor's middle: the sleigh's frame

        def at(x, y, z):  # [holes along, holes across, m up] on the sleigh, to the world
            return np.array([centre[0] + x * H, centre[1] + y * H, z])

        X, Y, Z = np.eye(3)
        parts = Parts(builder, self.parts_root)

        # the tow bar: from the hitch to the front axle
        bar_c = 0.5 * (axle + hitch)
        bar = _link(builder, bar_c, BAR_MASS, np.eye(3) * BAR_MASS * (BAR * H) ** 2 / 12.0, "tow_bar")
        u = (hitch - axle) / float(np.linalg.norm(hitch - axle))
        half = 0.5 * LAYER * Y
        parts.beam(bar, bar_c, axle - half, axle - half + 14 * H * u, Y, COLORS["red"])
        parts.beam(bar, bar_c, hitch + half - 14 * H * u, hitch + half, Y, COLORS["red"])
        for k in (BAR - 14, BAR - 13):  # two pins where the beams overlap: one long, stiff bar
            parts.pin(bar, bar_c, axle + k * H * u, Y)
        parts.pin(bar, bar_c, hitch - half, Y)

        # the sleigh
        sleigh = _link(builder, centre, SLEIGH_MASS, box_inertia(SLEIGH_MASS, LONG * H, WIDE * H, 2 * H), "sleigh")
        red, white = COLORS["red"], COLORS["white"]
        for y in range(-WIDE, WIDE + 1):  # the floor: beams laid flat, side by side
            parts.beam(sleigh, centre, at(-LONG, y, FLOOR_Z), at(LONG, y, FLOOR_Z), Z, red)
        for side in (-1, 1):
            y = side * WIDE
            parts.beam(sleigh, centre, at(-7, y, RUNNER_Z), at(7, y, RUNNER_Z), Y, COLORS["yellow"])  # a runner
            curl = at(-7, side * (WIDE + 1), RUNNER_Z)  # the runner's tip, curling up at the front
            parts.beam(sleigh, centre, curl, curl + 4 * H * (-X + Z) / math.sqrt(2.0), Y, COLORS["yellow"])
            parts.pin(sleigh, centre, curl - side * 0.5 * LAYER * Y, Y)
            parts.beam(sleigh, centre, at(-7, y, WALL_Z[0]), at(7, y, WALL_Z[0]), Y, white)  # the side wall
            parts.beam(sleigh, centre, at(-LONG, y, WALL_Z[1]), at(LONG, y, WALL_Z[1]), Y, red)
            for x in (-4, 4):  # a post from the runner to the top of the wall
                post = side * (WIDE + 1)
                parts.beam(sleigh, centre, at(x, post, RUNNER_Z), at(x, post, WALL_Z[1]), Y, white)
                for z in (RUNNER_Z, WALL_Z[0], WALL_Z[1]):
                    parts.pin(sleigh, centre, at(x, side * (WIDE + 0.5), z), Y)
        for x in (-LONG, LONG):  # the front and back walls, across between the side walls
            for z, color in zip(WALL_Z, (white, red), strict=True):
                parts.beam(sleigh, centre, at(x, -(WIDE - 1), z), at(x, WIDE - 1, z), X, color)
        parts.axle(sleigh, centre, at(-7, -WIDE, WALL_Z[0]), at(-7, WIDE, WALL_Z[0]))  # the bar hangs on it

        # what touches: the floor and the walls (for the presents), and the runners (on the floor)
        solid = newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.5, has_particle_collision=False, is_visible=False)
        runner = newton.ModelBuilder.ShapeConfig(
            density=0.0, mu=RUNNER_MU, has_particle_collision=False, is_visible=False
        )
        b = 0.5 * BEAM
        _box(builder, sleigh, centre, centre, (LONG * H + b, WIDE * H + b, b), solid)
        wall_z, wall_h = 0.5 * sum(WALL_Z), 0.5 * (WALL_Z[1] - WALL_Z[0]) + b
        for side in (-1, 1):
            _box(builder, sleigh, at(0, side * WIDE, wall_z), centre, (LONG * H + b, b, wall_h), solid)
            _box(builder, sleigh, at(side * LONG, 0, wall_z), centre, (b, (WIDE - 1) * H + b, wall_h), solid)
            builder.add_shape_capsule(
                sleigh,
                xform=wp.transform(wp.vec3(*(at(0, side * WIDE, RUNNER_Z) - centre)), wp.quat(*_quat_z_to(X))),
                radius=b,
                half_height=7 * H,
                cfg=runner,
            )

        hitch_joint = builder.add_joint_ball(
            parent=frame_body,
            child=bar,
            parent_xform=wp.transform(wp.vec3(*(hitch - c0)), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*(hitch - bar_c)), wp.quat_identity()),
            label="hitch",
            collision_filter_parent=True,
        )
        hinge = builder.add_joint_revolute(
            parent=bar,
            child=sleigh,
            parent_xform=wp.transform(wp.vec3(*(axle - bar_c)), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(*(axle - centre)), wp.quat_identity()),
            axis=wp.vec3(0.0, 1.0, 0.0),
            label="sleigh_hinge",
            collision_filter_parent=True,
        )
        self._sleigh_centre, self._top = centre, FLOOR_Z + b
        return [hitch_joint, hinge]

    def add_extras(self, builder):
        """The reindeer's head, and three presents loose in the sleigh."""
        n = len(self.built.body_ids)  # the machine's bodies come first in each world, then the bar and the sleigh
        self._sleigh_slot = n + 1
        self._add_head(builder, self.built.body_ids[0], self.built.body_centers[0])
        gift = newton.ModelBuilder.ShapeConfig(density=0.0, mu=PRESENT_MU, has_particle_collision=False)
        drawn = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        self._present_slots = []
        for k, (dx, dy) in enumerate(((-0.0225, -0.023), (0.0225, 0.0), (-0.0225, 0.023))):  # a triangle, apart
            at = self._sleigh_centre + np.array([dx, dy, self._top - FLOOR_Z + PRESENT + 0.0005])
            g = _link(builder, at, PRESENT_MASS, box_inertia(PRESENT_MASS, PRESENT, PRESENT, PRESENT), f"present{k}")
            _box(builder, g, at, at, (PRESENT, PRESENT, PRESENT), gift, PRESENTS[k])
            _box(builder, g, at, at, (PRESENT + 0.0004, 0.002, PRESENT + 0.0004), drawn, RED)  # a ribbon
            for side in (-1.0, 1.0):  # the Skild mark on the two sides the ribbon leaves clear
                builder.add_shape_mesh(g, mesh=_mark_mesh(side), cfg=drawn, color=wp.vec3(*MARK_COLORS[k]))
            builder.add_articulation([builder.add_joint_free(child=g, label=f"present{k}_free")], label=f"present{k}")
            self._present_slots.append(n + 2 + k)

    def _add_head(self, builder, frame, c0):
        """A head of Technic beams on the front of the frame, drawn only: a neck hung on a cross axle through the
        frame's front pivot, between the plates, a head of two beams, a red nose and antlers."""
        kit, parts = self.kit, Parts(builder, self.parts_root)
        front, back = kit._plates()
        mid = 0.5 * (front + back)

        def at(x, z, layers=0.0):  # [holes] in the board, [layers] from the middle between the plates
            return kit.world(np.array([x, z], float), mid + layers * LAYER)

        Y = np.array([0.0, 1.0, 0.0])
        brown, antler = COLORS["reddish_brown"], COLORS["tan"]
        parts.axle(frame, c0, at(-9, -1, (front - mid) / LAYER), at(-9, -1, (back - mid) / LAYER))  # plate to plate
        parts.beam(frame, c0, at(-9, -1), at(-9, 13), Y, brown)  # the neck, 15 holes, held up above the legs
        for side in (-1, 1):
            parts.beam(frame, c0, at(-9, 13, side), at(-13, 13, side), Y, brown)  # the head
            parts.pin(frame, c0, at(-11, 13, 1.5 * side), Y)  # an eye
            parts.beam(frame, c0, at(-9, 13, 2 * side), at(-9, 17, 2 * side), Y, antler)  # an antler
            parts.beam(frame, c0, at(-9, 15, 3 * side), at(-11, 15, 3 * side), Y, antler)  # its tines
            parts.beam(frame, c0, at(-9, 17, 3 * side), at(-7, 17, 3 * side), Y, antler)
            for z in (15, 17):
                parts.pin(frame, c0, at(-9, z, 2.5 * side), Y)
        parts.beam(frame, c0, at(-13, 13), at(-14, 13), Y, COLORS["red"])  # the red nose
        parts.pin(frame, c0, at(-13, 13), Y, layers=3)
        parts.axle(frame, c0, at(-9, 13, -2), at(-9, 13, 2))  # through the antlers, the head and the neck

    # ------------------------------------------------------------------------------------------------ checks
    def _score(self):
        super()._score()
        body_q = self.state_0.body_q.numpy().reshape(self.world_count, self.body_count, 7)
        s = self._scores
        sleigh = body_q[:, self._sleigh_slot]
        s["pull"] = float(np.abs(sleigh[:, 0] - self._sleigh_centre[0]).min())
        inv = sleigh[:, 3:] * np.array([-1.0, -1.0, -1.0, 1.0])
        out = 0.0
        # a present is in the tray while its centre is inside the walls, no lower than resting on the floor (less a
        # millimetre of contact give) and with its bottom no higher than the top of the walls
        low = 0.5 * BEAM + PRESENT - 0.001
        high = WALL_Z[1] - FLOOR_Z + 0.5 * BEAM + PRESENT
        for k in self._present_slots:
            p = quat_rotate(inv, body_q[:, k, :3] - sleigh[:, :3])
            over = np.maximum(np.abs(p[:, :2]) - np.array([LONG, WIDE]) * HOLE, 0.0)
            under = np.maximum(low - p[:, 2], 0.0) + np.maximum(p[:, 2] - high, 0.0)
            out = max(out, float(np.sqrt((over**2).sum(axis=1) + under**2).max()))
        s["present_out"] = max(s.get("present_out", 0.0), out)

    def test_final(self):
        super().test_final()
        s = self._scores
        assert s["pull"] >= self.min_pull, f"the sleigh moved {s['pull']:.3f} m (needs {self.min_pull} m)"
        assert s["present_out"] == 0.0, f"a present fell out of the sleigh ({1e3 * s['present_out']:.1f} mm out)"


# The Skild mark, as in site/src/assets/skild-mark-light.svg (its viewBox 7.2 3.8 16.3 23.6, y down).
SKILD_MARK = (
    "M20.9467 15.5853H18.8263C17.1912 15.5853 15.8963 14.3093 15.8963 12.7147C15.8963 11.6371 15.9094 10.4524 15.9094 10.2902C15.8992 9.97587 15.6429 9.72241 15.33 9.72241C15.0795 9.72241 14.7507 9.91069 14.7507 10.3017C14.7492 10.3104 14.7145 12.8016 14.7015 14.8018C14.7 15.1247 14.3104 15.3043 14.0685 15.0682C12.7288 13.7618 10.4506 11.5401 9.47003 10.5842C8.84 9.97007 8.52282 9.10396 8.53006 8.22627C8.5373 7.47023 8.54599 6.49405 8.55323 5.54828C8.56047 4.69086 9.25713 4 10.1145 4H12.3508C13.1662 4 13.9483 4.32733 14.5204 4.90956L14.6768 5.06888C16.6437 7.06759 19.8518 10.3408 22.1764 12.7118C23.2365 13.7937 22.4617 15.5868 20.9482 15.5868L20.9467 15.5853Z",
    "M9.71962 15.5856H11.84C13.4752 15.5856 14.77 16.8616 14.77 18.4562C14.77 19.5338 14.757 20.7185 14.757 20.8807C14.7671 21.195 15.0235 21.4485 15.3363 21.4485C15.5869 21.4485 15.9156 21.2602 15.9156 20.8692C15.9171 20.8605 15.9519 18.3693 15.9649 16.3692C15.9663 16.0462 16.3559 15.8666 16.5978 16.1027C17.9375 17.4091 20.2158 19.6308 21.1963 20.5867C21.8263 21.2008 22.1435 22.0669 22.1363 22.9446C22.129 23.7007 22.1203 24.6769 22.1131 25.6226C22.1059 26.48 21.4092 27.1709 20.5518 27.1709H18.3155C17.5001 27.1709 16.718 26.8436 16.1459 26.2614L15.9895 26.102C14.0227 24.1033 10.8146 20.8301 8.48998 18.4591C7.42979 17.3772 8.20466 15.5842 9.71818 15.5842L9.71962 15.5856Z",
)


def _mark_outlines(segments=6) -> list[np.ndarray]:
    """The mark's two outlines as polygons (n, 2), counter-clockwise with y up, MARK_HEIGHT tall and centred."""
    out = []
    for d in SKILD_MARK:
        tokens = re.findall(r"[MLHVCZ]|-?[0-9]*\.?[0-9]+(?:e-?[0-9]+)?", d)
        pts, cmd, i = [], None, 0
        while i < len(tokens):
            if tokens[i].isalpha():
                cmd, i = tokens[i], i + 1
                if cmd == "Z":
                    continue
            n = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6}[cmd]
            v = [float(t) for t in tokens[i : i + n]]
            i += n
            x, y = pts[-1] if pts else (0.0, 0.0)
            if cmd in "ML":
                pts.append((v[0], v[1]))
            elif cmd == "H":
                pts.append((v[0], y))
            elif cmd == "V":
                pts.append((x, v[0]))
            else:  # a cubic Bezier from the last point
                p0, p1, p2, p3 = np.array([x, y]), np.array(v[0:2]), np.array(v[2:4]), np.array(v[4:6])
                for t in np.linspace(0.0, 1.0, segments + 1)[1:]:
                    pts.append(
                        tuple((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3)
                    )
        poly = np.array(pts)
        if np.allclose(poly[0], poly[-1]):
            poly = poly[:-1]
        out.append(poly * (1.0, -1.0))  # y up
    lo, hi = np.min([p.min(0) for p in out], 0), np.max([p.max(0) for p in out], 0)
    scale = MARK_HEIGHT / (hi[1] - lo[1])
    out = [(p - 0.5 * (lo + hi)) * scale for p in out]
    return [p if _area(p) > 0 else p[::-1] for p in out]


def _area(p) -> float:
    return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))


def _ear_clip(p) -> list[tuple[int, int, int]]:
    """Triangles of the simple counter-clockwise polygon ``p`` (n, 2), by ear clipping."""
    idx, tris = list(range(len(p))), []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    while len(idx) > 3:
        for k in range(len(idx)):
            i, j, m = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = p[i], p[j], p[m]
            if cross(a, b, c) <= 1e-18:
                continue  # a reflex corner
            if any(
                cross(a, b, p[q]) >= 0 and cross(b, c, p[q]) >= 0 and cross(c, a, p[q]) >= 0
                for q in idx
                if q not in (i, j, m)
            ):
                continue  # another corner inside
            tris.append((i, j, m))
            idx.pop(k)
            break
        else:
            raise ValueError("not a simple polygon")
    tris.append(tuple(idx))
    return tris


@functools.cache
def _mark_mesh(side: float) -> newton.Mesh:
    """The mark as a 0.4 mm slab on a present's side at y = ``side`` * PRESENT, reading the right way from outside,
    in the present's frame."""
    verts, faces = [], []
    y0, y1 = side * (PRESENT - 0.0001), side * (PRESENT + 0.0003)
    for poly in _mark_outlines():
        u = poly[:, 0] if side < 0 else -poly[:, 0]  # seen from -y, x is to the right; from +y, -x is
        n, base = len(poly), len(verts)
        verts += [(x, y0, z) for x, z in zip(u, poly[:, 1])] + [(x, y1, z) for x, z in zip(u, poly[:, 1])]
        for a, b, c in _ear_clip(poly):
            faces += [(base + n + a, base + n + b, base + n + c), (base + a, base + c, base + b)]  # outer, inner
        for k in range(n):  # the slab's edge
            a, b = base + k, base + (k + 1) % n
            faces += [(a, b, b + n), (a, b + n, a + n)]
    return newton.Mesh(
        np.array(verts, np.float32), np.array(faces, np.int32).ravel(), compute_inertia=False, is_solid=False
    )


def _link(builder, at, mass, inertia, label):
    """A body at ``at`` [m] with its centre of mass there, its frame lined up with the world's."""
    return builder.add_link(
        xform=wp.transform(wp.vec3(*at), wp.quat_identity()),
        mass=mass,
        inertia=wp.mat33(*np.asarray(inertia, float).ravel()),
        com=wp.vec3(0.0, 0.0, 0.0),
        lock_inertia=True,
        label=label,
    )


def _box(builder, body, at, origin, half, cfg, color=(0.5, 0.5, 0.5)):
    """A box centred at ``at`` [m] on a body whose frame is at ``origin``."""
    builder.add_shape_box(
        body,
        xform=wp.transform(wp.vec3(*(np.asarray(at, float) - origin)), wp.quat_identity()),
        hx=half[0],
        hy=half[1],
        hz=half[2],
        cfg=cfg,
        color=wp.vec3(*color),
    )


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
