# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Steel for Kids: build a looped machine from Technic-style beams, pins, axles and gears.

Everything is measured in holes: one hole to the next is 8 mm, as on a LEGO® Technic beam. You build on a pegboard
frame seen from the front (x to the right, z up), in this order:

    kit = Kit("wiper")
    motor = kit.motor(0, 0, rpm=30)            # a motor turns an axle in the frame hole (0, 0)
    a = motor.hole(2, angle=90)                # a hole on the motor's arm, 2 holes from the axle
    p = kit.pivot(6, 0)                        # a pin in the frame hole (6, 0)
    b = kit.join(a, 6, p, 4, side="up")        # the hole 6 holes from a and 4 holes from p (the upper one)
    tip = kit.along(p, b, 9)                   # 9 holes from p, on the line from p through b
    kit.beam(motor.center, a, color="red")     # the crank arm: a beam on the motor axle turns with it
    kit.beam(a, b, color="yellow")             # a beam through a and b: pins at both holes
    kit.beam(p, b, tip, color="blue")          # a beam can carry more than two holes

The rules are the ones your hands know. A beam is straight and comes in 2, 3, 5, 7, 9, 11, 13 or 15 holes, like the
thick beams in a Technic set (there is no 4-hole beam). Two beams through the same hole are pinned there and turn
about the pin. A beam through an axle turns with the axle. Three beams pinned corner to corner make a triangle, which
cannot change shape, so the kit makes it one part. Two gears mesh when their axles are as far apart as their
pitch radii add up to: (teeth_a + teeth_b) / 16 holes. When something does not fit, :class:`TechnicError` says what
and where.

``kit.check()`` turns the motor through a whole revolution one degree at a time before anything is simulated: every
beam must keep its length, every hole must be reachable, and the machine must have exactly one way to move per motor.
Real parts must fit too: nothing collides in the simulation, so the kit stacks the beams in layers (gears behind the
beams on their axle) so that no beam, pin, axle or gear passes through another anywhere in the turn, and says which two
parts hit when no stacking works. ``kit.clashes()`` lists any that do (none, for a kit that builds). A crank's web
from one crank pin to the next turns with the axle without holding it, so the axle can stop short of it, as on a real
crankshaft.

A machine can also walk. ``kit.foot(hole)`` makes a hole a foot, and a machine with feet stands on the floor with
its frame free. ``with kit.back():`` puts the beams made inside it on the back of the frame (the motor's axle and the
frame's pins go right through), so legs on both faces keep it from tipping over. ``with kit.turned(180):`` reads the
side words of :meth:`Kit.join` with the motor turned back half a turn, so a leg on a crank pin half a turn on is
described with the same words as the first one.

``kit.build(builder)`` adds the machine to a Newton ``ModelBuilder`` the way Steel's looped examples are built: the
frame is welded to the world (or free, for a walker), one articulation reaches every part through a spanning tree of
pins, and every other pin closes a loop as a REVOLUTE closure (Steel: 5 rows). Gears become mimic joints on their axles.
All joint frames are world-aligned at the build pose, so every closure's two anchors coincide at t = 0.

``kit.build(builder, parts=ldraw.library())`` draws the machine with real Technic parts from an LDraw library
(common/ldraw.py) instead of simple shapes; only the drawing changes.

``kit.pose(angle)`` gives the exact position of every hole for a motor angle: the kinematic reference the examples
check Steel against. LEGO® and Technic are trademarks of the LEGO Group, which does not sponsor or endorse this code.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import numpy as np

HOLE = 0.008  # [m] one hole to the next
BEAM = 0.0072  # [m] beam width and thickness
LAYER = 0.008  # [m] one beam thickness plus clearance: beams on one pin stack this far apart along y
PIN_RADIUS = 0.0024  # [m]
AXLE_RADIUS = 0.0024  # [m]
ABS_DENSITY = 1050.0  # [kg/m^3]
BEAM_FILL = 0.55  # a beam is about half plastic and half holes: a 15-hole beam weighs about 3 g
AXLE_MASS = 0.00015  # [kg per hole] of a cross axle
CONNECTOR_MASS = 0.0006  # [kg] the yellow perpendicular connector at a piston's pin
GEAR_TEETH = (8, 16, 24, 40)  # spur gears the kit knows
GEAR_MASS = {8: 0.0004, 16: 0.0011, 24: 0.0023, 40: 0.0060}  # [kg]
AXIS = np.array([0.0, -1.0, 0.0])  # every pin and axle points out of the board, so +angle is counter-clockwise
LONGEST_BEAM = 15  # [holes] the longest straight beam in the kit
BEAM_SIZES = (2, 3, 5, 7, 9, 11, 13, 15)  # [holes] the straight thick beams Technic makes: no 4, 6, 8, ... hole beam
# LDraw part numbers, for drawing with real parts (common/ldraw.py): beams by holes, axles by length, gears by teeth,
# Technic bricks by studs
BEAM_PARTS = {2: "43857", 3: "32523", 5: "32316", 7: "32524", 9: "40490", 11: "32525", 13: "41239", 15: "32278"}
AXLE_PARTS = {
    2: "32062",
    3: "4519",
    4: "3705",
    5: "32073",
    6: "3706",
    7: "44294",
    8: "3707",
    9: "60485",
    10: "3737",
    11: "23948",
    12: "3708",
    16: "50451",
}
GEAR_PARTS = {8: "3647", 16: "4019", 24: "3648b", 40: "3649"}
BRICK_PARTS = {2: "3700", 4: "3701", 8: "3702", 16: "3703"}
TOL = 1e-6  # [holes] how close a length must be to a whole number of holes
FLAT_DEG = 5.0  # [deg] two beams at a pin closer than this to a straight line count as folded flat
# a machine with feet walks: its frame is free on the floor and carries the motor and a battery box
FOOT_RADIUS = 0.0036  # [m] a foot touches the floor with the round end of a beam
FOOT_MU = 0.5  # friction of a beam's plastic end on a table (feet that scrub at mu 1 make the motor stall)
MOTOR_MASS = 0.03  # [kg] a Power Functions M-motor
BATTERY_MASS = 0.2  # [kg] a battery box with six AA batteries
BATTERY_SIZE = (0.088, 0.032, 0.064)  # [m] its x, y and z; it hangs under the motor, between the frame plates
WALKER_GAP = 9 * LAYER  # [m] between a walker's front and back frame plates: the motor fits between their inner
# beams, and an axle from a crank on the front to one on the back is a real one (16 holes at most)

COLORS = {  # LEGO colour names, as RGB
    "black": (0.11, 0.11, 0.12),
    "red": (0.79, 0.10, 0.12),
    "yellow": (0.98, 0.78, 0.04),
    "blue": (0.00, 0.34, 0.66),
    "green": (0.14, 0.48, 0.25),
    "orange": (0.96, 0.49, 0.10),
    "lime": (0.65, 0.79, 0.05),
    "tan": (0.89, 0.80, 0.60),
    "white": (0.96, 0.96, 0.95),
    "light_grey": (0.63, 0.65, 0.65),
    "dark_grey": (0.39, 0.37, 0.38),
    "azure": (0.21, 0.68, 0.86),
    "reddish_brown": (0.35, 0.16, 0.08),
    "dark_tan": (0.58, 0.54, 0.40),
}


class TechnicError(ValueError):
    """A build that could not be made with real parts. The message says which part and why."""


@dataclass(frozen=True)
class Hole:
    """A named hole. Holes are made by the kit (``pivot``, ``motor``, ``hole``, ``join``, ``along``)."""

    index: int
    name: str


@dataclass
class _Point:
    name: str
    kind: str  # pivot | guide | center | arm | join | along | slide | parallel | meet
    args: tuple
    side: int = 0  # join: +1 left of the line from the first hole to the second, -1 right; slide: +1 along the guide
    front: bool = False  # pivot: its pin comes from the front frame, not the back one


@dataclass
class Axle:
    """An axle in a frame hole. The motor's axle is driven; others are turned by gears."""

    kit: Kit
    index: int
    name: str
    center: Hole
    rpm: float = 0.0  # motor only
    gears: dict = field(default_factory=dict)  # teeth -> 1 (a gear on this axle)

    def hole(self, radius: int, angle: float = 0.0, name: str | None = None) -> Hole:
        """A hole ``radius`` holes from the axle, at ``angle`` degrees (counter-clockwise from +x) at the build pose.

        The hole is on an arm that turns with the axle; add the arm with ``kit.beam(axle.center, hole)``."""
        return self.kit._add(
            _Point(
                name or f"{self.name}_arm{radius}_{angle:g}", "arm", (self.index, float(radius), math.radians(angle))
            )
        )

    def gear(self, teeth: int):
        """Put a spur gear with ``teeth`` teeth on this axle."""
        if teeth not in GEAR_TEETH:
            raise TechnicError(
                f"There is no {teeth}-tooth gear in the kit. Use one of {', '.join(map(str, GEAR_TEETH))}."
            )
        self.gears[teeth] = 1
        return (self, teeth)


@dataclass
class Beam:
    name: str
    holes: list  # Hole, in order along the beam
    color: tuple
    length: int = 0  # holes from end to end, minus one (a 5-hole beam has length 4)
    ends: tuple = ()  # (offset of the first hole, offset of the last hole) along the beam, in holes
    layer: int = 0
    face: int = 0  # 0: on the front of the frame, 1: on the back
    rod: bool = False  # a cross axle held by its two end holes, for blocks to slide along (see Kit.rod)


@dataclass
class Sleeve:
    """A block at a hole that slides along a rod (see :meth:`Kit.sleeve`)."""

    name: str
    rod: int  # index into Kit.beams
    at: Hole


@dataclass
class Piston:
    """An axle that slides through a guide hole in the frame, with a connector at its lower end for a pin."""

    name: str
    guide: Hole
    pin: Hole
    length: int  # [holes] from the pin to the axle's far end
    color: tuple
    layer: int = 0
    face: int = 0


@dataclass
class Mesh:
    a: tuple  # (Axle, teeth)
    b: tuple


class Kit:
    """One machine on one pegboard frame. See the module docstring for the rules."""

    def __init__(self, name: str, origin=(0.0, 0.0, 0.0)):
        self.name = name
        self.origin = np.asarray(origin, float)  # [m] world position of frame hole (0, 0)
        self.points: list[_Point] = []
        self.axles: list[Axle] = []
        self.beams: list[Beam] = []
        self.meshes: list[Mesh] = []
        self.pistons: list[Piston] = []
        self.sleeves: list[Sleeve] = []
        self.motor_axle: Axle | None = None
        self.feet: list[Hole] = []
        self._face = 0
        self._turn = 0.0  # [rad] join reads its side words with the motor turned back this far
        self._compiled = None

    # ------------------------------------------------------------------------------------------------ making holes
    def _add(self, p: _Point) -> Hole:
        if any(q.name == p.name for q in self.points):
            raise TechnicError(f"Two holes are called {p.name!r}. Give each hole its own name.")
        self.points.append(p)
        self._compiled = None
        return Hole(len(self.points) - 1, p.name)

    def pivot(self, x: int, z: int, name: str | None = None, front: bool = False) -> Hole:
        """A pin in the frame hole (x, z). Beams through it turn about it; the frame never moves.

        ``front=True`` holds the pin from a front frame instead: a bar on posts in front of the machine, tied to the
        back frame below it. Parts that turn on a pin from the back sweep over the back pin's hole, so they have to
        be in front of what that pin holds; a pin from the front lets two such parts each turn over the other's pin,
        as the discs of a shaft coupling do."""
        _whole(x, "the pivot's x"), _whole(z, "the pivot's z")
        if front and self._face:
            raise TechnicError("A pin from the front frame holds beams on the front. Make it outside kit.back().")
        return self._add(_Point(name or f"pivot_{x}_{z}", "pivot", (float(x), float(z)), front=front))

    def guide(self, x: int, z: int, direction: str = "up", name: str | None = None) -> Hole:
        """A round hole in the frame that an axle slides through, pointing ``direction`` ("up" or "right")."""
        _whole(x, "the guide's x"), _whole(z, "the guide's z")
        if direction not in ("up", "right"):
            raise TechnicError(f'A guide points "up" or "right", not {direction!r}.')
        u = (0.0, 1.0) if direction == "up" else (1.0, 0.0)
        return self._add(_Point(name or f"guide_{x}_{z}", "guide", (float(x), float(z), *u)))

    def slide(
        self, a: Hole, length: int, guide: Hole, side: str = "up", beside: int = 0, name: str | None = None
    ) -> Hole:
        """The hole on the axle sliding through ``guide`` that is ``length`` holes from ``a``.

        A beam from ``a`` reaches the sliding axle's line in two places; ``side`` picks one ("up"/"down" for a guide
        that points up, "right"/"left" for one that points right). ``beside`` puts the hole one hole to the right (1)
        or left (-1) of the axle's line, seen along the guide, as the pin hole of a yellow cross block sits beside
        its axle hole; 0 puts it on the line."""
        _whole(length, f"the length from {a.name}")
        if beside not in (-1, 0, 1):
            raise TechnicError(
                f"beside is -1, 0 or 1 (a cross block's pin hole is one hole from its axle), not {beside!r}."
            )
        if self.points[guide.index].kind != "guide":
            raise TechnicError(f"{guide.name} is not a guide. Make one with kit.guide(x, z).")
        ux, uz = self.points[guide.index].args[2:]
        words = {"up": 1, "down": -1} if uz else {"right": 1, "left": -1}
        if side not in words:
            raise TechnicError(f"For a guide that points {'up' if uz else 'right'}, side is one of {', '.join(words)}.")
        name = name or f"slide_{a.name}_{guide.name}"
        pts = self._positions(self._motor_angles(0.0))
        line = pts[guide.index] + beside * np.array([uz, -ux])
        if _on_line(pts[a.index], float(length), line, np.array([ux, uz]), 1) is None:
            raise TechnicError(
                f"{name}: a beam of {length} holes from {a.name} cannot reach the line through {guide.name}. "
                f"Make the beam longer or move the guide."
            )
        return self._add(_Point(name, "slide", (a.index, float(length), guide.index, beside), side=words[side]))

    def parallel(self, a: Hole, b: Hole, c: Hole, name: str | None = None) -> Hole:
        """The hole that is from ``c`` as ``b`` is from ``a``: the fourth corner of the parallelogram a, b, ?, c. Two
        equal beams from a part to another keep it turning as the first one does; the hole on the other part, where
        such a beam ends, is ``kit.parallel(start, end, other_start)``."""
        return self._add(
            _Point(name or f"parallel_{a.name}_{b.name}_{c.name}", "parallel", (a.index, b.index, c.index))
        )

    def meet(self, a: Hole, b: Hole, c: Hole, d: Hole, name: str | None = None) -> Hole:
        """The point where the line through ``a`` and ``b`` crosses the line through ``c`` and ``d``: where a block
        that slides along two rods (see :meth:`sleeve`) is."""
        return self._add(_Point(name or f"meet_{a.name}_{c.name}", "meet", (a.index, b.index, c.index, d.index)))

    @contextlib.contextmanager
    def back(self):
        """Beams made inside ``with kit.back():`` go on the back of the frame, behind the front ones. The motor's axle
        and the frame's pins go right through, so a crank on the back turns with the one on the front."""
        self._face = 1
        try:
            yield self
        finally:
            self._face = 0

    @contextlib.contextmanager
    def turned(self, degrees: float):
        """Inside ``with kit.turned(degrees):``, :meth:`join` reads "up", "down", "left" and "right" as you would see
        them with the motor turned back by ``degrees``. Build a copy of a mechanism on a crank pin ``degrees`` further
        round with the same words, and it is the same mechanism, half a turn (or any part of one) later."""
        self._turn = math.radians(degrees)
        try:
            yield self
        finally:
            self._turn = 0.0

    def foot(self, hole: Hole) -> Hole:
        """Make ``hole`` a foot. A machine with feet stands on the floor instead of hanging in the air: its frame is
        free, and only its feet touch the floor."""
        if hole in self.feet:
            raise TechnicError(f"{hole.name} is a foot already.")
        if self.points[hole.index].kind in ("pivot", "center", "guide"):
            raise TechnicError(f"{hole.name} is a hole in the frame. A foot is a hole on a moving beam.")
        self.feet.append(hole)
        self._compiled = None
        return hole

    def piston(self, guide: Hole, pin: Hole, length: int = 9, color: str = "light_grey", name: str | None = None):
        """An axle ``length`` holes long through ``guide``, with a connector at ``pin`` (made by :meth:`slide`)."""
        if self._face:
            raise TechnicError("Pistons go on the front of the frame. Make this one outside kit.back().")
        _whole(length, "the piston's length")
        if self.points[pin.index].kind != "slide" or self.points[pin.index].args[2] != guide.index:
            raise TechnicError(f"{pin.name} is not on {guide.name}'s line. Make it with kit.slide(..., {guide.name}).")
        if not 2 <= length + 1 <= LONGEST_BEAM:
            raise TechnicError(f"An axle is 2 to {LONGEST_BEAM} holes long, not {length + 1}.")
        if color not in COLORS:
            raise TechnicError(f"There is no {color!r} axle. Colours: {', '.join(COLORS)}.")
        p = Piston(name or f"piston_{guide.name}", guide, pin, int(length), COLORS[color])
        self.pistons.append(p)
        self._compiled = None
        return p

    def motor(self, x: int, z: int, rpm: float = 30.0, name: str = "motor") -> Axle:
        """The motor, turning an axle in the frame hole (x, z) at ``rpm`` turns a minute (negative: clockwise)."""
        if self.motor_axle is not None:
            raise TechnicError("This kit has one motor. Use gears to turn other axles.")
        axle = self.axle(x, z, name)
        axle.rpm = float(rpm)
        self.motor_axle = axle
        return axle

    def axle(self, x: int, z: int, name: str | None = None) -> Axle:
        """A free axle in the frame hole (x, z), for gears to turn."""
        _whole(x, "the axle's x"), _whole(z, "the axle's z")
        name = name or f"axle_{x}_{z}"
        center = self._add(_Point(name, "center", (len(self.axles), float(x), float(z))))
        axle = Axle(self, len(self.axles), name, center)
        self.axles.append(axle)
        return axle

    def join(self, a: Hole, length_a: int, b: Hole, length_b: int, side: str = "up", name: str | None = None) -> Hole:
        """The hole ``length_a`` holes from ``a`` and ``length_b`` holes from ``b``.

        Two holes fit; ``side`` picks one: "up", "down", "left" or "right" as you see the machine at the build pose
        (inside :meth:`turned`, with the motor turned back). The kit remembers which side of the line from ``a`` to
        ``b`` that is and keeps it while the motor turns."""
        _whole(length_a, f"the length from {a.name}"), _whole(length_b, f"the length from {b.name}")
        if side not in ("up", "down", "left", "right"):
            raise TechnicError(f'side must be "up", "down", "left" or "right", not {side!r}.')
        name = name or f"join_{a.name}_{b.name}"
        pts = self._positions(self._motor_angles(-self._turn), upto=len(self.points))
        options = []
        for s in (1, -1):
            p = _dyad(pts[a.index], float(length_a), pts[b.index], float(length_b), s)
            if p is None:
                d = float(np.linalg.norm(pts[b.index] - pts[a.index]))
                raise TechnicError(
                    f"{name}: {a.name} and {b.name} are {d:.2f} holes apart, {_reach_problem(d, length_a, length_b)}. "
                    f"Change a beam's length, or move a hole."
                )
            options.append((s, p))
        axis = {"up": (1, 1), "down": (1, -1), "right": (0, 1), "left": (0, -1)}[side]
        best = max(options, key=lambda o: axis[1] * o[1][axis[0]])
        if abs(options[0][1][axis[0]] - options[1][1][axis[0]]) < 1e-9:
            raise TechnicError(
                f'{name}: both holes are level, so side="{side}" does not pick one. Use the other two words.'
            )
        return self._add(_Point(name, "join", (a.index, float(length_a), b.index, float(length_b)), side=best[0]))

    def along(self, a: Hole, b: Hole, holes: int, name: str | None = None) -> Hole:
        """The hole ``holes`` holes from ``a`` on the line from ``a`` through ``b`` (negative: the other way)."""
        _whole(holes, f"the distance along {a.name}-{b.name}")
        return self._add(_Point(name or f"along_{a.name}_{b.name}_{holes}", "along", (a.index, b.index, float(holes))))

    # ------------------------------------------------------------------------------------------------ parts
    def beam(self, *holes: Hole, color: str = "black", name: str | None = None) -> Beam:
        """A straight beam through ``holes``. It is as long as it must be to reach the outer two."""
        if len(holes) < 2:
            raise TechnicError("A beam needs at least two holes to go through.")
        if len({h.index for h in holes}) != len(holes):
            raise TechnicError("A beam goes through each hole once.")
        if color not in COLORS:
            raise TechnicError(f"There is no {color!r} beam. Colours: {', '.join(COLORS)}.")
        name = name or f"beam_{'_'.join(h.name for h in holes)}"
        pts = self._positions(self._motor_angles(0.0))
        p0 = pts[holes[0].index]
        far = max(holes[1:], key=lambda h: float(np.linalg.norm(pts[h.index] - p0)))
        d = pts[far.index] - p0
        if float(np.linalg.norm(d)) < TOL:
            raise TechnicError(f"{name}: its holes are all in one place.")
        u = d / float(np.linalg.norm(d))
        offs = []
        for h in holes:
            v = pts[h.index] - p0
            along, across = float(v @ u), float(u[0] * v[1] - u[1] * v[0])
            if abs(across) > TOL:
                raise TechnicError(
                    f"{name}: {h.name} is {abs(across):.2f} holes off the line of the beam. A beam is straight."
                )
            if abs(along - round(along)) > TOL:
                lo, hi = math.floor(abs(along)), math.ceil(abs(along))
                raise TechnicError(
                    f"{name}: {h.name} is {abs(along):.2f} holes from {holes[0].name}. Beams come in whole holes, so it "
                    f"has to be {lo} or {hi}: move a hole or change a length."
                )
            offs.append(round(along))
        if len(set(offs)) != len(offs):
            same = [h.name for h, o in zip(holes, offs, strict=True) if offs.count(o) > 1]
            raise TechnicError(f"{name}: {' and '.join(same)} are in the same place. A beam has one hole there.")
        length = max(offs) - min(offs)
        if length + 1 > LONGEST_BEAM:
            raise TechnicError(
                f"{name} would be {length + 1} holes long, but the longest beam is {LONGEST_BEAM} holes. Pin two beams "
                f"together with two pins side by side, or move the holes closer."
            )
        if length + 1 not in BEAM_SIZES:
            lo = max(n for n in BEAM_SIZES if n < length + 1)
            hi = min(n for n in BEAM_SIZES if n > length + 1)
            raise TechnicError(
                f"{name} would be {length + 1} holes long, but there is no {length + 1}-hole beam: Technic beams come "
                f"in {', '.join(map(str, BEAM_SIZES[:-1]))} and {BEAM_SIZES[-1]} holes. Make it {lo} or {hi} holes: "
                f"move a hole or change a length."
            )
        b = Beam(name, list(holes), COLORS[color], length, (min(offs), max(offs)), face=self._face)
        self.beams.append(b)
        self._compiled = None
        return b

    def rod(self, a: Hole, b: Hole, color: str = "light_grey", name: str | None = None) -> Beam:
        """A cross axle from hole ``a`` to hole ``b``, for a block to slide along (see :meth:`sleeve`).

        Its ends are axles with a pin hole (part 22961), pinned at ``a`` and ``b``: pin both ends to one part, a beam
        whose line the rod runs along one layer away, and the rod is a slot in that part. It is a part like a beam
        otherwise: in its own layer, and moving with whatever it is pinned to."""
        if self._face:
            raise TechnicError("Rods go on the front of the frame. Make this one outside kit.back().")
        if color not in COLORS:
            raise TechnicError(f"There is no {color!r} axle. Colours: {', '.join(COLORS)}.")
        name = name or f"rod_{a.name}_{b.name}"
        pts = self._positions(self._motor_angles(0.0))
        length = float(np.linalg.norm(pts[b.index] - pts[a.index]))
        if abs(length - round(length)) > TOL or round(length) < 1:
            raise TechnicError(f"{name}: its ends are {length:.2f} holes apart. Axles come in whole holes.")
        if round(length) > 2 and round(length) - 1 not in AXLE_PARTS:  # the axle between its two ends' pieces
            raise TechnicError(
                f"{name} needs an axle {round(length) - 1} holes long between its ends, but axles come in "
                f"{', '.join(map(str, sorted(AXLE_PARTS)))} holes. Move an end."
            )
        rod = Beam(name, [a, b], COLORS[color], round(length), (0, round(length)), rod=True)
        self.beams.append(rod)
        self._compiled = None
        return rod

    def sleeve(self, rod: Beam, at: Hole, name: str | None = None) -> Hole:
        """A block at ``at`` that slides along ``rod`` while the motor turns: the kinematics must keep ``at`` on the
        rod's line. A beam through ``at`` turns on the block's pin (a pin with a cross hole for the rod, part 15100);
        a block on two rods at one hole is a cross block (part 6536), the rods a layer apart through its two holes."""
        if not rod.rod:
            raise TechnicError(f"{rod.name} is a beam. A block slides along a rod: make it with kit.rod(...).")
        if at in rod.holes:
            raise TechnicError(f"{at.name} is an end of {rod.name}, where it is pinned: a block slides between them.")
        if any(sv.rod == self.beams.index(rod) and sv.at == at for sv in self.sleeves):
            raise TechnicError(f"There is a block at {at.name} on {rod.name} already.")
        self.sleeves.append(Sleeve(name or f"block_{at.name}_{rod.name}", self.beams.index(rod), at))
        self._compiled = None
        return at

    def mesh(self, a, b) -> Mesh:
        """Mesh gear ``a`` with gear ``b`` (each from ``axle.gear(teeth)``)."""
        (axle_a, ta), (axle_b, tb) = a, b
        if axle_a is axle_b:
            raise TechnicError("Two gears on one axle cannot mesh with each other.")
        pts = self._positions(self._motor_angles(0.0))
        d = float(np.linalg.norm(pts[axle_b.center.index] - pts[axle_a.center.index]))
        need = (ta + tb) / 16.0
        if abs(d - need) > TOL:
            raise TechnicError(
                f"The {ta}-tooth gear on {axle_a.name} and the {tb}-tooth gear on {axle_b.name} are {d:.2f} holes apart, "
                f"but they mesh at {need:g} holes ({ta} + {tb} teeth, divided by 16)."
            )
        m = Mesh(a, b)
        self.meshes.append(m)
        self._compiled = None
        # a gear turned by a mesh must not already be driven another way: checked in _axle_ratios
        self._axle_ratios()
        return m

    # ------------------------------------------------------------------------------------------------ kinematics
    def _axle_ratios(self) -> list[float]:
        """Each axle's angle per motor angle: 1 for the motor, -t_in / t_out across each mesh, 0 if nothing turns it."""
        if self.motor_axle is None:
            return [0.0] * len(self.axles)
        ratio = {self.motor_axle.index: 1.0}
        grew = True
        while grew:
            grew = False
            for m in self.meshes:
                for (ax, tx), (ay, ty) in ((m.a, m.b), (m.b, m.a)):
                    if ax.index in ratio:
                        r = -ratio[ax.index] * tx / ty
                        if ay.index in ratio and abs(ratio[ay.index] - r) > 1e-12:
                            raise TechnicError(
                                f"The gears jam: {ay.name} would have to turn at two speeds at once. Take a gear out of the loop."
                            )
                        if ay.index not in ratio:
                            ratio[ay.index] = r
                            grew = True
        return [ratio.get(i, 0.0) for i in range(len(self.axles))]

    def _motor_angles(self, motor_angle: float) -> list[float]:
        return [r * motor_angle for r in self._axle_ratios()]

    def _positions(self, axle_angles: list[float], upto: int | None = None, at: str = "") -> np.ndarray:
        """Every hole (x, z) [holes] for the given axle angles [rad]; raises TechnicError if a hole cannot be reached."""
        n = len(self.points) if upto is None else upto
        out = np.zeros((n, 2))
        for i, p in enumerate(self.points[:n]):
            if p.kind == "pivot":
                out[i] = p.args
            elif p.kind == "guide":
                out[i] = p.args[:2]
            elif p.kind == "center":
                out[i] = p.args[1:]
            elif p.kind == "arm":
                ax, r, a0 = p.args
                c = out[self.axles[ax].center.index]
                th = a0 + axle_angles[ax]
                out[i] = c + r * np.array([math.cos(th), math.sin(th)])
            elif p.kind == "join":
                ia, la, ib, lb = p.args
                q = _dyad(out[ia], la, out[ib], lb, p.side)
                if q is None:
                    d = float(np.linalg.norm(out[ib] - out[ia]))
                    raise TechnicError(
                        f"{at}{p.name} cannot be reached: {self.points[ia].name} and {self.points[ib].name} are "
                        f"{d:.2f} holes apart, {_reach_problem(d, la, lb)}. The motor cannot turn all the way round: "
                        f"try a shorter crank or other beam lengths."
                    )
                out[i] = q
            elif p.kind == "slide":
                ia, la, ig, beside = p.args
                u = np.array(self.points[ig].args[2:])
                q = _on_line(out[ia], la, out[ig] + beside * np.array([u[1], -u[0]]), u, p.side)
                if q is None:
                    raise TechnicError(
                        f"{at}{p.name} cannot be reached: the {la:g}-hole beam from {self.points[ia].name} no longer "
                        f"reaches the line through {self.points[ig].name}. The motor cannot turn all the way round: "
                        f"try a shorter crank or a longer beam."
                    )
                out[i] = q
            elif p.kind == "meet":
                ia, ib, ic, id_ = p.args
                u, v = out[ib] - out[ia], out[id_] - out[ic]
                den = u[0] * v[1] - u[1] * v[0]
                if abs(den) < 1e-9 * max(1.0, float(u @ u) * float(v @ v)):
                    raise TechnicError(f"{p.name}: the two lines run side by side{at}, so they never meet.")
                w = out[ic] - out[ia]
                out[i] = out[ia] + u * ((w[0] * v[1] - w[1] * v[0]) / den)
            elif p.kind == "parallel":
                ia, ib, ic = p.args
                out[i] = out[ib] + out[ic] - out[ia]
            else:
                ia, ib, k = p.args
                d = out[ib] - out[ia]
                out[i] = out[ia] + k * d / float(np.linalg.norm(d))
        return out

    def pose(self, motor_angle: float) -> np.ndarray:
        """Every hole (x, z) [holes] with the motor turned ``motor_angle`` [rad] from the build pose."""
        return self._positions(self._motor_angles(motor_angle), at=f"At {math.degrees(motor_angle):.0f} degrees, ")

    def world(self, xz: np.ndarray, layer_y: float = 0.0) -> np.ndarray:
        """Holes (x, z) -> world points [m] on the board, at ``layer_y`` [m]."""
        xz = np.asarray(xz, float)
        out = np.zeros(xz.shape[:-1] + (3,))
        out[..., 0] = xz[..., 0] * HOLE
        out[..., 1] = layer_y
        out[..., 2] = xz[..., 1] * HOLE
        return out + self.origin

    # ------------------------------------------------------------------------------------------------ checking
    def check(self, steps: int = 360) -> dict:
        """Turn the motor one revolution (of the slowest axle) in ``steps`` steps and check that the machine works.

        Returns a report: parts, pins, loops (closures), how many ways it can move, and the closest the machine comes
        to folding flat (the smallest angle at any joined hole, in degrees)."""
        return self._compile(steps).report

    def _compile(self, steps: int = 360):
        if self._compiled is not None:
            return self._compiled
        if self.motor_axle is None:
            raise TechnicError("Add a motor first: kit.motor(x, z).")
        ratios = self._axle_ratios()
        for ax, r in zip(self.axles, ratios, strict=True):
            if r == 0.0:
                raise TechnicError(f"Nothing turns {ax.name}. Mesh a gear on it with a gear the motor turns.")
        used = {h.index for b in self.beams for h in b.holes} | {a.center.index for a in self.axles}
        used |= {q.pin.index for q in self.pistons} | {q.guide.index for q in self.pistons}
        used |= {sv.at.index for sv in self.sleeves}
        for i, p in enumerate(self.points):
            if i not in used and p.kind not in ("pivot", "guide"):
                raise TechnicError(f"{p.name} is not on any beam. Put a beam through it, or take it out.")
            if p.front and self.feet:
                raise TechnicError(f"{p.name} is on a front frame, but a walker's frame has none. Use a pivot.")
            if p.front and any(b.face and Hole(i, p.name) in b.holes for b in self.beams):
                raise TechnicError(f"{p.name}'s pin comes from the front, so its beams go on the front, not the back.")
        reached = {}  # per axle, the holes a chain of beams joins to its centre: its arm, and a crank's web on from it
        for ax in self.axles:
            on = {ax.center.index} | {i for i, p in enumerate(self.points) if p.kind == "arm" and p.args[0] == ax.index}
            reached[ax.index] = {ax.center.index}
            grew = True
            while grew:
                grew = False
                for b in self.beams:
                    holes = {h.index for h in b.holes} & on
                    if holes & reached[ax.index] and not holes <= reached[ax.index]:
                        reached[ax.index] |= holes
                        grew = True
        for i, p in enumerate(self.points):
            if p.kind == "arm" and i not in reached[p.args[0]]:
                ax = self.axles[p.args[0]]
                raise TechnicError(
                    f"{p.name} is on {ax.name}'s arm, but there is no arm: add kit.beam({ax.name}.center, {p.name})."
                )

        bodies, body_of_beam = self._bodies()
        joints, gear_joints = self._joints(bodies, body_of_beam)
        slides = [(b, q) for b, body in enumerate(bodies) if (q := body.get("piston")) is not None]
        sleeves = self._sleeve_edges(bodies, body_of_beam)

        # one revolution of the slowest axle, in whole degrees of the motor
        slow = min(abs(r) for r in ratios)
        n = max(steps, round(steps / slow))
        angles = np.linspace(0.0, 2.0 * math.pi / slow, n + 1)
        ref = self.pose(0.0)
        sweep = []
        for th in angles:
            pts = self.pose(float(th))
            for b in self.beams:
                for h in b.holes[1:]:
                    d0 = float(np.linalg.norm(ref[h.index] - ref[b.holes[0].index]))
                    d1 = float(np.linalg.norm(pts[h.index] - pts[b.holes[0].index]))
                    if abs(d1 - d0) > 1e-6:
                        raise TechnicError(
                            f"At {math.degrees(th):.0f} degrees, {b.name} would have to stretch: {b.holes[0].name} to "
                            f"{h.name} goes from {d0:.2f} to {d1:.2f} holes. Its holes are not held the way the beam needs."
                        )
            for sv in self.sleeves:  # a block stays on its rod's line, between its ends
                rod = self.beams[sv.rod]
                a, b, x = pts[rod.holes[0].index], pts[rod.holes[1].index], pts[sv.at.index]
                u = (b - a) / rod.length
                off, t = float(u[0] * (x - a)[1] - u[1] * (x - a)[0]), float(u @ (x - a))
                if abs(off) > 1e-6:
                    raise TechnicError(
                        f"At {math.degrees(th):.0f} degrees, {sv.at.name} is {abs(off):.2f} holes off {rod.name}'s "
                        f"line, so the block there would leave the rod. Put {sv.at.name} on the rod's line."
                    )
                if not 0.5 <= t <= rod.length - 0.5:
                    raise TechnicError(
                        f"At {math.degrees(th):.0f} degrees, the block at {sv.at.name} slides into an end of "
                        f"{rod.name} ({t:.2f} holes along a rod of {rod.length}). Make the rod longer."
                    )
            for i in {sv.at.index for sv in self.sleeves}:  # a cross block holds its two rods square
                rods = [self.beams[sv.rod] for sv in self.sleeves if sv.at.index == i]
                if len(rods) == 2:
                    u, v = (pts[r.holes[1].index] - pts[r.holes[0].index] for r in rods)
                    cos = float(u @ v) / float(np.linalg.norm(u) * np.linalg.norm(v))
                    if abs(cos) > 1e-6:
                        raise TechnicError(
                            f"At {math.degrees(th):.0f} degrees, {rods[0].name} and {rods[1].name} cross at "
                            f"{math.degrees(math.acos(abs(cos))):.0f} degrees, but a cross block's holes are square to "
                            f"each other. Make the rods cross at a right angle."
                        )
            for q in self.pistons:
                g, pin = pts[q.guide.index], pts[q.pin.index]
                t = float((g - pin) @ np.array(self.points[q.guide.index].args[2:]))
                if not 0.0 < t < q.length:
                    raise TechnicError(
                        f"At {math.degrees(th):.0f} degrees, {q.name} slides out of {q.guide.name}: the guide is "
                        f"{t:.2f} holes along an axle of {q.length + 1} holes. Use a longer axle or move the guide."
                    )
            sweep.append(pts)
        sweep = np.array(sweep)
        # at a singular pose (a loop folded flat) the constraints lose rank: count at several poses, keep the least
        mobility, at = min(
            (self._mobility(bodies, joints, gear_joints, slides, sweep[k], sleeves), k)
            for k in range(0, len(sweep) - 1, max(1, len(sweep) // 7))
        )
        if mobility > 1:
            loose = self._loose_part(bodies, joints, gear_joints, slides, sweep[at], sleeves)
            raise TechnicError(
                f"The machine is floppy: it can move {mobility} ways but has one motor. {loose} can still move while "
                f"the motor holds still. Add a beam to make a triangle, or pin a loose end to the frame."
            )
        if mobility < 1:
            raise TechnicError(
                "The machine is locked: no part of it can move. Take a beam out (or keep it as a stand!)."
            )
        tight = self._tightest(sweep, angles)  # how it moves first: a stack of beams is no help to one that folds flat
        self._assign_layers(sweep[:: max(1, len(sweep) // 180)], bodies, body_of_beam, joints)
        self._compiled = _Compiled(bodies, body_of_beam, joints, gear_joints, ratios, sweep, angles, slides, sleeves)
        cuts = len(joints) + len(slides) + len(sleeves) - (len(bodies) - 1)
        self._compiled.report = {
            "name": self.name,
            "beams": len(self.beams),
            "bodies": len(bodies) - 1,
            "pins": len(joints) - len(self.axles) + len(self._inner_pins(self._compiled)),
            "loops": cuts,
            "gears": 2 * len(self.meshes),
            "pistons": len(self.pistons),
            "blocks": len({sv.at.index for sv in self.sleeves}),
            "ways_to_move": mobility,
            "tightest_angle_deg": tight,
            "steel_closure_rows": 5 * cuts,
        }
        return self._compiled

    def _bodies(self):
        """Rigid bodies: the frame (0) with every beam that only goes through frame holes, one per axle with every
        beam on it (or on its crank pins only, like a crank's web), one per piston, and one per other beam, except
        that beams pinned into a triangle (and every beam pinned to such a part at two holes) are one part: a triangle
        of beams cannot change shape."""
        bodies = [{"name": "frame", "beams": [], "axle": None}]
        for ax in self.axles:
            bodies.append({"name": ax.name, "beams": [], "axle": ax.index})
        body_of_beam = []
        for b in self.beams:
            on = [ax for ax in self.axles if ax.center in b.holes]
            arms = {self.points[h.index].args[0] for h in b.holes if self.points[h.index].kind == "arm"}
            if not on and len(arms) == 1 and all(self.points[h.index].kind == "arm" for h in b.holes):
                on = [self.axles[arms.pop()]]  # a crank's web from one crank pin to the next turns with the axle
            if len(on) > 1:
                raise TechnicError(
                    f"{b.name} goes through two axles ({on[0].name}, {on[1].name}), so they could not turn."
                )
            if on:
                k = 1 + on[0].index
            elif all(self.points[h.index].kind in ("pivot", "guide") for h in b.holes):
                k = 0  # held only by the frame: part of it
            else:
                bodies.append({"name": b.name, "beams": [], "axle": None})
                k = len(bodies) - 1
            bodies[k]["beams"].append(len(body_of_beam))
            body_of_beam.append(k)
        bodies, body_of_beam = self._merge_rigid(bodies, body_of_beam)
        for q, piston in enumerate(self.pistons):
            bodies.append({"name": piston.name, "beams": [], "axle": None, "piston": q})
        for i in dict.fromkeys(sv.at.index for sv in self.sleeves):  # one block per hole, on one rod or two
            bodies.append({"name": f"block_{self.points[i].name}", "beams": [], "axle": None, "block": i})
        return bodies, body_of_beam

    def _sleeve_edges(self, bodies, body_of_beam) -> list[tuple[int, int, int]]:
        """(rod's body, block's body, sleeve index) of every block on a rod."""
        block = {b["block"]: k for k, b in enumerate(bodies) if b.get("block") is not None}
        out = []
        for n, sv in enumerate(self.sleeves):
            rod_body = body_of_beam[sv.rod]
            if rod_body == 0:
                raise TechnicError(f"{self.beams[sv.rod].name} is held by the frame. Use kit.piston for a slide in it.")
            out.append((rod_body, block[sv.at.index], n))
        return out

    def _merge_rigid(self, bodies, body_of_beam):
        """Merge the one-beam bodies that make rigid triangles, then every body pinned to one at two holes."""
        first = 1 + len(self.axles)
        ref = self._positions(self._motor_angles(0.0))
        groups = {k: {k} for k in range(first, len(bodies))}  # body -> the bodies merged into it
        holes = {k: {h.index for j in bodies[k]["beams"] for h in self.beams[j].holes} for k in groups}

        def merge(keep, *others):
            for o in others:
                groups[keep] |= groups.pop(o)
                holes[keep] |= holes.pop(o)

        changed = True
        while changed:
            changed = False
            keys = sorted(groups)
            for a in keys:  # a body pinned to another at two holes moves with it
                for b in keys:
                    if a < b and a in groups and b in groups and _apart(ref, holes[a] & holes[b]):
                        merge(a, b)
                        changed = True
            keys = sorted(groups)
            for a, b, c in ((a, b, c) for a in keys for b in keys for c in keys if a < b < c):
                if not (a in groups and b in groups and c in groups):
                    continue
                ab, bc, ca = holes[a] & holes[b], holes[b] & holes[c], holes[c] & holes[a]
                if not (ab and bc and ca):
                    continue
                p, q, r = (ref[next(iter(x))] for x in (ab, bc, ca))
                u, v = q - p, r - p
                if len({next(iter(ab)), next(iter(bc)), next(iter(ca))}) == 3 and abs(u[0] * v[1] - u[1] * v[0]) > TOL:
                    merge(a, b, c)  # three parts pinned corner to corner: a triangle
                    changed = True
        new = bodies[:first]
        renumber = {k: k for k in range(first)}
        for k in sorted(groups):
            beams = sorted(j for g in groups[k] for j in bodies[g]["beams"])
            new.append({"name": "+".join(self.beams[j].name for j in beams), "beams": beams, "axle": None})
            for g in groups[k]:
                renumber[g] = len(new) - 1
        return new, [renumber[k] for k in body_of_beam]

    def _inner_only(self, comp) -> list[tuple[int, int, int]]:
        """(hole, body, body) of the pins inside rigid parts at holes where no joint draws a pin already."""
        joined = {i for i, _, _ in comp.joints}
        return [(i, k, k) for i, k in self._inner_pins(comp) if i not in joined]

    def _inner_pins(self, comp) -> list[tuple[int, int]]:
        """(hole, body) of every pin that joins two beams of one rigid part: drawn, but not a joint."""
        out = []
        for k, body in enumerate(comp.bodies):
            if k == 0 or body["axle"] is not None or len(body["beams"]) < 2:
                continue
            count = {}
            for j in body["beams"]:
                for h in self.beams[j].holes:
                    count[h.index] = count.get(h.index, 0) + 1
            out += [(i, k) for i, n in count.items() if n >= 2]
        return out

    def _joints(self, bodies, body_of_beam):
        """(hole index, parent body, child body) pins: frame-to-axle first, then every hole two bodies share."""
        joints = [(ax.center.index, 0, 1 + ax.index) for ax in self.axles]
        for i, p in enumerate(self.points):
            if p.kind in ("center", "guide"):
                continue
            members = sorted({body_of_beam[k] for k, b in enumerate(self.beams) if Hole(i, p.name) in b.holes} - {0})
            members = sorted(set(members) | {k for k, b in enumerate(bodies) if b.get("block") == i})
            if p.kind == "pivot":
                members = [0] + members
            elif p.kind == "arm":
                members = sorted(set(members) | {1 + p.args[0]})
            elif p.kind == "slide":
                members = sorted(
                    set(members)
                    | {
                        k
                        for k, b in enumerate(bodies)
                        if b.get("piston") is not None and self.pistons[b["piston"]].pin.index == i
                    }
                )
            for m in members[1:]:
                joints.append((i, members[0], m))
        gear_joints = [(1 + m.a[0].index, 1 + m.b[0].index) for m in self.meshes]
        return joints, gear_joints

    def _mobility(self, bodies, joints, gear_joints, slides, ref, sleeves=()) -> int:
        """3 per moving body minus the rank of the planar pin, slide and gear constraints at the pose ``ref``."""
        rows = self._constraint_rows(bodies, joints, gear_joints, slides, ref, sleeves)
        rank = np.linalg.matrix_rank(rows, tol=1e-9) if len(rows) else 0
        return 3 * (len(bodies) - 1) - int(rank)

    def _loose_part(self, bodies, joints, gear_joints, slides, ref, sleeves=()) -> str:
        """The part that moves most while the motor holds still, for the "floppy" message."""
        n = len(bodies) - 1
        hold = np.zeros(3 * n)
        hold[3 * self.motor_axle.index + 2] = 1.0  # the motor's axle is body 1 + its index
        rows = self._constraint_rows(bodies, joints, gear_joints, slides, ref, sleeves)
        a = np.vstack([rows, hold]) if len(rows) else hold[None]
        _, sv, vt = np.linalg.svd(a)
        rank = int((sv > 1e-9 * max(1.0, sv[0])).sum())
        free = vt[rank:]  # every way to move with the motor held
        motion = np.zeros(n)
        for k, body in enumerate(bodies[1:]):
            size = max(
                [
                    float(np.linalg.norm(ref[h.index] - self._body_center(body, ref)))
                    for j in body["beams"]
                    for h in self.beams[j].holes
                ]
                + [1.0]
            )
            v = free[:, 3 * k : 3 * k + 3]
            motion[k] = float((v[:, :2] ** 2).sum() + size**2 * (v[:, 2] ** 2).sum())
        body = bodies[1 + int(np.argmax(motion))]
        if body.get("piston") is not None:
            return self.pistons[body["piston"]].name
        if body.get("block") is not None:
            return f"the block at {self.points[body['block']].name}"
        if body["beams"]:
            return " and ".join(self.beams[j].name for j in body["beams"])
        return self.axles[body["axle"]].name

    def _constraint_rows(self, bodies, joints, gear_joints, slides, ref, sleeves=()) -> np.ndarray:
        """The planar velocity constraints (x, z, angle per moving body) of pins, slides, blocks and gear meshes."""
        n = n_ = len(bodies) - 1
        rows = []
        centers = [self._body_center(b, ref) for b in bodies]
        for i, a, b in joints:
            for k in range(2):  # the pin point, seen from body a and from body b, moves together in x and z
                row = np.zeros(3 * n)
                for body, sgn in ((a, 1.0), (b, -1.0)):
                    if body == 0:
                        continue
                    r = ref[i] - centers[body]
                    c = 3 * (body - 1)
                    row[c + k] = sgn
                    row[c + 2] = sgn * (-r[1] if k == 0 else r[0])
                rows.append(row)
        for b, q in slides:  # a piston keeps its angle and moves only along its guide
            ux, uz = self.points[self.pistons[q].guide.index].args[2:]
            for r in ([-uz, ux, 0.0], [0.0, 0.0, 1.0]):
                row = np.zeros(3 * n)
                row[3 * (b - 1) : 3 * b] = r
                rows.append(row)
        for rod_body, block, si in sleeves:  # a block keeps its rod's angle and moves only along the rod
            rod = self.beams[self.sleeves[si].rod]
            u = ref[rod.holes[1].index] - ref[rod.holes[0].index]
            u = u / float(np.linalg.norm(u))
            x = ref[self.sleeves[si].at.index]
            turn, across = np.zeros(3 * n_), np.zeros(3 * n_)
            for body, sgn in ((block, 1.0), (rod_body, -1.0)):
                c = 3 * (body - 1)
                r_ = x - centers[body]
                turn[c + 2] += sgn
                across[c] += sgn * -u[1]
                across[c + 1] += sgn * u[0]
                across[c + 2] += sgn * (u[1] * r_[1] + u[0] * r_[0])
            rows += [turn, across]
        ratios = self._axle_ratios()
        for a, b in gear_joints:  # one row per mesh: the two axle angles keep their ratio
            row = np.zeros(3 * n)
            row[3 * (b - 1) + 2] = 1.0
            row[3 * (a - 1) + 2] = -ratios[b - 1] / ratios[a - 1]
            rows.append(row)
        return np.array(rows).reshape(-1, 3 * n)

    def _body_center(self, body, pts) -> np.ndarray:
        if body.get("piston") is not None:
            return pts[self.pistons[body["piston"]].pin.index]
        if body.get("block") is not None:
            return pts[body["block"]]
        if body["axle"] is not None:
            return pts[self.axles[body["axle"]].center.index]
        if not body["beams"]:
            return np.zeros(2)
        return np.mean([pts[h.index] for k in body["beams"] for h in self.beams[k].holes], axis=0)

    def _tightest(self, sweep, angles) -> float:
        """The smallest angle [deg] between the two beams at any joined hole over the sweep (0: folded flat); raises
        TechnicError if two beams fold flat, where a loop could flip to its mirror image."""
        worst = 180.0
        for i, p in enumerate(self.points):
            if p.kind == "slide":  # a beam square to its sliding axle would jam it
                ia, _, ig, _ = p.args
                u = sweep[:, ia] - sweep[:, i]
                cos = np.abs(u @ np.array(self.points[ig].args[2:])) / np.linalg.norm(u, axis=1)
                worst = min(worst, 90.0 - float(np.degrees(np.arccos(np.clip(cos, 0.0, 1.0))).max()))
                continue
            if p.kind != "join":
                continue
            ia, _, ib, _ = p.args
            u, v = sweep[:, ia] - sweep[:, i], sweep[:, ib] - sweep[:, i]
            cos = np.einsum("nk,nk->n", u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
            ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
            fold = np.minimum(ang, 180.0 - ang)
            k = int(np.argmin(fold))
            if fold[k] < FLAT_DEG:
                raise TechnicError(
                    f"At {math.degrees(angles[k]):.0f} degrees, the beams at {p.name} fold flat: they line up in "
                    f"one straight line, and from there the machine could go either way. Make the crank shorter or "
                    f"change a beam's length."
                )
            worst = min(worst, float(fold[k]))
        return worst

    def _assign_layers(self, sweep, bodies, body_of_beam, joints):
        """Stack the beams in layers so that no two parts pass through each other while the motor turns. Nothing
        collides in the simulation, so this is what makes the machine one that real parts can build: beams, pins,
        axles and gears are checked in 3D over the turn (see ``_Clearance``). A greedy colouring of crossing beams is
        the start; a search then moves beams between layers until nothing clashes, and an error names two parts that
        clash on every layering it tries."""
        self._greedy_layers(sweep[::3], body_of_beam)
        clear = _Clearance(self, sweep, bodies, body_of_beam, joints)
        clear.solve()
        self._clearance = clear

    def clashes(self) -> list[tuple[str, str, float]]:
        """Every two parts that pass through each other while the motor turns, with how far [mm]: empty for every kit
        that builds, since the kit stacks the beams so that none do (and says so when it cannot)."""
        self._compile()
        return self._clearance.report()

    def _derive_layers(self, body_of_beam):
        """Pistons in front of every beam on their pin; a frame beam with pistons through it in their layer."""
        for q in self.pistons:
            q.layer = 1 + max((b.layer for b in self.beams if q.pin in b.holes), default=-1)
        for k in range(len(self.beams)):
            if body_of_beam[k] == 0:
                on = [q for q in self.pistons if q.guide in self.beams[k].holes]
                if on:
                    layer = max(q.layer for q in on)
                    for q in on:
                        q.layer = layer
                    self.beams[k].layer = layer

    def _greedy_layers(self, sweep, body_of_beam):
        """Two beams through one hole, or two whose centre lines cross while the motor turns, in different layers
        (greedy colouring, most crowded beam first)."""
        nb = len(self.beams)
        clash = [set() for _ in range(nb)]
        moving = [k for k in range(nb) if body_of_beam[k] != 0]
        for i in moving:
            for j in (j for j in moving if j > i):
                bi, bj = self.beams[i], self.beams[j]
                if bi.face != bj.face:  # the frame is between them
                    continue
                share = {h.index for h in bi.holes} & {h.index for h in bj.holes}
                if share or any(_segments_cross(*_beam_ends(bi, pts), *_beam_ends(bj, pts)) for pts in sweep):
                    clash[i].add(j)
                    clash[j].add(i)
        placed = set()
        # a walker's axle runs through both faces, so its cranks sit right next to the frame, where it is shortest
        first = {k for k in moving if self.feet and body_of_beam[k] <= len(self.axles)}
        for i in sorted(moving, key=lambda k: (k not in first, -len(clash[k]))):
            taken = {self.beams[j].layer for j in clash[i] & placed}
            layer = 0
            while layer in taken:
                layer += 1
            self.beams[i].layer = layer
            placed.add(i)
        for k in range(nb):
            if body_of_beam[k] == 0:
                self.beams[k].layer = 0
        self._derive_layers(body_of_beam)

    def _guide_supports(self, ref) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
        """How a frame beam that axles slide through is held. It lies flat, its holes along the axles, in front of the
        frame, so a frame pin cannot hold it. Instead, at each end: a post's top hole takes an axle running from the
        frame to the beam, a cross block on that axle turns its pin hole along the slide, and a 2-hole pin goes from
        the block into the beam's hole, as on a real build. Returns (beam, beam hole, block pin hole, post top), in
        holes, for the end holes of every such beam that no sliding axle goes through."""
        out = []
        for k, b in enumerate(self.beams):
            guides = [h for h in b.holes if self.points[h.index].kind == "guide"]
            if not guides:
                continue
            u = np.array(self.points[guides[0].index].args[2:])
            p, q = _beam_ends(b, ref)
            d = (q - p) / float(np.linalg.norm(q - p))
            if abs(float(d @ u)) > TOL:
                continue  # a beam along its axles is held by its pins
            taken = {tuple(np.round(ref[h.index]).astype(int)) for h in guides}
            holes = [p + t * d for t in range(round(float(np.linalg.norm(q - p))) + 1)]
            free = [h for h in holes if tuple(np.round(h).astype(int)) not in taken]
            ends = []
            for hole, out_dir in ((free[0], -1), (free[-1], 1)) if free else ():
                for sign in (out_dir, -out_dir):  # the block's axle hole one hole along the beam, outward if it can
                    post = hole - u + sign * d
                    if tuple(np.round(post + u).astype(int)) not in taken:  # not under a sliding axle
                        ends.append((k, hole, hole - u, post))
                        break
            if not ends:
                raise TechnicError(
                    f"{b.name} lies flat, its holes along the sliding axles, so it needs a support under an end hole "
                    f"that no axle slides through, beside one that none does either. Make it a hole longer."
                )
            out += ends[:1] if len(free) == 1 else ends
        return out

    @staticmethod
    def _support_axle(y, frame_y) -> tuple[float, float, int]:
        """(front, back [m], holes) of a support's axle: flush with the front of the cross block at depth ``y``, the
        shortest real axle through both layers a frame post can be in (its beams overlap front and back)."""
        need = round((frame_y - y) / LAYER) + 2
        holes = min((n for n in AXLE_PARTS if n >= need), default=None)
        if holes is None:
            raise TechnicError(
                f"A support axle from the frame to a flat beam would be {need} holes long, but the longest axle is "
                f"{max(AXLE_PARTS)} holes. Use fewer layers in front of the frame."
            )
        return y - 0.5 * LAYER, y - 0.5 * LAYER + holes * LAYER, holes

    def _on_flat_guide_beam(self, i, ref) -> bool:
        """A frame hole on a beam held by :meth:`_guide_supports`: no post or frame pin of its own."""
        flat = {k for k, *_ in self._guide_supports(ref)}
        return any(Hole(i, self.points[i].name) in self.beams[k].holes for k in flat)

    def _frame_depth(self) -> float:
        """The y [m] of the frame's front plate: behind every layer, or close behind a walker's legs so that its axles
        are real lengths."""
        if self.feet:
            return LAYER
        return (1 + max([b.layer for b in self.beams] + [q.layer for q in self.pistons], default=0) + 0.5) * LAYER

    def _front_frame_y(self) -> float:
        """The y [m] of the front frame's bar: a layer in front of the front-most beam or piston."""
        layers = [b.layer for b in self.beams if not b.face] + [q.layer for q in self.pistons]
        return -(1 + max(layers, default=0)) * LAYER

    def _front_pivots(self) -> list[int]:
        return [i for i, p in enumerate(self.points) if p.front]

    def _axle_extent(self, bodies, ax, frame_y) -> tuple[float, float, int]:
        """(front, back [m], holes) of an axle as a real part: flush with the front of the front-most beam (or gear) on
        it, as long as the shortest real axle that reaches the back of every beam on it (or the frame), so a real
        axle a little longer than needed reaches past the back."""
        front = self._axle_fronts(bodies)[0][ax.index]
        need = max(1, round((self._axle_back(_Bodies(bodies), ax, frame_y) - front) / LAYER))
        holes = min((n for n in AXLE_PARTS if n >= need), default=need)
        return front, front + holes * LAYER, holes

    def _y(self, part) -> float:
        """The y [m] of a beam or piston: front layers step toward the viewer (-y) from y = 0; back layers step
        away from the back frame plate as far as the front ones are from the front plate."""
        if part.face == 0:
            return -part.layer * LAYER
        return 2.0 * self._frame_y + WALKER_GAP + part.layer * LAYER

    def _walker_loads(self, ref):
        """World centres [m] of a walker's motor and battery box: the motor between the plates on its axle, the
        battery box hanging under it."""
        motor_c = self.world(ref[self.motor_axle.center.index], self._frame_y + 0.5 * WALKER_GAP)
        drop = 1.5 * HOLE + 0.5 * BATTERY_SIZE[2] + 0.001
        return motor_c, motor_c - np.array([0.0, 0.0, drop])

    def _axle_back(self, comp, ax, frame_y) -> float:
        """The y [m] an axle reaches at its back: the frame plate, or past it to a crank on the back."""
        back = [self._y(self.beams[k]) for k in self._on_axle(comp.bodies, ax) if self.beams[k].face]
        return max([frame_y] + [y + 0.5 * LAYER for y in back])

    def _plates(self) -> list[float]:
        """The y [m] of the frame's plates: one, or a front and a back plate with the motor between them."""
        if any(b.face for b in self.beams) or self.feet:
            return [self._frame_y, self._frame_y + WALKER_GAP]
        return [self._frame_y]

    # ------------------------------------------------------------------------------------------------ Newton
    def build(
        self,
        builder,
        motor_ke: float = 2.0,
        motor_kd: float = 0.02,
        effort_limit: float = 0.5,
        parts=None,
        attach=None,
    ) -> Built:
        """Add the machine to ``builder`` (a ``newton.ModelBuilder`` with z up) and return what the examples need.

        A machine with feet (:meth:`foot`) walks: its frame is free, not welded, and carries the motor and a battery
        box; it starts with its lowest foot on the floor (z = 0), so the example adds a ground plane there, in collision
        group -1. Only the feet touch anything: spheres of FOOT_RADIUS at the foot holes, each in a group of its own.

        The motor is a PD drive on the motor axle's joint (``motor_ke`` [N m/rad], ``motor_kd`` [N m s/rad], torque
        limit ``effort_limit`` [N m], about a LEGO motor's stall torque); geared axles mimic it. ``parts``, an LDraw
        library folder (common/ldraw.py), draws the machine with real Technic parts; without it, with simple shapes.
        The shapes are only drawn: they have no mass and touch nothing, so the physics is the same either way.

        ``attach(builder, frame_body, frame_centre)`` adds more to the machine's articulation (a trailer on its frame):
        it is called after the machine's tree joints and before its loop-closing pins, adds bodies and tree joints, and
        returns the joints, which must hang from the machine's bodies (Steel closes loops only inside one
        articulation, and Newton's articulations are runs of joints)."""
        import newton
        import warp as wp

        comp = self._compile()
        ref = comp.sweep[0]
        walks = bool(self.feet)
        frame_y = self._frame_depth()
        self._frame_y = frame_y
        if walks:  # stand on the floor: the lowest foot at the build pose touches z = 0
            low = min(float(ref[f.index][1]) for f in self.feet)
            self.origin = self.origin.copy()
            self.origin[2] = FOOT_RADIUS - low * HOLE

        mass_props = [None] + [self._mass(body, ref) for body in comp.bodies[1:]]
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        ids, centers = [], []
        for k, body in enumerate(comp.bodies):
            if k == 0 and walks:  # the frame carries the motor and the battery box, between its plates
                motor_c, battery_c = self._walker_loads(ref)
                m = MOTOR_MASS + BATTERY_MASS
                c = (MOTOR_MASS * motor_c + BATTERY_MASS * battery_c) / m
                sx, sy, sz = BATTERY_SIZE
                inertia = np.diag([sy * sy + sz * sz, sx * sx + sz * sz, sx * sx + sy * sy]) * BATTERY_MASS / 12.0
                for mi, ci in ((MOTOR_MASS, motor_c), (BATTERY_MASS, battery_c)):
                    d = ci - c
                    inertia += mi * (float(d @ d) * np.eye(3) - np.outer(d, d))
                bid = builder.add_link(
                    xform=wp.transform(wp.vec3(*c), wp.quat_identity()),
                    mass=m,
                    inertia=wp.mat33(*inertia.ravel()),
                    com=wp.vec3(0.0, 0.0, 0.0),
                    lock_inertia=True,
                    label=f"{self.name}_frame",
                )
            elif k == 0:
                c = self.world(np.zeros(2), frame_y)
                bid = builder.add_link(
                    xform=wp.transform(wp.vec3(*c), wp.quat_identity()), mass=0.0, label=f"{self.name}_frame"
                )
            else:
                m, c, inertia = mass_props[k]
                bid = builder.add_link(
                    xform=wp.transform(wp.vec3(*c), wp.quat_identity()),
                    mass=float(m),
                    inertia=wp.mat33(*inertia.ravel()),
                    com=wp.vec3(0.0, 0.0, 0.0),
                    lock_inertia=True,
                    label=f"{self.name}_{body['name']}",
                )
            ids.append(bid)
            centers.append(c)
        if parts is not None:
            self._add_real_parts(builder, ids, centers, comp, ref, frame_y, cfg, parts)
        else:
            self._add_shapes(builder, ids, centers, comp, ref, frame_y, cfg)
        feet = []
        foot_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0, mu=FOOT_MU, has_particle_collision=False, is_visible=parts is None
        )
        for n, f in enumerate(self.feet):  # a sphere at the foot hole, on the first moving beam through it
            foot_cfg.collision_group = 2 + n  # a group of its own: it touches the floor (group -1), not other feet
            k = next(k for k, b in enumerate(self.beams) if f in b.holes and comp.body_of_beam[k] != 0)
            body = comp.body_of_beam[k]
            at = self.world(ref[f.index], self._y(self.beams[k]))
            builder.add_shape_sphere(
                ids[body],
                xform=wp.transform(wp.vec3(*(at - centers[body])), wp.quat_identity()),
                radius=FOOT_RADIUS,
                cfg=foot_cfg,
                color=wp.vec3(*COLORS["black"]),
            )
            feet.append((body, at - centers[body]))

        def anchor(i):
            return self.world(ref[i], 0.0)

        tree_joints, jid = [], []
        if walks:
            root = builder.add_joint_free(
                child=ids[0],
                parent_xform=wp.transform(wp.vec3(*centers[0]), wp.quat_identity()),
                label=f"{self.name}_frame_free",
            )
        else:
            root = builder.add_joint_fixed(
                parent=-1,
                child=ids[0],
                parent_xform=wp.transform(wp.vec3(*centers[0]), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                label=f"{self.name}_frame_weld",
            )
        tree_joints.append(root)
        parent_of = {0: -1}
        piston_joints = []
        for b, q in comp.slides:  # the axle slides through its guide: a tree joint (Steel closes no sliding loop)
            piston = self.pistons[q]
            ux, uz = self.points[piston.guide.index].args[2:]
            x = anchor(piston.pin.index)
            k = builder.add_joint_prismatic(
                parent=ids[0],
                child=ids[b],
                parent_xform=wp.transform(wp.vec3(*(x - centers[0])), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*(x - centers[b])), wp.quat_identity()),
                axis=wp.vec3(ux, 0.0, uz),
                target_ke=0.0,
                target_kd=0.0,
                actuator_mode=newton.JointTargetMode.NONE,
                armature=0.0,
                damping=0.0,
                friction=0.0,
                label=f"{self.name}_{piston.name}_slide",
                collision_filter_parent=True,
            )
            tree_joints.append(k)
            piston_joints.append(k)
            parent_of[b] = 0
        order = self._tree(comp)
        in_order = {ji for kind, ji in order if kind == "pin"}
        motor_body = 1 + self.motor_axle.index
        sleeve_joints = []
        for item in [*order, None, *(("pin", j) for j in range(len(comp.joints)) if j not in in_order)]:
            if item is None:  # between the tree and the loops
                if attach is not None:
                    tree_joints += list(attach(builder, ids[0], np.array(centers[0])))
                continue
            kind, ji = item
            if kind == "block":  # the block slides along its rod: a tree joint, from whichever the tree reached first
                rod_body, block, si = comp.sleeves[ji]
                a, b = (rod_body, block) if parent_of.get(rod_body) is not None else (block, rod_body)
                rod = self.beams[self.sleeves[si].rod]
                u = ref[rod.holes[1].index] - ref[rod.holes[0].index]
                u = u / float(np.linalg.norm(u))
                x = anchor(self.sleeves[si].at.index)
                k = builder.add_joint_prismatic(
                    parent=ids[a],
                    child=ids[b],
                    parent_xform=wp.transform(wp.vec3(*(x - centers[a])), wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(*(x - centers[b])), wp.quat_identity()),
                    axis=wp.vec3(float(u[0]), 0.0, float(u[1])),
                    target_ke=0.0,
                    target_kd=0.0,
                    actuator_mode=newton.JointTargetMode.NONE,
                    armature=0.0,
                    damping=0.0,
                    friction=0.0,
                    label=f"{self.name}_{self.sleeves[si].name}_slide",
                    collision_filter_parent=True,
                )
                tree_joints.append(k)
                sleeve_joints.append(k)
                parent_of[b] = a
                continue
            i, a, b = comp.joints[ji]
            in_tree = ji in in_order
            if in_tree and parent_of.get(b) is not None and parent_of.get(a) is None:
                a, b = b, a  # the tree reaches a through b: b is the parent
            x = anchor(i)
            driven = in_tree and b == motor_body and a == 0
            k = builder.add_joint_revolute(
                parent=ids[a],
                child=ids[b],
                parent_xform=wp.transform(wp.vec3(*(x - centers[a])), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*(x - centers[b])), wp.quat_identity()),
                axis=wp.vec3(*AXIS),
                target_ke=motor_ke if driven else 0.0,
                target_kd=motor_kd if driven else 0.0,
                effort_limit=effort_limit if driven else None,
                actuator_mode=newton.JointTargetMode.POSITION_VELOCITY if driven else newton.JointTargetMode.NONE,
                armature=0.0,
                damping=0.0,
                friction=0.0,
                label=f"{self.name}_{self.points[i].name}_{comp.bodies[a]['name']}_{comp.bodies[b]['name']}"
                + ("" if in_tree else "_loop"),
                collision_filter_parent=True,
            )
            jid.append((ji, k, in_tree))
            if in_tree:
                tree_joints.append(k)
                parent_of[b] = a
        builder.add_articulation(tree_joints, label=self.name)
        joint_of = {ji: k for ji, k, _ in jid}
        axle_joint = [joint_of[ax.index] for ax in self.axles]  # the first joints are frame-to-axle, in axle order
        motor_joint = axle_joint[self.motor_axle.index]
        for ax, r in zip(self.axles, comp.ratios, strict=True):
            if ax is not self.motor_axle:
                builder.set_joint_mimic(axle_joint[ax.index], motor_joint, coeffs=(0.0, float(r)))
        loops = [(comp.joints[ji], k) for ji, k, t in jid if not t]
        return Built(
            kit=self,
            body_ids=ids,
            body_centers=np.array(centers),
            motor_joint=motor_joint,
            axle_joints=axle_joint,
            axle_ratios=list(comp.ratios),
            loop_joints=[k for _, k in loops],
            loop_anchors=[(self.world(ref[i], 0.0), ids[a], ids[b]) for (i, a, b), _ in loops],
            piston_joints=piston_joints,
            sleeve_joints=sleeve_joints,
            report=comp.report,
            free=walks,
            feet=feet,
        )

    def _tree(self, comp) -> list[tuple[str, int]]:
        """A spanning tree from the frame, in order: ("pin", joint index) and ("block", sleeve edge index) items,
        frame-to-axle joints first, then breadth first. A block's slide on its rod is always in the tree (Steel closes
        loops with pins only): reaching a rod or a block reaches what slides with it straight away."""
        n = len(comp.bodies)
        order = [("pin", k) for k in range(len(self.axles))]
        reached = {0} | {1 + ax.index for ax in self.axles} | {b for b, _ in comp.slides}
        used = set()

        def reach(body, out):
            stack = [body]
            while stack:
                k = stack.pop()
                for e, (rb, bb, _) in enumerate(comp.sleeves):
                    if e in used or k not in (rb, bb):
                        continue
                    other = bb if k == rb else rb
                    if other in reached:
                        raise TechnicError(
                            f"{comp.bodies[other]['name']} slides on two ways into one loop: a loop of blocks "
                            f"needs a pin in it, since Steel closes a loop at a pin."
                        )
                    used.add(e)
                    order.append(("block", e))
                    reached.add(other)
                    out.append(other)
                    stack.append(other)

        frontier = sorted(reached)
        for body in list(frontier):
            reach(body, frontier)
        while frontier:
            nxt = []
            for body in frontier:
                for ji, (_, a, b) in enumerate(comp.joints):
                    if ("pin", ji) in order:
                        continue
                    if a == body and b not in reached:
                        other = b
                    elif b == body and a not in reached:
                        other = a
                    else:
                        continue
                    order.append(("pin", ji))
                    reached.add(other)
                    nxt.append(other)
                    reach(other, nxt)
            frontier = nxt
        if len(reached) != n:
            loose = [comp.bodies[k]["name"] for k in range(n) if k not in reached]
            raise TechnicError(f"{', '.join(loose)} is not connected to the frame. Pin it to something.")
        return order

    def _mass(self, body, ref):
        """Mass [kg], centre of mass [m, world] and inertia [kg m^2, world-aligned, about the COM] of one body."""
        parts = []  # (mass, centre, inertia about own centre)
        y = 0.0
        for k in body["beams"]:
            b = self.beams[k]
            p, q = _beam_ends(b, ref)
            y = self._y(b)
            pw, qw = self.world(p, y), self.world(q, y)
            length = float(np.linalg.norm(qw - pw)) + BEAM
            m = ABS_DENSITY * BEAM_FILL * BEAM * BEAM * length
            if b.rod:  # an axle, and an axle with a pin hole at each end
                m = AXLE_MASS * max(b.length - 1, 0) + 2 * CONNECTOR_MASS  # as drawn: two end pieces, an axle
            d = (qw - pw) / max(float(np.linalg.norm(qw - pw)), 1e-12)
            i_axis = m * BEAM * BEAM / 6.0
            i_perp = m * (length * length + BEAM * BEAM) / 12.0
            inertia = i_perp * (np.eye(3) - np.outer(d, d)) + i_axis * np.outer(d, d)
            parts.append((m, 0.5 * (pw + qw), inertia))
        if body["axle"] is not None:
            ax = self.axles[body["axle"]]
            c = self.world(ref[ax.center.index], 0.0)
            m = 0.0005  # [kg] the axle
            parts.append((m, c, np.diag([m * 1e-4, m * 1e-6, m * 1e-4])))
            for t in ax.gears:
                m, r = GEAR_MASS[t], 0.5e-3 * t
                parts.append((m, c, np.diag([0.25 * m * r * r, 0.5 * m * r * r, 0.25 * m * r * r])))
        if body.get("piston") is not None:
            q = self.pistons[body["piston"]]
            u = np.array(self.points[q.guide.index].args[2:])
            y = self._y(q)
            pin = self.world(ref[q.pin.index], y)
            top = self.world(ref[q.pin.index] + q.length * u, y)
            m = AXLE_MASS * (q.length + 1)
            d = (top - pin) / float(np.linalg.norm(top - pin))
            length = float(np.linalg.norm(top - pin))
            inertia = m * length * length / 12.0 * (np.eye(3) - np.outer(d, d))
            parts.append((m, 0.5 * (pin + top), inertia + np.eye(3) * m * AXLE_RADIUS**2 / 2.0))
            parts.append((CONNECTOR_MASS, pin, np.eye(3) * CONNECTOR_MASS * BEAM * BEAM / 6.0))
        if body.get("block") is not None:  # a pin with a cross hole, or a cross block, at its rods' depth
            at = self.world(ref[body["block"]], self._block_y(body["block"]))
            parts.append((CONNECTOR_MASS, at, np.eye(3) * CONNECTOR_MASS * BEAM * BEAM / 6.0))
        mass = sum(p[0] for p in parts)
        com = sum(p[0] * p[1] for p in parts) / mass
        inertia = np.zeros((3, 3))
        for m, c, i in parts:
            r = c - com
            inertia += i + m * (float(r @ r) * np.eye(3) - np.outer(r, r))
        return mass, com, inertia

    def _block_rods(self, i) -> list[Beam]:
        return [self.beams[sv.rod] for sv in self.sleeves if sv.at.index == i]

    def _block_y(self, i) -> float:
        """The y [m] of the block at hole ``i``: between its rods' layers."""
        ys = [self._y(rod) for rod in self._block_rods(i)]
        return 0.5 * (min(ys) + max(ys))

    def _pin_span(self, i, a, b, comp, frame_y):
        """The y range [m] a pin at hole ``i`` between bodies ``a`` and ``b`` spans: across the layers it joins, and
        back to the frame for a pin in the frame."""
        on = [
            self.beams[k]
            for k in range(len(self.beams))
            if comp.body_of_beam[k] in (a, b) and Hole(i, self.points[i].name) in self.beams[k].holes
        ]
        on += [q for q in self.pistons if q.pin.index == i]
        on += self._block_rods(i)  # a block's pin reaches up to its rod
        ys = [self._y(o) for o in on] or [0.0]
        lo, hi = min(ys), max(ys)
        if a == 0:  # a pin in the frame reaches its plate
            if self.points[i].front:
                lo = self._front_frame_y()
            elif any(o.face for o in on):
                lo = self._plates()[-1]
            else:
                hi = frame_y
        return lo, hi

    def _gear_planes(self, comp) -> dict:
        """Per axle, the y [m] of its front end: flush with the front of the front-most beam on it, or of its gear
        when no beam is on it."""
        return self._axle_fronts(comp.bodies)[0]

    def _gear_centres(self, comp) -> dict:
        """Per axle with gears, the y [m] of its gears' middle: in the layer behind every beam on the axle, between
        them and the frame, as on a real gearbox; gears that mesh share one layer, the furthest back of theirs."""
        return self._axle_fronts(comp.bodies)[1]

    def _on_axle(self, bodies, ax) -> list:
        """The beams the axle goes through: those with a hole on it. A crank's web from one crank pin to the next turns
        with the axle but does not hold it, so the axle can stop short of it, as on a real crankshaft."""
        return [k for k in bodies[1 + ax.index]["beams"] if ax.center in self.beams[k].holes]

    def _axle_fronts(self, bodies) -> tuple[dict, dict]:
        front, gear = {}, {}
        on = {
            ax.index: [self.beams[k].layer for k in self._on_axle(bodies, ax) if self.beams[k].face == 0]
            for ax in self.axles
        }
        for ax in self.axles:
            gear[ax.index] = -(min(on[ax.index], default=0) - 1) * LAYER
        for _ in self.meshes:  # one layer along every chain of meshes
            for m in self.meshes:
                i, j = m.a[0].index, m.b[0].index
                gear[i] = gear[j] = max(gear[i], gear[j])
        for ax in self.axles:
            if on[ax.index]:
                front[ax.index] = -max(on[ax.index]) * LAYER - 0.5 * LAYER
            else:
                front[ax.index] = gear[ax.index] - 0.5 * LAYER
        return front, {k: v for k, v in gear.items() if self.axles[k].gears}

    def _add_shapes(self, builder, ids, centers, comp, ref, frame_y, cfg):
        import warp as wp

        def put(body, kind, pos, quat=(0.0, 0.0, 0.0, 1.0), color=COLORS["light_grey"], **size):
            xf = wp.transform(wp.vec3(*(np.asarray(pos) - centers[body])), wp.quat(*quat))
            getattr(builder, f"add_shape_{kind}")(ids[body], xform=xf, cfg=cfg, color=wp.vec3(*color), **size)

        q_y = _quat_z_to(AXIS)  # local z (a cylinder's axis) along the pins
        # beams: a capsule from end hole to end hole has the rounded ends of a real beam
        for k, b in enumerate(self.beams):
            body = comp.body_of_beam[k]
            p, q = _beam_ends(b, ref)
            y = self._y(b)
            pw, qw = self.world(p, y), self.world(q, y)
            if b.rod:  # an axle, with a pin hole at each end
                put(
                    body,
                    "cylinder",
                    0.5 * (pw + qw),
                    _quat_z_to(qw - pw),
                    b.color,
                    radius=AXLE_RADIUS,
                    half_height=0.5 * float(np.linalg.norm(qw - pw)),
                )
                for end in (pw, qw):
                    put(body, "box", end, color=b.color, hx=0.45 * BEAM, hy=0.45 * BEAM, hz=0.45 * BEAM)
                continue
            put(
                body,
                "capsule",
                0.5 * (pw + qw),
                _quat_z_to(qw - pw),
                b.color,
                radius=0.5 * BEAM,
                half_height=0.5 * float(np.linalg.norm(qw - pw)),
            )
        # pins: one through every joined hole, across the layers it joins
        for i, a, bb in comp.joints + self._inner_only(comp):
            if self.points[i].kind == "center":
                continue
            lo, hi = self._pin_span(i, a, bb, comp, frame_y)
            c = self.world(ref[i], 0.5 * (lo + hi))
            color = COLORS["tan"] if a != 0 else COLORS["blue"]
            put(bb, "cylinder", c, q_y, color, radius=PIN_RADIUS, half_height=0.5 * (hi - lo) + 0.45 * BEAM)
        # axles, gears and the motor
        front = self._gear_planes(comp)
        for ax in self.axles:
            body = 1 + ax.index
            lo, hi = front[ax.index], self._axle_back(comp, ax, frame_y)
            c = self.world(ref[ax.center.index], 0.5 * (lo + hi))
            put(
                body,
                "cylinder",
                c,
                q_y,
                COLORS["red"] if ax is self.motor_axle else COLORS["light_grey"],
                radius=AXLE_RADIUS,
                half_height=0.5 * (hi - lo),
            )
            for t in ax.gears:
                g = self.world(ref[ax.center.index], self._gear_centres(comp)[ax.index])
                put(
                    body,
                    "cylinder",
                    g,
                    q_y,
                    COLORS["tan"] if t < 24 else COLORS["light_grey"],
                    radius=0.5e-3 * t + 0.6e-3,
                    half_height=0.45 * BEAM * 0.5,
                )
            if ax is self.motor_axle and self.feet:  # the motor between the plates, the battery box under it
                motor_c, battery_c = self._walker_loads(ref)
                put(0, "box", motor_c, color=COLORS["dark_grey"], hx=1.5 * HOLE, hy=3.0 * LAYER, hz=1.5 * HOLE)
                hx, hy, hz = (0.5 * v for v in BATTERY_SIZE)
                put(0, "box", battery_c, color=COLORS["light_grey"], hx=hx, hy=hy, hz=hz)
            elif ax is self.motor_axle:
                m = self.world(ref[ax.center.index], frame_y + 1.6 * LAYER)
                put(0, "box", m, color=COLORS["dark_grey"], hx=1.5 * HOLE, hy=1.2 * LAYER, hz=1.5 * HOLE)
        for b, q in comp.slides:
            piston = self.pistons[q]
            u = np.array(self.points[piston.guide.index].args[2:])
            y = self._y(piston)
            side = self.points[piston.pin.index].args[3] * np.array([u[1], -u[0]])
            at = ref[piston.pin.index] - side  # the axle's line, beside the pin when a cross block holds it
            pin, top = self.world(at, y), self.world(at + piston.length * u, y)
            put(
                b,
                "cylinder",
                0.5 * (pin + top),
                _quat_z_to(top - pin),
                piston.color,
                radius=AXLE_RADIUS,
                half_height=0.5 * float(np.linalg.norm(top - pin)),
            )
            block = self.world(at + 0.5 * side, y)
            put(
                b,
                "box",
                block,
                color=COLORS["yellow"],
                hx=0.45 * BEAM + 0.5 * abs(side[0]) * HOLE,
                hy=0.5 * BEAM,
                hz=0.6 * BEAM,
            )
        for k, body in enumerate(comp.bodies):  # blocks: a yellow block on its rod (or across its two rods)
            if body.get("block") is not None:
                i = body["block"]
                ys = [self._y(rod) for rod in self._block_rods(i)]
                put(
                    k,
                    "box",
                    self.world(ref[i], 0.5 * (min(ys) + max(ys))),
                    color=COLORS["yellow"],
                    hx=0.5 * BEAM,
                    hy=0.5 * (max(ys) - min(ys)) + 0.5 * BEAM,
                    hz=0.5 * BEAM,
                )
        # the frame: a grey beam under everything and a post up to every pivot, guide and axle
        fixed = [i for i, p in enumerate(self.points) if p.kind in ("pivot", "center", "guide")]
        if self.feet:  # a walker's frame: two plates, a beam along the lowest frame holes and posts up from it
            low = min(float(ref[i][1]) for i in fixed)
            xs = [ref[i][0] for i in fixed]
            for y in self._plates():
                put(
                    0,
                    "box",
                    self.world(np.array([0.5 * (min(xs) + max(xs)), low]), y),
                    color=COLORS["light_grey"],
                    hx=0.5 * (max(xs) - min(xs)) * HOLE + 0.5 * BEAM,
                    hy=0.5 * BEAM,
                    hz=0.5 * BEAM,
                )
                for i in fixed:
                    if ref[i][1] - low > 0.5:
                        pw, qw = self.world(np.array([ref[i][0], low]), y), self.world(ref[i], y)
                        put(
                            0,
                            "capsule",
                            0.5 * (pw + qw),
                            _quat_z_to(qw - pw),
                            COLORS["light_grey"],
                            radius=0.5 * BEAM,
                            half_height=0.5 * float(np.linalg.norm(qw - pw)),
                        )
            return
        low = float(comp.sweep[..., 1].min()) - 1.5
        xs = [ref[i][0] for i in fixed]
        x0, x1 = min(xs) - 1.0, max(xs) + 1.0
        put(
            0,
            "box",
            self.world(np.array([0.5 * (x0 + x1), low]), frame_y),
            color=COLORS["light_grey"],
            hx=0.5 * (x1 - x0) * HOLE + 0.5 * BEAM,
            hy=0.5 * BEAM,
            hz=0.5 * BEAM,
        )
        supports = self._guide_supports(ref)
        posts = [
            ref[i].copy()
            for i in fixed
            if self.points[i].kind != "guide" and not self.points[i].front and not self._on_flat_guide_beam(i, ref)
        ]
        for k, hole, block, post in supports:  # see _guide_supports: axle, cross block and pin up into the beam
            y = self._y(self.beams[k])
            posts.append(post)
            pw, qw = (self.world(post, v) for v in self._support_axle(y, frame_y)[:2])
            put(
                0,
                "cylinder",
                0.5 * (pw + qw),
                _quat_z_to(qw - pw),
                COLORS["light_grey"],
                radius=AXLE_RADIUS,
                half_height=0.5 * float(np.linalg.norm(qw - pw)),
            )
            put(
                0,
                "box",
                self.world(0.5 * (post + block), y),
                color=COLORS["yellow"],
                hx=0.5 * BEAM + 0.5 * abs(block[0] - post[0]) * HOLE,
                hy=0.5 * BEAM,
                hz=0.5 * BEAM + 0.5 * abs(block[1] - post[1]) * HOLE,
            )
            pw, qw = self.world(block, y), self.world(hole, y)
            put(
                0,
                "cylinder",
                0.5 * (pw + qw),
                _quat_z_to(qw - pw),
                COLORS["black"],
                radius=PIN_RADIUS,
                half_height=0.5 * float(np.linalg.norm(qw - pw)),
            )
        for top in posts:
            bottom = np.array([top[0], low])
            pw, qw = self.world(bottom, frame_y), self.world(top, frame_y)
            if float(np.linalg.norm(qw - pw)) > 1e-9:
                put(
                    0,
                    "capsule",
                    0.5 * (pw + qw),
                    _quat_z_to(qw - pw),
                    COLORS["light_grey"],
                    radius=0.5 * BEAM,
                    half_height=0.5 * float(np.linalg.norm(qw - pw)),
                )
        if self._front_pivots():  # the front frame: a bar along the bottom, posts up to its pins, ties back
            fy = self._front_frame_y()
            put(
                0,
                "box",
                self.world(np.array([0.5 * (x0 + x1), low]), fy),
                color=COLORS["light_grey"],
                hx=0.5 * (x1 - x0) * HOLE + 0.5 * BEAM,
                hy=0.5 * BEAM,
                hz=0.5 * BEAM,
            )
            for x in (x0, x1):
                put(
                    0,
                    "box",
                    self.world(np.array([x, low]), 0.5 * (fy + frame_y)),
                    color=COLORS["light_grey"],
                    hx=0.5 * BEAM,
                    hy=0.5 * (frame_y - fy) + 0.5 * BEAM,
                    hz=0.5 * BEAM,
                )
            for i in self._front_pivots():
                pw, qw = self.world(np.array([ref[i][0], low]), fy), self.world(ref[i], fy)
                put(
                    0,
                    "capsule",
                    0.5 * (pw + qw),
                    _quat_z_to(qw - pw),
                    COLORS["light_grey"],
                    radius=0.5 * BEAM,
                    half_height=0.5 * float(np.linalg.norm(qw - pw)),
                )

    def _add_real_parts(self, builder, ids, centers, comp, ref, frame_y, cfg, root):
        """Draw the machine with real Technic parts from the LDraw library in ``root`` (see common/ldraw.py)."""
        import newton
        import warp as wp

        from common import ldraw

        meshes = {}
        X, Y, Z = np.eye(3)

        def part(body, number, pos, axes, color):
            """LDraw part ``number`` with its origin at ``pos`` [m, world]; ``axes``: the world directions of the
            part's own x, y and z (LDraw's y points down)."""
            if number not in meshes:
                v, f = ldraw.load(f"{number}.dat", root)
                meshes[number] = newton.Mesh(v * ldraw.LDU, f.reshape(-1), compute_inertia=False, is_solid=False)
            q = _quat_from_matrix(np.column_stack(axes))
            xf = wp.transform(wp.vec3(*(np.asarray(pos) - centers[body])), wp.quat(*q))
            builder.add_shape_mesh(ids[body], xform=xf, mesh=meshes[number], cfg=cfg, color=wp.vec3(*color))

        def along_y(body, number, pos, color):  # a pin or axle (its own x) through the board
            part(body, number, pos, (Y, X, -Z), color)

        def axle_part(holes):
            return AXLE_PARTS[min(n for n in AXLE_PARTS if n >= holes)] if holes <= max(AXLE_PARTS) else None

        # beams: a thick Technic beam (its own z along the beam, its holes along its own y)
        for k, b in enumerate(self.beams):
            p, q = _beam_ends(b, ref)
            y = self._y(b)
            pw, qw = self.world(p, y), self.world(q, y)
            u = (qw - pw) / float(np.linalg.norm(qw - pw))
            if b.rod:  # an axle with a pin hole (its own origin, its own y) at each end, its axle along its own x
                body = comp.body_of_beam[k]
                for end, d in ((pw, u), (qw, -u)):
                    part(body, "22961", end, (d, Y, np.cross(d, Y)), b.color)
                if b.length >= 3:
                    part(body, axle_part(b.length - 1), 0.5 * (pw + qw), (u, Y, np.cross(u, Y)), b.color)
                continue
            holes = Y  # a beam's holes face out of the board, for pins
            for h in b.holes:  # but a beam that axles slide through lies flat, its holes along the axles
                if self.points[h.index].kind == "guide":
                    gx, gz = self.points[h.index].args[2:]
                    if abs(gx * u[0] + gz * u[2]) < TOL:
                        holes = np.array([gx, 0.0, gz])
            part(
                comp.body_of_beam[k], BEAM_PARTS[b.length + 1], 0.5 * (pw + qw), (np.cross(holes, u), holes, u), b.color
            )
        # pins: a black 2-hole pin, or a blue 3-hole pin across three layers; a block on a rod is a pin with a cross
        # hole (its own origin and own y) at the rod, its pin (its own +x) in the beam
        blocks = {body["block"]: k for k, body in enumerate(comp.bodies) if body.get("block") is not None}
        for i, a, bb in comp.joints + self._inner_only(comp):
            if self.points[i].kind == "center":
                continue
            lo, hi = self._pin_span(i, a, bb, comp, frame_y)
            span = round((hi - lo) / LAYER) + 1
            c = self.world(ref[i], 0.5 * (lo + hi))
            if blocks.get(i) in (a, bb):
                (rod,) = self._block_rods(i)
                ry = self._y(rod)
                down = Y if ry < 0.5 * (lo + hi) else -Y  # from the head to the beam
                u3 = self.world(ref[rod.holes[1].index], 0.0) - self.world(ref[rod.holes[0].index], 0.0)
                u3 /= float(np.linalg.norm(u3))
                part(blocks[i], "15100", self.world(ref[i], ry), (down, u3, np.cross(down, u3)), COLORS["black"])
                continue
            if span <= 2:
                along_y(bb, "2780", c, COLORS["black"])
            elif span == 3:
                along_y(bb, "6558", c, COLORS["blue"])
            else:
                along_y(bb, axle_part(span), c, COLORS["black"])
        # axles and gears; the motor behind the frame
        for ax in self.axles:
            body = 1 + ax.index
            lo, back, holes = self._axle_extent(comp.bodies, ax, frame_y)  # the extent the clearance check used
            color = COLORS["red"] if ax is self.motor_axle else COLORS["light_grey"]
            along_y(body, axle_part(holes), self.world(ref[ax.center.index], 0.5 * (lo + back)), color)
            for t in ax.gears:
                g = self.world(ref[ax.center.index], self._gear_centres(comp)[ax.index])
                part(body, GEAR_PARTS[t], g, (X, -Z, Y), COLORS["tan"] if t < 24 else COLORS["light_grey"])
            if ax is self.motor_axle:  # a Power Functions M-motor: its output at its origin, its body along its z
                motor_at = self.world(ref[ax.center.index], frame_y + (1.5 if self.feet else 0.5) * LAYER)
                part(0, "58120", motor_at, (X, -Z, Y), COLORS["dark_grey"])
                if self.feet:  # a battery box (its origin 9.5 LDU under its middle) hangs under a walker's motor
                    _, battery_c = self._walker_loads(ref)
                    part(0, "58119", battery_c - 9.5 * ldraw.LDU * Z, (X, -Z, Y), COLORS["light_grey"])
        for i, k in blocks.items():  # a cross block on two rods: one through its axle hole, one through its pin hole
            rods = self._block_rods(i)
            if len(rods) == 2:
                (ya, ra), (yb, rb) = sorted(((self._y(rd), rd) for rd in rods), key=lambda t: t[0])
                ua = self.world(ref[ra.holes[1].index], 0.0) - self.world(ref[ra.holes[0].index], 0.0)
                ua /= float(np.linalg.norm(ua))
                part(k, "6536", self.world(ref[i], ya), (ua, Y, np.cross(ua, Y)), COLORS["yellow"])
        # pistons: an axle sliding through its guide, a yellow cross block holding it and the rod's pin
        for b, q in comp.slides:
            piston = self.pistons[q]
            pin_point = self.points[piston.pin.index]
            u = np.array(self.points[piston.guide.index].args[2:])
            side = pin_point.args[3] * np.array([u[1], -u[0]])
            y = self._y(piston)
            at = ref[piston.pin.index] - side  # where the axle meets the cross block
            uw, sw = np.array([u[0], 0.0, u[1]]), np.array([side[0], 0.0, side[1]])
            part(
                b,
                axle_part(piston.length + 1),
                self.world(at + 0.5 * piston.length * u, y),
                (uw, Y, np.cross(uw, Y)),
                piston.color,
            )
            if pin_point.args[3]:
                part(b, "6536", self.world(at, y), (uw, sw, np.cross(uw, sw)), COLORS["yellow"])
        grey = COLORS["light_grey"]
        if self.feet:  # a walker's frame: in both plates, beams along the lowest frame holes and posts up from them
            fixed = [i for i, p in enumerate(self.points) if p.kind in ("pivot", "center")]
            low = min(round(ref[i][1]) for i in fixed)
            xs = sorted({round(ref[i][0]) for i in fixed})
            for n, y in enumerate(self._plates()):
                inner = (-1) ** n * LAYER  # toward the motor
                for j, (a, b) in enumerate(_cover(xs[0], xs[-1])):  # in the plate; an overlapping beam inside it
                    c = self.world(np.array([0.5 * (a + b), low]), y + (j % 2) * inner)
                    part(0, BEAM_PARTS[b - a + 1], c, (-Z, Y, X), grey)
                for i in fixed:  # posts up to the higher frame holes, inside the plate
                    top = round(ref[i][1])
                    if top > low:
                        for a, b in _cover(low, top):
                            c = self.world(np.array([round(ref[i][0]), 0.5 * (a + b)]), y + inner)
                            part(0, BEAM_PARTS[b - a + 1], c, (X, Y, Z), grey)
            return
        # the frame: a light grey beam standing up to each fixed hole, on Technic bricks
        base = math.floor(float(comp.sweep[..., 1].min())) - 1
        tops, front_tops = {}, {}
        for i in self._front_pivots():
            x, z = round(ref[i][0]), round(ref[i][1])
            front_tops[x] = max(front_tops.get(x, -math.inf), z)
        for i, p in enumerate(self.points):
            if p.kind not in ("pivot", "center") or p.front or self._on_flat_guide_beam(i, ref):
                continue
            x, z = round(ref[i][0]), round(ref[i][1])
            tops[x] = max(tops.get(x, -math.inf), z)
        for k, hole, block, post in self._guide_supports(ref):  # see _guide_supports
            x, z = round(post[0]), round(post[1])
            tops[x] = max(tops.get(x, -math.inf), z)
            y = self._y(self.beams[k])
            front, back, reach = self._support_axle(y, frame_y)
            along_y(0, AXLE_PARTS[reach], self.world(post, 0.5 * (front + back)), grey)
            u, d = hole - block, block - post  # along the slide, and from the block's axle hole to its pin hole
            uw, dw = np.array([u[0], 0.0, u[1]]), np.array([d[0], 0.0, d[1]])
            # the block as on a piston: its origin at its axle hole, its x along that axle, its y toward the pin hole
            part(0, "6536", self.world(post, y), (Y, dw, np.cross(Y, dw)), COLORS["yellow"])
            part(0, "2780", self.world(0.5 * (block + hole), y), (uw, Y, np.cross(uw, Y)), COLORS["black"])
        fy = self._front_frame_y()
        for posts, y0, step in ((tops, frame_y, LAYER), (front_tops, fy, -LAYER)):
            for x, top in posts.items():  # beams from the top down, each overlapping the last by a hole, in two rows
                k = 0
                while top > base or k == 0:
                    rows = top - base + 1
                    size = max(n for n in BEAM_SIZES if n <= max(rows, 2))
                    c = self.world(np.array([x, top - 0.5 * (size - 1)]), y0 + (k % 2) * step)
                    part(0, BEAM_PARTS[size], c, (X, Y, Z), grey)
                    top, k = top - size + 1, k + 1
                    if top - base + 1 <= 1:
                        break
        xs = sorted(set(tops) | set(front_tops))
        if front_tops:  # the front frame: beams along the bottom in front of its posts, tied back to the bricks
            for j, (a, b) in enumerate(_cover(xs[0] - 1, xs[-1] + 1)):
                c = self.world(np.array([0.5 * (a + b), base - (j % 2)]), fy - 2 * LAYER)
                part(0, BEAM_PARTS[b - a + 1], c, (-Z, Y, X), grey)
            n = round((frame_y + 2 * LAYER - (fy - 2 * LAYER)) / LAYER)
            for x in (xs[0] - 1, xs[-1] + 1):
                for j, (a, b) in enumerate(_cover(0, n)):
                    c = self.world(np.array([x, base - 1 - (j % 2)]), fy - 2 * LAYER + 0.5 * (a + b) * LAYER)
                    part(0, BEAM_PARTS[b - a + 1], c, (-X, Z, Y), grey)
        x, last = xs[0] - 1, xs[-1] + 1
        while x <= last:  # bricks with holes along the bottom, behind the posts: a 1 x n brick has n - 1 holes
            n = next(n for n in sorted(BRICK_PARTS, reverse=True) if n - 1 <= last - x + 1 or n == min(BRICK_PARTS))
            c = self.world(np.array([x + 0.5 * (n - 2), base]), frame_y + 2 * LAYER) + np.array(
                [0.0, 0.0, 10 * ldraw.LDU]
            )
            part(0, BRICK_PARTS[n], c, (X, -Z, Y), grey)
            x += n

    # ------------------------------------------------------------------------------------------------ reference
    def hole_anchor(self, built: Built, name: str) -> tuple[int, np.ndarray]:
        """(body slot, offset [m] in that body's frame) of the hole ``name``, on the first moving part through it, in
        front of that part's beam: where a pen in the hole would touch the paper."""
        comp = self._compile()
        i = next((i for i, p in enumerate(self.points) if p.name == name), None)
        if i is None:
            raise TechnicError(f"There is no hole called {name!r}.")
        block = next((k for k, b in enumerate(comp.bodies) if b.get("block") == i), None)
        if block is not None:  # a pen in a block on a rod
            at = self.world(comp.sweep[0][i], self._block_y(i) - 0.5 * BEAM)
            return built.body_ids[block], at - built.body_centers[block]
        k = next((k for k, b in enumerate(self.beams) if Hole(i, name) in b.holes and comp.body_of_beam[k] != 0), None)
        if k is None:
            raise TechnicError(f"{name} is not on a moving part, so it would draw a dot, not a line.")
        body = comp.body_of_beam[k]
        at = self.world(comp.sweep[0][i], self._y(self.beams[k]) - 0.5 * BEAM)
        return built.body_ids[body], at - built.body_centers[body]

    def body_poses(self, built: Built, motor_angle: float) -> np.ndarray:
        """Each moving body's centre of mass [m, world] with the motor at ``motor_angle`` [rad], from the kinematics."""
        comp = self._compile()
        ref, pts = comp.sweep[0], self.pose(motor_angle)
        out = np.zeros((len(comp.bodies), 3))
        for k, body in enumerate(comp.bodies):
            c0 = built.body_centers[k]
            if k == 0:
                out[k] = c0
                continue
            if body.get("piston") is not None or body.get("block") is not None:
                i = self.pistons[body["piston"]].pin.index if body.get("piston") is not None else body["block"]
                d = pts[i] - ref[i]
                out[k] = c0 + np.array([d[0], 0.0, d[1]]) * HOLE
                continue
            a, b = self._body_frame_holes(body)
            if a is None:  # an axle on its own: it turns about its centre
                out[k] = c0
                continue
            u0, u1 = ref[b] - ref[a], pts[b] - pts[a]
            phi = math.atan2(u1[1], u1[0]) - math.atan2(u0[1], u0[0])
            r = c0 - self.world(ref[a], c0[1] - self.origin[1])
            rx, rz = r[0], r[2]
            c, s = math.cos(phi), math.sin(phi)
            p = self.world(pts[a], c0[1] - self.origin[1])
            out[k] = p + np.array([c * rx - s * rz, 0.0, s * rx + c * rz])
        return out

    def hole_error(self, built: Built, body_q: np.ndarray, motor_angle: float) -> float:
        """The worst distance [m] between a hole as simulated and as the kinematics put it, with the motor at
        ``motor_angle`` [rad]. ``body_q`` holds one world's body transforms (bodies, 7: position, quaternion x y z w),
        in the order of ``built.body_ids``. Every hole of every moving part is checked, so a part that turns the wrong
        way about its own centre is caught too."""
        comp = self._compile()
        ref, pts = comp.sweep[0], self.pose(motor_angle)
        worst = 0.0
        for k, body in enumerate(comp.bodies):
            if k == 0:
                continue
            # every hole at the depth of the part it is in: a part that tips out of the board moves its holes most
            # in its front and back layers
            if body.get("piston") is not None:
                q = self.pistons[body["piston"]]
                holes, ys = [q.pin.index], [self._y(q)]
            elif body.get("block") is not None:
                holes, ys = [body["block"]], [self._block_y(body["block"])]
            else:
                holes = [h.index for j in body["beams"] for h in self.beams[j].holes]
                ys = [self._y(self.beams[j]) for j in body["beams"] for _ in self.beams[j].holes]
                if body["axle"] is not None:
                    holes.append(self.axles[body["axle"]].center.index)
                    ys.append(0.0)
            c0 = built.body_centers[k]
            ys = np.array(ys)[:, None]
            at0 = self.world(ref[holes]) + ys * np.array([0.0, 1.0, 0.0])
            at = self.world(pts[holes]) + ys * np.array([0.0, 1.0, 0.0])
            local = at0 - c0  # body frames are world-aligned at the build pose
            sim = body_q[k, :3] + quat_rotate(np.broadcast_to(body_q[k, 3:], local.shape[:-1] + (4,)), local)
            worst = max(worst, float(np.linalg.norm(sim - at, axis=1).max()))
        return worst

    def _body_frame_holes(self, body):
        holes = []
        if body["axle"] is not None:
            holes.append(self.axles[body["axle"]].center.index)
        for k in body["beams"]:
            holes += [h.index for h in self.beams[k].holes]
        holes = list(dict.fromkeys(holes))
        if len(holes) < 2:
            return None, None
        ref = self._compile().sweep[0]
        far = max(holes[1:], key=lambda h: float(np.linalg.norm(ref[h] - ref[holes[0]])))
        return holes[0], far


def _apart(ref, shared) -> bool:
    """Whether the holes ``shared`` include two in different places: two pins there hold two parts together."""
    pts = [ref[i] for i in shared]
    return any(float(np.linalg.norm(p - pts[0])) > TOL for p in pts[1:])


def _cover(a: int, b: int) -> list[tuple[int, int]]:
    """Real beams (first hole, last hole) that together cover holes a..b, each overlapping the last by one hole."""
    out = []
    while True:
        size = max(n for n in BEAM_SIZES if n <= max(b - a + 1, 2))
        out.append((a, a + size - 1))
        if a + size - 1 >= b:
            return out
        a += size - 1


@dataclass
class _Compiled:
    bodies: list
    body_of_beam: list
    joints: list
    gear_joints: list
    ratios: list
    sweep: np.ndarray
    angles: np.ndarray
    slides: list = field(default_factory=list)  # (body, piston index)
    sleeves: list = field(default_factory=list)  # (rod's body, block's body, sleeve index)
    report: dict = field(default_factory=dict)


@dataclass
class Built:
    """What :meth:`Kit.build` added: Newton body and joint indices of one world, and the facts the checks use."""

    kit: Kit
    body_ids: list
    body_centers: np.ndarray  # [m] world COM of each body at the build pose (frame first)
    motor_joint: int
    axle_joints: list
    axle_ratios: list
    loop_joints: list
    loop_anchors: list  # (world anchor [m], parent body id, child body id) per loop joint
    piston_joints: list  # prismatic joint per piston
    report: dict
    sleeve_joints: list = field(default_factory=list)  # prismatic joint per block on a rod
    free: bool = False  # the frame is free on the floor (a machine with feet)
    feet: list = field(default_factory=list)  # (body slot, foot centre in the body's build-pose frame [m]) per foot


# ------------------------------------------------------------------------------------------------ helpers
def quat_rotate(q, v):
    """Rotate ``v`` by unit quaternions ``q`` (x, y, z, w), batched."""
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _whole(v, what):
    if not float(v).is_integer():
        raise TechnicError(f"{what} is {v}: Technic parts go in whole holes.")


def _reach_problem(dist, la, lb):
    """Why beams reaching ``la`` and ``lb`` holes (a ``la + 1``-hole beam, counting both ends) cannot meet when their
    far ends are ``dist`` holes apart."""
    beams = f"a {la + 1:g}-hole and a {lb + 1:g}-hole beam"
    if dist > la + lb:
        return f"too far for {beams}: together they reach only {la + lb:g} holes across"
    if dist < 1e-9:
        return "on top of each other, so the two beams cannot meet at one hole"
    return f"too close for {beams}: they meet only {abs(la - lb):g} or more holes apart"


def _dyad(a, la, b, lb, side):
    """The point at ``la`` from ``a`` and ``lb`` from ``b``, on the left (+1) or right (-1) of the line a -> b."""
    d = b - a
    dist = float(np.linalg.norm(d))
    if dist < 1e-12 or dist > la + lb + 1e-12 or dist < abs(la - lb) - 1e-12:
        return None
    x = (la * la - lb * lb + dist * dist) / (2.0 * dist)
    h = math.sqrt(max(la * la - x * x, 0.0))
    e = d / dist
    n = np.array([-e[1], e[0]])  # left of a -> b
    return a + x * e + side * h * n


class Parts:
    """Draws Technic parts on a body the kit did not lay out (a sleigh an example builds itself): a beam between two
    end holes, a pin, a cross axle. With an LDraw library ``root`` (see common/ldraw.py) they are the real parts,
    otherwise the kit's simple shapes. Positions are world positions at the build pose; ``origin`` is the body's frame
    there, lined up with the world. The shapes are only drawn: they have no mass and touch nothing."""

    def __init__(self, builder, root=None):
        import newton

        self.builder, self.root, self._meshes = builder, root, {}
        self.cfg = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)

    def _shape(self, body, origin, kind, pos, quat, color, **size):
        import warp as wp

        xf = wp.transform(wp.vec3(*(np.asarray(pos, float) - origin)), wp.quat(*quat))
        getattr(self.builder, f"add_shape_{kind}")(body, xform=xf, cfg=self.cfg, color=wp.vec3(*color), **size)

    def _part(self, body, origin, number, pos, axes, color):
        """LDraw part ``number`` with its origin at ``pos``; ``axes``: the world directions of its own x, y and z."""
        import newton

        from common import ldraw

        if number not in self._meshes:
            v, f = ldraw.load(f"{number}.dat", self.root)
            self._meshes[number] = newton.Mesh(v * ldraw.LDU, f.reshape(-1), compute_inertia=False, is_solid=False)
        q = _quat_from_matrix(np.column_stack(axes))
        self._shape(body, origin, "mesh", pos, q, color, mesh=self._meshes[number])

    def beam(self, body, origin, p, q, holes, color):
        """A thick beam from end hole ``p`` to end hole ``q`` [m], its holes along the unit vector ``holes``."""
        p, q, holes = (np.asarray(v, float) for v in (p, q, holes))
        length = float(np.linalg.norm(q - p))
        n = round(length / HOLE) + 1
        if abs(length / HOLE - (n - 1)) > 1e-3:
            raise TechnicError(f"a beam's end holes {length / HOLE:.2f} holes apart: holes are whole holes apart.")
        if n not in BEAM_PARTS:
            raise TechnicError(f"a {n}-hole beam: Technic makes beams of {', '.join(map(str, BEAM_SIZES))} holes.")
        u = (q - p) / length
        if self.root is not None:
            self._part(body, origin, BEAM_PARTS[n], 0.5 * (p + q), (np.cross(holes, u), holes, u), color)
        else:  # a capsule from end hole to end hole has the rounded ends of a real beam
            self._shape(
                body,
                origin,
                "capsule",
                0.5 * (p + q),
                _quat_z_to(u),
                color,
                radius=0.5 * BEAM,
                half_height=0.5 * length,
            )

    def pin(self, body, origin, at, along, layers=2):
        """A friction pin through ``layers`` beams (2: black, 3: blue), centred at ``at``, along the unit ``along``."""
        along = np.asarray(along, float)
        color = COLORS["black"] if layers <= 2 else COLORS["blue"]
        if self.root is not None:
            side = np.cross(along, [0.0, 0.0, 1.0] if abs(along[2]) < 0.9 else [1.0, 0.0, 0.0])
            side /= float(np.linalg.norm(side))
            self._part(body, origin, "2780" if layers <= 2 else "6558", at, (along, side, np.cross(along, side)), color)
        else:
            half = 0.5 * (layers - 1) * LAYER + 0.45 * BEAM
            self._shape(body, origin, "cylinder", at, _quat_z_to(along), color, radius=PIN_RADIUS, half_height=half)

    def axle(self, body, origin, p, q, color=COLORS["light_grey"]):
        """A cross axle through the holes from ``p`` to ``q`` [m]: the shortest real one that reaches."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        length = float(np.linalg.norm(q - p))
        u = (q - p) / length
        holes = math.ceil(length / LAYER - 1e-6) + 1  # a part between whole holes needs the next size up
        if holes > max(AXLE_PARTS):
            raise TechnicError(f"A {holes}-hole axle: the longest Technic axle is {max(AXLE_PARTS)} holes.")
        if self.root is not None:
            n = min(k for k in AXLE_PARTS if k >= holes)
            side = np.cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0.0, 0.0])
            side /= float(np.linalg.norm(side))
            self._part(body, origin, AXLE_PARTS[n], 0.5 * (p + q), (u, side, np.cross(u, side)), color)
        else:
            half = 0.5 * holes * LAYER
            self._shape(
                body, origin, "cylinder", 0.5 * (p + q), _quat_z_to(u), color, radius=AXLE_RADIUS, half_height=half
            )


def _on_line(a, length, g, u, side):
    """The point on the line through ``g`` along unit ``u`` that is ``length`` from ``a``; ``side`` +1 the one further
    along ``u``, -1 the other. None if the line is out of reach."""
    w = a - g
    t0 = float(w @ u)
    perp2 = float(w @ w) - t0 * t0
    if length * length < perp2 - 1e-12:
        return None
    return g + (t0 + side * math.sqrt(max(length * length - perp2, 0.0))) * u


def _beam_ends(b: Beam, pts):
    p0 = pts[b.holes[0].index]
    far = max(b.holes[1:], key=lambda h: float(np.linalg.norm(pts[h.index] - p0)))
    u = (pts[far.index] - p0) / float(np.linalg.norm(pts[far.index] - p0))
    return p0 + b.ends[0] * u, p0 + b.ends[1] * u


GEAR_RADIUS_EXTRA = 0.0008  # [m] a gear's teeth reach this far past its pitch circle (teeth x 0.5 mm)
MAX_LAYERS = 12  # per face: a pin or axle across more layers than this is not a build anyone makes


@dataclass
class _Part:
    """A solid the clearance model checks: a rounded bar from ``p`` to ``q`` in the board (per pose, in holes) of
    radius ``r`` [holes], across a depth the layers decide."""

    name: str
    kind: str  # beam, pin, axle, gear, piston
    body: int
    touch: set  # bodies it may touch: its own, and what a pin holds
    holes: set  # holes it goes through
    p: np.ndarray
    q: np.ndarray
    r: float


class _Clearance:
    """Which parts pass through each other while the motor turns, for a choice of layers.

    The board-plane part of the test does not depend on the layers: two parts clash only if they come closer than
    the sum of their radii at some pose, so that is worked out once. Depths are cheap, so a search over layers only
    has to compare depth ranges of the pairs that come close."""

    def __init__(self, kit, sweep, bodies, body_of_beam, joints):
        self.kit, self.bodies, self.body_of_beam = kit, bodies, body_of_beam
        parts = []
        for k, b in enumerate(kit.beams):
            ends = np.array([np.concatenate(_beam_ends(b, pts)) for pts in sweep])
            holes = {h.index for h in b.holes}
            parts.append(
                _Part(
                    b.name,
                    "beam",
                    body_of_beam[k],
                    {body_of_beam[k]},
                    holes,
                    ends[:, :2],
                    ends[:, 2:],
                    0.5 * BEAM / HOLE,
                )
            )
        self.pins = []  # (part index, hole, bodies) for each pin
        inner = []
        for k, body in enumerate(bodies):
            if k == 0 or body["axle"] is not None or len(body["beams"]) < 2:
                continue
            count = {}
            for j in body["beams"]:
                for h in kit.beams[j].holes:
                    count[h.index] = count.get(h.index, 0) + 1
            inner += [(i, k, k) for i, n in count.items() if n >= 2]
        joined = {i for i, _, _ in joints}
        rods_at = {}  # per block hole, the bodies of the rods it slides on: its pin passes through their line
        for sv in kit.sleeves:
            rods_at.setdefault(sv.at.index, set()).add(body_of_beam[sv.rod])
        for i, a, b in list(joints) + [t for t in inner if t[0] not in joined]:
            if kit.points[i].kind == "center":
                continue
            at = sweep[:, i]
            self.pins.append((len(parts), i, (a, b)))
            touch = {a, b} | rods_at.get(i, set())
            parts.append(_Part(f"the pin at {kit.points[i].name}", "pin", b, touch, {i}, at, at, PIN_RADIUS / HOLE))
        self.axles = []
        for ax in kit.axles:
            at, body = sweep[:, ax.center.index], 1 + ax.index
            self.axles.append(len(parts))
            parts.append(
                _Part(f"{ax.name}'s axle", "axle", body, {0, body}, {ax.center.index}, at, at, AXLE_RADIUS / HOLE)
            )
        self.gears, self.gear_teeth = [], []
        for ax in kit.axles:
            at, body = sweep[:, ax.center.index], 1 + ax.index
            for t in ax.gears:
                self.gears.append((len(parts), ax.index))
                self.gear_teeth.append((len(parts), ax.index, t))
                r = (0.5e-3 * t + GEAR_RADIUS_EXTRA) / HOLE
                parts.append(
                    _Part(f"the {t}-tooth gear on {ax.name}", "gear", body, {body}, {ax.center.index}, at, at, r)
                )
        self.pistons = []
        for b, qi in [(b, body.get("piston")) for b, body in enumerate(bodies) if body.get("piston") is not None]:
            q = kit.pistons[qi]
            u = np.array(kit.points[q.guide.index].args[2:])
            side = kit.points[q.pin.index].args[3] * np.array([u[1], -u[0]])
            p0 = sweep[:, q.pin.index] - side
            self.pistons.append((len(parts), qi))
            parts.append(
                _Part(q.name, "piston", b, {b}, {q.pin.index, q.guide.index}, p0, p0 + q.length * u, AXLE_RADIUS / HOLE)
            )
        self.blocks = []  # (part, hole): a block that slides on a rod
        for k, body in enumerate(bodies):
            if body.get("block") is not None:
                i = body["block"]
                self.blocks.append((len(parts), i))
                parts.append(
                    _Part(
                        f"the block at {kit.points[i].name}",
                        "block",
                        k,
                        {k} | rods_at[i],
                        {i},
                        sweep[:, i],
                        sweep[:, i],
                        0.5 * BEAM / HOLE,
                    )
                )
        self.supports = []  # (part, kind, beam): what holds a flat guide beam, fixed in the frame
        ref = sweep[0]

        def at(x):  # fixed in the frame at every pose
            return np.broadcast_to(x, (len(sweep), 2))

        for k, hole, block, post in kit._guide_supports(ref):
            name = f"the support under {kit.beams[k].name} at ({hole[0]:.0f}, {hole[1]:.0f})"
            for kind, p, q, r in (
                ("axle", post, post, AXLE_RADIUS / HOLE),
                ("block", post, block, 0.5 * BEAM / HOLE),
                ("pin", block, hole, PIN_RADIUS / HOLE),
            ):
                self.supports.append((len(parts), kind, k))
                parts.append(_Part(f"{name} ({kind})", "frame", 0, {0}, set(), at(p), at(q), r))
        self.parts = parts
        meshed = {frozenset(((m.a[0].index, m.a[1]), (m.b[0].index, m.b[1]))) for m in kit.meshes}
        gear_of = {part: (ax, t) for part, ax, t in self.gear_teeth}
        # pairs that come close in the board's plane at some pose
        lo = np.array([np.minimum(x.p, x.q).min(0) - x.r for x in parts])
        hi = np.array([np.maximum(x.p, x.q).max(0) + x.r for x in parts])
        close = []
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                a, b = parts[i], parts[j]
                if "frame" in (a.kind, b.kind):
                    if a.body == b.body:
                        continue  # a support and the frame it is part of
                elif (a.body in b.touch or b.body in a.touch) and not {a.kind, b.kind} <= {"beam", "gear"}:
                    continue  # a pin, an axle or a piston with what it holds: two beams of one part still collide
                if a.holes & b.holes and not (a.kind == b.kind == "beam"):
                    continue  # a pin or axle in a hole of the other: they are joined there
                if i in gear_of and j in gear_of and frozenset((gear_of[i], gear_of[j])) in meshed:
                    continue  # the two gears of a mesh
                if (lo[i] > hi[j]).any() or (lo[j] > hi[i]).any():
                    continue
                d = _seg_dist(a.p, a.q, b.p, b.q)
                need = a.r + b.r - 1e-6
                if (d < need).any():
                    close.append((i, j, float((need - d).max())))
        self.close = close
        self.ci = np.array([c[0] for c in close], dtype=int)
        self.cj = np.array([c[1] for c in close], dtype=int)
        self.depth_of_beams = {}  # which beams set each part's depth: the beams a move can help
        for n, i, (a, b) in self.pins:
            self.depth_of_beams[n] = [
                k for k, bm in enumerate(kit.beams) if i in {h.index for h in bm.holes} and body_of_beam[k] in (a, b)
            ]
        for n, ax in zip(self.axles, kit.axles, strict=True):
            self.depth_of_beams[n] = kit._on_axle(bodies, ax)
        for n, ax in self.gears:
            self.depth_of_beams[n] = kit._on_axle(bodies, kit.axles[ax])
        for n, qi in self.pistons:
            self.depth_of_beams[n] = [k for k, bm in enumerate(kit.beams) if kit.pistons[qi].pin in bm.holes]
        rods_of = {}  # per block hole, the rods (beam indices) it slides on
        for sv in kit.sleeves:
            rods_of.setdefault(sv.at.index, []).append(sv.rod)
        for n, i in self.blocks:
            self.depth_of_beams[n] = rods_of[i]
        for n, i, _ in self.pins:
            self.depth_of_beams[n] = self.depth_of_beams[n] + rods_of.get(i, [])
        for k in range(len(kit.beams)):
            self.depth_of_beams[k] = [k]
        self.pin_holders = [  # per pin: the beams (and the rods of a block it holds) and pistons it goes through
            (
                [k for k, bm in enumerate(kit.beams) if i in {h.index for h in bm.holes} and body_of_beam[k] in (a, b)]
                + rods_of.get(i, []),
                [q for q, piston in enumerate(kit.pistons) if piston.pin.index == i],
            )
            for _, i, (a, b) in self.pins
        ]
        self.rods_of = rods_of
        guides = {
            k
            for k in range(len(kit.beams))
            if body_of_beam[k] == 0 and any(q.guide in kit.beams[k].holes for q in kit.pistons)
        }
        self.free = [k for k in range(len(kit.beams)) if k not in guides]

    def depths(self):
        """Depth range [m] of every part for the beams' current layers."""
        kit = self.kit
        kit._derive_layers(self.body_of_beam)
        kit._frame_y = kit._frame_depth()
        n = len(self.parts)
        lo, hi = np.empty(n), np.empty(n)
        ys = [kit._y(b) for b in kit.beams]
        for k, y in enumerate(ys):
            lo[k], hi[k] = y - 0.5 * BEAM, y + 0.5 * BEAM
        piston_y = [kit._y(q) for q in kit.pistons]
        back_plate = kit._plates()[-1]
        for (part, i, (a, _)), (on, on_q) in zip(self.pins, self.pin_holders, strict=True):
            at = [ys[k] for k in on] + [piston_y[q] for q in on_q] or [0.0]
            y0, y1 = min(at), max(at)
            if a == 0:
                if kit.points[i].front:
                    y0 = kit._front_frame_y()
                elif any(kit.beams[k].face for k in on):
                    y0 = back_plate
                else:
                    y1 = kit._frame_y
            lo[part], hi[part] = y0 - 0.45 * BEAM, y1 + 0.45 * BEAM
        gears = kit._axle_fronts(self.bodies)[1]
        self.axle_holes = []
        for part, ax in zip(self.axles, kit.axles, strict=True):
            lo[part], hi[part], holes = kit._axle_extent(self.bodies, ax, kit._frame_y)
            self.axle_holes.append(holes)
        for part, ax in self.gears:
            lo[part], hi[part] = gears[ax] - 0.5 * BEAM, gears[ax] + 0.5 * BEAM
        for part, qi in self.pistons:
            y = kit._y(kit.pistons[qi])
            lo[part], hi[part] = y - 0.5 * BEAM, y + 0.5 * BEAM
        for part, i in self.blocks:
            at = [ys[k] for k in self.rods_of[i]]
            lo[part], hi[part] = min(at) - 0.5 * BEAM, max(at) + 0.5 * BEAM
        for part, kind, k in self.supports:
            y = ys[k]
            if kind == "axle":
                lo[part], hi[part] = kit._support_axle(y, kit._frame_y)[:2]
            else:
                lo[part], hi[part] = y - 0.5 * BEAM, y + 0.5 * BEAM
        return lo, hi

    def clashing(self):
        """Indices into ``close`` of the pairs that also overlap in depth."""
        lo, hi = self.depths()
        if not len(self.ci):
            return np.zeros(0, dtype=int)
        hit = (lo[self.ci] < hi[self.cj] - 1e-6) & (lo[self.cj] < hi[self.ci] - 1e-6)
        return np.nonzero(hit)[0]

    def misfits(self) -> list[str]:
        """Blocks the real parts cannot make at the current layers: a pin with a cross hole reaches one layer, from
        its beam to its rod; a cross block's two holes are a layer apart."""
        kit, out = self.kit, []
        for _, i in self.blocks:
            rods = [kit.beams[k] for k in self.rods_of[i]]
            beams = [b for b in kit.beams if not b.rod and i in {h.index for h in b.holes}]
            layers = sorted({b.layer for b in rods + beams})
            if len(rods) == 1 and (len(beams) != 1 or len(layers) != 2 or layers[1] - layers[0] != 1):
                out.append(f"the block at {kit.points[i].name} needs its rod one layer from the one beam it is in")
            if len(rods) == 2 and (beams or abs(rods[0].layer - rods[1].layer) != 1):
                out.append(f"the cross block at {kit.points[i].name} needs its two rods one layer apart")
        return out

    def cost(self):
        hit = self.clashing()
        long = sum(h > max(AXLE_PARTS) for h in self.axle_holes)  # an axle longer than any real one
        long += len(self.misfits())
        layers = [self.kit.beams[k].layer for k in self.free]
        return (len(hit) + long, max(layers, default=0), sum(layers))

    def solve(self, steps=4000):
        """Tabu search over the beams' layers: each step moves the one beam, of those in a clash, to the layer that
        leaves the fewest clashes (into a layer, or into a new layer slid in under it), and that beam stays put for a
        few steps so the search does not undo it."""
        kit, rng = self.kit, np.random.default_rng(0)
        beams = kit.beams
        current = self.cost()
        best_cost, best = current, [b.layer for b in beams]
        tabu = {}
        for step in range(steps):
            if current[0] == 0:
                break
            hit = self.clashing()
            movers = sorted(
                {k for c in hit for n in (self.ci[c], self.cj[c]) for k in self.depth_of_beams.get(int(n), [])}
                & set(self.free)
            )
            if not movers:  # an axle too long: any beam on the face may help
                movers = list(self.free)
            if not movers:
                break  # nothing to move: the error below names the parts
            top = min(MAX_LAYERS - 1, max((b.layer for b in beams), default=0) + 1)
            move = None
            for k in movers:
                was = [b.layer for b in beams]
                face = beams[k].face
                for layer in range(top + 1):
                    for insert in (False, True):
                        if insert and (max(was) >= MAX_LAYERS - 1 or layer == top):
                            continue
                        if not insert and layer == was[k]:
                            continue
                        if insert:
                            for n, b in enumerate(beams):
                                if b.face == face and n != k and was[n] >= layer:
                                    b.layer = was[n] + 1
                        beams[k].layer = layer
                        c = self.cost()
                        if insert:
                            for n, b in enumerate(beams):
                                b.layer = was[n]
                        if tabu.get(k, -1) >= step and not c < best_cost:
                            continue
                        if move is None or c < move[0]:
                            move = (c, k, layer, insert)
                beams[k].layer = was[k]
            if move is None:
                continue
            current, k, layer, insert = move
            if insert:
                for n, b in enumerate(beams):
                    if b.face == beams[k].face and n != k and b.layer >= layer:
                        b.layer += 1
            beams[k].layer = layer
            tabu[k] = step + 5 + int(rng.integers(0, 6))
            if current < best_cost:
                best_cost, best = current, [b.layer for b in beams]
        for b, layer in zip(beams, best, strict=True):
            b.layer = layer
        # fewest layers: close up empty layers, then bring each beam as far back as it goes without a clash
        for face in (0, 1):
            for layer in range(MAX_LAYERS - 1, -1, -1):
                on = [b for b in beams if b.face == face]
                if any(b.layer == layer for b in on) or not any(b.layer > layer for b in on):
                    continue
                was, before = [b.layer for b in beams], self.cost()
                for b in on:
                    if b.layer > layer:
                        b.layer -= 1
                if self.cost()[0] > before[0]:
                    for b, w in zip(beams, was, strict=True):
                        b.layer = w
        for k in sorted(self.free, key=lambda k: -beams[k].layer):
            was = beams[k].layer
            for layer in range(was):
                beams[k].layer = layer
                if self.cost()[0] == 0:
                    break
            else:
                beams[k].layer = was
        hit = self.clashing()
        self.depths()
        if len(hit) or self.cost()[0]:
            if not len(hit) and self.misfits():
                raise TechnicError(
                    f"No way of stacking the beams the kit tried fits real parts: {self.misfits()[0]}. Move a hole "
                    f"so that fewer parts cross there."
                )
            if not len(hit):
                ax = kit.axles[int(np.argmax(self.axle_holes))]
                raise TechnicError(
                    f"{ax.name}'s axle would have to be {max(self.axle_holes)} holes long to reach every beam on it, "
                    f"but the longest axle is {max(AXLE_PARTS)} holes. Put fewer beams on it, or on the other face."
                )
            i, j, deep = max((self.close[c] for c in hit), key=lambda c: c[2])
            raise TechnicError(
                f"{self.parts[i].name} and {self.parts[j].name} pass through each other while the motor turns (by "
                f"{deep * HOLE * 1e3:.1f} mm), on every way of stacking the beams the kit tried. Move a hole so that they "
                f"miss each other, or put one of them on the back of the frame."
            )

    def report(self):
        """(part, part, overlap [mm]) for every pair that passes through each other at the current layers."""
        return [
            (self.parts[self.close[c][0]].name, self.parts[self.close[c][1]].name, self.close[c][2] * HOLE * 1e3)
            for c in self.clashing()
        ]


@dataclass
class _Bodies:
    bodies: list


def _seg_dist(p, q, a, b):
    """Distance between the segments pq and ab in the plane, per pose: arrays (poses, 2). Points are allowed."""

    def to_seg(x, a, b):
        d = b - a
        length = (d * d).sum(1)
        t = np.clip(((x - a) * d).sum(1) / np.where(length > 0, length, 1.0), 0.0, 1.0)
        return np.linalg.norm(x - (a + t[:, None] * d), axis=1)

    def orient(o, a, b):
        return (a[:, 0] - o[:, 0]) * (b[:, 1] - o[:, 1]) - (a[:, 1] - o[:, 1]) * (b[:, 0] - o[:, 0])

    d = np.minimum.reduce([to_seg(p, a, b), to_seg(q, a, b), to_seg(a, p, q), to_seg(b, p, q)])
    cross = (orient(a, b, p) * orient(a, b, q) < 0) & (orient(p, q, a) * orient(p, q, b) < 0)
    return np.where(cross, 0.0, d)


def _segments_cross(p1, p2, q1, q2) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    o1, o2, o3, o4 = orient(p1, p2, q1), orient(p1, p2, q2), orient(q1, q2, p1), orient(q1, q2, p2)
    return (o1 * o2 < -1e-12) and (o3 * o4 < -1e-12)


def _quat_from_matrix(m) -> tuple:
    """Quaternion (x, y, z, w) of the rotation matrix ``m`` (columns: the images of x, y and z)."""
    m = np.asarray(m, float)
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0.0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = ((m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s)
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(max(1.0 + m[i, i] - m[j, j] - m[k, k], 1e-300))
        v = [0.0, 0.0, 0.0]
        v[i] = 0.25 * s
        v[j] = (m[j, i] + m[i, j]) / s
        v[k] = (m[k, i] + m[i, k]) / s
        q = (*v, (m[k, j] - m[j, k]) / s)
    q = np.array(q)
    return tuple(float(c) for c in q / np.linalg.norm(q))


def _quat_z_to(d) -> tuple:
    """Quaternion (x, y, z, w) turning +z onto ``d``."""
    d = np.asarray(d, float) / float(np.linalg.norm(d))
    c = float(d[2])
    if c > 1.0 - 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    if c < -1.0 + 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    ax = np.cross([0.0, 0.0, 1.0], d)
    ax /= float(np.linalg.norm(ax))
    a = math.acos(c)
    s = math.sin(0.5 * a)
    return (float(ax[0] * s), float(ax[1] * s), float(ax[2] * s), math.cos(0.5 * a))
