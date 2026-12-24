# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Twin Pump
#
# Steel for Kids, a build from the table: a motor on its side, two long grey axles standing up through the round
# holes of a teal beam fixed above it, and a yellow perpendicular connector at the bottom of each axle. When the motor
# turns, the two axles pump up and down, taking turns, like the pistons of a two-cylinder engine.
#
# Here it is with whole-hole parts, built so real parts fit: two cranks side by side, 5 holes apart, each a red 3-hole
# beam with a pin 2 holes from its axle, turned by two 40-tooth gears behind them ((40 + 40) / 16 = 5 holes). Meshed
# gears turn opposite ways, so with one pin starting up and the other down, the axles take turns. A 7-hole beam from
# each crank pin up to the yellow cross block is the connecting rod (the block's pin hole sits one hole out from its
# axle hole, as on the real part); each 10-hole axle slides through the teal beam right above its crank, about 4 holes
# up and down. With one crank, the rods swing across each other's pins: no way of stacking them fits real parts. The
# teal beam lies flat, its holes along the axles, so a frame pin cannot hold it: under each end, an axle from a frame
# post carries a yellow cross block, and a pin goes up from the block into the beam (the kit adds these).
#
# Six moving parts: two cranks, two rods, two axles. Each axle slides through the teal beam (a prismatic joint in
# Steel's articulation tree, because Steel closes loops with pins and welds, not slides), the pin between a rod and its
# axle closes the loop (a REVOLUTE closure, 5 rows), and the second crank follows the first through the gears (a mimic
# joint): two loops, one motor at 30 rpm.
#
# check turns the motor three times and scores every frame against the kit's kinematics: every part within 0.5 mm,
# both loops shut to 0.1 mm, the gears in step, the motor on its command.
#
# Command: python -m shelf play technic_twin_pump
#
###########################################################################

from typing import ClassVar

import newton
import newton.examples

from common.technic_example import TechnicExample
from common.technic_kit import Kit


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (-0.08, -0.19, 0.15), "target": (0.02, 0.0, 0.08)}

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("twin_pump", origin=(0.0, 0.0, 0.03))
        motor = kit.motor(0, 0, rpm=30)
        # a second crank axle beside the motor, turned by two 40-tooth gears behind the cranks: (40 + 40) / 16 = 5
        # holes apart. It turns the other way, so pins at opposite angles go up and down in turn.
        other = kit.axle(5, 0, name="other_axle")
        kit.mesh(motor.gear(40), other.gear(40))
        left_pin = motor.hole(2, angle=90, name="left_crank_pin")
        right_pin = other.hole(2, angle=-90, name="right_crank_pin")
        kit.beam(motor.center, left_pin, color="red", name="left_crank")
        kit.beam(other.center, right_pin, color="red", name="right_crank")

        # the teal beam is fixed: its two round holes are the guides the axles slide through, one above each crank
        left_guide = kit.guide(0, 10, direction="up", name="left_guide")
        right_guide = kit.guide(5, 10, direction="up", name="right_guide")
        kit.beam(kit.pivot(-1, 10, name="teal_end"), left_guide, right_guide, color="azure", name="teal_beam")

        # each axle carries a yellow cross block: its pin hole, one hole out from the axle, takes the rod's pin
        for side, pin, guide, outward in (("left", left_pin, left_guide, -1), ("right", right_pin, right_guide, 1)):
            connector = kit.slide(pin, 6, guide, side="up", beside=outward, name=f"{side}_connector")
            kit.beam(pin, connector, color="black", name=f"{side}_rod")
            kit.piston(guide, connector, length=9, name=f"{side}_axle")
        return kit


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
