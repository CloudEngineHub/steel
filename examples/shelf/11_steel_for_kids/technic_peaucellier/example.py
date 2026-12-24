# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Peaucellier
#
# Steel for Kids: the Peaucellier-Lipkin linkage, the first linkage that draws a perfectly straight line using only
# pins and beams (Charles-Nicolas Peaucellier, 1864). Two 9-hole blue arms hang from one pin in the frame; four 5-hole
# beams make a diamond at their other ends. Push the diamond's inner corner round a circle that passes through the
# arms' pin and its outer corner, where the pen is, moves on a straight line: the arms make the two corners' distances
# from the pin multiply to the same number (8 x 8 - 4 x 4 = 48 square holes), and that turns the circle into a line.
#
# A green rocker carries the inner corner round its circle, 3 holes about a pin 3 holes from the arms' pin, and a crank
# and a push beam rock it back and forth: the motor turns all the way round while the pen goes up and down its line.
#
# Nine parts and twelve pins make four loops: eight pins are in Steel's articulation tree and four close the loops
# (REVOLUTE closures, 20 rows).
#
# check turns the motor three times and scores every frame against the kit's own kinematics (common/technic_kit.py):
# every part within 0.5 mm of where the beams put it, every loop shut to 0.1 mm, the motor on its command.
#
# Command: python -m shelf play technic_peaucellier
#
###########################################################################

from typing import ClassVar

import newton
import newton.examples

from common.technic_example import TechnicExample
from common.technic_kit import Kit


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (0.045, -0.19, 0.11), "target": (0.04, 0.0, 0.075)}
    pens: ClassVar = {"pen": (0.85, 0.1, 0.45)}

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("peaucellier", origin=(0.0, 0.0, 0.08))
        anchor = kit.pivot(0, 0, name="anchor")
        rocker_pivot = kit.pivot(3, 0, name="rocker_pivot")
        motor = kit.motor(5, -4, rpm=30)
        crank = motor.hole(2, angle=0, name="crank_pin")
        tip = kit.join(crank, 6, rocker_pivot, 4, side="up", name="rocker_tip")
        inner = kit.along(rocker_pivot, tip, 3, name="inner")  # on a circle through the anchor
        upper = kit.join(anchor, 8, inner, 4, side="up", name="upper")
        lower = kit.join(anchor, 8, inner, 4, side="down", name="lower")
        pen = kit.join(upper, 4, lower, 4, side="right", name="pen")
        kit.beam(motor.center, crank, color="red", name="crank")
        kit.beam(crank, tip, color="yellow", name="push_beam")
        kit.beam(rocker_pivot, inner, tip, color="green", name="rocker")
        kit.beam(anchor, upper, color="blue", name="upper_arm")
        kit.beam(anchor, lower, color="blue", name="lower_arm")
        kit.beam(inner, upper, color="yellow", name="inner_upper")
        kit.beam(inner, lower, color="yellow", name="inner_lower")
        kit.beam(upper, pen, color="red", name="upper_pen")
        kit.beam(lower, pen, color="red", name="lower_pen")
        return kit


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
