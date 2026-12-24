# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Shaper
#
# Steel for Kids: the quick-return mechanism of a shaping machine, which planes metal with a tool on a ram that pushes
# slowly while it cuts and hurries back when it does not. The motor turns a 3-hole red crank at a steady speed; a pin in
# the crank's end slides along the lever, an 11-hole blue axle that swings on a pin in the frame, and a yellow link from
# the lever's top drives the ram, an axle sliding through a fixed teal beam. The pin pushes the lever one way while
# the crank goes the long way round its circle (227 degrees, the far side from the lever's pivot) and back while it
# goes the short way (133 degrees: 2 acos(2/5), with the crank 2 holes long and the pivot 5 holes from the motor), so
# the ram comes back 1.7 times as fast as it pushes. Shaping machines of the 1830s on (Joseph Whitworth's among
# them) worked so.
#
# The lever's ends are axles with a pin hole, for its two pins; the crank's pin has a cross hole for the lever in its
# head (a block on a rod: a slide between two moving parts). The crank, lever, link, block and ram make two loops:
# Steel's articulation tree has the ram's slide in the frame, the motor's axle, the lever's pivot, the block's slide
# along the lever and the ram's pin, and two pins close the loops, the crank's pin in the block and the lever's top
# (REVOLUTE closures, 10 rows). Steel closes loops at pins, so every slide is in the tree.
#
# check turns the motor three times and scores every frame against the kit's own kinematics (common/technic_kit.py):
# every part within 0.5 mm of where the beams put it, every loop shut to 0.1 mm, the motor on its command.
#
# Command: python -m shelf play technic_shaper
#
###########################################################################

from typing import ClassVar

import newton
import newton.examples

from common.technic_example import TechnicExample
from common.technic_kit import Kit


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (-0.01, -0.22, 0.13), "target": (-0.015, 0.0, 0.095)}

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("shaper", origin=(0.0, 0.0, 0.1))
        motor = kit.motor(0, 0, rpm=30)
        crank_pin = motor.hole(2, angle=90, name="crank_pin")
        pivot = kit.pivot(0, -5, name="lever_pivot")
        top = kit.along(
            pivot, crank_pin, 10, name="lever_top"
        )  # the lever points from its pivot through the crank's pin
        guide = kit.guide(5, 6, direction="right", name="ram_guide")
        ram_pin = kit.slide(top, 4, guide, side="left", name="ram_pin")
        kit.beam(motor.center, crank_pin, color="red", name="crank")
        lever = kit.rod(pivot, top, color="blue", name="lever")
        kit.sleeve(lever, crank_pin, name="crank_block")
        kit.beam(top, ram_pin, color="yellow", name="link")
        kit.piston(guide, ram_pin, length=13, color="light_grey", name="ram")
        # the ram slides through the bottom hole of a fixed beam that stands up from it
        kit.beam(guide, kit.pivot(5, 8, name="bearing_top"), color="azure", name="ram_bearing")
        return kit


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
