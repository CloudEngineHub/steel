# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Chebyshev
#
# Steel for Kids: Chebyshev's lambda linkage, from three Technic-style beams. The motor turns a 3-hole red crank; an
# 11-hole blue leg hangs from the crank's pin and from a 7-hole yellow rocker that swings on a pin in the frame. The
# foot, at the end of the leg, moves along a straight line for half of every turn, then lifts away and comes back on a
# curve: a pen in the foot draws a "D". Pafnuty Chebyshev found these lengths in the 1850s, and machines that walk
# still use them, because a foot that moves on a straight line does not bob up and down.
#
# Four parts (the frame, crank, rocker, leg) and four pins make one loop: three pins are in Steel's articulation tree
# and the fourth closes the loop (a REVOLUTE closure, 5 rows). The lengths are 2, 4, 5 and 5 holes (Chebyshev's 1, 2,
# 2.5 and 2.5) and the foot is 10 holes from the crank's pin: on that line it stays within 0.2 mm of straight.
#
# check turns the motor three times and scores every frame against the kit's own kinematics (common/technic_kit.py):
# every part within 0.5 mm of where the beams put it, the loop shut to 0.1 mm, the motor on its command.
#
# Command: python -m shelf play technic_chebyshev
#
###########################################################################

from typing import ClassVar

import newton
import newton.examples

from common.technic_example import TechnicExample
from common.technic_kit import Kit


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (-0.025, -0.17, 0.1), "target": (-0.03, 0.0, 0.068)}
    pens: ClassVar = {"foot": (0.85, 0.1, 0.45)}

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("chebyshev", origin=(0.0, 0.0, 0.1))
        motor = kit.motor(0, 0, rpm=30)
        crank = motor.hole(2, angle=90, name="crank_pin")
        pivot = kit.pivot(-4, 0, name="rocker_pivot")
        knee = kit.join(crank, 5, pivot, 5, side="down", name="knee")
        rocker_end = kit.along(pivot, knee, 6, name="rocker_end")  # a 7-hole beam: Technic beams have odd lengths
        foot = kit.along(crank, knee, 10, name="foot")
        kit.beam(motor.center, crank, color="red", name="crank")
        kit.beam(pivot, knee, rocker_end, color="yellow", name="rocker")
        kit.beam(crank, knee, foot, color="blue", name="leg")
        return kit


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
