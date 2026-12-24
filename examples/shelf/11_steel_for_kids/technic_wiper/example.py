# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Wiper
#
# Steel for Kids, first build: a windscreen wiper from three Technic-style beams. The motor turns a 3-hole red crank;
# a 7-hole yellow beam pushes an 11-hole blue wiper arm that swings on a pin in the frame. The crank goes all the way
# round while the arm only swings back and forth: a crank-rocker four-bar, the machine inside real wipers.
#
# Four parts (the frame, crank, push beam, wiper arm) and four pins make one loop: three pins are in Steel's
# articulation tree and the fourth closes the loop (a REVOLUTE closure, 5 rows). The motor ramps to 30 rpm over 1 s.
# Real size: holes 8 mm apart, beams of about 0.2 g per hole.
#
# check turns the motor three times and scores every frame against the kit's own kinematics (common/technic_kit.py):
# every part within 0.5 mm of where the beams put it, the loop shut to 0.1 mm, the motor on its command.
#
# Command: python -m shelf play technic_wiper
#
###########################################################################

from typing import ClassVar

import newton
import newton.examples

from common.technic_example import TechnicExample
from common.technic_kit import Kit


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (0.03, -0.18, 0.12), "target": (0.02, 0.0, 0.075)}

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("wiper", origin=(0.0, 0.0, 0.05))
        motor = kit.motor(0, 0, rpm=30)
        crank = motor.hole(2, angle=90, name="crank_pin")
        pivot = kit.pivot(6, 0, name="arm_pivot")
        elbow = kit.join(crank, 6, pivot, 4, side="up", name="elbow")
        blade = kit.along(pivot, elbow, 10, name="blade")
        kit.beam(motor.center, crank, color="red", name="crank")
        kit.beam(crank, elbow, color="yellow", name="push_beam")
        kit.beam(pivot, elbow, blade, color="blue", name="wiper_arm")
        return kit


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
