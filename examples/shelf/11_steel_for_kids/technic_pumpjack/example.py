# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Pumpjack
#
# Steel for Kids, second build: a nodding-donkey oil pump from Technic-style beams and two gears. The motor turns an
# 8-tooth gear that turns a 24-tooth gear two holes away, so the crank turns once for every three turns of the motor
# (and three times as strongly). The crank pushes a 9-hole pitman beam that rocks an 11-hole walking beam on its
# post: the far end, the horse head, nods up and down.
#
# Five parts (the frame, motor axle, crank axle, pitman, walking beam), the gear mesh and four pins: the motor and
# crank axles turn in the frame (tree joints), the gears are a mimic joint (crank = -1/3 x motor), and the loop
# crank -> pitman -> walking beam -> post closes with one REVOLUTE closure (5 rows). The motor ramps to 60 rpm.
#
# check turns the crank twice (six motor turns) and scores every frame against the kit's kinematics: every part
# within 0.5 mm, the loop shut to 0.1 mm, the crank within 0.5 deg of a third of the motor, the motor on command.
#
# Command: python -m shelf play technic_pumpjack
#
###########################################################################

from typing import ClassVar

import newton
import newton.examples

from common.technic_example import TechnicExample
from common.technic_kit import Kit


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (-0.01, -0.21, 0.09), "target": (-0.01, 0.0, 0.07)}

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("pumpjack", origin=(0.0, 0.0, 0.03))
        motor = kit.motor(0, -2, rpm=60)
        crank = kit.axle(0, 0, name="crank_axle")
        kit.mesh(motor.gear(8), crank.gear(24))  # 8 + 24 teeth: the axles are (8 + 24) / 16 = 2 holes apart
        crank_pin = crank.hole(2, angle=90, name="crank_pin")
        post = kit.pivot(-4, 8, name="post")
        tail = kit.join(crank_pin, 8, post, 5, side="right", name="tail")
        head = kit.along(post, tail, -5, name="head")
        kit.beam(crank.center, crank_pin, color="red", name="crank")
        kit.beam(crank_pin, tail, color="yellow", name="pitman")
        kit.beam(tail, post, head, color="black", name="walking_beam")
        return kit


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
