# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Oldham
#
# Steel for Kids: an Oldham coupling, which joins two shafts that are side by side but not in line and turns the second
# exactly as fast as the first. The motor turns a red cross of two 9-hole beams; the blue 9-hole beam turns on a pin
# from the front frame, 3 holes across and 1 up. Each carries a rod (an axle held a layer away by an axle with a pin
# hole at each end), the two rods at right angles, and a yellow cross block slides along both: one rod goes through
# its round hole and the other through its cross hole, a layer apart. The block keeps the rods square, so the blue
# beam turns with the red cross, and the block runs round a small circle, twice for every turn: its pen draws it.
# John Oldham made the first one for a mill in Dublin, around 1820.
#
# Two parts and the block make one loop: Steel's articulation tree has the motor's axle and the block's slides on both
# rods, and the output's pin closes the loop (a REVOLUTE closure, 5 rows).
#
# check turns the motor three times and scores every frame against the kit's own kinematics (common/technic_kit.py):
# every part within 0.5 mm of where the beams put it, the loop shut to 0.1 mm, the motor on its command.
#
# Command: python -m shelf play technic_oldham
#
###########################################################################

from typing import ClassVar

import newton
import newton.examples

from common.technic_example import TechnicExample
from common.technic_kit import Kit


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (0.03, -0.2, 0.14), "target": (0.012, 0.0, 0.1)}
    pens: ClassVar = {"block": (0.85, 0.1, 0.45)}

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("oldham", origin=(0.0, 0.0, 0.1))
        motor = kit.motor(0, 0, rpm=30)
        red = [motor.hole(4, angle, name=f"in_{angle}") for angle in (0, 90, 180, 270)]
        output = kit.pivot(3, 1, name="output", front=True)
        # the blue beam: square to the red rod, through the output's pin
        blue = [
            kit.parallel(motor.center, red[1], output, name="out_a"),
            kit.parallel(motor.center, red[3], output, name="out_b"),
        ]
        block = kit.meet(red[0], red[2], blue[0], blue[1], name="block")  # where the two rods cross
        kit.beam(red[0], motor.center, red[2], color="red", name="input_bar")
        kit.beam(red[1], motor.center, red[3], color="red", name="input_cross")
        kit.beam(blue[0], output, blue[1], color="blue", name="output_bar")
        input_rod = kit.rod(red[0], red[2], name="input_rod")
        output_rod = kit.rod(blue[0], blue[1], name="output_rod")
        kit.sleeve(input_rod, block, name="block_on_input")
        kit.sleeve(output_rod, block, name="block_on_output")
        return kit


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
