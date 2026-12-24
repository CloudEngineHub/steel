# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Technic Schmidt
#
# Steel for Kids: a Schmidt coupling, which joins two shafts that are not in line and turns the second exactly as fast
# as the first, at every moment of the turn. Three discs, each a triangle of 7-, 9- and 11-hole beams (6, 8 and 10 holes
# apart: a right triangle), are joined by six 5-hole black links. The red disc turns on the motor's axle, which comes
# from the back frame; the blue disc turns on a pin from the front frame, 6 holes across and 2 up. Each set of three
# links is three parallelograms, so each disc keeps the same angle as the one before it, and the yellow disc between
# them turns in place. A real Schmidt coupling (Richard Schmidt, 1960s) lets the shafts move apart while it turns.
#
# The two shafts come from opposite sides because each disc sweeps over the other's shaft: a front frame (a bar on
# posts in front of the machine, tied to the back frame below it) holds the output pin.
#
# Ten parts (the frame, three discs, six links) and fourteen pins make five loops: nine pins are in Steel's
# articulation tree and five close the loops (REVOLUTE closures, 25 rows). Each stage's third link is one more than the
# motion needs (two parallel links would carry the disc round), but where two links line up a parallelogram can fold
# the wrong way, and the third holds it. Steel's loop solve takes the redundant rows in its stride.
#
# check turns the motor three times and scores every frame against the kit's own kinematics (common/technic_kit.py):
# every part within 0.5 mm of where the beams put it, every loop shut to 0.1 mm, the motor on its command.
#
# Command: python -m shelf play technic_schmidt
#
###########################################################################

import math
from typing import ClassVar

import newton
import newton.examples

from common.technic_example import TechnicExample
from common.technic_kit import Kit

CORNER = math.degrees(2.0 * math.asin(0.6))  # [deg] the triangle's right angle, seen from the middle of its long side


class Example(TechnicExample):
    file = __file__
    camera: ClassVar = {"eye": (0.04, -0.26, 0.14), "target": (0.02, 0.0, 0.09)}

    @staticmethod
    def make_kit() -> Kit:
        kit = Kit("schmidt", origin=(0.0, 0.0, 0.1))
        motor = kit.motor(0, 0, rpm=30)
        output = kit.pivot(6, 2, name="output", front=True)
        # the red input disc: its long side through the motor's axle, every corner 5 holes from it
        red = [motor.hole(5, 0, name="in_a"), motor.hole(5, 180, name="in_b"), motor.hole(5, CORNER, name="in_c")]
        # the blue output disc: the same triangle about the output pin, at the same angle
        blue = [kit.parallel(motor.center, h, output, name=f"out_{k}") for k, h in zip("abc", red, strict=True)]
        # the yellow middle disc: 4 holes from both, at the same angle again
        yellow_a = kit.join(red[0], 4, blue[0], 4, side="up", name="mid_a")
        yellow = [yellow_a] + [kit.parallel(red[0], yellow_a, h, name=f"mid_{k}") for k, h in zip("bc", red[1:])]
        yellow_centre = kit.parallel(red[0], yellow_a, motor.center, name="mid_centre")
        for holes, centre, color, name in (
            (red, motor.center, "red", "input"),
            (yellow, yellow_centre, "yellow", "middle"),
            (blue, output, "blue", "output"),
        ):
            kit.beam(holes[0], centre, holes[1], color=color, name=f"{name}_long")
            kit.beam(holes[0], holes[2], color=color, name=f"{name}_short")
            kit.beam(holes[1], holes[2], color=color, name=f"{name}_side")
        for k in range(3):
            kit.beam(red[k], yellow[k], color="black", name=f"link_in_{k}")
            kit.beam(yellow[k], blue[k], color="black", name=f"link_out_{k}")
        return kit


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
