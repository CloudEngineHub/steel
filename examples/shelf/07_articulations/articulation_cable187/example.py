# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Cable187
#
# A fixed 7-DOF revolute arm holds a 60-link cable of ball-jointed capsules out horizontally and lets go:
# 187 DOFs in one articulation, self-collision on. --env ground drops the cable on a ground plane,
# --env air lets it swing free. No loops: the work is the articulated-body mass solve of a long tree.
#
# The scene comes from common/largeart_scenes.py (the large-articulation scaling study's cable187).
# check scores the study's tier H: penetration and the trajectory against reference_<env>.npz, float64 MuJoCo C
# rollouts that make_reference.py next to this file regenerates.
#
# Command: python -m shelf run articulation_cable187 [--env air --solver steel_air]
#
###########################################################################

from typing import ClassVar

import newton.examples

from common.largeart_scenes import LargeArticulationExample


class Example(LargeArticulationExample):
    file = __file__
    scene = "cable"
    size = 60  # cable links: 7 + 3 x 60 = 187 DOFs
    camera: ClassVar = {"eye": (1.2, -3.2, 1.3), "target": (0.7, 0.0, 0.5)}
    max_trajectory_error: ClassVar = {"ground": 5e-3, "air": 5e-3}  # [m] the study's tier-H bound


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
