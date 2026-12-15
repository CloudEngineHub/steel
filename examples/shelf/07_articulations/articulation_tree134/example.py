# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Example Tree134
#
# A free torso box with five revolute chains (two legs, two arms, a neck) of alternating x / y hinges:
# 134 DOFs in one articulation, self-collision on. --env ground stands it 5 cm above a ground plane and lets
# it collapse; --env air lets it fall freely. No loops: the work is the articulated-body mass solve of a
# wide tree under an 850:1 torso-to-link mass ratio.
#
# The scene comes from common/largeart_scenes.py (the large-articulation scaling study's tree134).
# check scores the study's tier H: penetration and the trajectory against reference_<env>.npz, float64 MuJoCo C
# rollouts that make_reference.py next to this file regenerates.
#
# Command: python -m shelf run articulation_tree134 [--env air --solver steel_air]
#
###########################################################################

from typing import ClassVar

import newton.examples

from common.largeart_scenes import LargeArticulationExample


class Example(LargeArticulationExample):
    file = __file__
    scene = "tree"
    size = 128  # revolute DOFs: 6 + 128 = 134 DOFs
    camera: ClassVar = {"eye": (2.4, -2.8, 1.3), "target": (0.0, 0.0, 0.5)}
    # [m] the study's tier-H bounds. Ground: 3 x the reference's own spread under a tiny nudge of the initial state (the
    # contact-rich fall is chaotic, so two near-identical references part by ~22 mm over the 0.25 s window). Air:
    # the integrator offset in free fall only (no contact), as for every free-falling tree. Measured at the pin:
    # Steel 16.9 mm and MuJoCo 6.9 mm on the ground, so the ground bound tolerates a ~3-4x larger trajectory error.
    max_trajectory_error: ClassVar = {"ground": 66e-3, "air": 10.2e-3}


if __name__ == "__main__":
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
