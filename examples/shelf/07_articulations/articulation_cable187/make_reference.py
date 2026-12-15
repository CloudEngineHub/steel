# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Write reference_ground.npz and reference_air.npz next to this file: the scene's first 0.25 s as a float64
MuJoCo C rollout (128 substeps per 1/240 s frame, stiff converged contact), body origins [m] per frame.

These are the large-articulation scaling study's references (made by the study's tooling, not included, with the
same MuJoCo C settings), cut to the trajectory horizon example.py scores; this script regenerates them.
Run from examples/: python shelf/07_articulations/articulation_cable187/make_reference.py
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from common.largeart_scenes import FPS, mujoco_reference

if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE  # another folder, to compare with the shipped files
    out.mkdir(parents=True, exist_ok=True)
    for env in ("ground", "air"):
        body_pos, info = mujoco_reference("cable", 60, air=env == "air")
        np.savez_compressed(out / f"reference_{env}.npz", body_pos=body_pos, fps=FPS, info=json.dumps(info))
        print(env, body_pos.shape, info)
