# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Reference for the Robotiq 2F-85 curl grasp (loop_robotiq_curl/example.py)
#
# Writes reference.json from the float64 reference series of the Robotiq curl tuning study (the grippers scaling
# study's row and its Steel and MJWarp re-tunes), made by the study's tooling (not included) from a run of its
# reference integrator. That integrator is solver-independent: the
# 2F-85's planar linkage with the loop closures eliminated in closed form, compliant contacts in the rigid limit
# (k = 1e10 N/m, h = 0.33 us, 51,200 steps per 60 Hz frame), the real pad / palm friction (pads 0.6, palm 1.0), the
# same drive, spring, damping and transport script as the example. Convergence (study README): the scored window
# means move by < 6e-4 deg and < 6e-5 mm under h / 4, h * 16, k / 10 or a rigid contact law, >= 100x below the
# check's limits.
#
# reference.json keeps, at full float64 precision:
#   windows   the reference's window means (grasp 1.6-2.0 s, lifted 2.9-3.2 s, after_shake 5.5-6.0 s) of the pad
#             pitch [deg] and the ball centre in the base frame minus its spawn value [mm], computed from the full
#             1,200 Hz series (the example scores its window means against these)
#   end       the last sample (t = 6 s) of the same two signals (the all-world end-state check)
#   series    t [s], pitch [deg], ball_b [mm] (x, y, z), tilt [deg] decimated to the example's 60 Hz frames (every
#             20th sample of the 1,200 Hz series, so the frame times are exact samples); used for the transport
#             errors the check prints, not for the pass/fail tiers
#
# The study's series is not shipped, so reference.json is a frozen external study output that cannot be
# regenerated from this repo; with the series at hand:
#     python make_reference.py --series PATH/SERIES.npz
#
###########################################################################

from __future__ import annotations

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 60
WINDOWS = {"grasp": (1.6, 2.0), "lifted": (2.9, 3.2), "after_shake": (5.5, 6.0)}


def window_means(t, pitch, ball_b):
    """Mean pad pitch [deg] and ball_b [mm] over each scored window (inclusive ends, as the example scores)."""
    out = {}
    for name, (a, b) in WINDOWS.items():
        m = (t >= a - 1e-9) & (t <= b + 1e-9)
        out[name] = {"pitch": float(pitch[m].mean()), "ball_b": [float(x) for x in ball_b[m].mean(axis=0)]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--series", required=True, help="the study's float64 reference series (not shipped)")
    ap.add_argument("--out", default=os.path.join(HERE, "reference.json"))
    args = ap.parse_args()
    d = np.load(args.series)
    t, pitch, ball_b, tilt = (np.asarray(d[k], dtype=np.float64) for k in ("t", "pitch", "ball_b", "tilt"))
    step = round(1.0 / (FPS * float(t[1] - t[0])))
    assert abs(step * (t[1] - t[0]) * FPS - 1.0) < 1e-9, "series rate is not a multiple of 60 Hz"
    sel = np.arange(0, len(t), step)
    assert np.allclose(t[sel], np.arange(len(sel)) / FPS, atol=1e-12)
    ref = {
        "source": "float64 series of the Robotiq curl tuning study's independent reference integrator (not shipped); "
        "written by make_reference.py",
        "params": json.loads(str(d["meta"])),
        "windows": window_means(t, pitch, ball_b),
        "end": {"pitch": float(pitch[-1]), "ball_b": [float(x) for x in ball_b[-1]]},
        "series": {
            "t": [float(x) for x in t[sel]],
            "pitch": [float(x) for x in pitch[sel]],
            "ball_b": [[float(x) for x in row] for row in ball_b[sel]],
            "tilt": [float(x) for x in tilt[sel]],
        },
    }
    with open(args.out, "w") as f:
        json.dump(ref, f, indent=0)
        f.write("\n")
    print(
        f"wrote {args.out}: {len(sel)} frames, grasp pitch {ref['windows']['grasp']['pitch']:.6f} deg, "
        f"ball_b z {ref['windows']['grasp']['ball_b'][2]:.6f} mm"
    )


if __name__ == "__main__":
    main()
