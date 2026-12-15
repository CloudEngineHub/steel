# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Reference data for loop_iit_softfoot (reference.json)
#
# The reference run is MuJoCo C (mujoco 4.1.0, float64) on the same rig and foot as example.py, written as MJCF by
# the study's builder: every contact, joint limit and equality at solref (2 dt, 1) and solimp (0.9999, 0.9999,
# 0.001, 0.5, 2), Newton solver to 1e-12, implicitfast, the rig drives applied from the continuous-time targets, at
# dt = 1 / (60 x 1280) = 13 us; body poses recorded at the 631 frames of 1/60 s (frame 0 = t 0). Against a run at half
# that step it moves the gated hold angles by 3e-6 deg, penetration by 1.3e-5 mm and closure gaps by 9.3e-7 mm.
# Produced in the grippers scaling study's IIT SoftFoot row by the study's tooling (not included); the float64
# series it wrote (REF_NPZ below) is not shipped either, so reference.json cannot be regenerated from this repo.
#
# check needs only the phalanx angles in the six load holds (mean over each hold's last 0.2 s, 6 x 45 values); this
# script computes them from the reference poses with example.py's own geometry code and writes them, with the
# reference's own metrics for information, to reference.json. With --mech it also compares the model example.py
# builds from softfoot.xml with the study's model arrays (not shipped; the arrays the reference run and the tuning
# used).
#
# Usage (from examples/):
#     python shelf/06_looped_linkages_contacts/loop_iit_softfoot/make_reference.py REF_NPZ [--mech MECH_NPZ]
#
###########################################################################

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]  # examples/


def load_example():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("softfoot_example", HERE / "example.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare_mech(mech, path):
    """Largest difference between the model's arrays and the study's model arrays."""
    z = np.load(path, allow_pickle=False)
    assert [str(x) for x in z["names"]] == mech.names, "body names differ"
    assert [str(x) for x in z["jn"]] == mech.jn, "joint names differ"
    out = {}
    for key in ("pos", "quat", "mass", "com", "inertia", "janc", "jax", "lim", "arm", "damp", "stiff", "loop_a1",
                "loop_a2", "box_pos", "box_quat", "box_half"):  # fmt: skip
        a, b = np.asarray(getattr(mech, key), dtype=np.float64), z[key].astype(np.float64)
        fin = np.isfinite(b)
        assert a.shape == b.shape and (np.isfinite(a) == fin).all(), key
        out[key] = float(np.abs(a[fin] - b[fin]).max()) if fin.any() else 0.0
    mimic = np.array([[a, b, c0, c1] for a, b, c0, c1 in mech.mimic])
    out["mimic"] = float(np.abs(mimic - np.column_stack([z["mimic_j1"], z["mimic_j2"], z["mimic_c"]])).max())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ref", help="the study's float64 reference run (not shipped; body_q [631, 95, 7])")
    ap.add_argument("--mech", help="the study's model arrays (not shipped), to compare with the model built here")
    ap.add_argument("--out", default=str(HERE / "reference.json"))
    args = ap.parse_args()

    ex = load_example()
    mech = ex.build_mech()
    if args.mech:
        print("model vs --mech arrays, max abs difference:", json.dumps(compare_mech(mech, args.mech)))
    body_q = np.load(args.ref)["body_q"].astype(np.float64)
    fps = 60
    assert body_q.shape == (round(ex.DURATION * fps) + 1, mech.nb, 7), body_q.shape
    geo = ex.Geometry(mech)
    holds = ex.hold_windows()
    means = ex.hold_means(geo, body_q, fps)
    assert len(means) == len(holds)
    facts = ex.score(body_q[:, None], means, mech, fps)  # the reference against itself (angle error 0)
    data = {
        "description": "IIT SoftFoot rig: float64 MuJoCo reference (dt 13 us), phalanx angles in the 6 load holds",
        "source": "IIT SoftFoot row of the grippers scaling study: float64 series (not shipped) via make_reference.py",
        "fps": fps,
        "frames": int(body_q.shape[0] - 1),
        "holds": [
            {
                "station": ["bar", "step", "rock"][st],
                "load": [None, "L1 110 N", "L2 235 N"][lv],
                "t_ramp_end_s": t0,
                "t_hold_end_s": t1,
            }
            for st, lv, t0, t1 in holds
        ],  # fmt: skip
        "phalanges": [mech.names[i] for i in mech.phalanges],
        "hold_phalanx_angles_rad": [[float(x) for x in m] for m in means],
        "reference_metrics": {k: (round(v, 9) if isinstance(v, float) else v) for k, v in facts.items()},
    }
    with open(args.out, "w") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
    print(f"wrote {args.out}: {len(means)} holds x {len(means[0])} phalanges; reference metrics {facts}")


if __name__ == "__main__":
    main()
