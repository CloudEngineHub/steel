# NIST ten-part assembly (Isaac Lab port)

A Franka arm picks ten parts off a table and inserts them into a NIST task board, driven by a pretrained policy:
nuts onto bolts, pegs into holes, a gear onto its shaft and USB-A, RJ45, D-sub and waterproof connectors into their
sockets. Every contact between a part and a fixture is a mesh against a signed distance field.

This is a standalone Newton port of the NIST demo (`examples/demos/nist.py`) in
[isaac-sim/IsaacLab#9177](https://github.com/isaac-sim/IsaacLab/pull/9177), ported from the pull request's head
commit `2a28cad06`. It runs without Isaac Lab: Newton's `ModelBuilder` imports the same USD assets, Newton's
`CollisionPipeline` collides them and `SolverSteel` steps them. The demo and the alphaNIST policy are by
[ooctipus](https://github.com/ooctipus); the policy was trained in MuJoCo Warp.

```
uv sync --extra policy                                      # the policy needs torch
uv run python -m shelf play nist_assembly                   # Steel + rolling friction, 4 boards
uv run python -m shelf play nist_assembly --solver steel    # Steel without rolling friction
uv run python -m shelf play nist_assembly --viewer null --world-count 4 --seed 1703 --deterministic \
    --num-frames 3500 --record outputs/nist_1703                # a replay of every board's first episode
uv run python -m shelf check nist_assembly
```

The first run downloads the policy and about 120 MB of USD (for the default part set) from Isaac Lab's public content
(`omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab`) into
`~/.cache/steel-shelf/isaaclab-nist` (`STEEL_SHELF_CACHE` moves it). The policy and the USD assets are not
bundled here; the ported code keeps Isaac Lab's BSD-3-Clause notice (see *Provenance*).

## What the port reproduces

The example rebuilds the demo's scene, physics settings, policy inputs and resets, so that the same seed gives the
same board. Run against Isaac Lab's demo on the same Newton build and seeds, the finalized models agree on every
body mass, centre of mass and inertia, every collider's material, gap, margin, SDF and friction mode, and every drive
gain, limit, armature and target mode. The reset poses agree to 1e-16 rad, the policy's robot observations are
bitwise identical and its per-part observations agree to 1.2e-7, and the first actions agree to 6e-6. With
`--deterministic` on both sides, the arm follows the same path to within 3e-7 m until the first parts land. From
there those small differences grow through contact and the runs separate. For scale, two default (nondeterministic)
runs of the same stack are already millimetres apart when the parts land. Over the same 32 seeds of four boards,
Isaac Lab and this example finish with:

| Preset | Isaac Lab demo | This example | Boards lost (part left the workspace) |
|---|---|---|---|
| `steel_rolling` | 82.0% (105/128) | 83.6% (107/128) | 1 / 2 |
| `steel` | 55.5% (71/128) | 60.9% (78/128) | 24 / 23, 19 / 18 of them the 16 mm round peg |

Complete boards over every board's first 140 s episode; the remaining boards timed out with parts still loose.

| | |
|---|---|
| Scene | Franka (`franka_panda.usda`, gripper colliders only), the NIST board, the fixtures and ten loose parts per world; `--selection-seed` picks ten of the 19 part types (the default, 1701, picks the demo's set) and `--seed` seeds each reset |
| Timing | 100 Hz physics with 8 Steel substeps, policy at 25 Hz, 140 s episodes |
| Contacts | Texture SDF on every finite collider: resolution 256 and a +-5 mm band on parts and fixtures, resolution 64 elsewhere; 5 mm contact gap on parts and fixtures; contacts between the kinematic board and fixtures are skipped |
| Materials | mu 0.75 on parts, board, fixtures and fingers; ground mu 1.0 |
| Arm | the demo's implicit drives (stiffness 600 to 50, damping 50 to 15, armature 0.61 to 0.21), joint limits on; gravity is cancelled with a per-link body force, as the demo does for Steel |
| Policy | TorchScript; robot history [N, 195] and per-part history [N, 5, 10, 40]; relative joint targets re-applied every physics step and a binary gripper |
| Success | all ten parts seated (2.5 mm laterally, 1 mm deep, 0.025 rad tilt); a part leaving the workspace ends the episode |

## Presets

`steel_rolling` (the default) adds 1 mm of rolling friction to the loose parts
(`ShapeFrictionMode.SLIDING_ROLLING`, `mu_rolling = 0.001`). Without it the 16 mm round peg, when it lands on its
side, rolls off the edge of the workspace before the arm reaches it. `steel` is plain Steel at 12 iterations,
kept to show that failure; `steel_rolling` runs four. With only rolling friction changed, on the same 32 seeds of
four boards, the boards lost go from 23 to 1 at 12 iterations (18 to 0 of them the round peg) and from 43 to 2 at
four iterations (36 to 0).

Both presets differ from the demo's own Steel settings (`iterations=8`, `baumgarte=0.05`, joint limits off,
`free_body_constraint_max=4096`), which assembled about half the boards: joint limits on, Baumgarte 0.2,
`contact_gap_gate=0` (no rows for contacts that are still apart), `free_body_constraint_max=1280` and no contact
generation between the board and its fixtures, which never move relative to each other. The parity runs above used
these settings on both sides.

`check` runs four boards of seed 1701 for one full episode and fails on any board left unfinished, on fewer
complete boards than the preset's `check_min_success`, or on dropped contact rows.

## Replays

`--record DIR` writes every world's first episode for the NIST replay viewer: `manifest.json`, a pose stream per
world (`pub/`, every policy step, or with `--record-hz 100` every physics step in `hr/` plus each touching body
pair's net contact force and load centre) and `scene.glb`. `--deterministic` sorts contacts and fixes the solve order. On the build and
GPU the port was checked on, two runs of a seed matched bitwise over the first 50 policy steps.

## Provenance

- Code: ported from `examples/demos/nist.py` in [isaac-sim/IsaacLab#9177](https://github.com/isaac-sim/IsaacLab/pull/9177)
  (head `2a28cad06`), Copyright (c) 2022-2026 The Isaac Lab Project Developers, BSD-3-Clause
  (`licenses/IsaacLab-BSD-3-Clause.txt`). The part table, constants and reset sampling are copied; the scene,
  stepping, observations and actions are rewritten on Newton.
- Policy: `demo-alphaNIST.pt` by ooctipus, trained in MuJoCo Warp, downloaded at run time.
- Assets: the Franka, the NIST board, fixtures and parts are downloaded at run time from Isaac Lab's public content
  and remain under their own terms (see `licenses/runtime-assets/isaaclab-nist.txt`).
