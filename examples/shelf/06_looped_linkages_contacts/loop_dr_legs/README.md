# DR Legs (loop_dr_legs)

Disney Research's DR Legs: a pair of legs with 31 bodies and 36 hinges, 2.47 kg, whose knees are four-bar linkages and
whose ankles close spatial loops (6 loops in all). Twelve hinges are driven servos.

- **Source.** `newton/examples/kamino/example_kamino_robot_dr_legs.py` at skild-ai/newton 7565a26b1, converted to read
  its presets (the default `--scene flat`).
- **Model.** `disneyresearch/dr_legs/usd/dr_legs_with_meshes_and_boxes.usda` and the walking clip
  `dr_legs/animation/dr_legs_animation_100fps.npy` from newton-assets at the example's pinned revision
  `261cd1f429619d8ef4f546bd788ab9dea906b5e1`. Downloaded at run time (`newton.utils.download_asset`), not bundled.
  Licence: Disney Research's licence for the asset, `licenses/runtime-assets/disneyresearch--dr_legs.txt`.
- **Colliders.** The pelvis box and two 117 x 70 x 3 mm foot boxes (the asset's collision boxes).

## Scenes

`--scene flat` (default) is the original: the legs on a ground plane, standing (`--animated` plays the clip). Its
presets are `[steel]`, `[kamino]` and `[kamino_dvi]`.

`--scene drop`, `push`, `walk`, or a comma-separated sequence (`drop,push,walk`), puts the legs on seeded rough terrain.
A sequence runs its scenes back to back, each from a reset of every world to its start pose (as the study's runner
does). These scenes are the DR Legs row of the "Legged robots on terrain" section of the Steel legged-scaling
study; their presets are `[steel_terrain]`, `[mujoco_terrain]` and `[kamino_terrain]`. Code: `dr_legs_terrain.py`
and the `_init_terrain` / `_build_terrain_solver` / `_test_final_terrain` methods of `example.py`.

- **drop**: 3 s stance with the driven hinges held at q = 0, from 2 cm above the terrain (the lowest sole point; soles
  parallel to the least-squares plane of the terrain under them).
- **push**: the drop scene plus a 10 N lateral (+y) push on the pelvis for 0.1 s at t = 1 s.
- **walk**: the clip's 22.4 s on the 12 driven hinges, sample in effect at each substep start (zero-order hold of the
  100 Hz clip, the same continuous-time command for every substep count), from the same start pose. The timing scene.

```bash
python -m shelf run loop_dr_legs --solver steel_terrain --scene walk --world-count 64
python -m shelf bench loop_dr_legs --solver steel_terrain --world-count 1024 --frames 100 --warmup 50 --scene walk
```

### Model changes for the terrain scenes (all solvers)

- Steel and MuJoCo-Warp take the stage the flat scene builds for Steel (`_articulated_stage`, an in-memory edit): an
  articulation root, one parent joint per body (the driven one where a body has two), a FREE pelvis, 30 tree hinges and
  the other 6 hinges as REVOLUTE loop closures (`j5_l_i`, `j5_r_i`: the spatial ankle loops; `j9_*`: the knee
  four-bars). Kamino takes its native maximal-coordinate scene from the same file (36 hinges as constraints).
- Actuator: the example's animated mode (the 12 driven hinges at ke 150 N m/rad, the USD's kd 1 N m s/rad and effort
  limit 100 N m, joint damping 0) plus a servo rotor armature of 0.011 kg m^2 on the 12 driven hinges (passive hinges 0).
  The armature is the example's own value (its non-animated mode). Without it the driven ankle hinge carries only a 6 g
  bracket in the tree and MuJoCo (C and Warp), which integrates actuator stiffness explicitly, cannot run the robot at
  any step down to 62.5 us; the study gives every solver the same model.
- Friction 0.55 on every shape, robot and terrain: the example's effective foot-ground pair (robot 0.1 and ground 1.0,
  averaged by Kamino and Steel), one value everywhere so no combine rule matters (MuJoCo takes the maximum).
- Contact margin 1e-6 m on every shape (the example's value); the contact gap is the preset's `model.rigid_gap`, set on
  the robot's and the terrain's shapes. Steel's default angular damping of the floating pelvis (0.05 1/s) is zeroed
  (`model.rigid_body_angular_damping` in `[steel_terrain]`).
- Collision runs every substep through Newton's `CollisionPipeline` for every solver (Kamino's own detector off).

### Terrain

`dr_legs_terrain.patch`: the LeRobot terrain generator of the study scaled by the leg-length ratio 0.40 (hip to sole
0.264 m against 0.667 m): uniform noise on an 8 cm lattice, bilinear onto a 1 cm grid, half range 2, 4 or 6 mm; a slope
of 0 to 0.05 rad in a random direction; on one patch in three a 4 to 8 mm step edge through a point within 5 cm of the
robot. Patches are 2.4 m x 2.4 m heightfields (241 x 241 samples; the clip walks 0.93 m in +x), built in code from
`terrain_seeds.json`: 64 seeds that passed a MuJoCo C screen (drop and push at 0.5 and 1 ms: finite, no fall, tilt under
12 deg). World w of W stands on variant floor(64 w / W). All worlds share the origin and each collides only with its
own patch; the viewer spreads them out for display only.

## Check and tiers

The terrain presets' check runs `--scene drop,push,walk --world-count 64` (1,420 frames). With 64 worlds the sampled
worlds 0, 8, ..., 56, 63 stand on terrain variants 0, 8, ..., 56, 63, the variants of the reference. `test_final` holds
the row's tier H (fixed in the study before any tuning run):

| metric | limit | measured on |
|---|---|---|
| finite body poses | every frame | every world, every scene |
| no capacity overflow | contact buffer, triangle pairs, MuJoCo contacts and rows; Steel rows (`shelf check`) | every scene |
| no stance fall (tilt > 30 deg or pelvis 0.10 m below its start) | none | every world, drop and push |
| closure gap of the 6 cut hinges, peak | 0.1 mm | sampled worlds, every frame of every scene |
| sole penetration, peak / p99 | 1.0 mm / 0.5 mm | sampled worlds, every scene, frames before the robot first goes down |
| drop tracking: pelvis position / orientation / 36 hinge angles | 16.7 mm / 3.30 deg / 1.68 deg | sampled worlds vs the reference |
| push tracking: pelvis position / orientation / 36 hinge angles | 37.6 mm / 10.4 deg / 2.63 deg | sampled worlds vs the reference |
| walk: the robot on variant 0 stays up (tilt < 60 deg, pelvis > 0.12 m above the terrain) | | world 0 |

Penetration is geometric and identical for every solver: the sole's bottom-face points against the heightfield
triangulation, and terrain vertices inside the sole footprint and its box slab. A robot that has fallen while walking
lies with a sole on edge, where that measure reads the terrain inside the slab, so penetration stops at the frame the
robot first goes down (tilt 45 deg or 15 cm drop). The tracking limits are 1.5 x the largest disagreement between the
study's three references (floors 3 mm / 0.5 deg / 0.5 deg).

**Reference.** `reference_terrain.npz` is a Steel self-reference and a frozen study output that this repo cannot
regenerate: the study's R1 (Steel serial PGS, 128 iterations, 1 ms steps, 256 rows) on the
9 terrain variants 0, 8, ..., 56, 63, drop and push, float64: pelvis pose every frame and the 36 hinge angles every
second frame (decimated to keep the file at 0.45 MB; the check compares hinge angles on those frames). R1 agrees with R2
(Steel 256 iterations, 0.5 ms) to 3.3 mm / 0.57 deg (drop) and 6.5 mm / 1.2 deg (push) and with MuJoCo C (implicitfast
0.25 ms, elliptic cones) to 11 mm / 2.2 deg and 25 mm / 7.0 deg; the push spread comes from 2 to 3 rocking-sensitive
variants where the push rocks the stance onto a sole edge. `terrain_seeds.json` is an input (the terrain variants),
not a reference.

**Walking falls.** The clip is an open-loop gait: on this terrain about one world in nine falls with every solver and
with the references (R1 and MuJoCo C both 17 of 160 worlds; R1 pooled over 1,184 worlds 11.3 %). The study's falls tier
(fall rate within 1 point of R1's, pooled over tens of thousands of worlds) is an ensemble statistic and is not part of
the check; the check prints the 64-world fall fraction and requires the robot on variant 0, which every reference and
preset walked in every recorded run, to stay up.

## Presets (terrain)

Study results (RTX PRO 6000, warp 1.20.0, mean ms per 20 ms frame of walk frames 50-150, 3 rounds per point; ladder 1
to 36,864 worlds, every solver stops at 65,536 on a model-build size limit of the heightfield elevations):

| preset | study tree | ms @1 / 1,024 / 16,384 | peak world-frames/s | tier H |
|---|---|---|---|---|
| `[steel_terrain]` | merge 238434e2 | 4.05 / 12.80 / 118.1 | 174k @ 32,768 | 30 of 30 runs |
| `[mujoco_terrain]` | main a43b52fbf | 4.05 / 16.68 / 165.9 | 122k @ 32,768 | every point |
| `[kamino_terrain]` | main ef410d6e9 | 5.42 / 27.26 / 283.6 | 58k @ 16,384 | 29 of 30 runs (push 38.3 mm once) |

This port at newton a43b52fbf (RTX PRO 6000, warp 1.19.0), worst tier metric over the sampled worlds and the three
scenes (closure mm, penetration peak / p99 mm, push pelvis position mm) and `shelf bench` (one pass of walk frames
50-150):

| preset | 1 world | 1,024 worlds | ms @1,024 / 16,384 (vs study) |
|---|---|---|---|
| `[steel_terrain]` | 0.037, 0.29 / 0.19, 1.2 | 0.040, 0.46 / 0.15, 7.7 | 13.0 / 122.7 (1.02x / 1.04x) |
| `[mujoco_terrain]` | 0.061, 0.55 / 0.25, 10.0 | 0.062, 0.58 / 0.27, 29.0 | 17.2 / 178.0 (1.03x / 1.07x) |
| `[kamino_terrain]` | 0.010, -0.07 / -0.11, 5.9 | 0.044, 0.07 / -0.12, 33.0 | 30.5 / 303.3 (1.12x / 1.07x) |

## Not ported

- The falls-rate ensemble tier (above) and the study's 3-round timing protocol (`shelf bench` times one pass).
- The references themselves: R1 was generated by the study's tooling (not included; Steel, 20 substeps, 128 iterations,
  `articulation_constraint_max` 256, contact gap 10 mm); only its compact record ships. R2 and MuJoCo C (R3) are
  described above.
- Kamino's own collision detector and MuJoCo's own contacts: every solver here uses Newton's pipeline, as in the study.
