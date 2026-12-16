# LeRobot looped legs on rough terrain

The Hugging Face LeRobot humanoid legs with their real closed linkages, standing, squatting and taking a push on
seeded rough terrain under stiff motor PD drives, in many worlds. Per leg, a four-bar (crank, rod, shin) drives the
knee and two crank-rod pairs (a 2-RSS parallel mechanism) drive the two-axis ankle: six BALL loop closures in all
(18 closure rows), on a free-floating 13.31 kg robot with 12 motors.

This is the LeRobot humanoid legs row of the looped-linkage showcase (the Steel legged-terrain study with its Steel
re-run and MuJoCo-Warp re-tune), whose scene and harness come from the LeRobot terrain study (stage 1).

```
python -m shelf run loop_lerobot_legs                               # one world, squat, Steel
python -m shelf run loop_lerobot_legs --world-count 64 --scene push
python -m shelf check loop_lerobot_legs --every                     # squat at 64 worlds against tier H
python -m shelf bench loop_lerobot_legs --world-count 16384 --frames 390 --warmup 10
```

## Source and licence

- Model: [huggingface/lerobot-humanoid-model](https://github.com/huggingface/lerobot-humanoid-model) at
  `398fafc398043713732d08663f9473ccf17ffb72`, `models/bipedal_plateform_no_arms/mjcf/robot_fixed_base.xml`
  (onshape-to-robot export, serial legs), Apache-2.0. The full licence text is in `LICENSE` here and in
  `../../../licenses/lerobot-humanoid-model-Apache-2.0.txt`. The upstream repository has no NOTICE file.
- `lerobot_legs.xml` is the LeRobot terrain study's simulation model (md5 `3374c4d3...`). It is
  unchanged here. It was derived from the vendor MJCF in two steps, listed below.
- `lerobot_visual_meshes.npz` holds the vendor visual meshes (`mjcf/assets`), decimated, for drawing only (below).
- `reference.npz`, `terrain_seeds.json` and `example.py` are project-generated (Apache-2.0). `reference.npz` is a
  Steel self-reference and a frozen study output (see Reference below); `terrain_seeds.json` is an input.

### Modifications of the vendor model

The modifications come from two model-building steps (tooling not included): the loop gallery's added the linkages,
and the terrain study's then made the simulation model from that.

1. **Linkages added.** The serial chain is unchanged: hip z / x / y, knee, ankle y / x per leg. Each leg gets:
   - a knee crank on the femur at the knee-motor axis, which is driven;
   - a knee rod, ball-jointed at the crank pin;
   - two ankle cranks on the shin at the two ankle-motor axes, which are driven;
   - two ankle rods, ball-jointed at the cranks' spherical rod ends.

   Every pivot was measured from the vendor meshes in the CAD pose (q = 0), so each closure has zero gap at q = 0.

   - **Closures.** MuJoCo `<connect>` equalities close the rods onto the shin (knee) and the foot (ankle). Newton
     imports them as BALL loop joints, which are kept out of the articulation tree.
   - **Knee rod pin.** The real pin is a hinge bearing; here it is a ball joint. This adds a passive rod-spin DOF so
     that no closure row loses its Jacobian.
   - **Rod lengths.** The ankle-rod tube lengths come from the tube STLs in `huggingface/lerobot-humanoid-hardware`.
     No hardware file is bundled.
   - **Linkage masses and inertias.** They come from the part geometry with assumed densities: printed parts at
     700 kg/m^3 effective, steel studs at 7800 kg/m^3.
   - **Total mass.** The robot weighs 13.31 kg. This is the vendor's lumped inertials plus the linkage parts, which
     the gallery estimates counts about 6 % twice.
2. **Armature and damping.** The vendor-identified serial knee and ankle values (`config.json` `joint_properties`)
   were moved onto the motor joints, KE-equivalently: `diag(J^T A J)` and `diag(J^T D J)` with the closed-loop
   Jacobian at q = 0, dropping the off-diagonal coupling of the two ankle motors. This gives:

   | joint | armature [kg m^2] | damping [N m s] |
   | --- | --- | --- |
   | knee motor | 0.091 | 1.67 (right) / 1.45 (left) |
   | ankle motors | 0.029 | 0.18 |
   | passive knee and ankle hinges | 0.002 | none |
   | rod ball joints | 0.001 | none |

   The hips keep the vendor values.
3. **Limits and friction.** All joint position limits are off (`limited="false"`; the vendor ranges are recorded in
   the study). Frictionloss is 0 on every joint.
4. **Contacts.** Each foot's collision mesh (11,537 vertices) is replaced by a 150 x 60 x 10 mm box whose bottom face
   is the mesh's flat sole. The femur collision meshes and all visual meshes are removed (they are 42 MB). Self
   collision is off, and sole friction is 0.6 (vendor `config.json` `geom_properties.foot`).
5. **Applied in `example.py`.**
   - A free root at the torso.
   - Motor PD gains [N m/rad, N m s/rad]:

     | motors | ke | kd |
     | --- | --- | --- |
     | hip z, hip x | 300 | 10 |
     | hip y, knee motor | 400 | 12 |
     | ankle motors | 80 | 2 |

   - Effort limits: the vendor `forcerange` of the serial joint each motor replaces (hips and knee motor 88 N m,
     each ankle motor 44 N m).
   - No drive on the passive hinges or the rod joints.
   - The contact detection gap per solver (`model.rigid_gap`).
   - For Steel, no angular damping on the free root (Steel's default is 0.05 1/s; the reference and the other
     solvers have none).

When a viewer renders, `example.py` draws the vendor visual meshes from `lerobot_visual_meshes.npz` (290 KB): the
vendor MJCF's meshes (the linkage parts on the added crank and rod bodies, where the loop gallery mated them in the CAD
pose), merged per body and colour, loose parts under 4 mm dropped, decimated to 30,831 triangles (from 1,093,448) and
quantized to 16 bits per axis. The vendor model has no ankle-rod tubes (only their rod ends), so each ankle rod also
gets an orange capsule between its two balls. All are visual-only shapes (no mass, no collision); the sole boxes are
hidden (Show Collision brings them back). Headless runs (`check`, `bench`) build the study's model exactly.

## Scene

### Terrain

Each world has its own 1.6 m x 1.6 m heightfield patch: 65 x 65 samples, 2.5 cm apart. The patch is generated in code
from `terrain_seeds.json`, the 64 seeds the study kept out of 192 (the study's generator):

- uniform noise with a half range of 0.5, 1.0 or 1.5 cm on a 0.2 m lattice, interpolated bilinearly;
- a slope of up to 0.05 rad in a random direction;
- on one patch in three, a step edge of 1-2 cm within 12 cm of the robot.

World w stands on variant `(64 w) // W`. All worlds share the origin, and each world's robot collides only with its
own patch. The robot starts at q = 0 with both soles parallel to the least-squares terrain plane under them, and the
lowest sole point 3 mm above the terrain.

### Scenes

Control runs at 50 Hz: PD targets are held for each 20 ms frame.

| scene | length | what happens |
| --- | --- | --- |
| `drop` | 3 s, 150 frames | PD hold at q = 0 |
| `squat` | 7.8 s, 390 frames, the timing scene | Settle for 0.8 s. Then lower the pelvis 6 cm and raise it again, shift it 2.5 cm forward and back, and 4 cm left and right, with the feet planted. |
| `push` | 3 s, 150 frames | PD hold, with a 30 N push along +y on the torso for 0.1 s at t = 1 s |

The squat targets come from leg IK plus closed-loop motor IK in the study. `reference.npz` (`squat_targets`, 390 x 12,
float32) holds them exactly as the study's harness tabulated them.

## Check and tiers

In test mode the example measures 9 sampled worlds every frame, in float64, from body poses alone (the study's
`Probe`). The sampled worlds are 0, W/8, ..., 7W/8 and the last. The measurements are:

- **Closure gap:** the distance between the two anchors of each loop joint.
- **Sole penetration:** points on the sole's bottom face against Newton's heightfield triangulation, and terrain
  vertices inside the footprint against the face.
- **Falls:** pelvis tilt over 30 deg, or a pelvis drop of more than 0.25 m.
- **Tracking:** pelvis position, pelvis orientation and the 18 joint angles (12 motors plus the passive knee and ankle
  hinges), against the reference run on the same terrain variant.

`test_final` asserts tier H of the row (the study's, fixed 2026-12-09 before any tuning):

| metric | limit |
| --- | --- |
| closure gap, peak | 0.1 mm |
| sole penetration, peak / p99 | 1.0 / 0.5 mm |
| drop: pelvis position / orientation / joint error | 3.0 mm / 0.5 deg / 0.5 deg |
| squat: pelvis position / orientation / joint error | 11 mm / 1.0 deg / 1.0 deg |
| push: pelvis position / orientation / joint error | 5.5 mm / 1.7 deg / 0.5 deg |

It also asserts that:

- every world stays finite;
- no sampled world falls;
- the contact buffer and the contact reducer never overflow;
- MuJoCo-Warp sets no capacity-overflow bit;
- Steel drops no rows.

It prints the measured values as a `LEROBOT_METRICS {json}` line.

`check` runs the squat at 64 worlds, whose sampled worlds stand on exactly the 9 reference variants
(0, 8, ..., 56, 63). Run the other scenes with `--scene drop --num-frames 150` or `--scene push --num-frames 150`.

### Reference

The study's stiff reference ran Steel serial PGS with 128 iterations and 20 substeps (1 ms), colliding every substep
with a 5 mm gap. It ran on the 9 variants at Newton `2d6900ee5`. `reference.npz` is therefore a Steel self-reference
and a frozen study output that this repo cannot regenerate; `terrain_seeds.json` is an input, not a reference.
`reference.npz` keeps, per scene and variant, the pelvis pose and the 18 tracked joint angles at every second frame
(0, 2, 4, ...), in float64. The tracking errors are therefore maxima over those frames.

## Presets

Each preset is the page's tuned preset for this row. The comments in `presets.toml` give the settings, provenance and
the study's tier-H ladder for each one.

| preset | ms per frame at 1 / 1,024 / 16,384 worlds (study) | tier H held | first fail |
| --- | --- | --- | --- |
| `steel` | 1.905 / 4.539 / 26.653 | 1-393,216 worlds | 524,288 (int32 array size) |
| `mujoco` | 2.46 / 5.76 / 31.90 | 1-393,216 worlds | 524,288 (int32 array size) |
| `kamino` | 2.96 / 10.80 / 95.93 | 1-98,304 worlds | 131,072 (SCC int32 index range) |

The study timed 3 whole-squat passes as CUDA-graph replays on an RTX PRO 6000 Blackwell, with warp 1.20.0. The shelf
locks warp 1.19.0.

Settings that are not solver constructor arguments live in the `sim`, `collision` and `model` tables, which
`example.py` reads:

- `sim.collide_every`: collide on substeps k with `k % collide_every == 0`.
- `collision.rigid_contact_max_per_world` and `collision.max_triangle_pairs_per_world`: the pipeline gets
  `rigid_contact_max = C * W` (MuJoCo: the solver's own `nconmax * W`) and
  `max_triangle_pairs = max(1_000_000, T * W)`, as the study built them.
- `model.rigid_gap`.
- `model.rigid_body_angular_damping` (Steel).
- `model.eq_solref`, `eq_solimp`, `geom_solref` and `geom_solimp` (MuJoCo-Warp). They are written into the MuJoCo-Warp
  model after construction and again after every `notify_model_changed`.

MuJoCo-Warp's two iteration-cap warning bits are masked, as in the study. Kamino runs with its own collision detector
off, on the example's pipeline contacts.

## Not ported

- **Walking (the row's walking falls tier).** The study evaluated two stage-3 looped walking policies on a
  12,288-world ensemble. They are not ported, for three reasons:
  - Each actor is a 934 KB TorchScript file, close to this folder's whole data budget, and it needs torch, or an
    export, at run time.
  - The policies were trained and evaluated on a second model: the stage-3 ankle-fixed `lrt_robot_fixed_sim.xml`,
    whose ankle armature and damping sit on the passive serial ankle.
  - They need Isaac Lab's observation pipeline (a 1.0 x 0.6 m height scan, motor-space actions) on 16 m terrain sets with
    stairs.

  The walking tier is an ensemble statistic, not a per-run check.
- **Other parts of the study.**
  - The MuJoCo C cross-check references.
  - The 0.5 ms Steel cross-check reference.
  - The ladder runs above 16,384 worlds.
  - The study's separate timing of the collision pass.
- **Small differences from the study's harness.**
  - The study ran one eager warm-up frame, then `solver.reset()`, before recording. Here the solver is reset once on
    the initial state, with no warm-up frame.
  - The study recorded drop, squat and push at every ladder point. `check` runs the squat only.
