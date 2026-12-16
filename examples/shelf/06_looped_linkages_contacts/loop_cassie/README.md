# loop_cassie: Agility Cassie on rough terrain

Agility Cassie stands on seeded rough terrain in many worlds. Per leg the achilles rod closes the knee-tarsus loop
through the heel spring and the plantar rod closes the foot-crank loop: 4 MJCF `<connect>` constraints, 4 BALL loop
closures (12 constraint rows), on top of a 32-DOF tree (FREE pelvis + 2 x 13). The scene is the "Agility Cassie" row of
the looped-linkage showcase (section "Legged robots on terrain"), ported from the agility_cassie legged-terrain study.

```
python -m shelf run loop_cassie --world-count 64 --scene push
python -m shelf run loop_cassie --solver mujoco --scene squat
python -m shelf bench loop_cassie --world-count 16384 --scene squat
```

`--scene`: `drop` (stand 3 s), `squat` (7.8 s scripted squat and sway; the study's timing scene and the default),
`push` (3 s, 40 N sideways on the pelvis for 0.1 s at 1 s). `--world-count W`: world w stands on terrain variant
floor(64 w / W). All worlds share the origin and each collides only with its own terrain patch; the viewer spreads
them out (visual offset only).

No walking or stance policy exists for this robot here: the scenes are scripted (joint PD targets and the balance law
below). Training one was out of the study's scope.

## Model

`cassie.xml` is derived from MuJoCo Menagerie `agility_cassie/cassie.xml` at
`bf756430b615819654b640f321c71ba5c3ebeef8` (Copyright (c) 2022 Agility Robotics, MIT; `LICENSE` next to it and
`examples/licenses/MuJoCo-Menagerie-agility_cassie-MIT.txt`). 33.3 kg, 26 bodies. Changes, identical for every solver:

- visual meshes, materials, textures, lights, cameras, sites, sensors, the keyframe and the vendor `<motor>`
  actuators removed; the vendor collision capsules and the pelvis ellipsoid kept; self-collision off; friction 1.0
  (MuJoCo's default; the vendor sets none);
- joint position limits removed (no scene comes near them);
- leaf springs as drives: the shin (1500 N m/rad) and heel spring (1250 N m/rad), rest 0, are position drives with a
  constant target 0, kd 0 and no effort limit instead of passive joint stiffness (`cassie.json` `drives`). Kamino
  has no passive joint stiffness and Steel applies it explicitly; the continuous physics is the same and every solver
  integrates the springs like its drives. Vendor joint damping kept;
- armature floor 1e-3 kg m^2 on every DOF below it (rods, springs, tarsus, crank; MuJoCo-Warp produced NaNs on the rod
  BALL joints without one); the vendor rotor armatures (0.012-0.093) unchanged;
- motors: joint PD on hip roll, yaw, pitch, knee and foot with effort limits = vendor ctrlrange x gear (112.5, 112.5,
  195.2, 195.2, 45 N m); gains 2000 / 40 on hips and knees, 600 / 12 on the feet (N m/rad, N m s/rad);
- initial pose: the vendor keyframe leaves the loops open by 1.9 mm (plantar) and 0.6 mm (achilles). The study
  closed them with a closed-loop IK, let the stance settle 4 s on flat ground in MuJoCo C (26 mm sag, springs
  deflected -2.1 / -1.6 deg) and closed the loops again with the settled spring deflections (< 1e-8 m).
  `cassie.json` `initial_joints` holds that pose (`q`) and the motor targets (`target`). Each world's pelvis is
  placed so the feet are parallel to the least-squares terrain plane under them, lowest foot point 0.5 mm above it.

What the viewer draws: `cassie_visual_meshes.npz` (246 KB), the vendor's 13 visual meshes (`agility_cassie/assets`)
on the 25 bodies, split by the colours of the vendor's palette texture, merged per body and colour, decimated to
25,448 triangles (from 94,422) and quantized to 16 bits per axis. They are visual-only shapes (no collision, no
mass), added only when the example is drawn (not under `--viewer null`), so check and bench build the same model; the
collision capsules and the pelvis ellipsoid are hidden from the default view (Show Collision brings them back).

## Balance law

Cassie does not stand on a joint PD alone at any gain: the leaf springs leave a pelvis pitch mode (and, through the
two legs' length compliance, a roll mode) whose passive stiffness is below m g h. The stance carries the study's
50 Hz balance law, the same for every solver, computed in the CUDA graph once per 20 ms frame from the pelvis pose at
the frame start: both foot targets += -5.0 pitch - 0.5 d(pitch)/dt, knee targets += +-(1.5 roll + 0.3 d(roll)/dt)
(left +, right -); pitch = atan2(R02, R22), roll = atan2(R12, R22), rates = frame difference / 20 ms.

## Terrain

`cassie_scene.terrain_patch`: the LeRobot legs generator with every length scaled by 1.37 (Cassie hip-to-sole
0.916 m vs 0.667 m): noise lattice 0.274 m, noise half-range 0.69 / 1.37 / 2.06 cm, slope 0-0.05 rad, a 1.37-2.74 cm
step on one patch in three; patch 2.19 m x 2.19 m on 65 x 65 samples. `terrain_seeds.json` holds the 64 variant
seeds: the first 64 of 512 that passed the study's filter on MuJoCo C (the balanced stance stays below 10 deg tilt in
all three scenes at 0.125-1 ms, and the scene is well posed: 0.125 vs 0.25 ms agree within 10 mm / 2 deg / 2 deg).

## Scenes and timing

50 Hz control frames with zero-order-hold targets. Squat (`squat_targets.npz`, the study's closed-loop IK motor
targets, interpolated at each frame's end): settle 0.8 s, pelvis down 8.2 cm and up, fore-aft +-3.4 cm, sideways
+-2.5 cm, feet planted. One `step()` is one 20 ms frame in a CUDA graph: balance targets, S substeps of (clear
forces, push, collide, solver step), then the frame's records (measured worlds' body poses), the all-world finite
check and fall flags. The study timed the same graph (mean over full-scene passes of the squat).

## Check (tier H)

`test_final` measures the study's tier H on the measured worlds (world 0, 9 spread, the last) with the study's
float64 code (`cassie_scene.py`): closure gap peak <= 0.1 mm (MuJoCo connect anchors), foot penetration peak
<= 1.0 mm and p99 <= 0.5 mm (deepest foot-capsule point below the heightfield triangulation, exact point-triangle
distances, 65 points per capsule; p99 over foot-frames within 0.5 mm of contact), no fall (tilt < 30 deg, drop
< 0.25 m), finite poses in every world every frame, no contact-reduction overflow or full contact buffer, no
MuJoCo-Warp capacity overflow; in drop and push also the pelvis position / orientation / joint-angle (10 motors +
shin, tarsus, heel spring, crank, plantar rod per leg) error vs `reference.npz`: drop 35.4 mm / 15.8 deg / 5.9 deg,
push 33.5 mm / 15.7 deg / 7.3 deg (1.5 x the largest disagreement among three stiff references). `shelf check` adds
Steel's dropped-row check. `[check]` runs push at 64 worlds, whose measured worlds all stand on reference variants.

`reference.npz` is the study's tracking reference, a Steel self-reference (Steel serial PGS, 128 iterations at 1 ms,
collide every substep, gap 5 mm) and a frozen study output: this repo cannot regenerate it. It holds the pelvis pose and
the 20 tracked angles, every frame, float64, for the 13 variants that the measured worlds use at 1, 64 and >= 1,024
worlds (0, 1, 8, 9, 16, 24, 32, 39, 47, 54, 55, 62, 63). At other world counts only measured worlds on those variants
are compared.

## Presets

Tier-H presets of the study, one per solver; `presets.toml` has the settings and the study's results.

| preset | ms per frame at 1 / 1,024 / 16,384 worlds (study) | peak world-frames/s |
| --- | --- | --- |
| steel | 1.67 / 3.02 / 17.16 | 1,001,316 at 65,536 |
| mujoco | 7.42 / 17.86 / 82.87 | 210,072 at 98,304 |
| kamino | 2.42 / 6.82 / 65.57 | 255,350 at 65,536 |

Steel flag: from 32,768 worlds 1-5 unmeasured robots per run fell in the study (outside the measured-world H rule).

## Not ported

- The study's MuJoCo C reference and the second Steel reference (0.5 ms) used for the tier limits: only the 1 ms
  Steel reference that the tracking is measured against ships (`reference.npz`).
- The study's scaling ladders, GPU memory sampling and contact/row statistics beyond what the check needs.
- Spring-deflection compensation of the motor targets and the unloaded start: screened and dropped in the study.
