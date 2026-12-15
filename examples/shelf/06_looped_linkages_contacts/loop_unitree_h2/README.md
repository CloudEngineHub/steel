# loop_unitree_h2: Unitree H2 on rough terrain

The full-size Unitree H2 humanoid (75.8 kg, 61 tree DOF with the floating base) stands PD-held on a seeded
rough-terrain patch. Its knee, ankle-pitch and waist motors act only through six crank-rod loops: knee motor -> rod
(172 mm) -> knee; ankle A motor -> rod (371 mm) -> ankle pitch; two torso-constraint motors -> rods (65 mm) -> waist
(roll in common mode, pitch in differential). Each rod is spherical-spherical, so the six closures are BALL loop joints
(18 rows). The scene, the presets and the test are ported from the Unitree H2 row of the Steel legged-terrain study
(with its Steel re-run and MuJoCo-Warp re-tune).

```
python -m shelf run loop_unitree_h2                              # 1 world, squat, Steel
python -m shelf run loop_unitree_h2 --world-count 64 --scene push --solver mujoco
python -m shelf check loop_unitree_h2 --every                    # squat on 64 worlds, tier H vs reference.npz
python -m shelf bench loop_unitree_h2 --world-count 16384 --frames 360
```

## Model: source, revision, licence

- Source: [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) at
  `de7f712acbe0b9dde77ca4e1c35183396c2a9b82`, `robots/h2_description/H2_loop.xml` and its STL meshes.
- Licence: BSD-3-Clause, Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics"); the
  upstream text is [LICENSE](LICENSE) (also `examples/licenses/Unitree-H2-BSD-3-Clause.txt`).

Files derived from it:

| File | What | Size |
| --- | --- | --- |
| `h2_sim.xml` | the simulation model (bodies, joints, inertials, the six `<connect>`s, two sole boxes) | 16 KB |
| `h2_visual_meshes.npz` | the 38 vendor visual meshes decimated to 21,340 triangles (from 284,602) and quantized to 16 bits per axis, plus the six rod capsules; renders only | 163 KB |
| `h2_setup.json` | motor-space PD gains, effort limits, the loop-consistent stance, sole boxes (derived from the model) | 8 KB |

### Every modification of the vendor model

All made by the study's model tooling (not included); recorded in `h2_setup.json`:

- Floating base: the vendor `<freejoint/>` is removed; `add_mjcf(floating=True)` adds Newton's FREE root.
- Collision: the vendor model has **no collision geometry** (every geom `contype 0`). One 10 mm box per foot whose
  bottom face is the foot mesh's flat sole (1,112 vertices within 0.5 mm of z = -0.0543 m; 0.226 x 0.072 m).
  Nothing else collides (self-collision off). Friction 0.6 on soles and terrain (no vendor value).
- Meshes: removed from the simulation model; the visual meshes are decimated copies (`h2_visual_meshes.npz`), added
  as visual-only shapes (no collision, no mass) only when the example is drawn (not under `--viewer null`).
- `frictionloss 0.2` (vendor default class) dropped on every joint.
- Joint position limits removed on every joint (the scenes stay inside the vendor ranges).
- Vendor armature 0.01 and damping 0.05 kept on every joint; the rod ball joints keep damping 0.1.
- Actuators removed; PD drives on the motor joints only (the rod-driven knee, ankle pitch and waist roll / pitch are
  passive). Effort limits = the vendor `actuatorfrcrange` / motor `ctrlrange`: hips and knee motor 360 N m, ankle A
  105.6, ankle roll 19, waist yaw 120, torso constraint 90, arms 60-130, wrists 10, head 50.
- Gains: serial-equivalent stance gains (hips 3000/60, knee 3000/60, ankle pitch 2000/80, ankle roll 150/5, waist
  2000/60, waist yaw 2000/40, arms 200/5, wrists 50/1, head 100/2 N m/rad, N m s/rad) mapped to the motors with the
  closed-loop Jacobian at the stance: K_motor = r^2 K_serial for knee (r = 0.999) and ankle (r = -0.947),
  diag(J^T K J) for the 2 x 2 waist. Resulting motor gains: knee motor 2995/60, ankle A 1794/72, torso constraint
  901-907/27. The ankle roll is soft on purpose: at 600/15 the double-stance chain loaded it into its 19 N m limit and
  made the squat outcome solver dependent.
- Stance: pelvis 5 cm below the straight-leg zero pose, level, soles flat; the motor angles and rod ball poses come
  from the closed-loop IK (loop gaps < 2e-11 mm).
- Free-root angular damping: Steel's per-body default (0.05 1/s) is set to 0, as the other solvers and the reference.

## Terrain

`h2_scene.patch(v)` generates terrain variant `v` in code from its seed (`terrain_seeds.json`): the LeRobot terrain
generator rescaled by the leg ratio 1.488 (H2 hip-pitch-to-sole 0.992 m / LeRobot 0.667 m): coarse noise lattice
0.298 m with half range 0.74 / 1.49 / 2.23 cm, slope 0-0.05 rad, a 1.5-3.0 cm step on one patch in three (edge within
17.9 cm of the centre), patch 2.38 m on an 81 x 81 grid (2.975 cm). The 64 seeds are the first 64 of 73 / 256 that pass
the study's MuJoCo C filter (drop, squat and push at 0.5 and 1 ms: pelvis tilt < 8 deg, the two time steps within
0.3 deg, no actuator at its effort limit for > 2 % of a scene); seed 88 is replaced by seed 220. World `w` stands on
variant `floor(64 w / W)`; every world sits at the origin and collides only with its own patch. Initial pose: soles
parallel to the least-squares terrain plane under them, lowest sole point 3 mm above the terrain.

## Scenes (50 Hz control, targets held over each 20 ms frame)

- `drop` (3 s): stance PD hold from 3 mm above the terrain.
- `squat` (7.8 s, the study's timing scene; `squat_targets.npz`, motor targets per frame): settle 0.8 s; pelvis down
  8.9 cm and up with the waist pitched 0.15 rad forward at the bottom (knee and waist rods); pelvis forward / back 2 cm
  (ankle rods under load); pelvis left / right 2 cm with the torso counter-rolled +-0.08 rad (waist rods opposite).
- `push` (3.5 s): stance hold, 120 N on the torso_link COM along +y for 0.1 s at t = 1 s, then along +x at t = 2 s.

No walking policy exists for the H2 on this looped model (the study's falls tier for walking was out of scope; training
one is a separate decision), so the example has no walking scene.

## Test and tier H

`test_final` measures the sampled worlds (0, W/8, ..., 7W/8, last) every frame in float64 from body poses, exactly as
the study's harness (`h2_scene.Probe`): closure gap per loop (anchor distance), sole penetration (13 x 5 points of each
sole's bottom face against the heightfield triangulation, plus terrain vertices inside the footprint; peak, and p99 over
foot-frames within 0.5 mm of contact), pelvis pose and 21 tracked joints (15 leg / waist motors and the six rod-driven
passive joints). It asserts the study's tier H (fixed before any tuning run):

| | limit |
| --- | --- |
| every world | finite body poses every frame |
| sampled worlds | no fall (pelvis tilt < 30 deg, drop < 0.25 m) |
| closure gap peak | 0.1 mm |
| sole penetration peak / p99 | 1 mm / 0.5 mm |
| drop pelvis / orientation / joints | 13.34 mm / 0.86 deg / 0.68 deg |
| squat | 74.39 mm / 5.74 deg / 5.88 deg |
| push | 21.6 mm / 1.77 deg / 1.27 deg |

plus no full contact buffer and no MuJoCo-Warp capacity overflow (iteration caps excluded). Tracking limits are
max(floor, 1.5 x the largest disagreement among the study's three references): Steel serial PGS 128 iterations at
1 ms, Steel 256 iterations at 0.5 ms and MuJoCo C implicitfast at 0.25 ms. The squat limit is set by one chaotic patch
(variant 32), where the references disagree with each other by 20-50 mm. Falls of unsampled worlds are printed as
information, as in the study (not part of the tier).

`reference.npz` is the tier reference, a Steel self-reference (Steel serial 128 iterations, 20 substeps, collide every
substep, gap 5 mm) and a frozen study output that this repo cannot regenerate, on
variants 0, 8, ..., 56, 63 for all three scenes: pelvis pose and tracked joint angles at every frame including t = 0,
stored as float32 (0.1 um / 1e-7 rad, far below the limits) to keep the folder small; the comparison runs in float64.
`[check]` runs the squat on 64 worlds, whose sampled worlds stand on exactly those variants.

## Presets

Tables in `presets.toml`, each with the study, Newton commit and tier-H result in its comments:

- `[steel]` (the Steel re-run): direct sparse closure solve in sweep mode with
  contact warm start (pipeline `contact_matching = "latest"`), 2 substeps. Flags: every world on terrain variant 47
  falls in the squat (not a sampled variant; the tier holds); sole penetration peak 0.96 mm vs the 1 mm limit; 32,768
  worlds is the largest count (24-bit contact ids of contact matching).
- `[mujoco]` (the MuJoCo-Warp re-tune): MuJoCo-Warp with Newton
  contacts, 16 substeps, collide every 2nd substep, gap 2 mm.
- `[kamino]` (the legged-terrain study): the closest Kamino config to tier H; it misses it in the
  study (squat falls in 8-10 % of the worlds, push tracking 44 mm vs 21.6).

Settings the shelf cannot express as constructor arguments are example keys: `sim.collide_every` (collide on substeps
k with k % N == 0), `collision.rigid_contact_max_per_world` (`model.rigid_contact_max = C x W`, set before the solver
is built), `collision.max_triangle_pairs_per_world` (`max_triangle_pairs = max(1,000,000, T x W)`, the study's
formula), other `collision` keys go to `CollisionPipeline`; `model.rigid_gap` (every robot and terrain shape), and for
MuJoCo-Warp the post-construction edits `eq_solref`, `eq_solimp`, `geom_solref`, `geom_solimp` and `norefsafe`.
MuJoCo-Warp's pipeline takes `rigid_contact_max = solver.get_max_contact_count()`.

## Not ported

- Walking: no H2 policy exists (see above).
- The study's timing harness (3 timed passes of the full squat with a reset in between, separate collide timing,
  memory accounting): `python -m shelf bench` times the example's own frames instead.
- The MuJoCo C references and the seed filter (CPU MuJoCo runs); only their results ship (`terrain_seeds.json`,
  `reference.npz`).
