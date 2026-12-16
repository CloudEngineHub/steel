# LimX Luna loops on terrain

The LimX Dynamics Luna humanoid (HU_L04: 56.83 kg, 27 motors) with its real parallel linkages: per leg a two-rod
ankle (A and B motors on the shank, rods on ball joints closing on the foot; common mode = pitch, differential =
roll) and a two-rod waist (roll and pitch). The six rods close as BALL loop joints (MJCF `<connect>`); ankle
pitch / roll and waist roll / pitch are passive. A stiff joint-space PD holds a stance on rough and sloped terrain
while the robot is dropped, squats or is pushed. Ported from the LimX Luna row of the Steel legged-terrain study and
its Steel re-run.

```
python -m shelf run loop_limx_luna --world-count 64 --scene squat
python -m shelf check loop_limx_luna --every
python -m shelf bench loop_limx_luna --world-count 16384 --warmup 30 --frames 360
```

## Model

- Source: [limxdynamics/luna-description](https://github.com/limxdynamics/luna-description) at
  `e49a9a800409411a956cee4afbed82346061e7cf`, `HU_L04_description/xml/HU_L04_01.xml` (the vendor's looped MJCF),
  Apache-2.0, Copyright 2025 LimX Dynamics Technology Co., Ltd. The licence text is in `LICENSE`, the upstream
  notice in `NOTICE`.
- `luna_looped_sim.xml` is the study's simulation model (model v2, built by the study's model tooling, not
  included, at commit 7a4f8cf6d), unchanged except
  for the modification notice at the top. Changes from the vendor file:
  - removed `<option>` (1 ms), `<size>`, `<visual>`, floor, light, camera, textures, `<contact>` excludes, the 27
    `<motor>` actuators and all sensors (gains and effort limits are set in `example.py`); removed the vendor
    free joint (the importer adds the floating base) and placed `base_link` at z = 0.823210 m so the soles touch
    z = 0 at q = 0 (vendor 1.0);
  - removed all 49 vendor collision geoms (link meshes, per-foot box and nine 5 mm spheres) and added one sole box
    per foot (`sole_L`, `sole_R`: 0.21044 x 0.09097 x 0.010 m over the vendor's 8 lower contact spheres, mu 1.0,
    condim 3) and one massless capsule per link (fitted to the link's visual mesh, terrain-only: `contype 2`,
    `conaffinity 1`) except the feet, the ankle and waist crosses and the linkage parts; self-collision off;
  - joint limits off (vendor ranges dropped with their margin / solreflimit); vendor armature and the vendor
    joint damping 0.01 N m s/rad kept; the six rod ball joints get armature 1e-3 kg m^2 (vendor 0: MuJoCo-Warp
    goes non-finite without it, and Steel's explicit damping needs an inertia floor);
  - the 10 one-gram marker bodies lumped into their parents (exact mass and inertia), kept as sites;
  - the six `<connect>` loops keep the vendor anchors and solref 0.001 1 (written explicitly).
- The simulation uses only the sole boxes and capsules. What the viewer draws: `luna_visual_meshes.npz` (298 KB),
  the vendor visual meshes of `HU_L04_01.xml` (`meshes/HU_L04_01`, 69 MB) on all 40 bodies that have one, rods and
  cranks included, decimated to 31,299 triangles (from 1,301,238) and quantized to 16 bits per axis. They are
  visual-only shapes (no collision, no mass), added only when the example is drawn (not under `--viewer null`), so
  check and bench build the same model; the sole boxes and capsules are hidden from the default view (Show
  Collision brings them back).
- Drives (in `example.py`): kp = a (2 pi 10 Hz)^2 and kd = 4 a 2 pi 10 Hz per motor (a = motor armature; the
  luna-beyondmimic training rule), times the study's stance gain scale (kp x16, kd x8): a PD hold with the vendor
  gains alone cannot keep the robot up. Effort limits = the vendor `ctrlrange` (hips / knees 200, achilles /
  waist / shoulders 70, elbows 30, head / wrists 15.8 N m). Free-body angular damping of Steel off (0, as the
  other solvers and the reference). Friction 1.0 on soles and terrain, so every solver's combine rule gives 1.0.

## Terrain

64 variants of 1.6 m heightfield patches on a 2.5 cm grid, generated in `limx_luna_scene.py` from the seeds in
`terrain_seeds.json` (the study's generator; heights are bit-identical to the study's). World w stands on
variant floor(64 w / W); all worlds share the origin and each collides only with its own patch (the viewer spreads
them 2 m apart for display). Kinds by block v // 8: rough (v 0-7, 32-39; 0.6 / 1.2 / 1.8 cm lattice noise on a
plane of grade <= 0.05 rad, a 1.2-2.4 cm step on every third seed), fore-aft slope (8-15 toes up, 40-47 toes down),
side slope (16-23 left foot high, 48-55 right foot high), diagonal slope (24-31, 56-63), slopes 6-12 deg + 0.4 cm
noise. Each variant's seed is the first one of its kind on which the PD-held robot keeps its torso within 5 deg in
all three scenes (MuJoCo C at 1 and 0.5 ms; 67 candidates for 64 slots).

## Scenes (`--scene`, 50 Hz targets, zero-order hold)

Per variant an upright stance was solved on MuJoCo kinematics: torso level and lowered 3 cm, each sole flat on the
least-squares plane of the terrain under it with its deepest point 3 mm above the terrain, the centre of mass over
the sole midpoint, per-leg IK, ankle (pitch, roll) -> A / B motors by closed-form RSS IK, rods closed (initial
closure gap <= 3e-16 m). `motion.npz` holds these stances and targets (an input made by the study's tooling):

- `drop` (150 frames): the stance held, released with the lowest sole point 20 mm above the terrain;
- `squat` (390 frames, default, the study's timing scene): settle 0.8 s, pelvis down 7 cm and back, centre of mass
  +-1.5 cm fore-aft, +-3 cm sideways, feet planted, torso level;
- `push` (150 frames): the stance held, 128 N along +y on the torso for 0.1 s at t = 1 s.

The squat's leg targets are stored as the float32 values the simulation reads, coded losslessly (second differences
of their bit patterns along time, in byte planes; decoded in `limx_luna_scene.Motion`).

## Check (`test_final`, tier H of the study)

On the sampled worlds 0, W/8, ..., 7W/8, W - 1 (one per reference terrain variant at `--world-count 64`), over the
whole scene: every world finite; no fall (pelvis tilt < 30 deg, drop < 0.25 m); loop closure gap peak <= 0.1 mm;
sole penetration into the heightfield triangulation peak <= 1 mm and p99 <= 0.5 mm (the study's geometric measure);
pelvis position <= 3 mm, pelvis orientation <= 0.5 deg and the 33 motor and passive joint angles <= 0.5 deg from the
reference; the contact buffer never full; no MuJoCo-Warp capacity overflow (iteration caps allowed).

`reference.npz` is the study's comparison reference, a Steel self-reference (Steel, 128 iterations, 1 ms, gap 5 mm)
and a frozen study output that this repo cannot regenerate, on the nine sampled variants, float64, decimated to every
3rd frame (drop, push) and every 10th frame (squat). The study compared every frame, so the shipped check can read a
little lower than the study's numbers. The limits are the study's floors: 1.5 x the spread of its three references
(Steel 1 ms / 128 it, Steel 0.5 ms / 256 it, MuJoCo C 0.25 ms) stays below them in every scene.

## Presets

Settings and study results are in `presets.toml` (comments above each table). In short (study ms per frame at 1 /
1,024 / 16,384 worlds, RTX PRO 6000, warp 1.20.0; Kamino timed on a43b52fbf):

| solver | setup | ms per frame | peak world-frames/s | ladder |
|---|---|---|---|---|
| Steel | 2 substeps, sparse direct closure + eliminated contacts, gap 0.5 mm | 1.48 / 4.01 / 25.1 | 652k | H to 327,680, OOM 393,216 |
| MuJoCo-Warp | 5 substeps, pyramidal, Euler, solref 1 ms, 8 / 8 iterations, gap 1 mm | 2.46 / 8.01 / 58.7 | 279k | H to 262,144, OOM 327,680 |
| Kamino (Kamino re-tune) | SCC sparse, 3 substeps, 24 x 1 iterations, contact gamma 0.5, gap 1 mm | 3.16 / 14.0 / 140 | 120k | H to 49,152, size limit 65,536 |

Every preset collides every substep with Newton's CollisionPipeline and the study's budgets (contacts per world,
triangle pairs per world).

## Not ported

- Walking: there is no usable Luna policy. The looped-training branch's smoke policy trains poorly (it does not
  walk), so the study scripted stance, squat and push scenes instead, and so does this example.
- The stance IK and seed selection (the study's tooling, not included: MuJoCo C + SciPy, minutes per run): their
  outputs ship as inputs (`motion.npz`, `terrain_seeds.json`), not the code.
- The study's other references (Steel 0.5 ms / 256 it, MuJoCo C 0.25 / 0.125 ms) set the tier limits only.
- The vendor visual meshes and the serial (lumped-linkage) model.
