# Robotiq 2F-85 curl grasp, lift and shake

A Robotiq 2F-85 hovers fingers down over a 66 mm, 0.15 kg ball, closes on it, lifts it 100 mm and shakes it
+-15 mm at 3 Hz (0.54 g) along the closing direction, then holds. Each finger is a four-bar (driver, coupler, spring
link, follower) closed by a BALL loop joint, and the two drivers are mirrored by a joint equality. The proximal links
stop on the ball and the followers curl the pads around it; the physical answer is that the grasp does not move:
pad pitch 13.5 deg and the ball 4.0 mm toward the palm from its spawn point, through the lift and the shake.

- Source: `google-deepmind/mujoco_menagerie` `robotiq_2f85/` at commit `da76818e269b82289eba39808e2fb91d679d6994`
  (the Menagerie revision Newton's asset downloader pins), BSD-2-Clause, Copyright (c) 2013, ROS-Industrial (text in
  `LICENSE`, the upstream file). `2f85.xml` and the eight meshes in `assets/` are byte-identical to upstream (the
  collision meshes base_mount, base, driver, coupler, spring_link, follower, and the visual-only pad and silicone_pad).
  Upstream's `scene.xml`, `2f85.png`, `README.md` and `CHANGELOG.md` are not shipped.
- The scene is the one of the tuning study behind the showcase row `robotiq_curl_tuned` (Steel, MJWarp and Kamino on
  the same scene; the grippers scaling study with its Steel and MJWarp re-tunes). Its presets are the study's tuned
  settings.

## How the scene is built (adaptations, all in `example.py`)

- **Pose and support.** The gripper is a floating base 0.30 m up, rotated 180 deg about x (fingers down). Until
  t = 2 s every body gets its gravity compensated and a hold damping of -3 m v; the ball (sphere, r = 33 mm, density
  1000 kg/m^3, mu 0.5) spawns with its centre 127.0 mm below the base. No ground plane (never touched).
- **Collision.** Mesh collision geoms become convex hulls; every gripper shape is filtered against every other
  (only the ball touches the gripper); 5 mm rigid gap on every shape. The MJCF's pad friction (0.7 / 0.6, priority 1)
  is kept; Steel combines friction by max and Kamino mixes it by max, which is what the priority does in MuJoCo.
- **Drive.** The MJCF actuator (tendon "split", kp 100) is replaced by a PD on each driver joint, ke 20 N m/rad,
  kd 1 N m s/rad, clipped at 5 N m (`mujoco:ctrl_source` = joint target), whose target ramps 0 -> 0.8 rad at
  1.403509 rad/s from t = 1 s, evaluated at each substep's midpoint. Follower damping 0.01 N m s/rad (MJCF: 0); the
  spring links keep the MJCF spring (0.05 N m/rad, springref 2.62 rad) and damping.
- **Transport.** From t = 2 s the ball's support stops (gravity acts on it), the gripper's hold damping stops (its
  gravity compensation stays), and a scripted world force on the base, F = M_tot a(t) + m_ball g z_up, carries the
  gripper and ball: quintic lift 100 mm over 2.0-2.8 s, then 5 cycles of a 15 mm, 3 Hz shake along world x with
  one-cycle sin^2 ramps (3.2-4.87 s), then hold to 6 s. The M_tot a part acts through the system COM and the ball's
  weight through the ball, so nothing is turned; there is no position feedback.
- **Per solver** (the preset's `model` table): Steel's sparse direct closure solve needs one articulation per world,
  so for `ball_joint = "child_free"` the MJCF is loaded with its two `<connect>` elements removed (in a temporary
  copy), the ball is added on a FREE joint below the base, and the two loops are added back as BALL loop joints with
  the frames a full import gives them; Steel's default free-body damping is set to zero (MuJoCo and Kamino have
  none). MJWarp gets the preset's solref / solimp on the two connects, the finger mirror and every geom. Kamino on
  this Newton ignores joint springs and joint equalities, so its preset applies the spring links' spring, a penalty
  mimic (100 N m/rad, 1 N m s/rad) and the driver PD as explicit joint forces, with the equality disabled.

## Check

`python -m shelf check loop_robotiq_curl` runs the whole script (360 frames at 60 fps) and scores it from body poses,
the study's way, against `reference.json`: tier H of the study.

| metric | limit |
|---|---|
| pad penetration mean / p99 / peak (pad boxes, after the close command) | 0.1 / 0.35 / 0.5 mm |
| loop-closure gap mean / peak | 0.05 / 0.15 mm |
| pad pitch, worst window mean (grasp 1.6-2.0 s, lifted 2.9-3.2 s, after shake 5.5-6.0 s) vs reference | 0.3 deg |
| ball centre in the base frame, same windows, 3-D | 0.1 mm |
| settle time after first contact (pitch within 0.2 deg, ball within 0.2 mm of the grasp window) | 0.3 s |
| driver mirror error peak / base tilt peak | 5 mrad / 2 deg |
| finite, ball held, no contact or row overflow | in every world |

Scored on world 0, nine worlds spread over the rest and the last, plus an all-world GPU pass (finite, held, pad
penetration peak, gap peak, tilt, mimic, and every world's end pitch and ball position against the reference's end
state). Slip through the lift and shake is printed (proposed tier 0.1 mm) but not gated.

`reference.json` is project-generated data and a frozen external study output: `make_reference.py` writes it from
the study's float64 series, which is not shipped, so it cannot be regenerated from this repo. It is an independent
integrator of the 2F-85's planar linkage with the loops eliminated in closed form and compliant contacts in the rigid
limit (k = 1e10 N/m, 51,200 steps per frame), with the real pad and palm friction. It keeps the window means and end
state at full precision and the series at the example's 60 Hz.

## Known gaps

- Kamino misses tier H (see its preset's comment): without joint springs and mimic in this Newton's Kamino, the
  workarounds leave the pads 1.2 deg off in the grasp window, the pads 1 mm into the ball at first contact and the
  base tilting.
- The reference is planar (the real 2F-85 is symmetric about its finger plane, so out-of-plane motion is zero in
  exact dynamics); its friction is MuJoCo's priority-1 pad friction and the palm mesh's default 1.0.
- Rendering uses the shelf viewer's look, not Menagerie's materials.
