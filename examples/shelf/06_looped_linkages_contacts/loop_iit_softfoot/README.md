# IIT SoftFoot on a load rig

The IIT SoftFoot, an adaptive robot foot of five chains of nine phalanges on rolling joints, closed onto the frontal
arch by five ball joints and held open by joint springs. The MuJoCo Menagerie test rig presses it onto a bar, a
20 mm step and a rock, twice at each (110 N and 235 N above first touch), and the chains wrap around each obstacle.

- Source: `google-deepmind/mujoco_menagerie` `iit_softfoot/softfoot.xml` at commit
  `78ff4530713028c0571bd97d3c77c5b455a8ab59`, BSD-3-Clause, Copyright (c) 2024 Istituto Italiano di Tecnologia
  (text in `LICENSE`, the upstream file). `softfoot.xml` is byte-identical to upstream. The model is the
  reproduction by the IIT Soft Robotics group for the Natural Machine Motion Initiative (Piazza et al., IEEE T-RO
  2024; Crotti et al., arXiv:2412.03191).
- The rig follows the Menagerie `iit_softfoot/scene.xml` (not shipped: its values are in `example.py`): the
  vertical load slide (axis -z, position drive 1000 N/m, damping 100 N s/m) holding the foot's attachment cube.

## How the model is built (adaptations)

`example.py` compiles `softfoot.xml` with MuJoCo (the `mujoco` package Newton's MuJoCo solver already depends on)
and builds the Newton model from that compile:

- **Rolling joints.** The vendor puts two parallel hinges 13 mm apart in each phalanx body and couples them with a
  joint equality (q1 = q2). Newton's MJCF importer merges two offset hinges in one body into one joint about the
  first, which changes the motion, so a virtual body (0.1 g, isotropic 1e-9 kg m^2) is inserted between the two
  hinges. The kinematics are the vendor's exactly; the foot gains 4.5 g (0.94 kg in all). The 45 couplings become
  Newton mimic joints and the five `<connect>` loops BALL loop joints: 95 bodies, 94 DOFs.
- **Kept:** inertias (MuJoCo's diagonalisation of the vendor's `fullinertia`), armature 0.001 kg m^2, damping
  0.04 / 0.001 N m s/rad, springs 0.8 / 0.001 N m/rad, hinge ranges, the 46 collision boxes (heel and phalanges),
  no self-collision (the vendor's contype / conaffinity).
- **Dropped:** the mesh geoms are not simulated (MuJoCo compiles the file with its mesh geoms removed; every body has
  an explicit `<inertial>`, so no mass changes). That drops the three collision meshes of the cube and the arches,
  which stay at least 16 mm from every obstacle in the reference run. The five spatial tendons (limit 0.286 m) are
  not simulated: they never reach their limit on this path, and check computes their length from the recorded joint
  angles with MuJoCo's kinematics instead.
- **Drawn:** `softfoot_visual_meshes.npz` (221 KB) holds the vendor's 10 meshes as `softfoot.xml` places them (the
  phalanx visuals and the cube and arch meshes), merged per body and colour, decimated to 24,948 triangles (from
  304,926) and quantized to 16 bits per axis. The viewer draws them as visual-only shapes (no collision, no mass) and
  hides the collision boxes (Show Collision brings them back); they are added only when the example is drawn (not
  under `--viewer null`), so check and bench build the same model as before.
- **Frictionless contact** (`friction_mode = NONE`, MuJoCo condim 1). With the vendor's friction the pose under load
  depends on where each phalanx first sticks: converged float64 references disagree by 0.2-1.2 deg in the hold pose,
  the size of the check bound. Frictionless, they agree to 1e-5 deg.
- **Rig and obstacles:** a 1 kg carriage on an x slide (PD 2e4 N/m, 1e3 N s/m, scripted velocity as the velocity
  target) carries the load slide; ground, the rig's bar as a capsule (r 25 mm; the vendor's cylinder, identical where
  the foot touches it), a 20 mm step under the forefoot and a rock (sphere r 30 mm, centre on the ground, 25 mm off
  the centre line). Obstacles are shared by every world; worlds sit at the same place and do not collide.
- **Script:** 0.3 s hang; per obstacle: approach to 3 mm above first touch (0.5 s), ramp to 110 N (0.3 s), hold
  0.6 s, ramp to 235 N (0.3 s), hold 0.6 s, release and lift (0.5 s), carry 0.5 m to the next (0.8 s). 10.5 s,
  630 frames at 60 fps; first-touch heights were found quasi-statically on the reference model.

## Check

`check` runs the whole script and scores the poses of the sampled worlds (0, nine spread, last) at every frame
against the bounds of the showcase row (tier H):

| metric | bound |
|---|---|
| penetration of the 46 boxes into the analytic obstacles (pairs within 0.5 mm): mean / p99 / peak | 0.1 / 0.35 / 0.5 mm |
| loop-closure gap of the 5 BALL joints, mean / peak | 0.05 / 0.15 mm |
| phalanx angles (45, relative to the cube) in the 6 holds, mean of each hold's last 0.2 s vs the reference | 0.3 deg |
| settle time after each load ramp (0.1 deg band) | 0.3 s |
| rolling-joint (mimic) error | 5 mrad |
| vendor tendon length (MuJoCo kinematics at the recorded angles) | 0.286 m |

plus finite poses in every world, no full contact buffer, no dropped Steel rows and no MJWarp capacity overflow.

The reference (`reference.json`) is a frozen external study output: `make_reference.py` wrote it from the study's
float64 series, which is not shipped, so it cannot be regenerated from this repo. It is a float64 MuJoCo C run of the
same model at
dt = 13 us with every constraint stiff (solref 2 dt, solimp 0.9999), converged five orders of magnitude below the
angle bound. Its own metrics: penetration peak 1.3e-5 mm, closure gap peak 9.3e-7 mm, settle 0.167 s, tendon
0.28532 m.

## Known gaps

- Contact is frictionless (see above); the real foot relies on friction to hold its shape on a slope.
- The tendons are measured, not simulated; on another path they could bind.
- Kamino is unsupported: it ignores mimic joints and joint springs.
