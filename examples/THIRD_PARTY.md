# Third-party licenses and attribution

Reviewed 2026-11-09; migration reconciled with Steel Shelf main on 2026-11-11. This file declares the terms of the tracked code, scene
exports, documentation artwork and the asset references used by Steel Shelf.
The exact files, source revisions, notices and content hashes are recorded in
[third_party_inventory.json](third_party_inventory.json).

## What the package contains

Project source code and original project documentation artwork are Apache-2.0.
The package also contains exported robot model data under BSD-3-Clause, two MuJoCo
Menagerie models (Robotiq 2F-85 under BSD-2-Clause, IIT SoftFoot under BSD-3-Clause, below) and a
tactile sensor port with its background image under MIT (HydroShear, below) and LDraw parts under CC BY 4.0 and
CC BY 2.0 (below), so the wheel and sdist declare
**`Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND CC-BY-2.0 AND CC-BY-4.0 AND MIT`**. These are the terms of
distinct components, not a choice of license for every file.

Both distributions include all 11 tracked `scene.json` / `scene.bin` pairs and
the full notices below. The same model terms apply to both parts of each
export. They do not vendor optional external visual-mesh files, URDF/USD models,
policies, installed dependencies, or downloaded asset caches.
Documentation images remain in the Git repository and are omitted from both
Python distribution archives because they are not runtime data.

## Bundled scene data

The exports came through steel-webgpu. Procedural tabletop/scene content is
Apache-2.0; the robot-derived content retains these additional notices:

| Exported content | Scenes | Required notice |
| --- | --- | --- |
| Universal Robots UR10e | spinning_top, brick_pour, box_turn, toaster, toy_train | [BSD-3-Clause, Copyright 2018 ROS Industrial Consortium](licenses/UR10e-BSD-3-Clause.txt) |
| Universal Robots UR5e | air_hockey | [BSD-3-Clause, Copyright 2018 ROS Industrial Consortium](licenses/UR5e-BSD-3-Clause.txt) |
| Kinova Gen3 | viaduct_kit | [BSD-3-Clause, Copyright 2018 Kinova inc.](licenses/Kinova-Gen3-BSD-3-Clause.txt) |
| Franka model and gripper content | beer_pong, jenga, balance_board, drawer_fork; gripper components in other exports where used | [Complete upstream license: Apache-2.0 plus appended BSD/Willow Garage terms](licenses/Franka-complete-LICENSE.txt) |

The UR10e, UR5e and Gen3 identifications were checked against the scene metadata and
all model link masses in the pinned Menagerie models. The matching
source URLs and values are recorded in the inventory. The Franka notice is
preserved in full, including the BSD section after its Apache text. Generated
bodies, joints, inertias and collision geometry are model data even when the
original mesh or URDF is absent.

## Source-code attribution

Newton-derived examples retain their original copyright and Apache-2.0 SPDX
headers. The pinned Newton dependency is
[4616e85f4](https://github.com/skild-ai/newton/blob/4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b/LICENSE.md).

The 27 Steel WebGPU ports (16 builder scenes and 11 exported scenes) identify
**steel-webgpu as their direct source** in the source header and `presets.toml`.
Skild AI wrote both steel-webgpu's scenes and these ports, so the port headers
read `Copyright (c) 2026 Skild AI and the Steel contributors`. The
[steel-webgpu LICENSE.md](https://github.com/skild-ai/steel-webgpu/blob/f2f72c1e99aea7192cf2366eb918e630135afcf9/LICENSE.md)
carries `Copyright 2026 Skild AI` and `Copyright 2025 The Newton Developers`;
it is retained in full in
[licenses/steel-webgpu-LICENSE.txt](licenses/steel-webgpu-LICENSE.txt) and in
NOTICE. It provides Apache-2.0 code terms and, under *Bundled models*, the
UR10e, UR5e and Kinova Gen3 notices used above. It lists the Franka model under Apache-2.0; the
appended BSD/Willow Garage terms are supplemented above.

## MuJoCo Menagerie models in the looped-linkage contact examples

| Bundled files | Example | Terms | Source |
| --- | --- | --- | --- |
| `2f85.xml` and its 8 meshes in `assets/` (Robotiq 2F-85), unmodified | `loop_robotiq_curl` | [BSD-2-Clause, Copyright (c) 2013, ROS-Industrial](licenses/Robotiq-2F85-BSD-2-Clause.txt) | [mujoco_menagerie `da76818e` robotiq_2f85](https://github.com/google-deepmind/mujoco_menagerie/tree/da76818e269b82289eba39808e2fb91d679d6994/robotiq_2f85) |
| `softfoot.xml` (IIT SoftFoot), unmodified; `softfoot_visual_meshes.npz` (its 10 meshes, decimated, drawing only) | `loop_iit_softfoot` | [BSD-3-Clause, Copyright (c) 2024, Istituto Italiano di Tecnologia](licenses/IIT-SoftFoot-BSD-3-Clause.txt) | [mujoco_menagerie `78ff4530` iit_softfoot](https://github.com/google-deepmind/mujoco_menagerie/tree/78ff4530713028c0571bd97d3c77c5b455a8ab59/iit_softfoot) |

Each example folder keeps the upstream `LICENSE` next to the model, and its README.md lists what the example
changes at load time (pose, collision approximation, loop closures as loop joints, per-solver workarounds; the
SoftFoot's virtual rolling-joint bodies). The `reference.json` next to each example is project-generated
Apache-2.0 data (a float64 reference of the scene, not model geometry); `make_reference.py` next to it writes it.

## Bundled MuJoCo Menagerie Agility Cassie model

| Bundled files | Example | Terms | Source |
| --- | --- | --- | --- |
| `cassie.xml` and `cassie.json` (derived from `agility_cassie/cassie.xml`), `cassie_visual_meshes.npz` (decimated meshes), `LICENSE` | `loop_cassie` | [MIT, Copyright (c) 2022 Agility Robotics](licenses/MuJoCo-Menagerie-agility_cassie-MIT.txt) | [mujoco_menagerie `bf756430` agility_cassie](https://github.com/google-deepmind/mujoco_menagerie/tree/bf756430b615819654b640f321c71ba5c3ebeef8/agility_cassie) |

The example's README.md lists what the derived files change from the Menagerie model; `cassie_visual_meshes.npz` holds
the Menagerie visual meshes, decimated, which the example draws but does not simulate.
Its `reference.npz`, `squat_targets.npz` and `terrain_seeds.json` are project-generated Apache-2.0 data.

## HydroShear tactile model and GelSight Mini background image (MIT)

`common/tactile.py` ports the marker model of
[HydroShear](https://github.com/MMintLab/hydroshear) (Dang et al., RSS 2026, arXiv 2603.00446) at
[`f815b82`](https://github.com/MMintLab/hydroshear/tree/f815b82fdf3451852acd918933020a82cede1f3b) to Warp:
`HydroFotsSensor.step_hydrosoft_forces`, `get_marker_shear` and `get_marker_dilation` in
`rl/hydroshear_sensors/hydroshear_sensors.py`, the marker grid of `generate_tactile_points`, and the parameters and
randomization ranges of `configs/sensor/hydroshear.yaml`. `tests/test_tactile_hydroshear.py` re-states the same
dense formulas in numpy to check the port. `common/data/gs_mini/bg.png` is HydroShear's GelSight Mini background
image (`rl/tacsl_sensors/tactile_utils/gs_mini_data/mmint_gs_mini_2D9C-N227_07072025_bg_R_no_dots.png`), unchanged.
HydroShear is
`Copyright (c) 2026 MMintLab` under the MIT License, retained in full in
[licenses/hydroshear-LICENSE.txt](licenses/hydroshear-LICENSE.txt).

The RGB image follows the example-based method of Taxim (Si and Yuan, arXiv 2109.04027), written from the method
description; no Taxim code is included. TacSL (Akinola et al., NVIDIA) uses the same method; its renderer
(`rl/tacsl_sensors/tactile_utils/gelsight_render.py` in the HydroShear tree) carries an NVIDIA proprietary notice
and none of it is used here. No measured calibration table is included: the GelSight Mini `polycalib.npz` in the
HydroShear tree comes from TacSL's `gs_mini_data` folder, whose license is not stated, so it is not redistributed.
By default `common/tactile.py` computes the table from three coloured lights (`light_table`); a user can pass the
path of their own calibration (`calib=`).

The 11 `scene.json` / `scene.bin` pairs can be checked against public
[steel-webgpu](https://github.com/skild-ai/steel-webgpu) `assets/scenes/`:

- All 11 `scene.bin` files are byte-identical to
  [`f2f72c1`](https://github.com/skild-ai/steel-webgpu/tree/f2f72c1e99aea7192cf2366eb918e630135afcf9/assets/scenes)
  (unchanged since the first public commit).
- Eight `scene.json` files are byte-identical to
  [`58246f3`](https://github.com/skild-ai/steel-webgpu/tree/58246f3d3c6647edc66dd8518e50f13641418c38/assets/scenes):
  air_hockey, balance_board, beer_pong, brick_pour, drawer_fork, spinning_top,
  toy_train and viaduct_kit. The `box_turn` and `toaster` files matched it
  before a collision-filter-only edit (see below).
- The `jenga` JSON was exported from steel-webgpu at a pre-release revision
  that is not in its public history. It differs from the public file in solver
  settings, initial state and a few friction values; its binary matches.

The 16 builder scenes come from `tools/scenes.py`, whose functions are in
public steel-webgpu from `58246f3` on. The `@ ad03e49` in their `presets.toml`
`source` lines names the same pre-release revision. The inventory records the
public commit and hash for every file, and the audit checks all 22 current files
and both distributions against those hashes.

Newton-derived examples keep their original copyright headers, and “Modified
for Steel Shelf” marks the later adaptation. The ports, the shelf's own
examples (`loop_delta_robot`, `loop_hoberman_flower`, `loop_hoberman_sphere`, `loop_parallel_gripper`,
`articulation_cable187`, `articulation_tree134` and the six `mjorg_*` scenes) and the shared `common/`, `scripts/` and `tests/`
code were written by Skild AI and carry `Copyright (c) 2026 Skild AI and the Steel contributors` headers.
The MuJoCo model files in the `mjorg_*` scenes keep their own notices.

## Bundled robot models of the looped-linkage examples

| Bundled files | Example | Upstream | Required notice |
| --- | --- | --- | --- |
| `tb_scene.xml` (derived), `tb_home.json` (derived), `toddlerbot_visual_meshes.npz` (decimated meshes), `LICENSE.toddlerbot` | loop_toddlerbot_neck | [MuJoCo Menagerie `toddlerbot_2xc` at `bf75643`](https://github.com/google-deepmind/mujoco_menagerie/tree/bf756430b615819654b640f321c71ba5c3ebeef8/toddlerbot_2xc) | [MIT, Copyright (c) 2023 Haochen Shi](licenses/ToddlerBot-MIT.txt) |
| `h2_sim.xml` (derived), `h2_visual_meshes.npz` (decimated meshes), `h2_setup.json`, `LICENSE` | loop_unitree_h2 | [unitreerobotics/unitree_ros at `de7f712`](https://github.com/unitreerobotics/unitree_ros/tree/de7f712acbe0b9dde77ca4e1c35183396c2a9b82/robots/h2_description) `H2_loop.xml` | [BSD-3-Clause, Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD. ("Unitree Robotics")](licenses/Unitree-H2-BSD-3-Clause.txt) |

`tb_scene.xml` is `toddlerbot_2xc.xml` with the geometry, meshes, actuators, tendons, keyframes and waist joints
removed and the torso fixed (a comment at its top says so); `tb_home.json` is that file's home keyframe.
`toddlerbot_visual_meshes.npz` holds the Menagerie visual meshes, decimated, which the example draws but does not
simulate. `additional_bundled_assets` in the inventory lists the files and their hashes.

`loop_limx_luna` bundles a simulation model derived from the LimX Dynamics Luna (HU_L04) looped MJCF of
[limxdynamics/luna-description](https://github.com/limxdynamics/luna-description/tree/e49a9a800409411a956cee4afbed82346061e7cf)
(Apache-2.0, Copyright 2025 LimX Dynamics Technology Co., Ltd.; complete notice and licence:
[licenses/LimX-luna-description-Apache-2.0.txt](licenses/LimX-luna-description-Apache-2.0.txt), also `LICENSE` and
`NOTICE` next to the model). Its README lists every change from the vendor file; `luna_visual_meshes.npz` holds the vendor visual meshes, decimated,
which the example draws but does not simulate. The
example's stances, targets, terrain seeds and reference trajectories are project-generated Apache-2.0 data from the
study harness described in its README.

`loop_lerobot_legs` bundles `lerobot_legs.xml`, a looped-leg simulation model derived from
[huggingface/lerobot-humanoid-model](https://github.com/huggingface/lerobot-humanoid-model) at `398fafc3`
(`models/bipedal_plateform_no_arms/mjcf`), Apache-2.0 ([full notice](licenses/lerobot-humanoid-model-Apache-2.0.txt);
the example folder's `LICENSE` is the same text). The per-example README lists every modification;
`lerobot_visual_meshes.npz` holds the vendor visual meshes, decimated, which the example draws but does not simulate. Its
`reference.npz` and `terrain_seeds.json` are project-generated Apache-2.0 data.

## LDraw parts of the Technic kit (CC BY 4.0, CC BY 2.0)

`common/ldraw_parts/` holds the 188 LDraw files of every part the Technic kit (`common/technic_kit.py`) can draw:
its beams, axles, gears, pins, cross block, motor, battery box and bricks, with the subparts and primitives they use
(467 KB). The Steel for Kids examples draw their machines with them; the physics does not read them. Each file is
unchanged and byte-identical to the same path under
[the LDraw.org official library](https://library.ldraw.org/library/official/), and keeps its header naming its
authors, editors and license: CC BY 4.0, or, for 8 files edited before 2023-03-05, CC BY 2.0 and CC BY 4.0.

| Bundled files | Used by | Upstream | Required notice |
| --- | --- | --- | --- |
| `common/ldraw_parts/**/*.dat` (188 files) | `common/technic_kit.py`, the `11_steel_for_kids` examples | [LDraw.org Parts Library](https://library.ldraw.org), official parts up to update 2025-11 | [CC BY 4.0 and CC BY 2.0, the LDraw.org contributors (31 authors named)](licenses/LDraw-parts-CC-BY-4.0-and-CC-BY-2.0.txt) |

LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or endorse LDraw.org, these files or Steel.
`LDRAWDIR` can point the kit at a full LDraw library instead; that library is not distributed here.
`additional_bundled_assets` in the inventory lists every file with its hash and source URL. `common/ldraw_parts/`
has a `.gitattributes` that keeps the files' CRLF line ends, so their hashes hold on every checkout.

## Models and policies downloaded at runtime

These assets are not bundled in the repository, wheel or sdist. Copies of
their full license notices are supplied here for attribution and for anyone
assembling an asset cache. Keep the applicable notices with redistributed
models or policies; the root code license does not replace them.

The default newton-assets revision is
`ac1f172b6f53915f9b81aa9ccd765ae792cc264c`. The tabletop Panda helper pins the Franka model to `f8fb7abcbeba2318814a74f3eeb02780ad7925d6`, which carries the same model license. The DR Legs example overrides the default with
`261cd1f429619d8ef4f546bd788ab9dea906b5e1`. Menagerie and IsaacGymEnvs references
are pinned below and in the inventory.

| Asset | Terms | Evidence |
| --- | --- | --- |
| `anybotics_anymal_c/rl_policies` | Apache-2.0 | [Full notice](licenses/runtime-assets/anybotics_anymal_c--rl_policies.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/anybotics_anymal_c/rl_policies/LICENSE) |
| `anybotics_anymal_c` | BSD-3-Clause | [Full notice](licenses/runtime-assets/anybotics_anymal_c.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/anybotics_anymal_c/LICENSE) |
| `anybotics_anymal_d` | BSD-3-Clause | [Full notice](licenses/runtime-assets/anybotics_anymal_d.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/anybotics_anymal_d/LICENSE) |
| `asroballet/rl_policies` | Apache-2.0 | [Full notice](licenses/runtime-assets/asroballet--rl_policies.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/asroballet/rl_policies/LICENSE) |
| `asroballet` | MIT | [Full notice](licenses/runtime-assets/asroballet.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/asroballet/LICENSE) |
| `disneyresearch/dr_legs` | LicenseRef-Disney-Research | [Full notice](licenses/runtime-assets/disneyresearch--dr_legs.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/261cd1f429619d8ef4f546bd788ab9dea906b5e1/disneyresearch/dr_legs/LICENSE) |
| `disneyresearch/dr_testmech` | LicenseRef-Disney-Research | [Full notice](licenses/runtime-assets/disneyresearch--dr_testmech.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/disneyresearch/dr_testmech/LICENSE) |
| `franka_emika_panda` | Apache-2.0 AND BSD-3-Clause | [Full notice](licenses/runtime-assets/franka_emika_panda.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/franka_emika_panda/LICENSE) |
| `manipulation_objects/cup` | Apache-2.0 | [Full notice](licenses/runtime-assets/manipulation_objects--cup.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/manipulation_objects/cup/LICENSE) |
| `manipulation_objects/pad` | Apache-2.0 | [Full notice](licenses/runtime-assets/manipulation_objects--pad.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/manipulation_objects/pad/LICENSE) |
| `style3d` | BSD-3-Clause | [Full notice](licenses/runtime-assets/style3d.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/style3d/LICENSE) |
| `unitree_g1/rl_policies` | Apache-2.0 | [Full notice](licenses/runtime-assets/unitree_g1--rl_policies.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/unitree_g1/rl_policies/LICENSE) |
| `unitree_g1` | BSD-3-Clause | [Full notice](licenses/runtime-assets/unitree_g1.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/unitree_g1/LICENSE) |
| `unitree_go2/rl_policies` | Apache-2.0 | [Full notice](licenses/runtime-assets/unitree_go2--rl_policies.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/unitree_go2/rl_policies/LICENSE) |
| `unitree_go2` | BSD-3-Clause | [Full notice](licenses/runtime-assets/unitree_go2.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/unitree_go2/LICENSE) |
| `universal_robots_ur10` | BSD-3-Clause | [Full notice](licenses/runtime-assets/universal_robots_ur10.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/universal_robots_ur10/LICENSE) |
| `wonik_allegro` | BSD-2-Clause | [Full notice](licenses/runtime-assets/wonik_allegro.txt) · [Pinned source](https://github.com/newton-physics/newton-assets/blob/ac1f172b6f53915f9b81aa9ccd765ae792cc264c/wonik_allegro/LICENSE) |
| `MuJoCo Menagerie UR10e` | BSD-3-Clause | [Full notice](licenses/UR10e-BSD-3-Clause.txt) · [Pinned source](https://github.com/google-deepmind/mujoco_menagerie/blob/f054586a8e90465d49ee5be15335c4a0c7f57caf/universal_robots_ur10e/LICENSE) |
| `IsaacGymEnvs factory nut/bolt` | BSD-3-Clause | [Full notice](licenses/runtime-assets/IsaacGymEnvs-BSD-3-Clause.txt) · [Pinned source](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/LICENSE.txt) |
| `Isaac Lab NIST assets and alphaNIST policy` | Isaac Lab content terms (Isaac Sim License for assets not listed in Isaac Lab's `docs/licenses`) | [Notice](licenses/runtime-assets/isaaclab-nist.txt) · [Source](https://github.com/isaac-sim/IsaacLab/pull/9177) |

### Disney Research terms

`disneyresearch/dr_testmech` and `disneyresearch/dr_legs` permit use only for
research or software development, including benchmarking. Redistributions must
retain the copyright, conditions and disclaimer. Their names must not imply
endorsement, sponsorship or affiliation without permission. These are custom
field-of-use terms, not Apache-2.0 or an unrestricted open-source model license.
The two examples download the models separately; neither model is shipped here.
The complete terms are included in the linked notice files above.

### IsaacGymEnvs factory meshes

The two nut/bolt examples now pin their download to
`aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3`.
The [factory acknowledgments](licenses/runtime-assets/IsaacGymEnvs-factory-acknowledgments.txt)
identify the nut and bolt as custom-designed assets distributed under the
project's BSD-3-Clause terms. This declaration covers the nut/bolt folder used
by these examples, not unrelated IsaacGymEnvs assets.

### Isaac Lab NIST demo

`nist_assembly/example.py` is a port of `examples/demos/nist.py` from
[isaac-sim/IsaacLab#9177](https://github.com/isaac-sim/IsaacLab/pull/9177) (head `2a28cad06`) and keeps its
BSD-3-Clause header ([full notice](licenses/IsaacLab-BSD-3-Clause.txt)). The example downloads the Franka, the
NIST board, fixtures and parts and the alphaNIST policy (by ooctipus) from Isaac Lab's public content with
`urllib`, caches them outside the repository and never bundles them. The documentation site's NIST replays
(`site/public/examples/nist_assembly/replay-*.bin`) carry decimated display meshes of the robot, board, fixtures and
parts from the same Isaac Lab assets, credited to the Isaac Lab project; they keep the assets' terms.

## Newton dependency assets

`newton.examples.get_asset()` resolves files inside the pinned Newton
installation. The inventory lists all 35 built-in assets by path and Git blob
ID and lists the Shelf call sites separately. Newton supplies these files at
runtime. The Steel Shelf wheel and sdist exclude them.

Three files in `fanuc_palletizer/` (LICENSE, README and trajectory CSV) carry
[CC BY 4.0](https://github.com/skild-ai/newton/blob/4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b/newton/examples/assets/fanuc_palletizer/LICENSE).
FANUC authored the trajectory and Newton adapted it. The remaining files,
including the root-level `palletizer_scene.usda`, use Newton's
[Apache-2.0 repository license](https://github.com/skild-ai/newton/blob/4616e85f4b6e24d8fd5205cd7a706e3e2fe0ad8b/LICENSE.md).

The tabletop assets (crane, bolt, nut, washer, plate rack and plate) were
created by the Skild AI team; the crane's base is procedural, and its 138
visual-only detail meshes come from the detailed crane built for the Steel
launch video scene. The Newton helpers separately load Franka and Menagerie robot models;
those model notices are preserved above rather than inferred from Newton's code license.

### Newton test and Warp example assets

The optional Kamino USD-loading example uses
`newton.tests.get_kamino_basics_asset()`, which resolves a basic test scene
inside the pinned Newton dependency. Its path and Git blob ID are recorded
separately in the inventory. It is covered by Newton's Apache-2.0 repository
license; the file identifies a manually authored test scene. It is separate
from the custom-licensed Disney robot downloads described above.

The `cloth_twist` and `cloth_stiff_material_hanging` examples use
`warp/examples/assets/square_cloth.usd` from the separately installed Warp
package. The locked Warp 1.19.0 source distributes this asset under its
[Apache-2.0 repository license](https://github.com/NVIDIA/warp/blob/dca5011a3fd9857756ccd9824c637ca6f8b436d6/LICENSE.md);
its separate-license directory lists no square-cloth exception. The pinned
source blob and license hash are recorded in the inventory. Other installed
Warp versions retain their supplied notices. None of these dependency assets
is copied into Steel Shelf's wheel or sdist.

`loop_hoberman_flower` builds its Hoberman sphere at run time with
`newton.examples.kamino.utils.hoberman.generate_sphere` from the pinned Newton
dependency (Apache-2.0, The Newton Developers) and mounts and drives it as
Newton's `example_kamino_earworm_flowers` does; the six-second breath a(t) and its
resolution adapter in its `example.py` follow that example and are covered by the
Newton notice in [NOTICE](NOTICE). No Newton file is copied. Its
`reference_breath.npz` is generated by the `ground_truth.py` next to it.

## Documentation artwork

These are project-created charts and rendered example recordings, not imported
stock photos or third-party media. Original Steel Shelf chart/render artwork
is released under Apache-2.0. Applicable model notices above are retained for
the depicted model content; this does not relicense the underlying models.
The media's SHA-256 hashes are in the inventory.

| File | Creation |
| --- | --- |
| `docs/steel_tuning/frame_time_dark.png` | docs/steel_tuning/charts.py with evidence.json |
| `docs/steel_tuning/frame_time_light.png` | docs/steel_tuning/charts.py with evidence.json |
| `docs/steel_tuning/summary_dark.png` | docs/steel_tuning/charts.py with evidence.json |
| `docs/steel_tuning/summary_light.png` | docs/steel_tuning/charts.py with evidence.json |
| `docs/teaser.webp` | Recorded from the shelf's own examples |
| `docs/tuner.gif` | Recorded from the shelf's own tuner |

## Optional external files and Python dependencies

`STEEL_WEBGPU_ASSETS` can supply visual meshes from a user's separate checkout.
Those files are not distributed here. The checked WebGPU model notices are
listed above; preserve the supplied source's notices when assembling that
external asset directory. User-supplied replacement files retain their own terms.

Installed dependencies remain separate distributions with their own license
files. For example, certifi is MPL-2.0 and pyglet is BSD-3-Clause. Steel Shelf
does not vendor either dependency; its package license expression describes
its own shipped files, not a relicensing of the Python environment.

## Distribution checks

`python scripts/check_distribution_licenses.py DIST_DIR` checks the wheel and
sdist: exact JSON and binary scene bytes, inventory coverage, each complete notice and its
License-File metadata, robot-model notices, the steel-webgpu notice and port headers, and absence of external assets and
documentation images. It also rejects the original Apache-only wheel and a
wheel with the BSD notice removed. This declaration review does not change
solver behavior or grant rights beyond the stated component licenses.

Runtime call sites are compared by function, arguments and keyword values,
not line numbers or traversal order. After reviewing an intentional asset
reference change, refresh those records with
`python scripts/check_distribution_licenses.py --update-call-sites`.
Line numbers are retained only to help navigate the source.

These checks enforce the recorded inventory and archive contents; they do not
resolve arbitrary runtime Python expressions, establish original authorship,
or automatically approve a newly added asset-loading mechanism. New helpers,
changed dependency revisions and dynamic asset selections still need source
review, even when the archive check passes.

## Additions already present in the migrated main branch

The `box_turn` and `toaster` JSON files add collision filter pairs to the
exported scenes (toaster's carriage against its bread-guide wires, box_turn's
wrist against its own hand); their binaries and robot model data are unchanged.
The inventory retains both the original JSON hash and adapted hash.

The six `mjorg_*` examples retain MuJoCo XML/model assets under Apache-2.0,
including the card mesh and textures for the house of cards. Their per-example
README files describe the source and transformations, and their LICENSE files are
included in both distributions. Original linkage reference JSON/NPZ trajectories
are project-generated Apache-2.0 data. Their generating scripts are retained next to the example where
present; the others are frozen study outputs or Steel self-references, described in each example's header or README.
The GelSight Mini background image under `common/data/gs_mini/` is MIT data from HydroShear (above).
The grip policy weights of `tactile_gear_grasp` (`grip_policy.npz`) are project-trained Apache-2.0 data;
`grip_policy.md` next to them describes how they were trained.
`additional_bundled_assets` lists the exact files, hashes, notices and provenance.
