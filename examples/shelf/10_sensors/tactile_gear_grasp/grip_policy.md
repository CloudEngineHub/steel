# grip_policy.npz

The learned lane of `tactile_gear_grasp`: an MLP with 8,385 weights (60 inputs, two hidden layers of 64 with
LayerNorm and tanh-approximate GELU, one tanh output) that sets the grip per pad from the last three tactile frames.

**Input frame** (20 values, built by `GripPolicy.frame`): grip / 25 N; the summed pad tangential force / 5 N
(2 values) and twist / 0.1 N m, as a wrist force/torque sensor would see them; per pad: contact area / 100 mm²,
pressure centroid / 5 mm (2), the pad's own tangential force / 5 N (2), mean marker shear / 0.01 mm (2) and slip
fraction (the HydroShear stick/slip state of the contact points). No friction coefficient, load or other privileged
quantity.

The per-pad tangential force is there because the summed force cancels between the two mirrored pads, and
HydroShear's marker shear is almost zero while the contact sticks: without it a student cannot see the load before
the gear slips (it dropped every gear).

**Output:** a grip target in [1, 25] N per pad at 30 Hz. The example moves its target halfway to each new output
(`POLICY_SMOOTHING`, which removes a 2 N chatter under the twist) and slews the grip at 200 N/s.

**How it was made**
1. Teacher: the mean of six policies (48 -> 512 -> 256 -> 128 -> 1) trained without demonstrations on a randomized
   hold task on Steel (friction per world U(0.3, 1.0), push or twist events up to 6 N and 0.08 N m, a reward that
   trades grip force against slip). Training was Dreamer-style: a learned world model gets the friction and the load
   during training only, and the policy learns through imagined rollouts in it. The teachers read an earlier
   rigid-pad tactile model of this example (contact-patch shear and slip), so during distillation that model runs
   alongside HydroShear in the same worlds: the teacher labels from the earlier features, the student acts and
   learns from the HydroShear ones.
2. Distillation in this scene, 1024 worlds per rollout, 397k decisions in all: behaviour cloning on the teacher at
   friction 0.35, three DAgger rounds at 0.35 (the student drives, the teacher labels, the data is aggregated), then
   a teacher rollout and three more DAgger rounds with friction drawn per world from U(0.25, 1.0). Validation RMSE
   0.60 N of grip target.
3. Friction sweep on seeds not used in training (1024 worlds each, no drops for either controller):

   | gel-gear friction | slip reflex grip | learned policy grip |
   |---|---|---|
   | 0.25 | 14.35 N | 10.63 N |
   | 0.30 | 11.86 N | 9.67 N |
   | 0.35 (the example) | 10.70 N | 9.26 N |
   | 1.0 | 6.58 N | 6.42 N |

   The policy squeezes harder when the friction is lower, from wrist and tactile signals only.

**Limitation: sensor noise.** The inputs carry no noise in training or here, and this network has not been tested
under input noise. An earlier policy for the same task, with the earlier tactile model, stopped adapting to friction
when trained with noise of 0.1 (normalized units): at that level the friction cue in a 30 Hz frame was lost.

License: Apache-2.0, like the rest of this example.
