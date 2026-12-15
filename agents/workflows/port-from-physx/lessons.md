# Failure signatures from earlier ports

Part of [port-from-physx](README.md). Each item is something that made a ported task behave
differently, and the check that found it. They come from ports of locomotion tracking, multi-agent rigid-object,
detailed-mesh manipulation and planner-driven manipulation tasks from PhysX to a Newton solver; the solver-specific
details differ for Steel, the checks do not. Treat them as things to check, not as defaults.

## Before the solver changes (upgraded-PhysX gate)

- **Reset timing, quaternion conventions and asset import** changed between framework versions. The upgraded PhysX
  build failed parity until each was fixed; none of them was a solver difference.
- **Stale observation history** after a reset differed between backends on the first step only. Fix or disclose
  it before reading closed-loop error as a solver delta.
- **Data shipped in separate archives** (motions and labels), or with absolute symlinks that broke after
  extraction. Stage and hash every payload.
- **Two checkouts imported each other's code** through `PYTHONPATH` or editable installs. Print and check the
  imported module roots in every run, including spawned child processes, which do not inherit a parent's
  `sys.path` edits.

## Actuation and forces

- **Authored joint limits are ignored by default in Steel (`enable_joint_limits=None`).** `None` warns at
  construction when a tree DOF authors a finite limit; that warning is how a port notices. Without
  `enable_joint_limits=True`, fingers and other light joints can spin tens of rad past their limits under contact
  or aggressive policy commands. Even with limits on, a small fixed `joint_limit_activation_gap` can be skipped in
  one substep by a fast joint (`2 * max|qd| * dt > gap`), and `drive_mode="augmented"` only clamps the explicit
  drive force while leaving the implicit `dt * kd + dt^2 * ke` reaction unbounded. For PhysX-like clamped drives
  and reliable finger limits, set `enable_joint_limits=True` and `drive_mode="rows"`, and keep
  `joint_limit_activation_gap=None`: it is speed-aware under `augmented`, and under `rows` it creates the row of
  every finite limit each step. Drive rows are allocated first and count against `articulation_constraint_max`,
  and a drive row that does not fit is not applied, so with `rows` gate every run on
  `check_constraint_capacity()`.
- **Explicit actuator gains applied twice**, once by the framework and once by the backend adapter.
- **External wrenches cleared after the first internal substep.** Forces and targets applied by the application
  must hold for every solver substep.
- **A solver option dropped by a keyword filter.** The framework declared restitution off, the backend adapter did
  not pass the flag, and nominal parity still looked good. Randomized material runs regressed. Check that every
  option reaches the solver, and ablate material properties one at a time.
- **A blanket default that helped one task hurt others.** Turning restitution off recovered a tracking task and
  degraded ball and object-contact tasks. Make task-specific choices explicit in that task's launcher.

## Ordering and selection

- **Body and joint traversal order differs between backends.** Policy observation and action selectors, reward
  body lists and trace comparisons must use explicit semantic name order.

## Contacts and collision model

- **`shape_margin` is an outward surface inflation, not a detection distance (floating grasps).** In Newton/Steel,
  `shape_margin` (`newton:contactMargin`, PhysX `restOffset`) shifts both contact surfaces outward so two colliding
  shapes rest `margin_a + margin_b` apart: a 2 mm setting leaves a 4 mm phantom gap, and even 0.5 mm leaves a 1 mm
  gap. Keep `shape_margin = 0.0` for rigid contact and put speculative detection in `shape_gap` (`rigid_gap`,
  `newton:contactGap`, PhysX `contactOffset - restOffset`). Detection uses `gap_a + gap_b` per pair; keep that sum
  below the thinnest grasped wall, since a larger gap can break thin-wall grasps. `ModelBuilder.rigid_gap` (0.1 m) is
  only the default copied into each shape added with `ShapeConfig.gap=None`, so set it before adding shapes;
  changing it later leaves existing shapes unchanged.
- **Disabling or over-coarsening task-critical colliders hides pass-through until policy evaluation.** Filtering out
  cable or wire collisions, or dropping most of a cable's segments to save step time, lets fingers pass through them
  during data generation and breaks parity with PhysX and the real robot. Keep task-relevant collision pairs on and
  keep every cable or wire collider, with a tight polyline tolerance.
- **Real grasps failing without an assist force usually trace to stacked config errors.** Before blaming the solver
  or adding assist forces, verify `shape_margin = 0.0`, a tight `shape_gap`, `enable_joint_limits=True`,
  `drive_mode="rows"`, `friction_anchor_beta` at its `None` default (anchors), `contact_warmstart` left off, and
  converged substeps x iterations (doubling either leaves the grasp unchanged), then replay reference PhysX
  trajectories open-loop.
- **Collision APIs on instanced ancestors were not inherited** by the leaf meshes in the new backend; a collider
  overlay was needed. Check the finalized model's collision shapes, not the source asset's annotations.
- **A clone or import path substituted a convex hull** for a detailed mesh or SDF. Check the realized collision
  representation after every import path.
- **A fast free body needed its predictive contact horizon.** Shortening it globally brought back impact
  penetration; narrowing admission only for articulated pairs kept the free-body behavior.
- **A friction gap applied globally changed a ball's behavior** while aggregate reward looked fine. Scope such
  settings to the pairs they are meant for.
- **Higher contact counts were real but not an overflow.** Count contacts and rows separately, and read the
  overflow counters, before calling more contacts a capacity problem.
- **Independently randomized materials per collider** defeated contact reduction and made a reduction feature
  slower. Benchmark with the real randomization.

## Capacity

- **Collision candidates, retained contacts and each row family are separate capacities.** Raising one never fixes
  another.
- **The complete task horizon set the high-water mark**, not a start-up or short settle. Size capacities from full
  episodes over several seeds.
- **The busiest world's demand at a large world count was not predicted** by a smaller run, and varied between
  processes. Repeat target-scale screens.
- **The fastest settings at the largest world count all dropped rows.** Reject every point with candidate, contact
  or row loss whatever the exit status. If removing a whole row family still leaves an overflowing tail, stop tuning
  thresholds: the limit is structural.
- **A run of the reference backend exited 0 with a plausible throughput while overflowing its own contact buffer.**
  Log validation applies to both backends.

## Determinism and repeats

- **Deterministic contact ordering and sticky contact matching did not make full rollouts bitwise repeatable.**
  Outcome counts moved by a few items between identical processes, in both directions. Repeat before attributing a
  difference to a version.
- **A threshold miss is not a failure of the task.** Separate, for example, a lift height just under a threshold
  from an object actually dropped, using traces or video of the collision shapes.

## Viewers

- **Viewer transforms and cameras** needed explicit quaternion order conversion, a pumped update loop, framing once
  after reset (continuous tracking blocked manual camera control), and one pose publication per displayed frame
  rather than per physics substep.

## Tests and harnesses

- **A framework's test configuration changed a library setting** (for example disabling gradients) and produced a
  false failure in the solver's own tests. Run the solver's tests with its own runner and configuration.
- **A process can exit 0 with failures in its structured results, or pass every assertion and crash in teardown.**
  Require both valid results and a clean exit; keep teardown failures.
- **A saved "success" flag was not a physical gate.** An absolute height threshold passed an object that started
  above it; check relative change over the phase.
- **Destructor order and reference cycles** can make teardown crash after a run that otherwise passed. Capture
  unraisable exceptions in a subprocess and check terminal logs.
