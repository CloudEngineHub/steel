# Build a looped mechanism

> **Goal:** a looped mechanism on Steel whose closures are declared as intended, solved by the closure solver that suits it, and shown to stay closed and still move over the whole task at your target batch size.
> **Use when:** building, importing or tuning a mechanism with loop closures (four-bar, gripper, closed-chain leg, walker, scissor, Hoberman), or when a looped scene's closures open, jam, go non-finite or run slowly.
> **Done when:** every declared closure is built, the closure-health result is pass (not incomplete) against a reference run, the example's check passes at the final simulation settings with zero dropped rows, and the chosen solver is written down with its reason and cost.

**Inputs.** An example with loop closures (`uv run python -m shelf list` from `examples/`), or your scene made into
one ([add-an-example](../add-an-example/README.md)); your target batch size; what the mechanism must do (its
driven motion and output); the closure-gap and hinge-axis bounds the task needs. Read the site's
[Looped linkages](../../../site/src/content/docs/guides/looped-linkages.mdx) guide first: how closures are declared,
the solver table, the performance options and the failure modes.

**Tools.** `shelf` presets and `shelf trial --settings` take `SolverSteel` constructor arguments as plain `solver`
keys, the options of the direct closure solver and the articulated-body mass solve included, so all three solvers go
through the shelf. The shelf checks each key against the `SolverSteel` signature and refuses one it does not know with
a `PresetError`. A script that builds the example's model, as
[choose-closure-solve](../../steps/choose-closure-solve/README.md) shows, is only for trying options outside a preset;
it passes them to the constructor, which raises a `TypeError` on a misspelled name. The site's
[Closure and mass-solve options](../../../site/src/content/docs/reference/closure-options.mdx) lists every option with
the values the example presets use.

## Steps

1. [run-trial](../../steps/run-trial/README.md) at the current preset with `--seconds 1 --no-check`, to see that the
   scene builds and how many closures Steel made (`facts.episode.structure.connect_rows_joints`).
   - Fewer closures than you declared, or a `build_error` about a loop-closing joint's type or about two
     articulations → fix the declaration (guide, "Declaring a closure"); no setting changes it.
   - Measure the initial closure gap before the first simulation step: in a short script that builds the example's
     model, evaluate the initial state with `newton.eval_fk(model, model.joint_q, model.joint_qd, state)` and run the
     guide's `closure_residuals` on it. A gap there means the closing joint's two frames do not coincide at the
     authored pose → fix the frames. A gap that appears only after stepping is a solver or model question for step 3.
2. [choose-closure-solve](../../steps/choose-closure-solve/README.md): the solver and its starting settings, and a short
   build check at your target batch size.
3. [measure-closure-health](../../steps/measure-closure-health/README.md): the candidate against a reference with
   twice the substeps.
   - Gap too large with the iterative sweep → [tune-one-knob](../../steps/tune-one-knob/README.md): double `iterations`, then
     substeps; try `enable_bilateral_preelimination` where it fits.
   - Gap too large with the direct solver → one change at a time: `closure_direct_eps` toward `1e-4` (not below), then
     `baumgarte` toward 1.0-1.3, then substeps. Keep `iterations` at 1 and `closure_direct_contact_refinements` at 1.
   - Travel short of the reference (a jam) → check that hinge axes meant to be parallel are exact copies; with the
     direct solver, compare with the iterative sweep at the same substeps. If both solvers exhibit the same jam,
     inspect the mechanism's geometry, joint alignment and collision settings. Agreement between them does not prove
     the model wrong: both paths share Steel's model handling, closure-row construction and float32 arithmetic, so
     a run with another solver (`shelf run EXAMPLE --solver mujoco` or `--solver kamino`, where the example has
     those presets) helps separate a modeling cause from a numerical one.
   - Non-finite frames at a flat or folded pose → the iterative sweep (choose-closure-solve, scissor row).
   - Contact spikes under the direct solver's `"elim"` or `"sweep"` mode that grow with the number of worlds → double
     `closure_direct_contact_sweeps`, up to 16 or 32.
   - None of these, or the cause is unclear → [debug-instability](../debug-instability/README.md) with the trial.
4. Make it cheaper while it stays healthy, one change at a time, re-running step 3 for each
   ([tune-one-knob](../../steps/tune-one-knob/README.md) for preset settings):
   - reduce constraint rows and solver overhead (guide, "Improving performance"): a finite `joint_limit_activation_gap`,
     `contact_gap_gate` or a smaller shape gap (`ShapeConfig.gap`, `model.rigid_gap` in a preset; the pipeline's
     `speculative_contact_gap_max` cannot go below it), `contact_friction_gap_max=-inf` where every contact is
     frictionless, `closure_direct_contact_refinements=0` with the direct solver;
   - fewer substeps (with `velocity_terms_theta=0.5` on passive swinging loops, or `drive_stiffness_theta=0` with
     stiff PD drives and impacts);
   - point friction (`friction_anchor_beta=0`) where nothing is held and trajectory accuracy on the ground does not
     matter; `parallel_tree` on and off.
5. [size-capacities](../../steps/size-capacities/README.md) at your target batch size. Where closure rows count
   depends on the contact response ([Capacities](../../../site/src/content/docs/concepts/capacities.mdx)):
   - under the default `articulated_contact_response="immediate"` (and always with the direct solver, which does not
     support propagation), closure rows share the articulation family with limits, drives, mimic rows and the
     contacts of articulated bodies; pass the measured peak plus a margin as `articulation_constraint_max`;
   - under `"propagation"`, closure rows are propagation rows, which Steel adds on top of `propagation_constraint_max`
     for the busiest world. They do not count against `articulation_constraint_max`, so size each family from its
     own high-water mark.
6. [check-example](../../steps/check-example/README.md) with the final `[steel]` table, the direct solver's options as
   plain `solver` keys.
7. [benchmark-throughput](../../steps/benchmark-throughput/README.md): the chosen solver against the next-best one
   from choose-closure-solve (for example the direct solver against the iterative sweep), both passing step 3, at your
   target batch size; add `--solver mujoco` or `--solver kamino` for reference where the example has those presets.
8. [render-and-grade](../../steps/render-and-grade/README.md) for the scene, then
   [visual-review](../../steps/visual-review/README.md): a loop that tilts out of its plane, a link that lags its
   drive or a mechanism that stops can pass every number.

## Before finalizing

- The final simulation settings, not cheaper test settings, pass step 3 and the example's check at your target batch
  size. With the direct solver the dense closure kernel is chosen by the number of worlds, so a run with another
  batch size can take another kernel: results can differ slightly between batch sizes due to floating-point rounding.
- The settings reached the solver: `trial.json` `facts.settings` (as passed) and `facts.solver_kwargs` (as
  resolved). The shelf refuses unknown `solver` and `kernel_overrides` keys with a `PresetError`. In a script with constructor
  arguments, read each option back from the solver (`solver.closure_direct_eps`), and construct the solver outside
  any `kernel_overrides` context, whose keys would replace the arguments. In a script through `kernel_overrides`,
  Newton ignores unknown keys, which leaves those settings at their defaults, and `solver._closure_ds_active` shows
  only whether the direct solver was selected.
- A floating mechanism compared with a reference or another solver runs with zero free-root angular damping, and
  the report says so.
- Physics the task relies on stays on: joint limits, friction that holds a grasp, collision between the
  mechanism's links. If a solver needs one of them off, it is the wrong solver for this scene.

## Deliverables

The `[steel]` table in `presets.toml`, the direct solver's options as plain `solver` keys, with a comment per
setting saying why (the solver and the facts that chose it); a script and its constructor arguments only for options
tried outside a preset; the closure-health rows of steps 3-4
(candidate and reference); the throughput comparison of step 7; the gallery for the scene; and a short report:
solver, settings, health numbers and result (pass, fail or incomplete, naming any required measurement that could
not be made), cost, and what was rejected and why.
