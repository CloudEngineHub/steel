# Measure closure health

> **Does:** measures whether a looped mechanism's closures hold (gap, hinge-axis and weld errors) and whether the mechanism still moves (joint travel against a reference run), over a whole episode at your target batch size.
> **Use in:** build-a-looped-mechanism, debug-instability.
> **Passes when:** every required measurement was made, every closure stays within the task's gap and axis bounds over every world and frame, the joint travel is within 5% of the reference run's, no frame is non-finite, and the example's check passes. A run with any required measurement missing is **incomplete**, never a pass.

**Inputs.** An example with loop closures; candidate settings; a reference setting that is the same with more
substeps (twice, or the most the scene allows), so it is closer to the exact motion; the target batch size; the bounds the
task needs (a gap in mm and a hinge-axis error in rad). **Tools.** `shelf trial` (its episode probe measures the
closure gap every frame, in every world) for every solver, with the direct solver's options as plain `solver` keys
in the settings; the guide's `closure_residuals` helper in your own loop for the axis errors and joint travel with any
solver, and for options you try outside a preset. In that loop, build the solver as
[choose-closure-solve](../choose-closure-solve/README.md) step 4 does, with the options as `SolverSteel` arguments.

## Shelf settings (every solver)

```bash
cd examples
uv run python -m shelf trial EXAMPLE --settings "$(cat cand.json)" --out outputs/EXAMPLE_cand --world-count 1024
uv run python -m shelf trial EXAMPLE --settings "$(cat ref.json)" --out outputs/EXAMPLE_ref --world-count 1024
uv run python -c "
import json
for run in ('cand', 'ref'):
    t = json.load(open(f'outputs/EXAMPLE_{run}/trial.json'))
    ep = t['facts']['episode']
    print(run, t['status'], {k: ep.get(k) for k in ('loop_gap_max_m', 'loop_gap_joint')},
          'nonfinite', ep['health'].get('nonfinite_frames'), 'check', t['facts'].get('check'))"
```

Drop `--world-count` for examples that do not take it. Each settings file replaces the example's whole `[steel]`
table, so start both from that table ([choose-closure-solve](../choose-closure-solve/README.md), step 4). `loop_gap_max_m` is the largest distance between a
closure's two anchors over every closure, world and frame; `loop_gap_joint` names the closure.

## Your own loop (axis errors, travel, script-only options)

Step the candidate and the reference from the same initial state, with the same drive targets, and record per frame,
using `closure_residuals` from the [Looped linkages](../../../site/src/content/docs/guides/looped-linkages.mdx) guide:

- the worst `gap` over closures and worlds, and its mean over the episode: a max far above the mean is a spike (an
  impact frame); a mean close to the max is a loop that stays open;
- the worst `axis_error` of REVOLUTE closures and `rotation_error` of FIXED closures;
- joint travel: the summed |change| of `joint_q` over the hinge and slider coordinates of the looped articulation.
  A mechanism can hold its gap because it is stuck; a jam shows as travel far below the reference's;
- non-finite frames (`np.isfinite(state.body_q.numpy()).all()` per frame).

**Required measurements.** Items 1-4 below always; item 5 for a floating mechanism (one with a free root) that
is checked in zero gravity without contacts or drives; item 6 when the task sets a load bound (a grip force, a
transmitted torque).

**Result.** Exactly one of:

- **pass**: every required measurement was made and meets its criterion;
- **fail**: a measurement that was made misses its criterion (name it);
- **incomplete**: no measurement failed, but a required one could not be made (a missing tool, a run that did not
  record it, a reference that did not run). Name what is missing. Do not report incomplete as pass, and do not drop
  a required measurement to reach pass.

The criteria, in the candidate:

1. no frame is non-finite and the run built and stepped without error;
2. the worst gap and axis error are within the task's bounds (the advisor counts a loop as open above 1 mm; precise
   mechanisms such as walkers and grippers were gated at 0.1 mm);
3. joint travel is within 5% of the reference run's, and the reference itself passes 1-2;
4. the example's own check passed (`facts.check.ok`, or the same test in your loop): the driven coordinates follow
   their targets;
5. linear and angular momentum per world (the guide's `momentum` helper) drift no more than the reference run's, and
   the drift shrinks when the step is halved;
6. the `body_parent_f` wrenches the task bounds stay within them (this observable reports each body's inbound-joint
   wrench, not an individual closure's reaction).

**Read with care.**

- The gap is computed from `body_q`, which is float32 in world coordinates: worlds far from the origin limit what it
  can resolve (31 µm per component at 256 m). For bounds below about 0.1 mm, check worlds near the origin before
  blaming the solver.
- A gap that grows with the number of worlds but not with the distance from the origin points to rare failures; one that grows
  with the distance is float32 position rounding.
- Joint travel compares like with like only when both runs start from the same state and drive the same targets.

**Outputs.** One row per run: settings, worst and mean gap, worst axis and rotation errors, joint travel,
non-finite frames, check result, momentum drift and wrenches where required, and the result (pass, fail with the
failing criterion, or incomplete with the missing measurement).

**Missing tools.** Until these exist, make the measurements in your own loop as the guide shows. If a required
measurement cannot be made at all, the result is incomplete:

- the mean gap, axis and weld errors and joint travel in `shelf trial` (today it reports only the worst gap);
- momentum drift of a floating mechanism (linear and angular momentum over the episode, zero gravity, no contacts);
- driven-coordinate tracking per drive (target against achieved), a sharper jam check than travel;
- a public count of the direct solver's pivot-shift refactors (today a private solver field), which shows
  `closure_direct_eps` below what float32 resolves;
- the gap from float64 forward kinematics of `joint_q`, so worlds far from the origin measure as precisely as
  world 0;
- per-closure reaction forces: `body_parent_f` reports each body's inbound-joint wrench, with closure impulses
  included but not separable per closure.
