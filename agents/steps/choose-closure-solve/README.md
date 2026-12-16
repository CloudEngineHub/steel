# Choose a closure solver

> **Does:** picks the closure solver for a looped mechanism (iterative sweep, bilateral pre-elimination or the experimental direct solver) and the settings that go with it, from the mechanism's size, contacts, poses and the features it needs.
> **Use in:** build-a-looped-mechanism, debug-instability.
> **Passes when:** a short run with the chosen settings builds and steps (no `NotImplementedError`), the number of closures Steel built per world equals the number you declared, and the choice is written down with its reason.

**Inputs.** An example with loop closures (`uv run python -m shelf list`); your target batch size; what the
mechanism touches (nothing, the ground or static geometry, free objects); whether it passes a flat or folded
(singular) pose. **Tools.** `shelf trial` for the facts and for candidates of every solver (direct-solver keys go under
`solver.kernel_overrides`); your own script only for override keys the shelf does not accept. The rules are on the site's [Looped linkages](../../../site/src/content/docs/guides/looped-linkages.mdx)
guide; this step applies them.

## 1. Read the facts

```bash
cd examples
uv run python -m shelf trial EXAMPLE --seconds 1 --no-check --out outputs/EXAMPLE_facts
uv run python -c "
import json; f = json.load(open('outputs/EXAMPLE_facts/trial.json'))['facts']
print(json.dumps({k: f['model'][k] for k in ('world_count', 'articulations_world0', 'articulated_dofs_world0',
      'free_bodies_world0', 'limited_dofs_world0', 'joint_types_world0')}, indent=1))
s = f['episode']['structure']
w = f['model']['world_count']
print('closures per world', s['connect_rows_joints'] / w, 'mimic per world', s['mimic_constraints'] / w)
print('contacts max', f['episode']['contact_count_max'], 'solver', {k: f['solver_kwargs'].get(k) for k in
      ('enable_joint_limits', 'velocity_iterations', 'articulated_contact_response')},
      'drive_mode', f['settings'].get('solver', {}).get('drive_mode', 'augmented (default)'))"
```

- `connect_rows_joints` and `mimic_constraints` count all worlds together, so the script divides both by
  `world_count`; compare that with the closures you declared per mechanism. Zero, or fewer than you declared, means a closing
  joint went into the articulation (builder), lacks `physics:excludeFromArticulation` (USD), or its bodies are in
  two top-level bodies (MJCF); fix the scene before going on. A `build_error` naming a PRISMATIC, D6 or DISTANCE
  loop-closing joint means the loop must be cut at a revolute, ball or weld.
- The articulated DOFs of world 0 give the mechanism's size (closure joints add their own DOFs to this count).

## 2. Which direct-solver mode can run?

The direct solver needs CUDA and one loop-closed mechanism per world, identical in every world, with no closure
touching more than 64 DOFs. Then the contact mode (`closure_direct_contacts`) decides what else it supports:

- **`"off"`**: no contacts and no enforced joint limits (both raise during stepping); mimic rows only with
  `"closure_direct_mimic": "factor"` (swept mimic rows are rejected at construction); no free bodies or other
  articulations, no drive rows, `velocity_iterations=0`, no warm start.
- **`"elim"`**: adds contacts (`friction_mode="fixed_normal"`), joint limits and mimic rows; still no free bodies,
  other articulations, contact torsion, compliance, adhesion, joint friction, joint velocity limits, warm start or
  drive rows.
- **`"sweep"`**: everything the regular sweep builds, free bodies and drive rows included; not with a `row_schedule`
  other than `"interleaved"`, `solve_mode="colored"`, pre-elimination, rod joints or the propagation response.

If no mode fits, use the iterative sweep in step 3.

## 3. Pick

| Mechanism | Settings to start from |
|---|---|
| Small loops (up to about 24 DOFs), without contacts | direct solver: `{"closure_direct_factor": "sparse", "closure_direct_eps": 1e-3}`, `iterations=1` |
| The same on the ground or static geometry | add `"closure_direct_contacts": "elim"` and `"closure_direct_contact_sweeps"`: 4 for small mechanisms, 8 for drops, 16 for throws and heavy impacts at scale |
| Holding a free object, or needing drive rows, joint friction, velocity limits or warm start | `"closure_direct_contacts": "sweep"` instead of `"elim"` |
| Medium (about 20-60 DOFs) | as above, plus `parallel_tree=True` for branched trees |
| Large (hundreds of DOFs and closures) | direct solver with `"mass_solve": "articulated_body"`, `parallel_tree=True`, `iterations=1`, `baumgarte=1.3` |
| Passes a flat or folded pose (scissors), or a closure touches more than 64 DOFs | iterative sweep: `iterations=4`, `velocity_terms_theta=0.5`, 16-32 substeps; `"mass_solve": "articulated_body"` for long chains |
| No direct-solver mode fits (step 2), or CPU | iterative sweep at the preset's iterations; add `enable_bilateral_preelimination=True` when every articulation owns at most 8 bilateral rows and no closure has a world or kinematic parent, and time it at your target batch size |

Keys in quotes inside a dict are `kernel_overrides` keys (in `cand.json`, under `solver.kernel_overrides`); the others
are `SolverSteel` arguments. Then the two
dynamics options, with every solver:

- passive, swinging loops: `velocity_terms_theta=0.5`;
- stiff PD drives that ring after an impact or a settle: `drive_stiffness_theta=0`; keep the default 1 otherwise.

For a floating mechanism you will compare with a reference or another solver, zero the free-root angular damping
(`model.steel.rigid_body_angular_damping.fill_(0.0)`); it is a model attribute, not a solver setting.

## 4. Check that it builds

Every solver goes through the shelf. `cand.json` is the settings dict (`{"sim": {...}, "solver": {...}}`). It
replaces the example's `[steel]` table for the trial, so start from that table, keep its `sim`, `collision` and `model`
entries (some examples need keys such as `sim.collide_every`), and change the solver settings. Constructor arguments go
in `solver`, and the direct solver's keys under `solver.kernel_overrides`. For an example whose table has only `sim`
and `solver`:

```json
{"sim": {"fps": 60, "substeps": 4},
 "solver": {"iterations": 1, "baumgarte": 1.0,
            "kernel_overrides": {"closure_direct_factor": "sparse", "closure_direct_contacts": "elim",
                                 "closure_direct_contact_sweeps": 8}}}
```

```bash
cd examples
uv run python -m shelf trial EXAMPLE --settings "$(cat cand.json)" --seconds 1 --no-check --out outputs/EXAMPLE_build
```

Add `--world-count N` for examples that take it. The shelf refuses a key it does not know with
`PresetError: ... unknown kernel_overrides [...]`, so a typo fails here; with `closure_direct_factor` spelled right, the
solver either selects the direct solver or raises at construction.

Build it at your target batch size: the dense closure kernel is chosen by the number of worlds, so a small run can
take another kernel than the final one. Run a few steps too: contacts and enforced joint limits under `"off"` raise
during stepping, not at construction (joint limits need `"elim"` or `"sweep"`). A `NotImplementedError` naming
`closure_direct_factor` or `closure_direct_contacts` lists the conflict: change the mode, remove the conflict from the scene, or use the iterative sweep.

**Keys the shelf does not accept** (`closure_direct_pivot_floor`, `closure_direct_pivot_shift`) need a script that
builds the example's model and constructs the solver inside `kernel_overrides`:

```python
from newton._src.solvers.steel._testing import kernel_overrides

overrides = {"closure_direct_factor": "sparse", "closure_direct_eps": 1e-4, "closure_direct_pivot_shift": 3e-3}
with kernel_overrides(overrides):  # read once, at construction
    solver = newton.solvers.SolverSteel(model, iterations=1, baumgarte=1.0)
assert solver._closure_ds_active, "the direct solver was not selected: check the override keys"
```

There Newton ignores unknown keys, which leaves those settings at their defaults, so check every key against the
guide's table. At the pinned Newton revision the private `_closure_ds_active` in the assert above shows whether the
direct solver was selected; it does not verify individual tuning settings. A misspelled `closure_direct_factor`
together with `"closure_direct_contacts": "elim"` or `"sweep"` raises a `ValueError` at construction instead.

**Outputs.** `cand.json` (or, for keys the shelf does not accept, the script and its override dict), and one line: the
solver chosen, the rows of the table that decided it, and the facts that ruled the others out.

**Missing tool.** `shelf advise` has no closure-solver rule: the table above is applied by hand. The advisor's loop-gap rule always doubles `iterations` (then substeps), which is
right for the iterative sweep and wrong for the direct solver, where `iterations` counts refinements and should stay 1.
