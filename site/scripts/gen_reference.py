#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Generate the Steel configuration reference from SolverSteel's source.

Reads ``newton/_src/solvers/steel/solver_steel.py`` with ``ast`` (nothing is imported, so no GPU or Warp
is needed) and extracts every constructor option (type, default, docstring, units, whether it is read
every step), every ``steel:`` custom attribute, the Model/State/Control/Contacts inputs the docstrings
name, and the public methods. Option availability is checked against other refs of the same clone.

Writes ``site/src/data/reference.json``, which the reference pages render at build time. From ``site/``:

    git -C path/to/newton fetch upstream --tags
    python scripts/gen_reference.py --source path/to/newton \
        --refs "Newton 1.9.0=v1.9.0" "Newton main=upstream/main"

``--source`` is a clone of the Newton build the docs describe (skild-ai/newton ``main``) with the upstream
remote fetched, so the availability refs resolve.
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOLVER = "newton/_src/solvers/steel/solver_steel.py"
OUT = HERE.parent / "src" / "data" / "reference.json"

CATEGORIES = {
    "Solve": ["solve_mode", "articulated_contact_response", "iterations", "relaxation", "cfm", "row_schedule",
              "nesterov_momentum", "velocity_iterations", "velocity_drive_mode", "deterministic",
              "enable_bilateral_preelimination", "bilateral_preelimination_include_mimics",
              "velocity_terms_theta", "closure_row_basis"],
    "Stabilization": ["baumgarte", "contact_regularization", "contact_speculative_scale", "contact_gap_gate"],
    "Contacts and friction": ["friction_anchor_beta", "friction_mode", "friction_combine", "contact_friction_scale",
                              "contact_warmstart", "contact_warmstart_decay", "enable_restitution",
                              "restitution_velocity_threshold", "restitution_combine",
                              "contact_friction_position_iterations", "contact_friction_gap_max",
                              "contact_shared_anchor", "contact_friction_shared_anchor", "contact_torsion_device",
                              "contact_compliance", "free_rigid_torsional_friction", "free_rigid_rolling_friction",
                              "articulated_rolling_friction", "pinch_blocks", "friction_history_compact"],
    "Joints and drives": ["enable_joint_limits", "joint_limit_activation_gap", "enable_joint_velocity_limits",
                          "velocity_limit_activation_fraction", "velocity_limit_mode", "fuse_joint_velocity_limits",
                          "enable_joint_friction", "drive_mode", "drive_stiffness_theta"],
    "Loop closures and mass solve": ["mass_solve", "parallel_tree_ab_factor_max_articulations",
                                     "closure_direct_factor", "closure_direct_contacts",
                                     "closure_direct_contact_sweeps", "closure_direct_contact_refinements",
                                     "closure_direct_mimic", "closure_sweep_row_offset", "closure_direct_eps",
                                     "closure_direct_pivot_floor", "closure_direct_pivot_shift", "closure_direct_bias",
                                     "closure_direct_timeconst", "closure_direct_dampratio",
                                     "closure_direct_dense_max_dofs", "closure_dd_lanes", "closure_dd_threads",
                                     "closure_ds_threads", "closure_ds_bc", "closure_ds_contact_warps",
                                     "closure_ds_contact_rows_per_warp", "closure_compact_worlds_per_warp"],
    "Capacity and diagnostics": ["articulation_constraint_max", "free_body_constraint_max",
                                 "propagation_constraint_max", "propagation_contact_max",
                                 "propagation_same_articulation_contact_max", "friction_locations_max", "row_watermark",
                                 "warn_constraint_overflow"],
    "Propagation response": ["propagation_same_articulation_rows", "propagation_cached_response",
                             "propagation_cached_response_body_max", "propagation_color_order", "propagation_interval"],
    "Sleeping": ["enable_sleeping", "sleep_linear_threshold", "sleep_angular_threshold", "sleep_quiet_time",
                 "sleep_skip_constraints"],
    "Performance": ["update_mass_matrix_interval", "parallel_tree", "reuse_kinematics", "use_parallel_streams",
                    "double_buffer", "shared_articulation_model"],
}

# When to change an option. Hand-written guidance; every option must have an entry.
WHEN = {
    "solve_mode": "Use \"colored\" (with the propagation response) for worlds with many free bodies, such as piles "
                  "and pours. Keep \"serial\" for articulated robots, small scenes and loop closures.",
    "articulated_contact_response": "\"propagation\" is required by the colored sweep. Keep \"immediate\" for "
                                    "loop-closing joints, Nesterov momentum and coupled solvers.",
    "iterations": "Raise for tall stacks, large mass ratios, loop closures and slipping grasps. Lower only after a "
                  "full-episode check passes at the lower value.",
    "relaxation": "Leave at 1. Under-relaxation (about 0.6) helped one momentum-accelerated rope; values above 1 "
                  "made a heavy impactor sink further.",
    "cfm": "Rarely changed. On ordinary scalar rows it shifts the diagonal, which damps the sweep like a relaxation below 1 and "
           "leaves the converged impulses of unregularized rows unchanged. It deepens the resting penetration of "
           "contacts under contact_regularization and floors the pre-elimination regularization; soften contacts "
           "with contact_regularization or contact_compliance instead.",
    "row_schedule": "Try \"phased\" for grasps tuned against PhysX. Avoid \"contact_then_internal\" when contacts "
                    "load a joint limit or drive: the load sinks through at any iteration count. Contact torsion, "
                    "compliance and the sparse mass factors need \"interleaved\".",
    "nesterov_momentum": "On by default on CUDA; CPU runs plain sweeps. It helps resting stacks with mass ratios of "
                         "roughly 100:1 to 1000:1 and long chains. Set False to compare the plain sweep across "
                         "devices, and check accuracy and step time before lowering the sweep count.",
    "velocity_iterations": "Set 2 to 4 when position correction launches bodies (deep start overlaps). Must be 0 "
                           "with sleeping, compliance, and torsion under propagation.",
    "velocity_drive_mode": "Only matters with drive_mode=\"rows\" and velocity_iterations > 0.",
    "deterministic": "Set wp.DeterministicMode.RUN_TO_RUN for tests, debugging and data generation that must "
                     "reproduce bit for bit. Pair it with CollisionPipeline(deterministic=True).",
    "enable_bilateral_preelimination": "Loop closures or mimic couplings that drift at your iteration budget.",
    "bilateral_preelimination_include_mimics": "Set False if a mimic row is nearly dependent on a closure and the "
                                               "eliminated block becomes singular.",
    "baumgarte": "Up to 0.5 for light bodies pressed into the ground by heavy ones. Higher values launched bodies "
                 "in testing; prefer velocity_iterations for deep start overlaps.",
    "contact_regularization": "About 0.01 removes warm-start bursts on deeply wedged contacts and makes "
                              "indeterminate load splits unique, at a small resting penetration.",
    "contact_speculative_scale": "Rarely changed. 1 lets a contact close exactly its gap in one step; 0 removes the "
                                 "speculative allowance.",
    "contact_gap_gate": "Set 0 where speculative rows never engage (for example many small rollers) to save rows.",
    "friction_anchor_beta": "Keep the default (anchors) for anything held, carried or pinched. Set 0 (point "
                            "friction) for scenes where nothing is held; it is cheaper.",
    "friction_mode": "Experimental. Leave at \"fixed_normal\"; \"coulomb_newton\" for free bodies near the friction "
                     "limit. \"bisection\" and \"bisection_desaxce\" let a box near the friction "
                     "limit slide; a fix is in review in skild-ai/newton#26.",
    "friction_combine": "Match the combine mode of the engine you are porting from (PhysX average, min, multiply "
                        "or max).",
    "contact_friction_scale": "Sweeps or domain randomization over friction without editing shape materials.",
    "contact_warmstart": "Off by default. Turn on only where a measured scene needs it (for example a house of "
                         "cards with momentum). Needs contact matching; never for a grasp without anchors.",
    "contact_warmstart_decay": "Values below 1 weaken the carried impulses of warm start.",
    "enable_restitution": "Set False to ignore authored restitution everywhere, or to use contact_compliance with "
                          "shapes that author restitution.",
    "restitution_velocity_threshold": "Lower to let slower impacts bounce; raise to make slow impacts inelastic.",
    "restitution_combine": "Match the combine mode of the engine you are porting from.",
    "contact_friction_position_iterations": "Rarely changed. Solves friction only in the last k position iterations; "
                                            "rejects warm start and compliance.",
    "contact_friction_gap_max": "-inf for a frictionless scene, which saves the friction rows.",
    "contact_shared_anchor": "Match PhysX's single-point contact application.",
    "contact_friction_shared_anchor": "Remove the friction couple of witness points separated along the normal.",
    "contact_torsion_device": "Set True whenever shapes author steel:min_torsional_patch_radius and you capture "
                              "CUDA graphs or use the propagation response.",
    "contact_compliance": "Experimental. Soft fingertips or pads modeled with hydroelastic contacts.",
    "free_rigid_torsional_friction": "Sweeps over spin friction of free bodies without editing shapes.",
    "free_rigid_rolling_friction": "Sweeps over rolling friction of free bodies without editing shapes.",
    "articulated_rolling_friction": "Set True when cable or robot links must resist rolling (shapes whose "
                                    "friction mode enables rolling).",
    "pinch_blocks": "Leave None (on with cables). Set True for grasps of light objects between fingers of "
                    "other articulations that slip under the row-by-row sweep.",
    "enable_joint_limits": "Set True whenever the model authors joint limits. Off, limits are not simulated. "
                           "DISTANCE joint limits hold only on articulation roots.",
    "joint_limit_activation_gap": "A fixed gap such as 0.1 builds limit rows only near a limit and is often faster "
                                  "than the speed-aware default. Keep it above 2 * max|qd| * dt.",
    "enable_joint_velocity_limits": "Set True when the task depends on joint velocity limits.",
    "velocity_limit_activation_fraction": "Raise toward 1 to skip rows of DOFs far below their limit.",
    "velocity_limit_mode": "Leave \"releasable\". \"stateless\" reproduces the PhysX-style clamp of earlier "
                           "releases, for comparing against older results.",
    "fuse_joint_velocity_limits": "Leave on; set False to keep explicit velocity-limit rows on driven DOFs.",
    "enable_joint_friction": "Set True for models that author joint friction (MJCF frictionloss). It disables "
                             "several fast paths, so leave it off otherwise.",
    "drive_mode": "\"rows\" when drive torques must respect the effort limit exactly (torque-limited robots, "
                  "sim-to-real), or to solve drives together with contacts.",
    "velocity_terms_theta": "0.5 for fast closed loops whose period drifts with the explicit Coriolis and "
                            "gyroscopic terms; keep 0.0 otherwise. 0.5 can still diverge at a large step "
                            "times angular rate, and can cost phase accuracy on slow loops.",
    "closure_row_basis": "Leave at \"eig\". \"world\" builds the world-axis rows of earlier pins, to compare "
                         "against results recorded before the eigenbasis rows.",
    "drive_stiffness_theta": "0.0 integrates drive stiffness symplectically, as MuJoCo integrates position "
                             "actuators, for mechanisms that flex on impact and should spring back without "
                             "losing drive energy each step. Only with drive_mode=\"augmented\".",
    "friction_history_compact": "Many worlds where the friction-anchor history's memory or per-step store "
                                "matters. The solve is unchanged while no record is dropped. Not with "
                                "enable_sleeping.",
    "friction_locations_max": "Leave None (one record per contact slot). Set a budget only to shrink the packed "
                              "history further, and read friction_history_status() for dropped records.",
    "mass_solve": "\"articulated_body\" when the dense mass factor dominates the step: articulations of more than "
                  "a few tens of DOFs, large looped mechanisms under the direct solve, long badly conditioned "
                  "linkages. Measure the full step; small mechanisms in large batches can be faster on \"cholesky\".",
    "parallel_tree_ab_factor_max_articulations": "Speed only. Cap it (for example 4096) when the articulated-body "
                                                 "solve with parallel_tree is slow in large batches; results are "
                                                 "unchanged.",
    "closure_direct_factor": "Experimental. \"sparse\" when loops open or drift at the iteration counts you can "
                             "afford, or the iterations that hold them dominate the step, and the mechanism meets "
                             "the direct solve's requirements.",
    "closure_direct_contacts": "Set when a direct-solve scene has contacts, enforced joint limits or swept mimic "
                               "rows. \"elim\" for one mechanism per world with fixed-normal friction; \"sweep\" "
                               "for free bodies, torsion, compliance, drive rows and the rest \"elim\" refuses.",
    "closure_direct_contact_sweeps": "Raise for residual penetration, slip or contact spikes that grow with the "
                                     "world count; lower when the contact sweep dominates and accuracy holds.",
    "closure_direct_contact_refinements": "0 where the closure gap stays within tolerance under contact load "
                                          "without it and step time matters; keep 1 when contacts push the loops "
                                          "open.",
    "closure_direct_mimic": "\"factor\" for mimic rows on a mechanism without a contact mode, or couplings that "
                            "must hold as tightly as the loops.",
    "closure_sweep_row_offset": "Set True when GPU memory limits the batch size under closure_direct_contacts="
                                "\"sweep\"; results are unchanged. Not with drive_mode=\"rows\".",
    "closure_direct_eps": "Lower when the closure gap or trajectory error exceeds tolerance under load; raise when "
                          "the extra compliance stays within tolerance and saves a substep. Screen a range.",
    "closure_direct_pivot_floor": "Rarely. 0 when the default floor fires every step and the shifted solve costs "
                                  "accuracy. Keep it below closure_direct_pivot_shift.",
    "closure_direct_pivot_shift": "Rarely. Where the nearly singular mode matters, use the iterative sweep instead.",
    "closure_direct_bias": "Leave \"baumgarte\". \"implicit\" (MuJoCo-style solref springs) left larger closure "
                           "gaps at the same cost in testing.",
    "closure_direct_timeconst": "Only with closure_direct_bias=\"implicit\".",
    "closure_direct_dampratio": "Only with closure_direct_bias=\"implicit\".",
    "closure_direct_dense_max_dofs": "Set to the mechanism's DOF count so it takes the dense kernel at every batch "
                                     "size, for example when a small rerun must follow a large batch exactly; 0 "
                                     "keeps the block kernel.",
    "closure_dd_lanes": "Speed only. 2 can help from about 16,384 worlds; measure at your batch size.",
    "closure_dd_threads": "Rarely; changes only how worlds are grouped into blocks.",
    "closure_ds_threads": "Speed only. A narrower block (for example 192 or 128) for large batches of a mechanism "
                          "on the block kernel; measure at your batch size.",
    "closure_ds_bc": "Rarely; the solver lowers it to what fits in shared memory.",
    "closure_ds_contact_warps": "Rarely; leave None.",
    "closure_ds_contact_rows_per_warp": "Large mechanisms with many contact rows under \"elim\"; measure 4 "
                                        "against the default.",
    "closure_compact_worlds_per_warp": "Small mechanisms in large batches under \"elim\", where one world leaves "
                                       "most of a warp idle; measure 8 against \"auto\".",
    "articulation_constraint_max": "The default None sizes it from joint rows and estimated dense contacts, 32 "
                                   "to 256. If that drops rows, size from row_watermark: about 2x the requested "
                                   "mark while overflowing, then 1.3x a non-overflowing mark. An overflowing run "
                                   "can gain energy and diverge.",
    "free_body_constraint_max": "Size from row_watermark under the immediate response. Past the shared-memory limit "
                                "the immediate sweep keeps running with these impulses in global memory, slower per "
                                "sweep; colored propagation is usually faster for such large worlds.",
    "propagation_constraint_max": "Size from row_watermark under the propagation response.",
    "propagation_contact_max": "Leave None; set it from row_watermark to shrink the colored sweep's unit lists in "
                               "many-world propagation runs.",
    "propagation_same_articulation_contact_max": "Leave None; set it to cap the storage for self-contacts of one "
                                                 "articulation when memory is tight.",
    "row_watermark": "On while tuning. Read constraint_row_watermarks() after a full episode.",
    "warn_constraint_overflow": "Turn off only when you check constraint_overflow yourself.",
    "propagation_same_articulation_rows": "Robots with many self-contacts under the propagation response, to move those "
                                          "contacts off the dense rows.",
    "propagation_cached_response": "Leave on; compare both on your model if the propagation sweep dominates.",
    "propagation_cached_response_body_max": "Raise when many contact-active bodies per world fall back to the "
                                            "tree walk.",
    "propagation_color_order": "\"rotating\" spreads Gauss-Seidel bias over a symmetric grasp on a sorted contact "
                               "stream; \"longest_first\" can shorten sweeps with uneven row counts.",
    "propagation_interval": "Raise above 1 to propagate long rod trees less often; keep 1 for inextensible rods.",
    "enable_sleeping": "Settling scenes with many passive objects. Excludes warm start and velocity iterations. In "
                       "many worlds, pair it with CollisionPipeline(deterministic=True), or most islands can stay "
                       "awake; check body_awake.",
    "sleep_linear_threshold": "Lower if bodies fall asleep while still creeping.",
    "sleep_angular_threshold": "Lower if slowly spinning bodies fall asleep. Raise (for example to 0.3) if resting "
                               "stacks stay awake with the default contact order.",
    "sleep_quiet_time": "Raise if islands fall asleep before they settle.",
    "sleep_skip_constraints": "Set False when consumers read contact forces of sleeping bodies and the pipeline has no "
                              "contact matching; with matching, sleeping contacts report their last solved force.",
    "update_mass_matrix_interval": "Leave at 1. Values above 1 reuse the mass matrix and its factorization between "
                                   "rebuilds, so the solve sees stale inertia while the articulation changes shape; "
                                   "on light chains that change shape quickly, the stale matrix lost energy. The "
                                   "cadence is counted on the device, so any captured graph length works.",
    "parallel_tree": "Broad trees such as hands; time the full step before keeping it.",
    "reuse_kinematics": "Time it on your scene; call notify_state_changed after writing state outside step().",
    "use_parallel_streams": "Models with several articulation sizes, or many independent single-DOF joints on one "
                            "base.",
    "double_buffer": "Time it on your scene; results are unchanged.",
    "shared_articulation_model": "Leave on; results are unchanged. Set False only to time the per-articulation "
                                 "kernels.",
}

MODEL_ROLE = r":(?:attr|class|meth|func):`~?newton\.((?:Model|State|Control|Contacts|ModelBuilder\.ShapeConfig)\.\w+)`"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="Newton checkout to document")
    ap.add_argument("--refs", nargs="*", default=["Newton 1.9.0=v1.9.0", "Newton main=upstream/main"],
                    help="label=git-ref pairs checked for option availability in the same clone")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    source = Path(args.source).expanduser()
    text = (source / SOLVER).read_text()
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SolverSteel")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    head = git(source, "rev-parse", "HEAD").strip()

    step_options = step_option_names(cls)
    docs = parse_args_section(ast.get_docstring(init))
    availability = {label: signature_names(source, ref) for label, ref in (r.split("=", 1) for r in args.refs)}

    options = []
    positional = init.args.kwonlyargs
    for arg, default in zip(positional, init.args.kw_defaults):
        name = arg.arg
        # Each option renders alone, so drop pointers to __init__ prose outside its Args entry.
        desc = re.sub(r"\s*\(see\s+above\)", "", docs.get(name, ""))
        options.append({
            "name": name,
            "type": ast.unparse(arg.annotation) if arg.annotation else "",
            "default": ast.unparse(default) if default is not None else "",
            "units": "" if arg.annotation is not None and ast.unparse(arg.annotation) == "bool" else units_of(desc),
            "step": name in step_options,
            "category": category_of(name),
            "doc": rst_to_html(desc),
            "when": WHEN[name],
            "available": {label: name in sig for label, sig in availability.items()},
            "differences": value_differences(name, ast.unparse(arg.annotation) if arg.annotation else "",
                                             ast.unparse(default) if default is not None else "", availability),
            "line": arg.lineno,
        })
    missing = [n for n in WHEN if n not in {o["name"] for o in options}]
    if missing:
        raise SystemExit(f"WHEN entries for options that do not exist: {missing}")

    constants = {t.id: n.value.value for n in tree.body if isinstance(n, ast.Assign)
                 and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)
                 for t in n.targets if isinstance(t, ast.Name)}
    attributes = custom_attributes(cls, constants)
    class_doc = ast.get_docstring(cls) + "\n" + ast.get_docstring(init)
    inputs = model_inputs(class_doc)
    methods = public_methods(cls)

    data = {
        "source": {"commit": head, "file": SOLVER, "init_line": init.lineno},
        "options": options,
        "attributes": attributes,
        "inputs": inputs,
        "methods": methods,
        "counts": {
            "options": len(options),
            "documented": sum(1 for o in options if o["doc"] and o["when"]),
            "step_options": len(step_options),
            "attributes": len(attributes),
            "inputs": len(inputs),
            "methods": len(methods),
        },
    }
    Path(args.out).write_text(json.dumps(data, indent=1) + "\n")
    c = data["counts"]
    print(f"{c['documented']}/{c['options']} options documented ({c['step_options']} read every step), "
          f"{c['attributes']} steel: attributes, {c['inputs']} model inputs, {c['methods']} methods; "
          f"source {head[:10]}")


def step_option_names(cls: ast.ClassDef) -> set[str]:
    names = set()
    for node in cls.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = ast.unparse(node.value.func)
            if func in ("_StepOption", "_FrictionGapOption"):
                names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return names


def parse_args_section(doc: str) -> dict[str, str]:
    """Split a Google-style ``Args:`` section into ``{name: text}``, keeping nested paragraphs."""
    lines = doc.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "Args:")
    out, name, buf, base = {}, None, [], None
    for line in lines[start + 1:]:
        if line.strip() and not line.startswith(" "):
            break
        m = re.match(r"^(\s+)(\w+):\s?(.*)$", line)
        if m and (base is None or len(m.group(1)) == base):
            if name:
                out[name] = "\n".join(buf).strip()
            base = len(m.group(1))
            name, buf = m.group(2), [m.group(3)]
        elif name:
            buf.append(line[base + 4:] if line.startswith(" " * (base + 4)) else line.strip())
    if name:
        out[name] = "\n".join(buf).strip()
    return out


def units_of(desc: str) -> str:
    for m in re.finditer(r"\[([^\]]{1,24})\]", desc):
        unit = m.group(1)
        if re.search(r"\b(m|s|rad|N|kg)\b|m/s|rad/s|N·m|N s/m|N/m|1/s", unit):
            return unit
    return ""


def category_of(name: str) -> str:
    for cat, names in CATEGORIES.items():
        if name in names:
            return cat
    raise SystemExit(f"option {name} has no category in CATEGORIES")


def leading_units(text: str) -> str:
    m = re.match(r"\s*\[([^\]]+)\]", text)
    return m.group(1) if m else ""


def usd_name(name: str, kw: dict, constants: dict[str, str]) -> str:
    if "usd_attribute_name" not in kw:  # ModelBuilder.CustomAttribute's default: newton:<namespace>:<name>
        return f"newton:steel:{name}"
    usd = ast.literal_eval(kw["usd_attribute_name"])
    if usd == "*":  # resolved by a transformer that reads a module constant
        return constants.get("_JOINT_FRICTION_LOAD_COEFFICIENT_USD", "")
    return usd


def custom_attributes(cls: ast.ClassDef, constants: dict[str, str]) -> list[dict]:
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "register_custom_attributes")
    doc = ast.get_docstring(method)
    bullets = {}
    for m in re.finditer(r"^- ``steel:(\w+)``(.*?)(?=^- ``steel:|^\S|\Z)", doc, re.M | re.S):
        bullets[m.group(1)] = (m.group(1), m.group(2))
    pair = r"^- ``steel:(\w+)`` (\[[^\]]*\]) and ``steel:(\w+)``(.*?)(?=^- ``steel:|^\S|\Z)"
    for m in re.finditer(pair, doc, re.M | re.S):
        bullets[m.group(1)] = (m.group(1), " " + m.group(2) + re.sub(r"^\s*\[[^\]]*\]", "", m.group(4)))
        bullets[m.group(3)] = (m.group(3), m.group(4))
    # A loop such as `for name in ("a", "b"): ...CustomAttribute(name=name, ...)` registers one attribute per value.
    loop_names = {}
    for loop in ast.walk(method):
        if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name):
            for call in ast.walk(loop):
                loop_names[id(call)] = (loop.target.id, ast.literal_eval(loop.iter))
    out = []
    for call in ast.walk(method):
        if not (isinstance(call, ast.Call) and ast.unparse(call.func).endswith("CustomAttribute")):
            continue
        kw = {k.arg: k.value for k in call.keywords}
        var, values = loop_names.get(id(call), (None, ()))
        if isinstance(kw["name"], ast.Name) and kw["name"].id == var:
            out += [entry(name, kw, bullets, constants) for name in values]
        else:
            out.append(entry(ast.literal_eval(kw["name"]), kw, bullets, constants))
    return out


# Attributes the register_custom_attributes docstring does not list; text from Newton's articulations concept page.
UNLISTED_ATTRIBUTES = {
    "dahl_eps_max": " Dahl hysteresis of a rod joint: the hysteretic moment relative to the joint's stiffness. "
                    "Set with ``dahl_tau`` on the participating rod joints; 0 (default) turns it off.",
    "dahl_tau": " Dahl hysteresis of a rod joint: the deformation scale over which the hysteretic moment evolves. "
                "Set with ``dahl_eps_max``.",
}


def entry(name: str, kw: dict, bullets: dict, constants: dict[str, str]) -> dict:
    text = bullets.get(name, ("", UNLISTED_ATTRIBUTES.get(name, "")))[1]
    mjcf = ast.literal_eval(kw["mjcf_attribute_name"]) if "mjcf_attribute_name" in kw else ""
    # A prefixed name is not well-formed MJCF without a namespace declaration, so no file can author it.
    mjcf = "" if ":" in mjcf else mjcf
    return {
        "name": f"steel:{name}",
        "frequency": ast.unparse(kw["frequency"]).split(".")[-1].lower(),
        "dtype": ast.unparse(kw["dtype"]).replace("wp.", ""),
        "default": ast.unparse(kw["default"]).replace("_DEFAULT_ANGULAR_DAMPING", "0.05"),
        "usd": usd_name(name, kw, constants),
        "mjcf": mjcf,
        "units": leading_units(text),
        "doc": rst_to_html(re.sub(r"^\s*\[[^\]]*\]\s*", "", re.sub(r"\s+", " ", text)).strip(" .") + "."),
    }


def model_inputs(doc: str) -> list[dict]:
    """Every newton.Model/State/Control/Contacts attribute the docstrings name, with the first sentence naming it."""
    # Split into paragraphs, bullets and Args entries first, so a sentence never spans two of them.
    blocks = re.split(r"\n\s*\n|\n(?=\s*- )|\n(?=\s{4,}\w+: )", doc)
    found: dict[str, str] = {}
    for block in blocks:
        for sentence in re.split(r"(?<=[.;])\s+(?=[A-Z:`(])", squash(block).strip()):
            for m in re.finditer(MODEL_ROLE, sentence):
                name = m.group(1)
                text = re.sub(r"^\s*(- |\w+: )", "", sentence)
                if len(text) > 420:
                    start = max(0, m.start() - 180)
                    chunk = text[start:start + 400].rsplit(" ", 1)[0]
                    text = ("…" + chunk.split(" ", 1)[1] if start else chunk) + "…"
                if name not in found:
                    found[name] = text
    return [{"name": k, "context": rst_to_html(v)} for k, v in sorted(found.items())]


def public_methods(cls: ast.ClassDef) -> list[dict]:
    out = []
    for node in cls.body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_") or node.name.startswith("coupling_"):
            continue
        decos = [ast.unparse(d) for d in node.decorator_list]
        kind = "property" if "property" in decos else "classmethod" if "classmethod" in decos else "method"
        first = (ast.get_docstring(node) or "").split("\n\n")[0]
        out.append({"name": node.name, "kind": kind, "doc": rst_to_html(re.sub(r"\s+", " ", first))})
    return out


def signature_names(source: Path, ref: str) -> dict[str, tuple[str, str]]:
    """``{option: (annotation, default)}`` of ``SolverSteel.__init__`` at ``ref``; empty if the ref is missing."""
    try:
        text = git(source, "show", f"{ref}:{SOLVER}")
    except subprocess.CalledProcessError:
        return {}
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SolverSteel")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    return {a.arg: (ast.unparse(a.annotation) if a.annotation else "", ast.unparse(d) if d is not None else "")
            for a, d in zip(init.args.kwonlyargs, init.args.kw_defaults)}


def literal_values(annotation: str) -> list[str]:
    m = re.match(r"Literal\[(.*)\]$", annotation)
    return [v.strip() for v in m.group(1).split(",")] if m else []


def value_differences(name: str, annotation: str, default: str, availability: dict) -> list[str]:
    """Values or defaults of an option that differ in other refs, as short notes."""
    notes = []
    for label, sig in availability.items():
        if name not in sig:
            continue
        other_annotation, other_default = sig[name]
        missing = [v for v in literal_values(annotation) if v not in literal_values(other_annotation)]
        if missing and literal_values(other_annotation):
            notes.append(f"{', '.join(missing)} not in {label}")
        if other_default != default:
            notes.append(f"default in {label}: {other_default}")
    return notes


def rst_to_html(text: str) -> str:
    """Convert the docstrings' RST inline markup to small HTML."""
    s = html.escape(text, quote=False)
    s = re.sub(r"\.\. (deprecated|experimental)::\s*([\d.]*)", lambda m: f"<b>{m.group(1).capitalize()}"
               f"{' ' + m.group(2) if m.group(2) else ''}.</b>", s)
    s = re.sub(r":\w+:`([^`<]+?) &lt;[^`]+&gt;`", r"\1", s)
    s = re.sub(r":\w+:`~?([\w.]+)`", lambda m: f"<code>{m.group(1).split('.')[-1]}</code>", s)
    s = re.sub(r"``(.+?)``", lambda m: "<code>" + squash(m.group(1)) + "</code>", s, flags=re.S)
    s = re.sub(r"(?<![\w*])\*(\S[^*]*?)\*(?![\w*])", r"<em>\1</em>", s)
    paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
    out = []
    for p in paras:
        if re.match(r"^- ", p):
            items = [i.strip() for i in re.split(r"(?m)^- ", p) if i.strip()]
            out.append("<ul>" + "".join("<li>" + squash(i) + "</li>" for i in items) + "</ul>")
        else:
            out.append("<p>" + squash(p) + "</p>")
    return "".join(out)


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout


if __name__ == "__main__":
    main()
