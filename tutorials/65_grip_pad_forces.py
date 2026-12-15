# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-pad forces in a parallel grip: what a pair of fingertip force or tactile sensors reads."""

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverSteel

from replay import Recorder

DT = 1.0 / 240.0
SUBSTEPS = 4
GRIP = 10.0  # squeeze per pad [N]
PUSH = 3.0  # upward push on the part from 1.5 s [N]
HALF = 0.015  # half width of the part [m]


def build():
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    part = builder.add_body(xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()), label="part")
    builder.add_shape_box(
        part,
        hx=HALF,
        hy=0.015,
        hz=0.015,
        cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.8),
    )
    # a fixed palm with two pads on prismatic joints, pushed together by joint forces
    palm = builder.add_link(xform=wp.transform((0.0, 0.0, 0.14), wp.quat_identity()), mass=0.1)
    joints = [
        builder.add_joint_fixed(
            parent=-1, child=palm, parent_xform=wp.transform((0.0, 0.0, 0.14), wp.quat_identity())
        )
    ]
    pads = []
    for sign in (-1.0, 1.0):
        rel = wp.transform((sign * (HALF + 0.005), 0.0, -0.04), wp.quat_identity())
        pad = builder.add_link(
            xform=wp.transform((sign * (HALF + 0.005), 0.0, 0.1), wp.quat_identity()), mass=0.05
        )
        joints.append(
            builder.add_joint_prismatic(
                parent=palm,
                child=pad,
                axis=(-sign, 0.0, 0.0),
                parent_xform=rel,
                target_kd=20.0,
                limit_lower=-0.01,
                limit_upper=0.01,
            )
        )
        pads.append(
            builder.add_shape_box(
                pad,
                hx=0.005,
                hy=0.012,
                hz=0.012,
                cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.8),
            )
        )
    builder.add_articulation(joints)
    return builder.finalize(), part, pads, joints[1:]


def simulate(rec, label, **options):
    model, part, pads, pad_joints = build()
    solver = SolverSteel(model, **options)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    observed = solver.observables({"contact_f"}, contacts=contacts)
    state_0, state_1, control = model.state(), model.state(), model.control()
    squeeze = np.zeros(model.joint_dof_count, np.float32)
    squeeze[model.joint_qd_start.numpy()[pad_joints]] = GRIP
    control.joint_f.assign(squeeze)
    weight = float(model.body_mass.numpy()[part]) * 9.81
    push = np.zeros((model.body_count, 6), np.float32)
    push[part, 2] = PUSH

    run = rec.variant(label, model)
    for i in range(rec.frames(3.0)):
        n = contacts.rigid_contact_count.numpy()[0]
        force = observed.contact_f.numpy()[:n]
        s0, s1 = (
            contacts.rigid_contact_shape0.numpy()[:n],
            contacts.rigid_contact_shape1.numpy()[:n],
        )
        # vertical (shear) force each pad carries; contact_f acts on shape 0's body
        shear = [0.0, 0.0]
        for k in range(n):
            for p, pad in enumerate(pads):
                if s0[k] == pad:
                    shear[p] -= force[k][2]
                elif s1[k] == pad:
                    shear[p] += force[k][2]
        pushing = i >= rec.frames(1.5)
        run.frame(
            state_0, left_n=shear[0], right_n=shear[1], even_split_n=(weight - PUSH * pushing) / 2
        )
        for _ in range(SUBSTEPS):
            state_0.body_f.assign(push if pushing else np.zeros_like(push))
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT, observables=observed)
            state_0, state_1 = state_1, state_0
    run.check(solver)


if __name__ == "__main__":
    rec = Recorder()
    simulate(rec, "default")
    simulate(rec, "iterations=48", iterations=48)
    # a unique split: each pad carries half the load, as an elastic gel pair would
    simulate(
        rec, "contact_regularization=0.2, iterations=48", contact_regularization=0.2, iterations=48
    )
    rec.save()
