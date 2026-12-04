# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``common.live``: tier ordering when model changes accompany a solver swap."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

from common import live, presets


class _FakeArray:
    def __init__(self, values):
        self._data = np.array(values, dtype=np.float32)

    @property
    def shape(self):
        return self._data.shape

    def numpy(self):
        return self._data.copy()

    def assign(self, data):
        self._data = np.array(data, dtype=np.float32)


class _FakeSolverBase:
    def __init__(self):
        self.notified: list[str] = []

    def notify_model_changed(self, flags):
        self.notified.append(flags)


def _install_fake_newton(monkeypatch):
    class _ShapeConfig:
        restitution = 0.0
        mu = 0.5

    class _JointDofConfig:
        target_ke = 0.0
        target_kd = 0.0

    class _ModelBuilder:
        ShapeConfig = _ShapeConfig
        JointDofConfig = _JointDofConfig

    class _ModelFlags:
        SHAPE_PROPERTIES = "SHAPE_PROPERTIES"
        MODEL_PROPERTIES = "MODEL_PROPERTIES"
        JOINT_DOF_PROPERTIES = "JOINT_DOF_PROPERTIES"

    newton_mod = types.ModuleType("newton")
    newton_mod.ModelBuilder = _ModelBuilder
    newton_mod.ModelFlags = _ModelFlags
    newton_mod.solvers = types.SimpleNamespace(SolverBase=_FakeSolverBase)
    monkeypatch.setitem(sys.modules, "newton", newton_mod)
    monkeypatch.setattr(live, "recapture", lambda example: None)


def _preset(name: str = "steel", *, model: dict | None = None, solver: dict | None = None) -> presets.Preset:
    return presets._build(
        "test_example",
        name,
        Path("presets.toml"),
        {
            "status": "works",
            "sim": {"fps": 60, "substeps": 4},
            "model": dict(model or {}),
            "solver": dict(solver or {}),
        },
    )


def test_model_changes_apply_before_solver_swap(monkeypatch):
    """A combined model + swap Apply updates model arrays before constructing the new solver,
    and does not notify the outgoing solver (which may reject transitions such as enabling
    restitution on a sparse-mass-factor Steel solver)."""
    _install_fake_newton(monkeypatch)
    events: list[tuple[str, float]] = []

    class _StrictOutgoingSolver(_FakeSolverBase):
        def notify_model_changed(self, flags):
            raise ValueError("outgoing solver rejects restitution transition")

    class _Example:
        def __init__(self):
            self.preset = _preset(model={"default_shape_cfg": {"restitution": 0.0}})
            self.model = types.SimpleNamespace(shape_material_restitution=_FakeArray([0.0, 0.0]))
            self.solver = _StrictOutgoingSolver()

        def build_solver(self):
            seen = float(self.model.shape_material_restitution.numpy()[0])
            events.append(("build_solver", seen))
            self.solver = _FakeSolverBase()

    example = _Example()
    new_preset = _preset(
        model={"default_shape_cfg": {"restitution": 0.5}},
        solver={"restitution_combine": "max"},
    )
    used = live.apply(
        example,
        {
            "model.default_shape_cfg.restitution": 0.5,
            "solver.restitution_combine": "max",
        },
        new_preset,
    )

    assert used == "swap"
    assert events == [("build_solver", 0.5)]
    assert example.solver.notified == []
    assert example.preset is new_preset


def test_model_scalar_applies_before_solver_swap(monkeypatch):
    _install_fake_newton(monkeypatch)
    seen: list[float] = []

    class _Example:
        def __init__(self):
            self.preset = _preset(model={"soft_contact_kd": 1.0})
            self.model = types.SimpleNamespace(soft_contact_kd=1.0)
            self.solver = _FakeSolverBase()

        def build_solver(self):
            seen.append(self.model.soft_contact_kd)
            self.solver = _FakeSolverBase()

    example = _Example()
    old_solver = example.solver
    new_preset = _preset(model={"soft_contact_kd": 5.0}, solver={"solve_mode": "matrix_free"})

    used = live.apply(
        example,
        {"model.soft_contact_kd": 5.0, "solver.solve_mode": "matrix_free"},
        new_preset,
    )

    assert used == "swap"
    assert seen == [5.0]
    assert old_solver.notified == []
    assert example.solver.notified == []


def test_model_only_change_notifies_active_solver(monkeypatch):
    _install_fake_newton(monkeypatch)

    class _Example:
        def __init__(self):
            self.preset = _preset(model={"default_shape_cfg": {"mu": 0.5}})
            self.model = types.SimpleNamespace(shape_material_mu=_FakeArray([0.5, 0.2]))
            self.solver = _FakeSolverBase()

    example = _Example()
    new_preset = _preset(model={"default_shape_cfg": {"mu": 0.9}})

    used = live.apply(example, {"model.default_shape_cfg.mu": 0.9}, new_preset)

    assert used == "model"
    np.testing.assert_allclose(example.model.shape_material_mu.numpy(), [0.9, 0.2])
    assert example.solver.notified == ["SHAPE_PROPERTIES"]


def test_model_failure_aborts_before_solver_swap(monkeypatch):
    _install_fake_newton(monkeypatch)
    swapped = False

    class _Example:
        def __init__(self):
            self.preset = _preset(model={"default_shape_cfg": {"mu": 0.5}})
            self.model = types.SimpleNamespace(shape_material_mu=_FakeArray([0.1, 0.2]))
            self.solver = _FakeSolverBase()

        def build_solver(self):
            nonlocal swapped
            swapped = True

    example = _Example()
    old_preset = example.preset
    new_preset = _preset(model={"default_shape_cfg": {"mu": 0.9}}, solver={"solve_mode": "matrix_free"})

    with pytest.raises(live.NeedsRebuild, match="previous value"):
        live.apply(
            example,
            {"model.default_shape_cfg.mu": 0.9, "solver.solve_mode": "matrix_free"},
            new_preset,
        )

    assert not swapped
    assert example.preset is old_preset


def test_failed_swap_preserves_example_preset(monkeypatch):
    _install_fake_newton(monkeypatch)

    class _Example:
        def __init__(self):
            self.preset = _preset()
            self.solver = _FakeSolverBase()

        def build_solver(self):
            raise RuntimeError("boom")

    example = _Example()
    old_preset = example.preset
    new_preset = _preset(solver={"solve_mode": "matrix_free"})

    with pytest.raises(live.NeedsRebuild, match="RuntimeError: boom"):
        live.apply(example, {"solver.solve_mode": "matrix_free"}, new_preset)

    assert example.preset is old_preset


def test_steel_restitution_model_and_swap_apply_together():
    """Real SolverSteel regression: enabling positive restitution on a branched articulation while
    swapping a SolverSteel setting succeeds instead of failing on the sparse-mass-factor check."""
    wp = pytest.importorskip("warp")
    newton = pytest.importorskip("newton")
    if not wp.get_device().is_cuda:
        pytest.skip("sparse mass factors are CUDA-only")

    builder = newton.ModelBuilder()
    builder.default_shape_cfg.restitution = 0.0
    builder.add_ground_plane()
    root = builder.add_link(xform=wp.transform((0.0, 0.0, 0.6), wp.quat_identity()))
    builder.add_shape_box(root, hx=0.1, hy=0.1, hz=0.1)
    j_root = builder.add_joint_free(parent=-1, child=root)
    left = builder.add_link(xform=wp.transform((-0.2, 0.0, 0.6), wp.quat_identity()))
    builder.add_shape_box(left, hx=0.05, hy=0.05, hz=0.05)
    j_left = builder.add_joint_revolute(
        parent=root,
        child=left,
        parent_xform=wp.transform((-0.1, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform((0.1, 0.0, 0.0), wp.quat_identity()),
        axis=(0.0, 1.0, 0.0),
    )
    right = builder.add_link(xform=wp.transform((0.2, 0.0, 0.6), wp.quat_identity()))
    builder.add_shape_box(right, hx=0.05, hy=0.05, hz=0.05)
    j_right = builder.add_joint_revolute(
        parent=root,
        child=right,
        parent_xform=wp.transform((0.1, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform((-0.1, 0.0, 0.0), wp.quat_identity()),
        axis=(0.0, 1.0, 0.0),
    )
    builder.add_articulation([j_root, j_left, j_right])
    model = builder.finalize()

    class _SteelExample:
        def __init__(self):
            self.preset = _preset(
                model={"default_shape_cfg": {"restitution": 0.0}},
                solver={"enable_restitution": True},
            )
            self.model = model
            self.build_solver()
            self.state_0 = model.state()
            self.state_1 = model.state()
            self.control = model.control()

        def build_solver(self):
            self.solver = self.preset.make_solver(self.model)
            self.collision_pipeline = newton.CollisionPipeline(self.model)
            self.contacts = self.collision_pipeline.contacts()

    example = _SteelExample()
    new_preset = _preset(
        model={"default_shape_cfg": {"restitution": 0.5}},
        solver={"enable_restitution": True, "restitution_combine": "max"},
    )

    used = live.apply(
        example,
        {
            "model.default_shape_cfg.restitution": 0.5,
            "solver.restitution_combine": "max",
        },
        new_preset,
    )

    assert used == "swap"
    np.testing.assert_allclose(example.model.shape_material_restitution.numpy(), 0.5)
    example.collision_pipeline.collide(example.state_0, example.contacts)
    example.solver.step(example.state_0, example.state_1, example.control, example.contacts, 1.0 / 240.0)
    wp.synchronize_device()
