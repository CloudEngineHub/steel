# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""A [steel] preset's solver.kernel_overrides reach Steel's private seam; anything else is refused (no Newton needed)."""

import contextlib
import sys
import tomllib
import types
from pathlib import Path

import pytest

from common import presets

SHELF = Path(__file__).parents[1] / "shelf"


class FakeSteel:
    seen = None

    def __init__(self, model, iterations=1):
        FakeSteel.seen = {"iterations": iterations, "overrides": dict(_active)}


class FakeSteelSubclass(FakeSteel):
    pass


class FakeMuJoCo:
    def __init__(self, model, iterations=1):
        pass


class FakeKamino:
    class Config:
        def __init__(self, **kwargs):
            pass

    def __init__(self, model, config=None):
        pass


_active: dict = {}


@contextlib.contextmanager
def _kernel_overrides(overrides):
    _active.update(overrides)
    try:
        yield
    finally:
        _active.clear()


@pytest.fixture
def fake_newton(monkeypatch):
    newton = types.ModuleType("newton")
    newton.solvers = types.SimpleNamespace(SolverSteel=FakeSteel, SolverMuJoCo=FakeMuJoCo, SolverKamino=FakeKamino)
    testing = types.ModuleType("newton._src.solvers.steel._testing")
    testing.kernel_overrides = _kernel_overrides
    monkeypatch.setitem(sys.modules, "newton", newton)
    monkeypatch.setitem(sys.modules, "newton._src.solvers.steel._testing", testing)
    FakeSteel.seen = None
    return newton


def _preset(kind, solver):
    return presets._build("fake", kind, Path("presets.toml"), {"solver": solver}, kind=kind)


def test_overrides_reach_the_seam_at_construction(fake_newton):
    preset = _preset("steel", {"iterations": 2, "kernel_overrides": {"closure_direct_factor": "sparse"}})
    preset.make_solver(model=None)
    assert FakeSteel.seen == {"iterations": 2, "overrides": {"closure_direct_factor": "sparse"}}
    assert _active == {}  # the context closes after construction


def test_steel_subclass_is_accepted(fake_newton):
    fake_newton.solvers.SolverSteel = FakeSteel
    preset = _preset("steel", {"kernel_overrides": {"mass_solve": "articulated_body"}})
    preset.make_solver(model=None, solver="steel")
    fake_newton.solvers.SolverMuJoCo = FakeSteelSubclass
    preset = _preset("mujoco", {"kernel_overrides": {"mass_solve": "articulated_body"}})
    preset.make_solver(model=None)
    assert FakeSteel.seen["overrides"] == {"mass_solve": "articulated_body"}


def test_unknown_key_is_refused(fake_newton):
    preset = _preset("steel", {"kernel_overrides": {"closure_direct_facter": "sparse"}})
    with pytest.raises(presets.PresetError, match="unknown kernel_overrides"):
        preset.make_solver(model=None)
    assert FakeSteel.seen is None


def test_other_solvers_refuse_overrides(fake_newton):
    with pytest.raises(presets.PresetError, match="SolverSteel only"):
        _preset("mujoco", {"kernel_overrides": {"mass_solve": "articulated_body"}}).make_solver(model=None)
    kamino = _preset("kamino", {"kernel_overrides": {"mass_solve": "articulated_body"}})
    with pytest.raises(presets.PresetError, match="SolverSteel only"):
        kamino.make_solver(model=None)
    with pytest.raises(presets.PresetError, match="SolverSteel only"):
        kamino.make_config(model=None)


def test_shipped_presets_use_known_keys():
    used = set()
    for path in SHELF.glob("*/*/presets.toml"):
        for table in tomllib.loads(path.read_text()).values():
            if not isinstance(table, dict):
                continue
            for block in (table, *table.get("entries", {}).values()):
                keys = set(block.get("solver", {}).get("kernel_overrides", {}))
                assert keys <= presets.STEEL_KERNEL_OVERRIDES, (path, keys - presets.STEEL_KERNEL_OVERRIDES)
                used |= keys
    assert used, "no shipped preset sets kernel_overrides"
