# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""Filled presets in issue 14 set model.rigid_gap, and the builder copies it before shapes exist."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from common import presets

SHELF = Path(__file__).parents[1] / "shelf"

# Contact gap [m] for each example in https://github.com/skild-ai/steel/issues/14.
GAPS = {
    "00_basics/basic_joints": 0.01,
    "00_basics/basic_pendulum": 0.01,
    "00_basics/basic_shapes": 0.01,
    "00_basics/basic_urdf": 0.01,
    "01_basic_contacts/basic_conveyor": 0.01,
    "01_basic_contacts/basic_conveyor_forces": 0.01,
    "07_articulations/robot_anymal_d": 0.005,
    "07_articulations/robot_g1": 0.005,
    "09_coupling/boxes_chain_cloth_soft": 0.01,
    "09_coupling/boxes_into_sand": 0.01,
    "09_coupling/proxy_joint_gripper": 0.005,
    "09_coupling/shapes_onto_sand": 0.01,
}

# Builders that add shapes. The scene builder is the second call.
CALLS = {
    "basic_urdf": 2,
    "robot_anymal_d": 2,
    "robot_g1": 2,
}


def test_filled_presets_set_rigid_gap():
    for rel, gap in GAPS.items():
        example = SHELF / rel / "example.py"
        data = presets.read(example)
        filled = 0
        for name, table in data.items():
            if name in ("check", "gallery") or not isinstance(table, dict):
                continue
            model = table.get("model") or {}
            if presets.is_placeholder(name, table):
                assert "rigid_gap" not in model, f"{rel} [{name}] is empty and must not set rigid_gap"
                continue
            assert model.get("rigid_gap") == gap, f"{rel} [{name}]"
            filled += 1
        assert filled > 0, rel
        assert example.read_text().count("apply_rigid_gap(") == CALLS.get(example.parent.name, 1)


def test_apply_rigid_gap_copies_the_preset_value():
    preset = presets.load(SHELF / "00_basics/basic_pendulum/example.py", name="steel")
    builder = SimpleNamespace(rigid_gap=0.1)
    preset.apply_rigid_gap(builder)
    assert builder.rigid_gap == 0.01


def test_apply_rigid_gap_leaves_the_builder_when_the_preset_omits_it():
    preset = presets._build("t", "steel", Path("presets.toml"), {"status": "works"})
    builder = SimpleNamespace(rigid_gap=0.1)
    preset.apply_rigid_gap(builder)
    assert builder.rigid_gap == 0.1


def test_tuner_updates_rigid_gap_on_the_model():
    pytest.importorskip("numpy")
    from common import live

    assert live.tier(None, "model.rigid_gap") == "model"
    assert live.MODEL_ARRAYS["rigid_gap"][0] == "shape_gap"
