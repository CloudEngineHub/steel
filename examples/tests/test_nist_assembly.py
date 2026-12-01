# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""nist_assembly episode bookkeeping on the CPU, with a stand-in solver and no Isaac Lab assets."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
wp = pytest.importorskip("warp")
newton = pytest.importorskip("newton")
import newton.solvers  # noqa: E402

EXAMPLE = Path(__file__).parents[1] / "shelf/03_mesh_sdf_contacts/nist_assembly/example.py"
spec = importlib.util.spec_from_file_location("nist_assembly_example", EXAMPLE)
nist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nist)

WORLDS = 2


class LatchedSteel(newton.solvers.SolverSteel):
    """Keeps an overflow flag that a masked reset clears, as SolverSteel does per world."""

    def __init__(self):
        self.overflow = False

    def check_constraint_capacity(self, *, snapshot=False):
        if self.overflow:
            raise RuntimeError("Steel dropped rows")


def _example(test_mode):
    ex = object.__new__(nist.Example)
    ex.world_count, ex.test_mode, ex.recorder = WORLDS, test_mode, None
    ex.frame_dt, ex.episodes, ex.successes = 0.04, 0, 0
    ex.solver = LatchedSteel()
    ex.state_0 = SimpleNamespace(
        body_q=wp.zeros((WORLDS, 7), dtype=wp.float32, device="cpu"),
        joint_q=wp.zeros(WORLDS, dtype=wp.float32, device="cpu"),
        joint_qd=wp.zeros(WORLDS, dtype=wp.float32, device="cpu"),
    )
    ex.hand_body = torch.arange(WORLDS)
    ex.robot_q = ex.robot_qd = torch.arange(WORLDS)[:, None]
    ex.episode_steps = torch.tensor([10, 10])
    ex.first_done = torch.zeros(WORLDS, dtype=torch.bool)
    ex.first_success = torch.zeros(WORLDS, dtype=torch.bool)
    ex.first_timeout = torch.zeros(WORLDS, dtype=torch.bool)
    ex.first_count = torch.zeros(WORLDS, dtype=torch.long)
    ex.first_steps = torch.zeros(WORLDS, dtype=torch.long)
    ex.first_assembled = torch.full((WORLDS, nist.NUM_PARTS), -1)
    ex.first_left = torch.full((WORLDS, nist.NUM_PARTS), -1)
    # World 0 lost a part; world 1 is mid-episode with three parts seated.
    ex.assembled = torch.zeros((WORLDS, nist.NUM_PARTS), dtype=torch.bool)
    ex.assembled[1, :3] = True
    ex.outside = torch.zeros((WORLDS, nist.NUM_PARTS), dtype=torch.bool)
    ex.outside[0, 4] = True
    ex.invalid = ex.outside.any(dim=1)
    ex._slot_geometry = lambda body_q, hand: None
    ex.reset_worlds = lambda env_ids: setattr(ex.solver, "overflow", False)
    return ex


def test_dropped_rows_fail_before_the_reset_clears_them():
    ex = _example(test_mode=True)
    ex.solver.overflow = True
    with pytest.raises(RuntimeError, match="dropped rows"):
        ex._terminate_and_reset()


def test_play_mode_resets_without_checking():
    ex = _example(test_mode=False)
    ex.solver.overflow = True
    ex._terminate_and_reset()
    assert bool(ex.first_done[0]) and not ex.solver.overflow


def test_recording_keeps_unfinished_worlds_as_partial(tmp_path):
    ex = _example(test_mode=True)
    ex._terminate_and_reset()
    ex.assemblies = nist.select_assemblies(nist.SELECTION_SEED)
    ex.preset = SimpleNamespace(name="steel_rolling")
    ex.robot_bodies = torch.zeros((WORLDS, 0), dtype=torch.long)
    ex.socket_names, ex.seed, ex.selection_seed = [], 1703, 1701
    ex.model = SimpleNamespace(body_label=[])
    recorder = object.__new__(nist.Recorder)
    recorder.out, recorder.ex, recorder.hz, recorder.source = tmp_path, ex, 25, "pub"
    frame = np.zeros((WORLDS, 1, 7), dtype=np.float32)
    frame[..., 6] = 1.0
    recorder.frames = [frame] * 10
    recorder.ended_at, recorder.closed = [0, None], False
    recorder._write_glb = lambda path: None
    recorder.close()
    runs = json.loads((tmp_path / "manifest.json").read_text())["runs"]
    lost, unfinished = runs["0"]["pub"]["steel_rolling"], runs["1"]["pub"]["steel_rolling"]
    assert lost["outcome"] == "invalid" and lost["outcome_label"] == "Left workspace: round peg 16mm"
    assert unfinished["outcome"] == "partial" and unfinished["outcome_label"] == "Unfinished: 3/10 assembled"
    assert unfinished["duration"] == 0.4 and unfinished["assembled"] == 3 and unfinished["frames"] == 10
