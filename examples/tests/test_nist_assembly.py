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
pytest.importorskip("newton.solvers")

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
    recorder = _recorder(ex, tmp_path)
    frame = np.zeros((WORLDS, 1, 7), dtype=np.float32)
    frame[..., 6] = 1.0
    recorder.frames = [frame] * 10
    recorder.ended_at = [0, None]
    recorder.close()
    runs = _runs(tmp_path)
    lost, unfinished = runs["0"]["pub"]["steel_rolling"], runs["1"]["pub"]["steel_rolling"]
    assert lost["outcome"] == "invalid" and lost["outcome_label"] == "Left workspace: round peg 16mm"
    assert unfinished["outcome"] == "partial" and unfinished["outcome_label"] == "Unfinished: 3/10 assembled"
    assert unfinished["duration"] == 0.4 and unfinished["assembled"] == 3 and unfinished["frames"] == 10


def test_rejected_step_records_no_success(tmp_path):
    ex = _example(test_mode=True)
    ex.assembled[:] = True
    ex.outside[:] = False
    ex.invalid = ex.outside.any(dim=1)
    recorder = _recorder(ex, tmp_path)
    recorder.frames = [recorder._pose()] * 5
    ex.recorder = recorder
    ex.solver.overflow = True
    with pytest.raises(RuntimeError, match="dropped rows"):
        ex._terminate_and_reset()
    recorder.close()  # what the atexit handler does after the run fails
    outcomes = [run["pub"]["steel_rolling"]["outcome_label"] for run in _runs(tmp_path).values()]
    assert outcomes == ["Rejected: Steel dropped rows"] * WORLDS
    assert not bool(ex.first_success.any())


def _recorder(ex, out):
    ex.assemblies = nist.select_assemblies(nist.SELECTION_SEED)
    ex.preset = SimpleNamespace(name="steel_rolling")
    ex.robot_bodies = torch.zeros((WORLDS, 0), dtype=torch.long)
    ex.socket_names, ex.seed, ex.selection_seed = [], 1703, 1701
    ex.model = SimpleNamespace(body_label=[])
    ex.env_origin_t = torch.zeros((WORLDS, 3))
    body_q = np.zeros((WORLDS, 7), dtype=np.float32)
    body_q[:, 6] = 1.0
    ex.state_0.body_q = wp.array(body_q, dtype=wp.float32, device="cpu")
    recorder = object.__new__(nist.Recorder)
    recorder.out, recorder.ex, recorder.hz, recorder.source = out, ex, 25, "pub"
    recorder.body_ids = torch.arange(WORLDS)[:, None]
    recorder.frames, recorder.ended_at, recorder.closed, recorder.rejected = [], [None] * WORLDS, False, None
    recorder.done = torch.zeros(WORLDS, dtype=torch.bool)
    recorder._write_glb = lambda path: None
    return recorder


def _runs(out):
    return json.loads((out / "manifest.json").read_text())["runs"]
