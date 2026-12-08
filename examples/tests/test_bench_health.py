# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""`shelf bench` flags a run whose contacts overflowed or whose bodies went non-finite."""

from types import SimpleNamespace

import numpy as np

from common import modes


class _Array:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape = self.values.shape

    def numpy(self):
        return self.values


def _contacts(count, capacity=100, overflow=0):
    return SimpleNamespace(
        rigid_contact_count=_Array([count]), rigid_contact_max=capacity, _reduction_overflow=_Array([overflow])
    )


def test_contact_flags():
    assert modes._contact_flags([]) == (False, False)
    assert modes._contact_flags([_contacts(10)]) == (False, False)
    assert modes._contact_flags([_contacts(10, overflow=3)]) == (True, False)
    assert modes._contact_flags([_contacts(10), _contacts(100)]) == (False, True)
    # a buffer without the reduction counter (an older Newton) is still checked for a full buffer
    old = SimpleNamespace(rigid_contact_count=_Array([5]), rigid_contact_max=5)
    assert modes._contact_flags([old]) == (False, True)


def test_nonfinite_bodies():
    q = np.zeros((4, 7))
    q[2, 0] = np.nan
    assert modes._nonfinite_bodies(SimpleNamespace(state_0=SimpleNamespace(body_q=_Array(q)))) == 1
    assert modes._nonfinite_bodies(SimpleNamespace()) == 0


def test_report_warns(capsys):
    r = {
        "example": "e", "preset": "steel", "device": "d", "worlds": 1, "substeps": 1, "frames": 10, "warmup_frames": 5,
        "build_s": 0.1, "frame_ms_mean": 1.0, "frame_ms_median": 1.0, "frame_ms_p95": 1.0, "substep_ms_mean": 1.0,
        "frames_per_s": 1000.0, "world_steps_per_s": 1000.0, "world_substeps_per_s": 1000.0, "warp_mem_peak_mb": None,
        "process_gpu_mem_mb": None, "health": ["contact reduction overflowed in 8 of 10 frames (contacts dropped)"],
    }  # fmt: skip
    modes.Throughput.report(r, has_world_count=True)
    assert "WARNING: contact reduction overflowed in 8 of 10 frames" in capsys.readouterr().out


def test_report_notes_unchecked_contacts(capsys):
    r = {
        "example": "e", "preset": "steel", "device": "d", "worlds": 1, "substeps": 1, "frames": 10, "warmup_frames": 5,
        "build_s": 0.1, "frame_ms_mean": 1.0, "frame_ms_median": 1.0, "frame_ms_p95": 1.0, "substep_ms_mean": 1.0,
        "frames_per_s": 1000.0, "world_steps_per_s": 1000.0, "world_substeps_per_s": 1000.0, "warp_mem_peak_mb": None,
        "process_gpu_mem_mb": None, "health": [], "contact_buffers_checked": 0,
    }  # fmt: skip
    modes.Throughput.report(r, has_world_count=True)
    assert "contacts were not checked" in capsys.readouterr().out
    r["contact_buffers_checked"] = 1
    modes.Throughput.report(r, has_world_count=True)
    assert "not checked" not in capsys.readouterr().out
