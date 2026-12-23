# SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests of the tutorial tools: timing-group routing and cost-table provenance.

usage: python -m unittest discover -s tutorials/tools -p 'test_*.py'
"""

import importlib.metadata
import importlib.util
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parent))

import record_all  # noqa: E402
from timing_groups import runners, workload_sha256  # noqa: E402

TUTORIALS = Path(__file__).resolve().parent.parent


class TimingGroups(unittest.TestCase):
    def test_every_timing_group_has_a_runner(self):
        owner = runners()
        for path in TUTORIALS.glob("*.toml"):
            if path.name in ("index.toml", "ruff.toml"):
                continue
            group = tomllib.loads(path.read_text()).get("timing", {}).get("group")
            if group:
                self.assertIn(group, owner, path.name)

    def test_groups_are_routed_to_their_runner(self):
        calls = []

        def fake_run(cmd, env, check, timeout):
            calls.append((Path(cmd[1]).name, cmd[3:], env.get("CUDA_VISIBLE_DEVICES")))
            rows = [{"group": g, "label": "x", "worlds": 1} for g in cmd[3:]]
            Path(cmd[2]).write_text(json.dumps({"gpu": "GPU", "rows": rows}))

        selected = [
            {"id": "a", "timing": {"group": "patch"}},
            {"id": "b", "timing": {"group": "row_schedule"}},
            {"id": "c", "timing": {"group": "patch"}},
        ]
        with mock.patch.object(record_all.subprocess, "run", fake_run):
            result = record_all.measure_timing(selected, {"NEWTON_COMMIT": "abc"}, "cuda:3", 10)
        self.assertEqual(
            sorted(calls),
            [("timing.py", ["patch"], "3"), ("timing_rows.py", ["row_schedule"], "3")],
        )
        self.assertEqual(result["a"]["rows"], result["c"]["rows"])
        self.assertEqual(result["b"]["runner"], "timing_rows.py")
        self.assertEqual(result["a"]["newton_commit"], "abc")


class Provenance(unittest.TestCase):
    def record(self, script, newton, previous):
        """Run record_all.main on a one-tutorial folder whose fake recorder writes script/newton."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "recordings").mkdir()
            (root / "index.toml").write_text('[[group]]\nname = "G"\ntutorials = ["t"]\n')
            (root / "01_t.toml").write_text('id = "t"\n[timing]\ngroup = "patch"\n')
            out = root / "recordings" / "t.json"
            out.write_text(json.dumps(previous))

            def fake_run(cmd, cwd, env, check, timeout):
                Path(cmd[3]).write_text(
                    json.dumps({"script_sha256": script, "newton_commit": newton})
                )

            with (
                mock.patch.object(record_all, "TUTORIALS", root),
                mock.patch.object(record_all.subprocess, "run", fake_run),
                mock.patch.object(sys, "argv", ["record_all.py"]),
                mock.patch.dict(record_all.os.environ, {"NEWTON_COMMIT": newton}),
            ):
                record_all.main()
            return json.loads(out.read_text())

    RUNNER = runners()["patch"]
    OLD = {
        "script_sha256": "s1",
        "newton_commit": "n1",
        "timing": {
            "gpu": "OLD",
            "runner": "timing.py",
            "runner_sha256": workload_sha256(runners()["patch"]),
            "rows": [{"ms": 99}],
        },
    }

    def test_unchanged_recording_keeps_its_cost_table(self):
        self.assertEqual(self.record("s1", "n1", self.OLD)["timing"], self.OLD["timing"])

    def test_changed_script_drops_the_cost_table(self):
        self.assertNotIn("timing", self.record("s2", "n1", self.OLD))

    def test_changed_timing_harness_drops_the_cost_table(self):
        stale = dict(self.OLD, timing=dict(self.OLD["timing"], runner_sha256="0" * 64))
        self.assertNotIn("timing", self.record("s1", "n1", stale))

    def test_table_without_provenance_is_not_reused(self):
        legacy = dict(self.OLD, timing={"gpu": "OLD", "rows": [{"ms": 99}]})
        self.assertNotIn("timing", self.record("s1", "n1", legacy))

    def test_workload_hash_covers_scene_scripts(self):
        runner = runners()["row_schedule"]
        self.assertIn("27_row_schedule", runner.read_text())
        real = Path.read_bytes
        base = workload_sha256(runner)

        def edited(path):
            return b"changed" if path.name == "27_row_schedule.py" else real(path)

        with mock.patch.object(Path, "read_bytes", edited):
            self.assertNotEqual(base, workload_sha256(runner))

    def test_changed_newton_drops_the_cost_table(self):
        self.assertNotIn("timing", self.record("s1", "n2", self.OLD))


class NewtonCommit(unittest.TestCase):
    def _init_git_repo(self, root: Path) -> str:
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / "README.md").write_text("x\n")
        subprocess.run(["git", "-C", str(root), "add", "README.md"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@example.com",
                "commit",
                "-q",
                "-m",
                "init",
            ],
            check=True,
        )
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()

    def _load_replay(self, fake_newton):
        import numpy  # noqa: F401 - load once before patch.dict snapshots sys.modules

        spec = importlib.util.spec_from_file_location("_test_replay", TUTORIALS / "replay.py")
        mod = importlib.util.module_from_spec(spec)
        fake_geo = types.SimpleNamespace(
            PLANE=1,
            SPHERE=3,
            CAPSULE=4,
            ELLIPSOID=5,
            CYLINDER=6,
            BOX=7,
            MESH=8,
            CONE=9,
            CONVEX_MESH=10,
        )
        fake_newton.GeoType = fake_geo
        fake_newton.Model = object
        fake_newton.State = object
        with (
            mock.patch.dict(sys.modules, {"newton": fake_newton, "warp": mock.MagicMock()}),
            mock.patch.object(sys, "path", [str(TUTORIALS), *sys.path]),
        ):
            spec.loader.exec_module(mod)
        return mod

    def test_reads_direct_url_commit_for_venv_install(self):
        sha = "06dd39d0aee6036c66aeb5358ba61ad798c594ec"
        dist = mock.MagicMock()
        dist.read_text.return_value = json.dumps({"vcs_info": {"commit_id": sha}})
        fake_newton = types.ModuleType("newton")
        fake_newton.__file__ = "/nonexistent/.venv/lib/python3.12/site-packages/newton/__init__.py"
        replay_mod = self._load_replay(fake_newton)
        with (
            mock.patch.object(importlib.metadata, "distribution", return_value=dist),
            mock.patch.dict("os.environ", {}, clear=False),
        ):
            record_all.os.environ.pop("NEWTON_COMMIT", None)
            self.assertEqual(record_all.newton_commit(), sha)
            self.assertEqual(replay_mod._newton_commit(), sha)

    def test_venv_inside_enclosing_git_repo_does_not_return_enclosing_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "steel"
            repo.mkdir()
            enclosing_sha = self._init_git_repo(repo)
            pkg = repo / "examples" / ".venv" / "lib" / "python3.12" / "site-packages" / "newton"
            pkg.mkdir(parents=True)
            init_py = pkg / "__init__.py"
            init_py.write_text("")
            fake_newton = types.ModuleType("newton")
            fake_newton.__file__ = str(init_py)
            replay_mod = self._load_replay(fake_newton)
            with (
                mock.patch.object(
                    importlib.metadata,
                    "distribution",
                    side_effect=importlib.metadata.PackageNotFoundError("newton"),
                ),
                mock.patch.dict(sys.modules, {"newton": fake_newton}),
                mock.patch.dict("os.environ", {"NEWTON_COMMIT": ""}),
            ):
                got_rec = record_all.newton_commit()
                got_rep = replay_mod._newton_commit()
            self.assertEqual(got_rec, "")
            self.assertIsNone(got_rep)
            self.assertNotEqual(got_rec, enclosing_sha)
            self.assertNotEqual(got_rep, enclosing_sha)

    def test_editable_newton_clone_returns_its_git_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "newton"
            repo.mkdir()
            newton_sha = self._init_git_repo(repo)
            pkg = repo / "newton"
            pkg.mkdir()
            init_py = pkg / "__init__.py"
            init_py.write_text("")
            fake_newton = types.ModuleType("newton")
            fake_newton.__file__ = str(init_py)
            replay_mod = self._load_replay(fake_newton)
            with (
                mock.patch.object(
                    importlib.metadata,
                    "distribution",
                    side_effect=importlib.metadata.PackageNotFoundError("newton"),
                ),
                mock.patch.dict(sys.modules, {"newton": fake_newton}),
                mock.patch.dict("os.environ", {"NEWTON_COMMIT": ""}),
            ):
                self.assertEqual(record_all.newton_commit(), newton_sha)
                self.assertEqual(replay_mod._newton_commit(), newton_sha)


if __name__ == "__main__":
    unittest.main()
