"""Functional coverage for reusable framework contracts."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from framework.datasets.registry import validate_split_groups
from framework.evaluation.metrics import pareto, rate
from framework.experiments.runner import run
from framework.methodology import state
from framework.methodology.state import digest
from framework.release_management.releases import install, seal, select, verify
from framework.training.governance import allowed_models, verify_models


class FrameworkTests(unittest.TestCase):
    def test_archived_artifact_paths_resolve_only_to_configured_task_stores(self):
        with tempfile.TemporaryDirectory() as scratch:
            workspace = Path(scratch)
            root = state.WorkspacePath(workspace)
            assets = workspace / "tasks/example/assets"
            (assets / "sessions").mkdir(parents=True)
            with patch.object(state, "WORKSPACE", workspace), patch.dict("os.environ", {}, clear=True):
                self.assertEqual(root / ".artifacts" / "example" / "run.json", assets / "sessions/run.json")
                self.assertEqual(root / ".artifacts/other/run.json", workspace / ".artifacts/other/run.json")
                self.assertEqual(root / ".artifacts/models/base", workspace / ".artifacts/models/base")
                with patch.dict("os.environ", {"CLASSIFICATION_TASK_ASSETS": "example"}):
                    self.assertEqual(root / ".artifacts/models/base", assets / "models/base")
                    self.assertEqual(root / ".artifacts/other/run.json", workspace / ".artifacts/other/run.json")

    def test_allowlist_and_split_integrity(self):
        self.assertEqual(len(allowed_models()), 5)
        with self.assertRaises(ValueError):
            verify_models([{"source": "https://invalid.example/model", "revision": "a" * 40}])
        with self.assertRaises(ValueError):
            validate_split_groups({"train": [{"group": "shared"}], "protected": [{"group": "shared"}]},
                                  lambda row: (row["group"],))

    def test_metrics(self):
        self.assertIsNone(rate(0, 0)["rate"])
        self.assertEqual(rate(2, 4)["rate"], 0.5)
        rows = [{"quality": 2, "seconds": 3}, {"quality": 1, "seconds": 3}]
        self.assertEqual(pareto(rows, ["quality"], ["seconds"]), rows[:1])

    def test_release_promotion_and_rollback_pin_artifacts(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            bundle = directory / "bundle"
            bundle.mkdir()
            asset = bundle / "fixture.txt"
            store = directory / "releases"
            previous = None
            for version in ("v1", "v2"):
                asset.write_text(version)
                seal(bundle, {"release_id": version, "models": []})
                destination = install(bundle, store)
                decision = {"approved": True, "release_id": version, "compared_to": previous,
                            "manifest_sha256": digest(destination / "manifest.json"),
                            "gates": {"functional": True}}
                select(store, version, decision)
                previous = version
            result = select(store, "v1", {}, rollback=True)
            self.assertEqual((result / asset.name).read_text(), "v1")
            asset.write_text("tampered")
            with self.assertRaises(ValueError):
                verify(bundle)

    def test_experiment_records_real_exit(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            spec = directory / "TASK_SPEC.md"
            spec.write_text("A generic task")
            (directory / "experiments/runs").mkdir(parents=True)
            (directory / "TASK_STATE.json").write_text(
                json.dumps({"task_version": "1", "spec_sha256": digest(spec)})
            )
            config = {"id": "generic-test", "command": ["{python}", "-c", "raise SystemExit(17)"]}
            result = run(directory, config, "test", budget_seconds=10)
            self.assertEqual((result["status"], result["exit_code"]), ("failed", 17))

            extended = {**config, "id": "extended-test"}
            with self.assertRaisesRegex(ValueError, "user-authorized"):
                run(directory, extended, "extended", budget_seconds=18_000)
            with self.assertRaisesRegex(ValueError, "user-authorized"):
                run(directory, extended, "extended", budget_seconds=18_000, authorized_budget_seconds=17_999)
            result = run(directory, extended, "extended", budget_seconds=18_000,
                         authorized_budget_seconds=18_000, run_limit_seconds=1)
            self.assertEqual(result["authorized_budget_seconds"], 18_000)

    def test_experiment_obeys_wall_deadline(self):
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            spec = directory / "TASK_SPEC.md"
            spec.write_text("A generic task")
            (directory / "experiments/runs").mkdir(parents=True)
            (directory / "TASK_STATE.json").write_text(
                json.dumps({"task_version": "1", "spec_sha256": digest(spec)})
            )
            marker = directory / "started"
            config = {
                "id": "expired",
                "command": ["{python}", "-c", "from pathlib import Path; Path('started').touch()"],
            }
            deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
            result = run(directory, config, "deadline", wall_deadline=deadline)
            self.assertEqual(result["status"], "wall_deadline_reached")
            self.assertFalse(marker.exists())

            config = {"id": "running", "command": ["{python}", "-c", "from time import sleep; sleep(5)"]}
            deadline = datetime.now(timezone.utc) + timedelta(seconds=0.3)
            result = run(directory, config, "deadline", budget_seconds=10, wall_deadline=deadline)
            self.assertEqual(result["status"], "wall_deadline_reached")
            self.assertLess(result["elapsed_seconds"], 4)


if __name__ == "__main__":
    unittest.main()
