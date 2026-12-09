import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run as runner


class RunDiscoveryTests(unittest.TestCase):
    def make_run(self, root, stamp, method="sight", seed=2, stage="train"):
        run = root / "peg" / method / f"seed{seed}" / stamp
        (run / "checkpoints").mkdir(parents=True)
        (run / "run.json").write_text(json.dumps(dict(task="peg", method=method, train_seed=seed, stage=stage)))
        return run

    def options(self, **overrides):
        return SimpleNamespace(**(dict(task="peg", method="sight", seed=2, run_dir=None) | overrides))

    def test_cli_selects_unique_run_for_each_method(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for method in ("rlt", "sight", "pd", "pld"):
                expected = self.make_run(root, "run-time", method=method)
                self.make_run(root, "different-seed", method=method, seed=1)
                output = io.StringIO()
                with patch.dict(os.environ, {"SIGHT_RLT_OUTPUT_DIR": directory}), \
                     patch.object(runner.sys, "argv", ["run.py", "eval-run", "--task", "peg", "--method", method,
                                                       "--seed", "2", "--eval-workers", "2", "--dry-run"]), \
                     patch.object(runner, "evaluate") as evaluate, contextlib.redirect_stdout(output):
                    runner.main()
                options, selected = evaluate.call_args.args
                self.assertEqual(selected, expected)
                self.assertEqual((options.seed, options.eval_workers, options.dry_run), (2, 2, True))
                self.assertIn(f"Selected training run: {expected}", output.getvalue())

    def test_multiple_runs_are_listed_without_selecting_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.make_run(root, "20261209_010000")
            second = self.make_run(root, "20261209_020000")
            error = io.StringIO()
            with patch.dict(os.environ, {"SIGHT_RLT_OUTPUT_DIR": directory}), \
                 patch.object(runner.sys, "argv", ["run.py", "eval-run", "--task", "peg", "--seed", "2"]), \
                 patch.object(runner, "evaluate") as evaluate, contextlib.redirect_stderr(error):
                with self.assertRaises(SystemExit) as raised:
                    runner.main()
                self.assertEqual(raised.exception.code, 2)
                evaluate.assert_not_called()
            self.assertIn(str(first), error.getvalue())
            self.assertIn(str(second), error.getvalue())
            self.assertIn("--run-dir", error.getvalue())

    def test_explicit_run_does_not_require_output_root_or_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = self.make_run(root, "custom-time")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(runner.find_training_run(self.options(run_dir=run, seed=None)), run)
                with self.assertRaisesRegex(ValueError, "does not exist"):
                    runner.find_training_run(self.options(run_dir=root / "missing"))
                with self.assertRaisesRegex(ValueError, "Specify --seed"):
                    runner.find_training_run(self.options(seed=None))

    def test_nontraining_directories_are_excluded_and_identity_is_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_run(root, "eval-only", stage="eval")
            empty = root / "peg/sight/seed2/empty"
            empty.mkdir()
            with patch.dict(os.environ, {"SIGHT_RLT_OUTPUT_DIR": directory}):
                with self.assertRaisesRegex(ValueError, "No training runs"):
                    runner.find_training_run(self.options())
                run = self.make_run(root, "actual-training")
                self.assertEqual(runner.find_training_run(self.options()), run)
                (run / "run.json").write_text(json.dumps(dict(task="peg", method="sight", train_seed=3, stage="train")))
                with self.assertRaisesRegex(ValueError, "Conflicting train_seed"):
                    runner.find_training_run(self.options())

    def test_incomplete_training_is_not_silently_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.make_run(root, "completed")
            for episode in (440, 460, 480, 500):
                (first / "checkpoints" / f"td3_ep{episode:05d}.pt").touch()
            # A run interrupted before run.json is saved still has training args.
            partial = root / "peg/sight/seed2/interrupted"
            (partial / "checkpoints").mkdir(parents=True)
            (partial / "args.json").write_text('{"seed_torch": 2}')
            with patch.dict(os.environ, {"SIGHT_RLT_OUTPUT_DIR": directory}):
                with self.assertRaisesRegex(ValueError, "Multiple training runs"):
                    runner.find_training_run(self.options())


if __name__ == "__main__":
    unittest.main()
