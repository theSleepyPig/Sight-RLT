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
from scripts.run_identity import checkpoint_identity, training_identity


class RunIdentityTests(unittest.TestCase):
    def options(self, **overrides):
        return SimpleNamespace(**(dict(task="peg", method="sight", seed=None,
                                      split="both", dry_run=True, eval_workers=2) | overrides))

    def test_published_checkpoint_infers_seed_and_rejects_wrong_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "peg/sight/seed3/rl_ep00500.pt"
            env = dict(SIGHT_RLT_RL_CHECKPOINT=str(checkpoint), SIGHT_RLT_OUTPUT_DIR=directory,
                       SIGHT_RLT_BASE_DIR="/example/base", SIGHT_RLT_READOUT="/example/readout.pt")
            with patch.dict(os.environ, env), patch.object(runner, "run_evaluation_jobs") as schedule, \
                 contextlib.redirect_stdout(io.StringIO()):
                runner.evaluate(self.options())
                jobs = schedule.call_args.args[0]
                self.assertEqual(len(jobs), 6)
                for _, dest in jobs:
                    self.assertTrue(dest.is_relative_to(Path(directory) / "peg/sight/seed3"))
                for overrides, field in [({"seed": 0}, "train_seed"), ({"task": "lift"}, "task"),
                                         ({"method": "rlt"}, "method")]:
                    schedule.reset_mock()
                    with self.assertRaisesRegex(ValueError, f"Conflicting {field}"):
                        runner.evaluate(self.options(**overrides))
                    schedule.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_unknown_checkpoint_requires_explicit_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(SIGHT_RLT_RL_CHECKPOINT=str(Path(directory) / "model.pt"),
                       SIGHT_RLT_OUTPUT_DIR=directory, SIGHT_RLT_BASE_DIR="/example/base",
                       SIGHT_RLT_READOUT="/example/readout.pt")
            with patch.dict(os.environ, env), patch.object(runner, "run_evaluation_jobs") as schedule, \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(ValueError, "specify --seed"):
                    runner.evaluate(self.options())
                schedule.assert_not_called()
                runner.evaluate(self.options(seed=2))
                schedule.assert_called_once()

    def test_local_run_seed_is_not_environment_reset_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "args.json").write_text(json.dumps(dict(seed=7, seed_torch=3)))
            self.assertEqual(checkpoint_identity(root / "checkpoints/td3_ep00500.pt"), {"train_seed": 3})
            (root / "run.json").write_text(json.dumps(dict(task="peg", method="sight", train_seed=0)))
            with self.assertRaisesRegex(ValueError, "Conflicting train_seed"):
                training_identity(root)

    def test_baseline_seed_is_read_from_resolved_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "resolved_config.json").write_text(json.dumps(dict(pipeline=dict(seed=4))))
            self.assertEqual(checkpoint_identity(root / "checkpoints/residual_ep00500.pt"), {"train_seed": 4})


if __name__ == "__main__":
    unittest.main()
