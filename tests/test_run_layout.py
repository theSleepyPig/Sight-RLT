import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("layout_runner", ROOT / "scripts/run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunLayoutTests(unittest.TestCase):
    def test_training_and_evaluation_share_exact_run_for_all_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"SIGHT_RLT_OUTPUT_DIR": str(root), "SIGHT_RLT_BASE_DIR": "/example/base",
                   "SIGHT_RLT_READOUT": "/example/readout.pt"}
            for task in ("peg", "kit", "lift", "charger"):
                for method in ("rlt", "sight", "pd", "pld"):
                    with self.subTest(task=task, method=method):
                        run = root / task / method / "seed3" / "run-time"

                        def launch_td3(module, values, dry):
                            self.assertFalse(dry)
                            expected = runner.resolve(runner.read_recipe("rl", task, method))
                            expected.update(seed_torch=3, out_dir=str(run), exact_run_dir=True)
                            self.assertEqual(values, expected)
                            self.assertEqual(module, "scripts.rlt.train_online_td3_maniskill")
                            run.mkdir(parents=True, exist_ok=False)
                            (run / "args.json").write_text(json.dumps(values))

                        def launch_baseline(command, **kwargs):
                            self.assertEqual(command[command.index("--output-dir") + 1], str(run))
                            self.assertEqual(command[command.index("--seed") + 1], "3")
                            self.assertEqual(command[command.index("--method-config") + 1],
                                             str(ROOT / f"configs/baselines/{task}_{method}.json"))
                            run.mkdir(parents=True, exist_ok=False)

                        def completed_training(options, actual):
                            self.assertEqual(actual, run)
                            self.assertTrue(run.exists())
                            identity = json.loads((run / "run.json").read_text())
                            self.assertEqual(identity, dict(task=task, method=method, train_seed=3, stage="train"))

                        with patch.dict(runner.os.environ, env), patch.object(runner, "timestamp", return_value="run-time"), \
                             patch.object(runner.sys, "argv", ["run.py", "train", "--task", task, "--method", method, "--seed", "3"]), \
                             patch.object(runner, "execute", side_effect=launch_td3), \
                             patch.object(runner.subprocess, "run", side_effect=launch_baseline), \
                             patch.object(runner, "evaluate", side_effect=completed_training) as evaluate, \
                             contextlib.redirect_stdout(io.StringIO()):
                            runner.main()
                            evaluate.assert_called_once()

    def test_eval_run_uses_saved_identity_and_separates_repeated_batches(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "peg/sight/seed3/run-time"
            (run / "checkpoints").mkdir(parents=True)
            (run / "args.json").write_text('{"seed_torch": 3}')
            (run / "run.json").write_text(json.dumps(dict(task="peg", method="sight", train_seed=3)))
            for ep in (440, 460, 480, 500):
                (run / "checkpoints" / f"td3_ep{ep:05d}.pt").touch()
            options = SimpleNamespace(task="peg", method="sight", split="both", dry_run=False, seed=None, eval_workers=2)
            env = {"SIGHT_RLT_BASE_DIR": "/example/base", "SIGHT_RLT_READOUT": "/example/readout.pt"}
            destinations = []
            for stamp in ("eval-1", "eval-2"):
                with patch.dict(runner.os.environ, env, clear=True), \
                     patch.object(runner, "timestamp", return_value=stamp), \
                     patch.object(runner, "run_evaluation_jobs") as schedule, contextlib.redirect_stdout(io.StringIO()):
                    runner.evaluate(options, run)
                jobs, workers, dry = schedule.call_args.args
                self.assertEqual((len(jobs), workers, dry), (24, 2, False))
                for command, dest in jobs:
                    checkpoint = Path(command[command.index("--args.checkpoint") + 1])
                    self.assertEqual(checkpoint.parent, run / "checkpoints")
                    self.assertTrue(dest.is_relative_to(run / "evaluation" / stamp))
                    self.assertIn(command[command.index("--args.seed-torch") + 1], ("0", "1", "2"))
                destinations.append({dest for _, dest in jobs})
                metadata = json.loads((run / "evaluation" / stamp / "evaluation.json").read_text())
                self.assertEqual(metadata["train_seed"], 3)
                self.assertEqual(metadata["training_run"], str(run))
                self.assertEqual(len(metadata["checkpoints"]), 4)
            self.assertFalse(destinations[0] & destinations[1])
            options.task = "lift"
            with patch.object(runner, "run_evaluation_jobs") as schedule:
                with self.assertRaisesRegex(ValueError, "Conflicting task"):
                    runner.evaluate(options, run)
                schedule.assert_not_called()

    def test_dry_run_does_not_create_outputs_and_standalone_eval_keeps_seed_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"SIGHT_RLT_OUTPUT_DIR": str(root), "SIGHT_RLT_BASE_DIR": "/example/base",
                   "SIGHT_RLT_READOUT": "/example/readout.pt", "SIGHT_RLT_RL_CHECKPOINT": "/example/seed2/rl_ep00500.pt"}
            options = SimpleNamespace(task="peg", method="sight", split="both", dry_run=True, seed=2, eval_workers=2)
            with patch.dict(runner.os.environ, env), patch.object(runner, "timestamp", return_value="stamp"), \
                 patch.object(runner, "run_evaluation_jobs") as schedule, contextlib.redirect_stdout(io.StringIO()):
                runner.evaluate(options)
                jobs = schedule.call_args.args[0]
                self.assertEqual(len(jobs), 6)
                for command, dest in jobs:
                    self.assertTrue(dest.is_relative_to(root / "peg/sight/seed2/stamp/evaluation/stamp/checkpoint"))
                    self.assertEqual(command[command.index("--args.checkpoint") + 1], env["SIGHT_RLT_RL_CHECKPOINT"])
                with patch.object(runner.sys, "argv", ["run.py", "train", "--task", "peg", "--dry-run"]), \
                     patch.object(runner.subprocess, "run") as launch:
                    runner.main()
                    launch.assert_not_called()
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
