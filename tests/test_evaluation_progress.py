import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("progress_runner", ROOT / "scripts/run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class EvaluationProgressTests(unittest.TestCase):
    def test_summary_formats_and_old_results(self):
        for residual in (False, True):
            with self.subTest(residual=residual), tempfile.TemporaryDirectory() as directory:
                dest = Path(directory)
                old = dest / "old" / "summary.json"
                old.parent.mkdir()
                old.write_text('{}')
                previous = runner.summary_versions(dest)
                with self.assertRaises(ValueError):
                    runner.read_evaluation_result(dest, previous)
                stats = dict(episodes=4, success_rate=0.75,
                             records=[{"success": value} for value in [True, True, False, True]])
                if not residual:
                    stats["successes"] = 3
                path = dest / "summary.json"
                path.write_text(json.dumps({"residual": stats} if residual else stats))
                self.assertEqual(runner.read_evaluation_result(dest, previous), (path, 3, 4, 0.75))
                stats["success_rate"] = 0.5
                path.write_text(json.dumps({"residual": stats} if residual else stats))
                with self.assertRaises(ValueError):
                    runner.read_evaluation_result(dest, previous)

    def evaluate_output(self, full_run, missing=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "rl_ep00500.pt"
            checkpoint.touch()
            run = root / "run"
            (run / "checkpoints").mkdir(parents=True)
            (run / "args.json").write_text('{}')
            for episode in (440, 460, 480, 500):
                (run / "checkpoints" / f"td3_ep{episode:05d}.pt").touch()
            env = {"SIGHT_RLT_BASE_DIR": str(root / "base"),
                   "SIGHT_RLT_READOUT": str(root / "readout.pt"),
                   "SIGHT_RLT_RL_CHECKPOINT": str(checkpoint),
                   "SIGHT_RLT_OUTPUT_DIR": str(root / "output")}
            options = SimpleNamespace(task="peg", method="sight", split="both", eval_workers=2, dry_run=False, seed=0)

            def finish_jobs(jobs, workers, dry_run, on_result):
                self.assertEqual(len(jobs), 24 if full_run else 6)
                for _, dest in reversed(jobs):
                    flow = int(dest.name[-1])
                    if missing and dest.parent.name == "seen" and flow == 2:
                        continue
                    count = 40 + 10 * flow
                    path = dest / "timestamp" / "summary.json"
                    (path.parent / "videos").mkdir(parents=True)
                    on_result(dest, (path, count, 100, count / 100))

            output = io.StringIO()
            with patch.dict(os.environ, env), patch.object(runner, "run_evaluation_jobs", finish_jobs), contextlib.redirect_stdout(output):
                runner.evaluate(options, run=run if full_run else None)
            return output.getvalue()

    def test_single_checkpoint_displays_flow_and_checkpoint_means(self):
        output = self.evaluate_output(False)
        self.assertIn("ep500 / seen / flow 0: 40/100, success rate 40.00%", output)
        self.assertEqual(output.count("mean over flows 0, 1, 2 = 50.00%"), 2)
        self.assertNotIn("single-training-seed mean", output)
        self.assertIn("Saved video directories:", output)

    def test_four_checkpoints_display_single_seed_means(self):
        output = self.evaluate_output(True)
        for episode in (440, 460, 480, 500):
            self.assertIn(f"ep{episode} / seen: mean over flows", output)
        self.assertEqual(output.count("mean over flows 0, 1, 2 = 50.00%"), 8)
        self.assertEqual(output.count("single-training-seed mean (4 checkpoints × 3 flows) = 50.00%"), 2)

    def test_missing_flow_does_not_produce_partial_averages(self):
        output = self.evaluate_output(True, missing=True)
        self.assertNotIn("/ seen: mean over flows", output)
        self.assertNotIn("/ seen: single-training-seed mean", output)
        self.assertIn("/ unseen: single-training-seed mean", output)


if __name__ == "__main__":
    unittest.main()
