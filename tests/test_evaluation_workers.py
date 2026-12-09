import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eval_runner", ROOT / "scripts/run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class EvaluationWorkerTests(unittest.TestCase):
    def test_process_limit_and_separate_logs(self):
        code = "import time,json; a=time.monotonic(); time.sleep(0.2); print(json.dumps([a,time.monotonic()]))"
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            jobs = [([sys.executable, "-B", "-c", code], Path(directory) / str(i)) for i in range(4)]
            runner.run_evaluation_jobs(jobs, 2)
            events = []
            for _, dest in jobs:
                start, end = json.loads((dest / "worker.log").read_text())
                events.extend([(start, 1), (end, -1)])
            active = peak = 0
            for _, delta in sorted(events):
                active += delta
                peak = max(peak, active)
            self.assertEqual(peak, 2)
            self.assertEqual(active, 0)

    def test_failure_stops_running_workers_and_pending_jobs(self):
        failed = Mock()
        failed.poll.return_value = 1
        running = Mock()
        running.poll.return_value = None
        with tempfile.TemporaryDirectory() as directory, patch.object(
            runner.subprocess, "Popen", side_effect=[failed, running]
        ) as launch, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            jobs = [(["unused"], Path(directory) / str(i)) for i in range(5)]
            with self.assertRaises(subprocess.CalledProcessError):
                runner.run_evaluation_jobs(jobs, 2)
            self.assertEqual(launch.call_count, 2)
            running.terminate.assert_called_once()
            running.wait.assert_called_once_with(timeout=5)
            for call in launch.call_args_list:
                self.assertTrue(call.kwargs["stdout"].closed)

    def test_dry_run_and_invalid_worker_counts_do_not_launch(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(runner.subprocess, "Popen") as launch:
            dest = Path(directory) / "not-created"
            with contextlib.redirect_stdout(io.StringIO()):
                runner.run_evaluation_jobs([(["unused"], dest)], 3, dry_run=True)
            self.assertFalse(dest.exists())
            for value in [0, -1, True, 1.5]:
                with self.assertRaises(ValueError):
                    runner.run_evaluation_jobs([], value)
            launch.assert_not_called()

    def test_all_methods_keep_the_same_evaluation_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "args.json").write_text("{}")
            env = {"SIGHT_RLT_OUTPUT_DIR": directory, "SIGHT_RLT_BASE_DIR": "/example/base",
                   "SIGHT_RLT_READOUT": "/example/readout.pt"}
            for method in ["sight", "rlt", "pd", "pld"]:
                for override in [None, 2, 3]:
                    options = SimpleNamespace(method=method, task="peg", split="both", dry_run=True, eval_workers=override)
                    with patch.dict(runner.os.environ, env), patch.object(runner, "run_evaluation_jobs") as schedule:
                        runner.evaluate(options, run)
                    jobs, workers, dry = schedule.call_args.args
                    self.assertEqual(workers, override or runner.read(ROOT / "configs/evaluation.json")["workers"])
                    self.assertTrue(dry)
                    self.assertEqual(len(jobs), 24)
                    self.assertEqual(len({dest for _, dest in jobs}), 24)
                    actual = set()
                    for command, dest in jobs:
                        td3 = method in ("sight", "rlt")
                        seed_flag = "--args.seed" if td3 else "--seed"
                        flow_flag = "--args.seed-torch" if td3 else "--flow"
                        ckpt_flag = "--args.checkpoint" if td3 else "--checkpoint"
                        actual.add((Path(command[command.index(ckpt_flag) + 1]).stem,
                                    command[command.index(seed_flag) + 1], command[command.index(flow_flag) + 1]))
                    prefix = "td3" if method in ("sight", "rlt") else "residual"
                    self.assertEqual(actual, {(f"{prefix}_ep{ep:05d}", str(seed), str(flow))
                                             for ep in [440, 460, 480, 500] for seed in [7, 1007] for flow in [0, 1, 2]})


if __name__ == "__main__":
    unittest.main()
