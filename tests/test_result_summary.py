import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("result_summary", ROOT / "scripts/summarize_results.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)
PROTOCOL = json.loads((ROOT / "configs/evaluation.json").read_text())


def make_summary(root, method="sight", ep=440, flow=0, successes=50):
    path = Path(root) / f"ep{ep}" / "seen" / f"flow{flow}" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    baseline = method in ("pd", "pld")
    records = [{("reset_seed" if baseline else "seed"): 7 + i, "success": i < successes} for i in range(100)]
    stats = dict(episodes=100, records=records, success_rate=successes / 100)
    data = (dict(residual=stats, environment_seed=7, flow_seed=flow, flow_seed_mode="benchmark_v1") if baseline
            else dict(stats, seed_start=7, seed_torch=flow, episode_keyed_torch_seed=True,
                      td3_checkpoint=f"/checkpoints/td3_ep{ep:05d}.pt"))
    path.write_text(json.dumps(data))
    return path


class SummaryTests(unittest.TestCase):
    def test_recorded_identity_is_inferred_and_conflicting_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_summary(root)
            identity = dict(task="peg", method="sight", train_seed=3)
            (root / "evaluation.json").write_text(json.dumps(identity))
            cells, _ = summary.collect([dict(root=str(root))], PROTOCOL)
            self.assertEqual(cells[0]["train_seed"], 3)
            for field, wrong in [("task", "lift"), ("method", "rlt"), ("train_seed", 0)]:
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"Conflicting {field}"):
                    summary.collect([dict(root=str(root), **{field: wrong})], PROTOCOL)

    def test_nested_batch_metadata_and_run_metadata_must_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "evaluation/time"
            make_summary(batch)
            (root / "run.json").write_text(json.dumps(dict(task="peg", method="sight", train_seed=3)))
            (batch / "evaluation.json").write_text(json.dumps(dict(task="peg", method="sight", train_seed=4)))
            with self.assertRaisesRegex(ValueError, "Conflicting train_seed"):
                summary.collect([dict(root=str(root / 'evaluation'))], PROTOCOL)

    def test_all_four_method_schemas(self):
        for method in summary.METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as directory:
                make_summary(directory, method=method)
                rows, _ = summary.collect([dict(root=directory, task="peg", method=method, train_seed=4)], PROTOCOL)
                self.assertEqual(rows[0]["train_seed"], 4)
                self.assertEqual(rows[0]["flow_seed"], 0)
                self.assertEqual(rows[0]["success_percent"], 50)

    def test_hierarchical_statistics_exclude_incomplete_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            entries = []
            for seed, score in [(0, 20), (1, 80), (2, 100)]:
                root = Path(directory) / f"seed{seed}"
                entries.append(dict(root=str(root), task="peg", method="sight", train_seed=seed))
                for ep in PROTOCOL["checkpoints"]:
                    for flow in PROTOCOL["flow_seeds"]:
                        if seed != 2 or (ep, flow) == (440, 0):
                            make_summary(root, ep=ep, flow=flow, successes=score)
            cells, groups = summary.collect(entries, PROTOCOL)
            seeds, totals = summary.aggregate(cells, groups, PROTOCOL)
            seen = next(r for r in totals if r["split"] == "seen")
            self.assertEqual(seen["mean_percent"], 50)
            self.assertAlmostEqual(seen["sample_sd_percent"], 42.426406871)
            self.assertEqual(seen["complete_seeds"], 2)
            self.assertEqual(seen["incomplete_seeds"], "2")
            self.assertIsNone(next(r for r in totals if r["split"] == "unseen")["mean_percent"])
            output = Path(directory) / "tables"
            summary.write_outputs(output, cells, seeds, totals)
            self.assertIn("50.00 ± 42.43", (output / "summary.md").read_text())
            self.assertEqual(len(list(output.iterdir())), 4)

    def test_duplicate_and_inconsistent_summaries_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = make_summary(directory)
            entry = dict(root=directory, task="peg", method="sight", train_seed=0)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                summary.collect([entry, entry], PROTOCOL)
            data = json.loads(path.read_text())
            for key, value, error in [("success_rate", 0.9, "Success rate"), ("seed_torch", 1, "Flow directory"),
                                      ("td3_checkpoint", "/checkpoints/td3_ep00500.pt", "conflicting"),
                                      ("episodes", 99, "completed episodes"), ("errors", 1, "contains errors")]:
                path.write_text(json.dumps(dict(data, **{key: value})))
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, error):
                    summary.collect([entry], PROTOCOL)

    def test_single_checkpoint_requires_episode_and_has_no_late_average(self):
        with tempfile.TemporaryDirectory() as directory:
            original = make_summary(directory, method="pd")
            target = Path(directory) / "checkpoint/seen/flow0/summary.json"
            target.parent.mkdir(parents=True)
            original.rename(target)
            entry = dict(root=directory, task="peg", method="pd", train_seed=0)
            with self.assertRaisesRegex(ValueError, "checkpoint episode"):
                summary.collect([entry], PROTOCOL)
            cells, groups = summary.collect([dict(entry, checkpoint_episode=440)], PROTOCOL)
            _, totals = summary.aggregate(cells, groups, PROTOCOL)
            self.assertTrue(all(row["mean_percent"] is None for row in totals))
            self.assertEqual(cells[0]["success_percent"], 50)


if __name__ == "__main__":
    unittest.main()
