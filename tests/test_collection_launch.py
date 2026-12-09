import importlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


class CollectionLaunchTests(unittest.TestCase):
    def test_peg_launch_parses_with_matching_recovery_and_video_variants(self):
        from scripts import sft

        collector = importlib.import_module("scripts.rlt.collect_centeredpeg_recovery_lerobot_joint")
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "maniskill_peginsertionside_centered3mm_joint_recovery100x4"
            with patch.dict(os.environ, {"SIGHT_RLT_DATASET_DIR": str(dataset)}), \
                    patch.object(sft.sys, "argv", ["sft.py", "collect", "--task", "peg"]), \
                    patch.object(sft.subprocess, "run") as launch:
                sft.main()
            command = launch.call_args.args[0]
            with patch.object(collector.sys, "argv", ["collector", *command[4:]]):
                args = collector.parse_args()
            self.assertEqual(tuple(args.env_seeds), tuple(range(7, 107)))
            self.assertEqual(args.variant_ids, (0, 10, 11, 12))
            self.assertEqual(args.max_traj_attempts_per_variant, 500)
            self.assertEqual(args.video_variant_ids, (0, 10, 12))
            self.assertTrue(set(args.video_variant_ids).issubset(args.variant_ids))
            self.assertEqual(launch.call_args.kwargs["env"]["HF_LEROBOT_HOME"], directory)
            self.assertFalse(dataset.exists())


if __name__ == "__main__":
    unittest.main()
