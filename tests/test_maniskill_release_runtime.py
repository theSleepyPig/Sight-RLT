"""CPU checks for environment setup and baseline entry points; physics is mocked."""

import contextlib
import importlib
import io
from pathlib import Path
import unittest
from unittest.mock import patch

from openpi.rlt import maniskill_env
from openpi.rlt.charger_kitmatched_env import socket_yaw_kwargs
from openpi.rlt.ravens_kitting_v16_td3 import RavensKittingV16TD3Env
from scripts.run import read_recipe


class ManiSkillReleaseRuntimeTests(unittest.TestCase):
    def test_four_task_train_eval_environment_setup(self):
        expected_ids = {
            "peg": "PegInsertionSideCentered3mmObserverWideWrist-v1",
            "kit": "RavensKittingYaw30Goal20Noise02-v16",
            "lift": "LiftPegUprightStable-v8",
            "charger": "PlugChargerKitMatched-v1",
        }
        for task, expected_id in expected_ids.items():
            for method in ("rlt", "sight"):
                setups = []
                for group in ("rl", "eval"):
                    with self.subTest(task=task, method=method, group=group):
                        recipe = read_recipe(group, task, method)
                        kwargs = {
                            key: recipe[key] for key in (
                                "env_id", "obs_mode", "control_mode", "state_mode",
                                "render_mode", "reward_mode", "max_steps",
                            )
                        }
                        kwargs["policy_config_name"] = recipe["base_policy_config"]
                        kwargs["gym_kwargs"] = socket_yaw_kwargs(
                            recipe["env_id"], recipe["base_policy_config"],
                            recipe.get("charger_socket_yaw_half_range_deg"),
                        )
                        if recipe["sim_freq"] > 0:
                            kwargs["gym_kwargs"]["sim_config"] = {
                                "sim_freq": recipe["sim_freq"], "control_freq": recipe["control_freq"],
                            }
                        if recipe["charger_clearance"] is not None:
                            kwargs["gym_kwargs"]["charger_clearance"] = recipe["charger_clearance"]
                        with patch.object(maniskill_env.gym, "make") as make:
                            env = maniskill_env.make_env(**kwargs)
                        if task == "kit":
                            self.assertIsInstance(env, RavensKittingV16TD3Env)
                            self.assertIn(expected_id, maniskill_env.gym.registry)
                            self.assertEqual(make.call_args.kwargs["shape_ids"], [15])
                            self.assertTrue(Path(make.call_args.kwargs["asset_root"]).is_dir())
                        else:
                            self.assertIs(type(env), maniskill_env.ManiSkillEnv)
                        self.assertFalse(env._use_human_render_main)
                        self.assertFalse(env._mask_side_image)
                        self.assertEqual(make.call_args.args, (expected_id,))
                        sensors = make.call_args.kwargs["sensor_configs"]
                        self.assertEqual((sensors["width"], sensors["height"]), (384, 384))
                        self.assertEqual(make.call_args.kwargs["sim_config"],
                                         {"sim_freq": 100, "control_freq": 10})
                        if task == "charger":
                            self.assertEqual(make.call_args.kwargs["charger_socket_yaw_half_range_deg"], 10.0)
                        setups.append(make.call_args)
                self.assertEqual(len(setups), 2)
                if len(setups) == 2:
                    self.assertEqual(setups[0], setups[1])

    def test_renderwrist_camera_routing_is_preserved(self):
        with patch.object(maniskill_env.gym, "make") as make:
            env = maniskill_env.ManiSkillEnv(
                env_id="PlugCharger-v1",
                policy_config_name=maniskill_env.CHARGER_RENDERWRIST_V1_CONFIG,
            )
        self.assertTrue(env._use_human_render_main)
        self.assertTrue(env._mask_side_image)
        self.assertIn("human_render_camera_configs", make.call_args.kwargs)

    def test_baseline_training_requires_explicit_recipes(self):
        for package in ("policy_decorator", "pld"):
            entry = importlib.import_module(f"baselines.{package}.run")
            for arguments in ([], ["--task-config", "task.json"], ["--method-config", "method.json"]):
                with self.subTest(package=package, arguments=arguments):
                    error = io.StringIO()
                    with contextlib.redirect_stderr(error), self.assertRaises(SystemExit) as exc:
                        entry.main(["train", *arguments])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("Specify --task-config and --method-config", error.getvalue())

    def test_baseline_checkpoint_preview_needs_no_training_recipe(self):
        for package in ("policy_decorator", "pld"):
            entry = importlib.import_module(f"baselines.{package}.run")
            evaluation = importlib.import_module(f"baselines.{package}.evaluation")
            with self.subTest(package=package), patch.object(
                evaluation, "read_checkpoint", return_value=(None, None, None, {"preview": True})
            ) as read, contextlib.redirect_stdout(io.StringIO()):
                entry.main(["eval", "--checkpoint", "model.pt", "--dry-run"])
            read.assert_called_once_with(Path("model.pt"))


if __name__ == "__main__":
    unittest.main()
