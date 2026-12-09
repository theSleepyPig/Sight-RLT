#!/usr/bin/env python3
"""Collect fixed PlugCharger scenes with two-view recovery100x4 demos.

This task profile reuses the CenteredPeg collector's replay-validated joint
conversion and env-seed grouping while swapping in the native PlugCharger env
and the socket-frame recovery expert.
"""

# ruff: noqa: E402, SLF001

from __future__ import annotations

import numbers
import os
from pathlib import Path
import sys

RLT_ROOT = Path(os.environ.get("RLT_ROOT", Path(__file__).resolve().parents[2])).resolve()
if str(RLT_ROOT) not in sys.path:
    sys.path.insert(0, str(RLT_ROOT))

from scripts.rlt import collect_centeredpeg_recovery_lerobot_joint as collector


def _configure_charger(upstream, _unused_widepeg_env) -> None:
    def register_charger_env() -> None:
        import mani_skill.envs  # noqa: F401

    upstream.ENV_ID = "PlugCharger-v1"
    upstream.CAMERA_ENV_ID = "PlugCharger-v1"
    upstream.CAMERA_ROBOT_UID = "panda_wristcam"
    upstream.MAIN_CAMERA_CANDIDATES = ("base_camera",)
    upstream.WRIST_CAMERA_CANDIDATES = ("hand_camera",)
    upstream.SOLVER_MODULE_CANDIDATES = (
        "mani_skill.examples.motionplanning.panda.solutions.plug_charger",
    )
    upstream._register_camera_collection_env = register_charger_env

    def build_charger_env(args, *, control_mode: str):
        """Build solver/replay envs with an explicitly recorded clearance."""

        import gymnasium as gym
        import mani_skill.envs  # noqa: F401

        upstream._register_camera_collection_env()
        sim_freq = max(args.sim_freq, args.control_freq * 8)
        sim_freq -= sim_freq % args.control_freq
        env_kwargs = {
            "id": upstream.CAMERA_ENV_ID,
            "obs_mode": "rgb",
            "control_mode": control_mode,
            "reward_mode": args.reward_mode,
            "render_mode": "rgb_array",
            "sim_backend": args.sim_backend,
            "sim_config": {"sim_freq": sim_freq, "control_freq": args.control_freq},
            "sensor_configs": {
                "shader_pack": args.shader_pack,
                "width": args.image_width,
                "height": args.image_height,
            },
            "max_episode_steps": args.max_episode_steps,
            "robot_uids": args.robot_uids or upstream.CAMERA_ROBOT_UID,
        }
        if args.charger_clearance is not None:
            env_kwargs["charger_clearance"] = args.charger_clearance
        return gym.make(**env_kwargs)

    upstream._build_env = build_charger_env

    # ManiSkill motion-planning stages use -1 as a failure sentinel.  The
    # shared collector's generic truthiness check otherwise sends those
    # obviously failed rollouts through an expensive joint-delta replay.
    generic_solver_success = upstream._solver_success

    def charger_solver_success(result) -> bool:
        if isinstance(result, numbers.Real) and result < 0:
            return False
        return generic_solver_success(result)

    upstream._solver_success = charger_solver_success


def main() -> None:
    # Make the two-view contract explicit even when the caller inherited old
    # side-camera environment variables from another experiment shell.
    os.environ["OPENPI_MANISKILL_SIDE_CAMERA"] = "0"
    os.environ["OPENPI_CHARGER_LOCK_OFFICIAL_GRASP"] = "0"
    collector.RECOVERY_MODULE = "scripts.rlt.charger_recovery_motionplan"
    collector.DEFAULT_REPO_ID = "maniskill_plugcharger_joint_recovery100x4"
    collector.DEFAULT_ENV_SEEDS = tuple(range(7, 107))
    collector.DEFAULT_VARIANT_IDS = (0, 10, 11, 12)
    collector.DEFAULT_VIDEO_VARIANT_IDS = (0, 10, 12)
    collector.DEFAULT_TASK = "insert the charger into the receptacle"
    collector.COLLECTOR_DESCRIPTION = (
        "Collect fixed-scene PlugCharger nominal + socket-frame recovery demonstrations."
    )
    collector.INTERLEAVE_SELECTION_AND_COLLECTION = True
    collector._configure_collector = _configure_charger
    collector.main()


if __name__ == "__main__":
    main()
