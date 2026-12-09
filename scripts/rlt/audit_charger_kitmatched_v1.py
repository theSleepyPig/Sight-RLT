"""Replay every saved KIT-range Charger demonstration before publication."""

import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

from openpi.rlt import charger_kitmatched_env as task
from scripts.rlt.augment_charger_v6_sidecam import CAMERA_ENV


def audit(dataset):
    import gymnasium as gym

    os.environ.update(
        {
            **CAMERA_ENV,
            "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_FOV": "0.45",
            "OPENPI_MANISKILL_CHARGER_PEG_COLOR": "0.02 0.02 0.02 1.0",
        }
    )
    task.register_env()
    dataset = Path(dataset)
    manifest = [json.loads(line) for line in (dataset / "meta/recovery_manifest.jsonl").read_text().splitlines()]
    initial = {}
    rows = []
    for item in manifest:
        ep, seed = item["episode_index"], item["env_seed"]
        table = pq.read_table(dataset / f"data/chunk-000/episode_{ep:06d}.parquet")
        states = np.asarray(table["state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
        if states.shape != (len(table), 9) or actions.shape != (len(table), 8):
            raise ValueError("Expected joint state9/action8")
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError("Nonfinite labels")
        first = {key: table[key][0].as_py()["bytes"] for key in ("image", "wrist_image", "side_image")}
        if seed in initial:
            old_state, old_images = initial[seed]
            if not np.array_equal(old_state, states[0]) or old_images != first:
                raise ValueError(f"seed{seed}: variant reset is not identical")
        else:
            initial[seed] = states[0].copy(), first
        env = gym.make(
            task.ENV_ID,
            robot_uids="panda_wristcam",
            obs_mode="rgb",
            control_mode="pd_joint_delta_pos",
            reward_mode="sparse",
            sim_backend="physx_cpu",
            sim_config={"sim_freq": 100, "control_freq": 10},
            sensor_configs={"shader_pack": "default", "width": 384, "height": 384},
            max_episode_steps=500,
            charger_clearance=0.001,
        )
        try:
            obs, _ = env.reset(seed=seed)
            qpos_error, rgb_error = 0.0, 0.0
            for frame, action in enumerate(actions):
                qpos = obs["agent"]["qpos"].cpu().numpy().reshape(-1)[:9]
                qpos_error = max(qpos_error, float(np.max(np.abs(qpos - states[frame]))))
                if frame in (0, len(table) // 2, len(table) - 1):
                    for key, camera in (
                        ("image", "base_camera"),
                        ("wrist_image", "hand_camera"),
                        ("side_image", "side_camera"),
                    ):
                        saved = np.asarray(Image.open(io.BytesIO(table[key][frame].as_py()["bytes"])))
                        actual = obs["sensor_data"][camera]["rgb"].cpu().numpy().reshape(384, 384, 3)
                        rgb_error = max(rgb_error, float(np.abs(saved.astype(float) - actual).mean()))
                obs, _, terminated, truncated, info = env.step(action)
                success = bool(info["success"].item())
                if bool(truncated.item()) or (bool(terminated.item()) and not success):
                    raise ValueError(f"seed{seed}/ep{ep}: premature replay termination")
            pose = env.unwrapped.goal_pose.sp.inv() * env.unwrapped.charger.pose.sp
            pos_error = float(np.max(np.abs(pose.p)))
            quat_error = float(np.linalg.norm(np.asarray(pose.q)[1:]))
            if not success or qpos_error > 1e-4 or rgb_error > 2 or pos_error > 0.0015 or quat_error > 0.01:
                raise ValueError(f"seed{seed}/ep{ep}: failed replay verification")
            rows.append(
                {
                    "episode_index": ep,
                    "env_seed": seed,
                    "variant_id": item["variant_id"],
                    "frames": len(table),
                    "success": success,
                    "max_qpos_error": qpos_error,
                    "sampled_max_rgb_mae": rgb_error,
                    "final_position_error_m": pos_error,
                    "final_quat_vector_error": quat_error,
                }
            )
        finally:
            env.close()
    report = {
        "complete": True,
        "same_seed_identical_initial_state_and_images": True,
        "episodes": len(rows),
        "frames": sum(row["frames"] for row in rows),
        "rows": rows,
    }
    (dataset / "meta/replay_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
