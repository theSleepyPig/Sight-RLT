"""V6 pedestal expert and independent joint-delta replay videos; no SFT data writes."""

import argparse
from datetime import UTC
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

from collect_lift_stable_v2_pilot import solve as solve_end_grasp
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np

from openpi.rlt.lift_peg_upright_pedestal_env import EDGE_MARGIN
from openpi.rlt.lift_peg_upright_pedestal_env import ENV_ID
from openpi.rlt.lift_peg_upright_pedestal_env import PEDESTAL_HEIGHT
from openpi.rlt.lift_peg_upright_pedestal_env import PEDESTAL_SIDE
from openpi.rlt.lift_peg_upright_pedestal_env import TASK_PROMPT
from openpi.rlt.lift_peg_upright_pedestal_env import register_lift_peg_upright_pedestal_env


def solve(env, seed):
    return solve_end_grasp(
        env,
        seed,
        transfer_yaw_search=True,
        grasp_symmetry_search=True,
        withdrawal_pose_search=True,
        scale_timing=True,
        support_height=PEDESTAL_HEIGHT,
    )


def scalar_metrics(base):
    return {key: value.detach().cpu().reshape(-1)[0].item() for key, value in base.get_info().items()}


def video_frame(obs):
    # Concatenation snapshots both reusable renderer tensors immediately.
    views = [obs["sensor_data"][name]["rgb"][0].detach().cpu().numpy() for name in ("base_camera", "hand_camera")]
    return np.concatenate(views, axis=1).copy()


class RecordActions(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.actions = []

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32).reshape(-1).copy())
        return self.env.step(action)


def main(*, env_id=ENV_ID, pedestal_side=PEDESTAL_SIDE, solver=solve, version="V6", extra_sources=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 1007])
    parser.add_argument("--output-root", type=Path, default=Path(f"data/smoke/lift_stable_{version.lower()}_pedestal"))
    parser.add_argument("--camera-size", type=int, default=384)
    parser.add_argument(
        "--state-only", action="store_true", help="Expert feasibility preflight, without videos/replay."
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("seeds must be nonnegative and unique")
    for key in list(os.environ):
        if "HAND_CAMERA" in key:
            del os.environ[key]
    os.environ["OPENPI_MANISKILL_CAMERA_SIZE"] = str(args.camera_size)
    register_lift_peg_upright_pedestal_env()
    output = args.output_root.resolve() / datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve()
    sources = [
        source,
        source.with_name("collect_lift_stable_v2_pilot.py"),
        source.parents[2] / "src/openpi/rlt/lift_peg_upright_pedestal_env.py",
        source.parents[2] / "src/openpi/rlt/lift_peg_upright_stable_env.py",
        *extra_sources,
    ]
    contract = {
        "env_id": env_id,
        "task": TASK_PROMPT,
        "seeds": args.seeds,
        "pedestal_side_m": pedestal_side,
        "expert_align_square_edges": version == "V7",
        "pedestal_height_m": PEDESTAL_HEIGHT,
        "footprint_edge_margin_m": EDGE_MARGIN,
        "xy_rule": "all_four_bottom_corners_inside_square",
        "height_target_m": PEDESTAL_HEIGHT + 0.12,
        "height_tolerance_m": 0.005,
        "support_force_z_min_N": 0.05,
        "upright_degrees": 5,
        "stable_steps": 20,
        "sim_freq": 100,
        "control_freq": 10,
        "max_steps": 500,
        "camera_size": args.camera_size,
        "robot_uids": "panda_wristcam",
        "sim_backend": "physx_cpu",
        "state_only": args.state_only,
        "goal_xy_bounds_m": [[-0.05, 0.05], [0.20, 0.40]],
        "expert_heights_m": {"transfer": 0.25, "hover": 0.175, "place": 0.1505},
        "source_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }
    (output / "args.json").write_text(json.dumps(contract, indent=2))
    kwargs = {
        "reward_mode": "sparse",
        "render_mode": "sensors",
        "sim_backend": "physx_cpu",
        "robot_uids": "panda_wristcam",
        "sim_config": {"sim_freq": 100, "control_freq": 10},
        "max_episode_steps": 500,
        "sensor_configs": {"width": args.camera_size, "height": args.camera_size},
    }
    results = []
    for seed in args.seeds:
        reference = RecordActions(gym.make(env_id, obs_mode="state", control_mode="pd_joint_pos", **kwargs))
        try:
            record = {"seed": seed, "reference": solver(reference, seed)}
            record["goal_xy_m"] = reference.unwrapped.goal_region.pose.p[0, :2].cpu().tolist()
            record["initial_peg_xy_m"] = record["reference"]["diagnostics"][0]["peg_xyz"][:2]
            actions = reference.actions
        finally:
            reference.close()
        record["success"] = record["reference"]["success"]
        if record["success"] and not args.state_only:
            replay = gym.make(env_id, obs_mode="rgb", control_mode="pd_joint_delta_pos", **kwargs)
            frames = []
            try:
                obs, _ = replay.reset(seed=seed)
                frames.append(video_frame(obs))
                np.testing.assert_allclose(
                    replay.unwrapped.goal_region.pose.p[0, :2].cpu().numpy(), record["goal_xy_m"], atol=1e-7, rtol=0
                )
                controller = replay.unwrapped.agent.controller.controllers["arm"]
                low, high = np.asarray(controller.config.lower), np.asarray(controller.config.upper)
                max_delta = 0.0
                for target in actions:
                    delta = target[:7] - replay.unwrapped.agent.robot.get_qpos()[0, :7].cpu().numpy()
                    max_delta = max(max_delta, float(np.abs(delta).max()))
                    if np.any(delta < low - 1e-6) or np.any(delta > high + 1e-6):
                        raise RuntimeError(f"seed{seed}: expert delta outside controller bounds; clipping forbidden")
                    action = np.r_[2 * (delta - low) / (high - low) - 1, target[7]]
                    obs, _, terminated, truncated, _ = replay.step(action.astype(np.float32))
                    frames.append(video_frame(obs))
                    if bool(terminated.any()) or bool(truncated.any()):
                        break
                record["replay_metrics"] = scalar_metrics(replay.unwrapped)
                record["success"] = record["replay_metrics"]["success"]
                record["max_arm_delta_rad"] = max_delta
                record["frames"] = len(frames)
                path = output / f"seed{seed:06d}_{'success' if record['success'] else 'failure'}.mp4"
                imageio.mimwrite(path, frames, fps=10)
                record["video"] = str(path)
            finally:
                replay.close()
        results.append(record)
        (output / "summary.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(record), flush=True)
    print(f"{version} pilot {sum(row['success'] for row in results)}/{len(results)}; output={output}", flush=True)
    if not all(row["success"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
