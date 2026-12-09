#!/usr/bin/env python3
"""Strict-seed, replay-verified nominal Lift Stable v4 LeRobot collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from collect_centeredpeg_lerobot_joint import _load_rlinf_collector
from collect_centeredpeg_lerobot_joint import _prepare_paths
import numpy as np


def parse_seeds(raw: str) -> list[int]:
    seeds = []
    for part in raw.split(","):
        bounds = part.strip().split("-")
        if len(bounds) == 1:
            seeds.append(int(bounds[0]))
        elif len(bounds) == 2:
            start, end = map(int, bounds)
            if end < start:
                raise ValueError("Seed range must be ascending")
            seeds.extend(range(start, end + 1))
        else:
            raise ValueError(f"Invalid seed range: {part}")
    if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be nonnegative and unique")
    return seeds


def validate_resume(saved: dict, contract: dict, dataset_episodes: int) -> None:
    if saved["contract"] != contract:
        raise ValueError("Resume contract differs; use a new dataset identity")
    completed = saved["completed_seeds"]
    if completed != contract["seeds"][: len(completed)] or len(completed) != dataset_episodes:
        raise ValueError("Dataset/manifest mismatch; refusing to skip or duplicate seeds")


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def snapshot_sensor_rgb(obs):
    """Camera tensors are reusable render buffers: snapshot them at every step."""
    copied = dict(obs)
    copied["sensor_data"] = {name: dict(sensor) for name, sensor in obs.get("sensor_data", {}).items()}
    for sensor in copied["sensor_data"].values():
        if "rgb" in sensor:
            rgb = sensor["rgb"]
            if hasattr(rgb, "detach"):
                rgb = rgb.detach().cpu().numpy()
            sensor["rgb"] = np.asarray(rgb).copy()
    return copied


def main(*, bench_10hz=False, pedestal_v7=False, pedestal_fix1=False, slow_once_threeview=False) -> None:
    if slow_once_threeview and not pedestal_fix1:
        raise ValueError("Slow-once three-view collection requires the V7 fix1 parent")
    if pedestal_fix1 and not pedestal_v7:
        raise ValueError("Pedestal fix1 requires the V7 environment")
    if pedestal_v7 and not bench_10hz:
        raise ValueError("V7 collection requires the bench-matched 10 Hz path")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-id",
        default="maniskill_lift_stable_v8_joint_1x100_10hz_slow_once_threeview"
        if slow_once_threeview
        else "maniskill_lift_stable_v7_joint_1x100_10hz_fix1"
        if pedestal_fix1
        else "maniskill_lift_stable_v7_joint_1x100_10hz"
        if pedestal_v7
        else "maniskill_lift_stable_v5_joint_1x100_10hz_fix2"
        if bench_10hz
        else "maniskill_lift_stable_v4_joint_1x100",
    )
    parser.add_argument("--env-seeds", default="7-106")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--video-seed-limit", type=int, default=3)
    parser.add_argument("--image-writer-processes", type=int, default=2)
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--grasp-symmetry-search",
        action="store_true",
        default=bench_10hz,
        help="DS1 fix1: score both nominal end-grasp chains",
    )
    parser.add_argument(
        "--withdrawal-pose-search",
        action="store_true",
        default=bench_10hz,
        help="DS1 fix2: reachable withdrawal pose fallback",
    )
    args = parser.parse_args()
    seeds = parse_seeds(args.env_seeds)
    if args.image_size < 32 or args.video_seed_limit < 0:
        parser.error("image-size must be >=32 and video-seed-limit must be nonnegative")

    collector_path = _prepare_paths()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from collect_lift_stable_v4_pilot import solve
    import gymnasium as gym
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    import numpy as np

    from openpi.rlt.lift_peg_upright_stable_env import V4_ENV_ID
    from openpi.rlt.lift_peg_upright_stable_env import V5_ENV_ID
    from openpi.rlt.lift_peg_upright_stable_env import register_lift_peg_upright_stable_env

    collector = _load_rlinf_collector(collector_path)
    if bench_10hz:
        original_extract = collector._extract_record  # noqa: SLF001
        collector._extract_record = lambda obs: original_extract(snapshot_sensor_rgb(obs))  # noqa: SLF001
        original_conversion = collector._convert_solver_action_to_joint_delta  # noqa: SLF001

        def checked_conversion(curr_qpos, solver_action, arm_delta_lower, arm_delta_upper):
            delta = solver_action[:7] - curr_qpos[:7]
            if np.any(delta < arm_delta_lower - 1e-6) or np.any(delta > arm_delta_upper + 1e-6):
                raise RuntimeError(f"Expert delta exceeds action bounds: {float(np.abs(delta).max())} rad")
            return original_conversion(curr_qpos, solver_action, arm_delta_lower, arm_delta_upper)

        collector._convert_solver_action_to_joint_delta = checked_conversion  # noqa: SLF001
    env_id = V5_ENV_ID if bench_10hz else V4_ENV_ID
    if pedestal_v7:
        from collect_lift_stable_v7_pilot import solve as solve_pedestal

        if pedestal_fix1:
            from collect_lift_stable_v7_fix1_pilot import solve as solve_pedestal

        from openpi.rlt.lift_peg_upright_pedestal_env import TASK_PROMPT
        from openpi.rlt.lift_peg_upright_pedestal_v7_env import ENV_ID as V7_ENV_ID
        from openpi.rlt.lift_peg_upright_pedestal_v7_env import register_lift_peg_upright_pedestal_v7_env

        env_id = V7_ENV_ID
        register_lift_peg_upright_pedestal_v7_env()
    if slow_once_threeview:
        from collect_lift_stable_v8_slow_once_pilot import solve as solve_pedestal

        from openpi.rlt.lift_peg_upright_pedestal_v8_env import ENV_ID as V8_ENV_ID
        from openpi.rlt.lift_peg_upright_pedestal_v8_env import register_lift_peg_upright_pedestal_v8_env

        env_id = V8_ENV_ID
        register_lift_peg_upright_pedestal_v8_env()

        def create_threeview_dataset(**kwargs):
            return LeRobotDataset.create(
                repo_id=kwargs["repo_id"],
                robot_type="panda",
                fps=kwargs["fps"],
                features={
                    **{
                        key: {"dtype": "image", "shape": kwargs["image_shape"], "names": ["height", "width", "channel"]}
                        for key in ("image", "wrist_image", "side_image")
                    },
                    "state": {"dtype": "float32", "shape": (9,), "names": ["state"]},
                    "actions": {"dtype": "float32", "shape": (8,), "names": ["actions"]},
                },
                image_writer_threads=kwargs["image_writer_threads"],
                image_writer_processes=kwargs["image_writer_processes"],
            )

        collector._create_dataset = create_threeview_dataset  # noqa: SLF001
        collector._make_video_frame = lambda frame: np.concatenate(  # noqa: SLF001
            [frame[key] for key in ("image", "wrist_image", "side_image")], axis=1
        )
    control_freq = 10 if bench_10hz else 20
    required_stable_steps = 2 * control_freq
    output = collector._resolve_output_path(args.repo_id)  # noqa: SLF001
    audit = Path(str(output) + "_collection")
    summary_path = audit / "summary.json"
    task = "pick up the peg, stand it upright in the small target circle, and release it"
    if pedestal_v7:
        task = TASK_PROMPT
    source_paths = [
        Path(__file__).resolve(),
        Path(__file__).with_name("collect_lift_stable_v2_pilot.py"),
        Path(__file__).with_name("collect_lift_stable_v4_pilot.py"),
        Path(__file__).parents[2] / "src/openpi/rlt/lift_peg_upright_stable_env.py",
        collector_path,
    ]
    if bench_10hz:
        source_paths.append(Path(__file__).with_name("collect_lift_stable_v5_lerobot_joint.py"))
    if pedestal_v7:
        source_paths.extend(
            [
                Path(__file__).with_name("collect_lift_stable_v7_lerobot_joint.py"),
                Path(__file__).with_name("collect_lift_stable_v7_pilot.py"),
                Path(__file__).parents[2] / "src/openpi/rlt/lift_peg_upright_pedestal_env.py",
                Path(__file__).parents[2] / "src/openpi/rlt/lift_peg_upright_pedestal_v7_env.py",
            ]
        )
    contract = {
        "recipe": (
            "lift_stable_v8_nominal_ds4_10hz_slow_once_threeview"
            if slow_once_threeview
            else "lift_stable_v7_nominal_ds3_10hz_fix1"
            if pedestal_fix1
            else "lift_stable_v7_nominal_ds3_10hz"
            if pedestal_v7
            else "lift_stable_v5_nominal_ds2_10hz_fix2"
            if bench_10hz
            else "lift_stable_v4_nominal_ds1_fix2"
            if args.withdrawal_pose_search
            else "lift_stable_v4_nominal_ds1_fix1"
            if args.grasp_symmetry_search
            else "lift_stable_v4_nominal_ds1"
        ),
        "env_id": env_id,
        "seeds": seeds,
        "trajectories_per_seed": 1,
        "injected_recovery": False,
        "grasp_symmetry_search": args.grasp_symmetry_search,
        "withdrawal_pose_search": args.withdrawal_pose_search,
        "image_size": args.image_size,
        "sim_backend": "physx_cpu",
        "sim_freq": 100,
        "control_freq": control_freq,
        "max_episode_steps": 500,
        "robot_uids": "panda_wristcam",
        "state_dim": 9,
        "action_dim": 8,
        "action_mode": "pd_joint_delta_pos_normalized",
        "goal_xy_bounds_m": [[-0.05, 0.05], [0.20, 0.40]],
        "required_stable_steps": required_stable_steps,
        "task": task,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
        "wrist_camera_environment": {key: value for key, value in sorted(os.environ.items()) if "HAND_CAMERA" in key},
    }
    if bench_10hz:
        contract.update(
            stable_seconds=2.0,
            expert_timing="waits_seconds_matched_to_ds1_fix2",
            joint_vel_limit=0.375,
            joint_acc_limit=0.75,
            reject_clipped_actions=True,
            per_step_rgb_snapshot=True,
            single_live_render_scene=True,
            action_horizon_seconds=1.0,
        )
    dataset = None
    if pedestal_v7:
        contract.update(
            pedestal_side_m=0.08,
            pedestal_height_m=0.03,
            footprint_edge_margin_m=0.001,
            xy_rule="all_four_bottom_corners_inside_square",
            height_target_m=0.15,
            height_tolerance_m=0.005,
            support_force_z_min_N=0.05,
            expert_align_square_edges=True,
            expert_transfer_chain_search=pedestal_fix1,
            expert_heights_m={"transfer": 0.25, "hover": 0.175, "place": 0.1505},
        )
    if pedestal_fix1:
        for name in ("collect_lift_stable_v7_fix1_pilot.py", "collect_lift_stable_v7_fix1_lerobot_joint.py"):
            path = Path(__file__).with_name(name)
            contract["source_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if slow_once_threeview:
        from openpi.rlt.lift_peg_upright_pedestal_v8_env import PLACEMENT_PHASE_SECONDS
        from openpi.rlt.lift_peg_upright_pedestal_v8_env import SIDE_EYE_FROM_TOP
        from openpi.rlt.lift_peg_upright_pedestal_v8_env import SIDE_FOV_DEGREES
        from openpi.rlt.lift_peg_upright_pedestal_v8_env import SIDE_TARGET_FROM_TOP

        contract.update(
            parent_env_id="LiftPegUprightStable-v7",
            image_keys=["image", "wrist_image", "side_image"],
            placement_phase_seconds=PLACEMENT_PHASE_SECONDS,
            alignment_passes=1,
            side_camera_eye_from_top=list(SIDE_EYE_FROM_TOP),
            side_camera_target_from_top=list(SIDE_TARGET_FROM_TOP),
            side_camera_fov_degrees=SIDE_FOV_DEGREES,
            shader_pack="default",
            reference_obs_mode="state_dict",
            collection_implementation="state_dict_reference_fix1",
        )
        for path in (
            Path(__file__).with_name("collect_lift_stable_v8_slow_once_pilot.py"),
            Path(__file__).with_name("collect_lift_stable_v8_slow_once_lerobot_joint.py"),
            Path(__file__).parents[2] / "src/openpi/rlt/lift_peg_upright_pedestal_v8_env.py",
        ):
            contract["source_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if args.resume:
        summary = json.loads(summary_path.read_text())
        if output.exists():
            dataset = LeRobotDataset(args.repo_id)
        validate_resume(summary, contract, dataset.meta.total_episodes if dataset is not None else 0)
        if dataset is not None:
            dataset.start_image_writer(args.image_writer_processes, args.image_writer_threads)
    else:
        if output.exists() or audit.exists():
            raise FileExistsError(f"Output already exists: {output}; use --resume or a new --repo-id")
        audit.mkdir(parents=True)
        summary = {"contract": contract, "completed_seeds": [], "episodes": [], "complete": False}
        write_json(summary_path, summary)
    write_json(audit / "args.json", {**vars(args), "contract": contract, "output": str(output)})
    if summary["complete"]:
        print(f"Already complete: {len(seeds)} episodes at {output}", flush=True)
        if dataset is not None:
            dataset.stop_image_writer()
        return

    register_lift_peg_upright_stable_env()
    env_kwargs = {
        "obs_mode": "rgb",
        "reward_mode": "sparse",
        "render_mode": "sensors",
        "sim_backend": "physx_cpu",
        "robot_uids": "panda_wristcam",
        "sim_config": {"sim_freq": 100, "control_freq": control_freq},
        "max_episode_steps": 500,
        "sensor_configs": {"width": args.image_size, "height": args.image_size},
    }
    if slow_once_threeview:
        env_kwargs["sensor_configs"]["shader_pack"] = "default"
    reference_env = None if bench_10hz else gym.make(env_id, control_mode="pd_joint_pos", **env_kwargs)
    replay_env = None
    try:
        if not bench_10hz:
            replay_env = gym.make(env_id, control_mode="pd_joint_delta_pos", **env_kwargs)
            lower, upper = collector._joint_delta_arm_bounds(replay_env)  # noqa: SLF001
        for seed in seeds[len(summary["completed_seeds"]) :]:
            attempt = {"seed": seed, "success": False}
            try:
                if bench_10hz:
                    reference_kwargs = dict(env_kwargs)
                    if slow_once_threeview:
                        reference_kwargs["obs_mode"] = "state_dict"
                    reference_env = gym.make(env_id, control_mode="pd_joint_pos", **reference_kwargs)

                def adapted_solve(env, seed, _attempt=attempt, **_kwargs):
                    if pedestal_v7:
                        result = solve_pedestal(env, seed)
                        result["goal_xy_m"] = env.unwrapped.goal_region.pose.p[0, :2].cpu().tolist()
                        result["initial_peg_xy_m"] = result["diagnostics"][0]["peg_xyz"][:2]
                    else:
                        result = solve(
                            env,
                            seed,
                            grasp_symmetry_search=args.grasp_symmetry_search,
                            withdrawal_pose_search=args.withdrawal_pose_search,
                            scale_timing=bench_10hz,
                        )
                    _attempt["reference"] = result
                    return result

                reference = collector._run_solver_reference(  # noqa: SLF001
                    env=reference_env,
                    solve=adapted_solve,
                    seed=seed,
                )
                if reference is None:
                    raise RuntimeError("Nominal expert failed; seed is not replaced")
                if bench_10hz:
                    reference_env.close()
                    reference_env = None
                    replay_env = gym.make(env_id, control_mode="pd_joint_delta_pos", **env_kwargs)
                    lower, upper = collector._joint_delta_arm_bounds(replay_env)  # noqa: SLF001
                replay = collector._replay_joint_delta_episode(  # noqa: SLF001
                    env=replay_env,
                    seed=seed,
                    reference_records=reference[0],
                    solver_actions=reference[1],
                    arm_delta_lower=lower,
                    arm_delta_upper=upper,
                )
                metrics = replay_env.unwrapped.evaluate()
                attempt["replay_metrics"] = {
                    key: collector._to_numpy(value).tolist()  # noqa: SLF001
                    for key, value in metrics.items()
                }
                goal_xy = replay_env.unwrapped.goal_region.pose.p[0, :2].cpu().tolist()
                if not np.allclose(goal_xy, attempt["reference"]["goal_xy_m"], rtol=0, atol=1e-7):
                    raise RuntimeError("Reference/replay goal mismatch")
                if replay is None or int(metrics["stable_steps"].item()) < required_stable_steps:
                    raise RuntimeError("Joint-delta replay failed; seed is not replaced")
                frames = collector._build_frames(  # noqa: SLF001
                    records=replay[0],
                    actions=replay[1],
                    task=task,
                    main_camera="base_camera",
                    wrist_camera="hand_camera",
                )
                if slow_once_threeview:
                    for frame, record in zip(frames, replay[0][:-1], strict=True):
                        side = collector._camera_image(record.obs, "side_camera")  # noqa: SLF001
                        if side is None or side.shape != frame["image"].shape:
                            raise ValueError("Missing or malformed synchronized side camera")
                        frame["side_image"] = side.copy()
                if dataset is None:
                    dataset = collector._create_dataset(  # noqa: SLF001
                        repo_id=args.repo_id,
                        image_shape=frames[0]["image"].shape,
                        wrist_image_shape=frames[0]["wrist_image"].shape,
                        fps=control_freq,
                        image_writer_threads=args.image_writer_threads,
                        image_writer_processes=args.image_writer_processes,
                    )
                episode_index = len(summary["completed_seeds"])
                for frame in frames:
                    dataset.add_frame(frame)
                dataset.save_episode()
                attempt.update(success=True, episode_index=episode_index, frames=len(frames), goal_xy_m=goal_xy)
                summary["completed_seeds"].append(seed)
                summary["episodes"].append(attempt)
                summary.pop("blocked_seed", None)
                summary["complete"] = summary["completed_seeds"] == seeds
                write_json(summary_path, summary)
                print(f"Accepted {episode_index + 1}/{len(seeds)}: seed={seed}, frames={len(frames)}", flush=True)
            except Exception as exc:
                attempt["error"] = f"{type(exc).__name__}: {exc}"
                summary.update(complete=False, blocked_seed=seed)
                write_json(summary_path, summary)
                raise
            finally:
                if bench_10hz:
                    for active_env in (reference_env, replay_env):
                        if active_env is not None:
                            active_env.close()
                    reference_env = replay_env = None
                with (audit / "attempts.jsonl").open("a") as stream:
                    stream.write(json.dumps(attempt) + "\n")
            # Videos are diagnostics, not a prerequisite for accepting a valid episode.
            if episode_index < args.video_seed_limit:
                collector._write_episode_video(  # noqa: SLF001
                    frames=frames,
                    video_dir=Path(str(output) + "_videos"),
                    episode_index=episode_index,
                    seed=seed,
                    fps=control_freq,
                )
        if dataset is None or dataset.meta.total_episodes != len(seeds):
            raise RuntimeError("Final dataset count does not match requested seeds")
    finally:
        if reference_env is not None:
            reference_env.close()
        if replay_env is not None:
            replay_env.close()
        if dataset is not None:
            dataset.stop_image_writer()
    print(f"Complete: {len(seeds)} replay-verified episodes at {output}; audit={audit}", flush=True)


if __name__ == "__main__":
    main()
