#!/usr/bin/env python3
"""Collect strict 1.5 mm RavensKitting recovery100x4 LeRobot data.

This collector is deliberately separate from the completed 1 mm/1x100 data
contract. Each reset seed contributes one nominal episode, one alternate-grasp
episode, one yaw-recovery segment, and one contact/backoff recovery segment.
"""

# The upstream LeRobot adapter intentionally has no public library API. This
# task-local collector reuses the same private conversion and writer helpers as
# the existing Kit adapter to keep the saved schema/action scaling identical.
# ruff: noqa: SLF001

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np

RLT_ROOT = Path(os.environ.get("RLT_ROOT", Path(__file__).resolve().parents[2])).resolve()
if str(RLT_ROOT) not in sys.path:
    sys.path.insert(0, str(RLT_ROOT))

from scripts.rlt import collect_ravens_kitting_lerobot_joint as base_collector  # noqa: E402
from scripts.rlt import collect_ravens_kitting_pilot as expert  # noqa: E402

LOG = logging.getLogger("collect_ravens_kitting_recovery_lerobot_joint")

DEFAULT_REPO_ID = "maniskill_ravens_kitting_lshape_c1p5mm_depth20_recovery100x4"
DEFAULT_ENV_SEEDS = tuple(range(7, 107))
RECOVERY_VARIANTS = tuple(range(4))
RAVENS_CLEARANCE_M = 0.0015
MIN_TERMINAL_OPEN_FRAMES = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--env-seeds",
        type=base_collector._parse_env_seeds,
        default=DEFAULT_ENV_SEEDS,
        help="Strict fixed environment seeds (default: 7-106).",
    )
    parser.add_argument("--shape-id", type=int, default=base_collector.DEFAULT_SHAPE_ID)
    parser.add_argument("--asset-root", type=Path, default=RLT_ROOT / "assets" / "ravens_kitting")
    parser.add_argument("--max-route-attempts", type=int, default=56)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--task", default=base_collector.DEFAULT_TASK)
    parser.add_argument("--main-camera", default="base_camera")
    parser.add_argument("--wrist-camera", default="hand_camera")
    parser.add_argument("--image-width", type=int, default=384)
    parser.add_argument("--image-height", type=int, default=384)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--control-freq", type=int, default=10)
    parser.add_argument("--sim-freq", type=int, default=100)
    parser.add_argument("--sim-backend", default="physx_cpu")
    parser.add_argument("--shader-pack", default="default")
    parser.add_argument("--reward-mode", default="sparse")
    parser.add_argument("--max-episode-steps", type=int, default=950)
    parser.add_argument("--solver-control-mode", default="pd_joint_pos")
    parser.add_argument("--target-control-mode", default="pd_joint_delta_pos")
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--image-writer-processes", type=int, default=4)
    parser.add_argument("--save-videos", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video-dir", default="")
    parser.add_argument(
        "--video-seed-limit",
        type=int,
        default=0,
        help="Save all four videos for the first N seeds; 0 saves every seed.",
    )
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if args.shape_id != base_collector.DEFAULT_SHAPE_ID:
        parser.error(f"This contract is fixed to L-shape ID {base_collector.DEFAULT_SHAPE_ID}")
    if args.max_route_attempts <= 0:
        parser.error("--max-route-attempts must be positive")
    if args.control_freq <= 0 or args.sim_freq < args.control_freq or args.sim_freq % args.control_freq:
        parser.error("sim-freq must be a positive multiple of control-freq")
    if args.max_episode_steps <= 0:
        parser.error("--max-episode-steps must be positive")
    if args.video_seed_limit < 0:
        parser.error("--video-seed-limit must be non-negative")
    if args.solver_control_mode != "pd_joint_pos":
        parser.error("The Kit expert requires --solver-control-mode=pd_joint_pos")
    if args.target_control_mode != "pd_joint_delta_pos":
        parser.error("The saved contract requires --target-control-mode=pd_joint_delta_pos")
    args.asset_root = args.asset_root.resolve()
    if not (args.asset_root / "manifest.json").is_file():
        parser.error(f"Ravens asset manifest is missing: {args.asset_root / 'manifest.json'}")
    return args


def _build_env(args: argparse.Namespace, *, control_mode: str):
    import gymnasium as gym

    from openpi.rlt import ravens_kitting_env

    ravens_kitting_env.register_ravens_kitting_env()
    return gym.make(
        ravens_kitting_env.ENV_ID,
        obs_mode="rgb",
        control_mode=control_mode,
        reward_mode=args.reward_mode,
        render_mode=None,
        sim_backend=args.sim_backend,
        sim_config={"sim_freq": args.sim_freq, "control_freq": args.control_freq},
        sensor_configs={
            "shader_pack": args.shader_pack,
            "width": args.image_width,
            "height": args.image_height,
        },
        max_episode_steps=args.max_episode_steps,
        robot_uids="panda_wristcam",
        asset_root=str(args.asset_root),
        shape_ids=[args.shape_id],
        ravens_clearance=RAVENS_CLEARANCE_M,
    )


def _terminal_run_length(actions: list[np.ndarray], value: float) -> int:
    count = 0
    for action in reversed(actions):
        if not np.isclose(float(np.asarray(action).reshape(-1)[-1]), value):
            break
        count += 1
    return count


def _replay_complete_reference(
    *,
    collector: Any,
    env: Any,
    seed: int,
    solver_actions: list[np.ndarray],
    arm_delta_lower: np.ndarray,
    arm_delta_upper: np.ndarray,
) -> tuple[list[Any], list[np.ndarray], dict[str, Any]] | None:
    """Replay every expert action, including the post-success open/retreat tail."""
    obs, _ = env.reset(seed=seed)
    records = [collector._extract_record(obs)]
    actions: list[np.ndarray] = []
    success_first_step: int | None = None
    final_info: dict[str, Any] = {}

    for step_idx, solver_action in enumerate(solver_actions):
        action = collector._convert_solver_action_to_joint_delta(
            records[-1].qpos,
            solver_action,
            arm_delta_lower,
            arm_delta_upper,
        )
        obs, _reward, _terminated, truncated, info = env.step(action)
        final_info = info
        actions.append(action.astype(np.float32))
        records.append(collector._extract_record(obs))
        if success_first_step is None and collector._bool_scalar(info.get("success", False)):
            success_first_step = step_idx
        if collector._bool_scalar(truncated):
            LOG.info("Rejecting seed %d: complete replay reached TimeLimit", seed)
            return None

    if success_first_step is None or not collector._bool_scalar(final_info.get("success", False)):
        LOG.info("Rejecting seed %d: complete replay did not remain successful", seed)
        return None
    terminal_open_frames = _terminal_run_length(actions, 1.0)
    if terminal_open_frames < MIN_TERMINAL_OPEN_FRAMES:
        LOG.info(
            "Rejecting seed %d: terminal open tail has %d frames, expected at least %d",
            seed,
            terminal_open_frames,
            MIN_TERMINAL_OPEN_FRAMES,
        )
        return None
    diagnostics = {
        "success_first_step": success_first_step,
        "full_replay_frames": len(actions),
        "terminal_open_frames": terminal_open_frames,
    }
    return records, actions, diagnostics


def _intended_pairs(env_seeds: tuple[int, ...]) -> list[tuple[int, int]]:
    return [(int(seed), variant) for seed in env_seeds for variant in RECOVERY_VARIANTS]


def _expert_route_candidates(
    *,
    max_route_attempts: int,
    recovery_spec: dict[str, Any],
    nominal_expert_route_attempt: int | None,
) -> tuple[int, ...]:
    """Return unique routes and require a genuinely different alternate grasp point."""
    offset = int(recovery_spec["grasp_route_offset"])
    routes = tuple(range(max_route_attempts))
    ordered = routes[offset:] + routes[:offset]
    if int(recovery_spec["variant_id"]) != 1:
        return ordered
    if nominal_expert_route_attempt is None:
        raise RuntimeError("alternate_grasp requires the accepted nominal expert route")
    nominal_fraction = expert._route_variant(nominal_expert_route_attempt)["grasp_long_axis_fraction"]
    return tuple(
        route
        for route in ordered
        if expert._route_variant(route)["grasp_long_axis_fraction"] != nominal_fraction
    )


def _resume_dataset(
    args: argparse.Namespace,
    *,
    output_path: Path,
) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]], str, str]:
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    summary_path = output_path / "meta" / "ravens_recovery_collection_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Cannot resume without {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected = {
        "repo_id": args.repo_id,
        "task": args.task,
        "shape_id": args.shape_id,
        "requested_environment_seeds": list(args.env_seeds),
        "recovery_variants": list(RECOVERY_VARIANTS),
        "trajectories_per_seed": 4,
        "clearance_m": RAVENS_CLEARANCE_M,
        "sim_freq": args.sim_freq,
        "control_freq": args.control_freq,
        "image_size": [args.image_height, args.image_width],
    }
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError(f"Cannot resume: summary {key}={summary.get(key)!r}, expected {value!r}")
    accepted = list(summary.get("accepted", []))
    completed_pairs = [(int(row["env_seed"]), int(row["recovery_variant"])) for row in accepted]
    intended = _intended_pairs(args.env_seeds)
    if completed_pairs != intended[: len(completed_pairs)]:
        raise ValueError("Cannot resume: accepted seed/variant rows are not a strict prefix")
    dataset = LeRobotDataset(repo_id=args.repo_id)
    if dataset.meta.total_episodes != len(accepted):
        raise ValueError("Cannot resume: LeRobot episode count does not match accepted rows")
    dataset.start_image_writer(args.image_writer_processes, args.image_writer_threads)
    return (
        dataset,
        accepted,
        list(summary.get("attempts", [])),
        str(summary.get("main_camera", "")),
        str(summary.get("wrist_camera", "")),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    collector = base_collector._load_upstream_collector()
    output_path = collector._resolve_output_path(args.repo_id)
    video_dir = collector._video_output_dir(args.repo_id, args.video_dir)
    if output_path.exists():
        if args.overwrite:
            shutil.rmtree(output_path)
        elif not args.resume:
            raise FileExistsError(f"Dataset exists at {output_path}; pass --resume or --overwrite")
    elif args.resume:
        raise FileNotFoundError(f"Cannot resume missing dataset: {output_path}")
    if video_dir.exists():
        if args.overwrite:
            shutil.rmtree(video_dir)
        elif args.save_videos and not args.resume:
            raise FileExistsError(f"Video directory exists at {video_dir}; pass --resume or --overwrite")

    solver_env = _build_env(args, control_mode=args.solver_control_mode)
    replay_env = _build_env(args, control_mode=args.target_control_mode)
    arm_delta_lower, arm_delta_upper = collector._joint_delta_arm_bounds(replay_env)
    dataset = None
    accepted_rows: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []
    main_camera = ""
    wrist_camera = ""
    if args.resume:
        dataset, accepted_rows, attempt_rows, main_camera, wrist_camera = _resume_dataset(args, output_path=output_path)
    intended_pairs = _intended_pairs(args.env_seeds)
    blocked_pair: tuple[int, int] | None = None
    summary_path = output_path / "meta" / "ravens_recovery_collection_summary.json"
    manifest_path = output_path / "meta" / "ravens_recovery_collection_manifest.jsonl"

    def write_summary(*, complete: bool) -> None:
        completed_seeds = [
            seed
            for seed in args.env_seeds
            if all(
                any(r["env_seed"] == seed and r["recovery_variant"] == v for r in accepted_rows)
                for v in RECOVERY_VARIANTS
            )
        ]
        base_collector._write_json(
            summary_path,
            {
                "complete": complete,
                "repo_id": args.repo_id,
                "task": args.task,
                "shape_id": args.shape_id,
                "clearance_m": RAVENS_CLEARANCE_M,
                "requested_environment_seeds": list(args.env_seeds),
                "completed_environment_seeds": completed_seeds,
                "blocked_seed_variant": list(blocked_pair) if blocked_pair is not None else None,
                "recovery_variants": list(RECOVERY_VARIANTS),
                "recovery_variant_names": list(expert.RECOVERY_VARIANT_NAMES),
                "trajectories_per_seed": 4,
                "total_episodes": len(accepted_rows),
                "max_route_attempts_per_variant": args.max_route_attempts,
                "full_post_success_tail": True,
                "minimum_terminal_open_frames": MIN_TERMINAL_OPEN_FRAMES,
                "solver_control_mode": args.solver_control_mode,
                "target_control_mode": args.target_control_mode,
                "sim_freq": args.sim_freq,
                "control_freq": args.control_freq,
                "image_size": [args.image_height, args.image_width],
                "main_camera": main_camera,
                "wrist_camera": wrist_camera,
                "accepted": accepted_rows,
                "attempts": attempt_rows,
            },
        )

    try:
        for pair_index, (env_seed, recovery_variant) in enumerate(intended_pairs):
            if pair_index < len(accepted_rows):
                continue
            pair_accepted = False
            recovery_spec = expert.recovery_variant_spec(env_seed, recovery_variant)
            nominal_row = next(
                (
                    row
                    for row in reversed(accepted_rows)
                    if row["env_seed"] == env_seed and row["recovery_variant"] == 0
                ),
                None,
            )
            expert_route_candidates = _expert_route_candidates(
                max_route_attempts=args.max_route_attempts,
                recovery_spec=recovery_spec,
                nominal_expert_route_attempt=(
                    int(nominal_row["expert_route_attempt"]) if nominal_row is not None else None
                ),
            )
            for route_attempt, expert_route_attempt in enumerate(expert_route_candidates):
                LOG.info(
                    "Kit env_seed=%d variant=%d(%s) route=%d/%d",
                    env_seed,
                    recovery_variant,
                    recovery_spec["variant_name"],
                    route_attempt,
                    len(expert_route_candidates) - 1,
                )
                result_box: dict[str, Any] = {}

                def solve_route(
                    env,
                    *,
                    seed=None,
                    debug=False,
                    vis=False,
                    _env_seed=env_seed,
                    _expert_route_attempt=expert_route_attempt,
                    _recovery_variant=recovery_variant,
                    _result_box=result_box,
                ):
                    del debug, vis
                    result = expert.solve_one(
                        env,
                        seed=_env_seed if seed is None else int(seed),
                        shape_id=args.shape_id,
                        route_attempt=_expert_route_attempt,
                        recovery_variant=_recovery_variant,
                    )
                    _result_box["result"] = result
                    return result

                try:
                    reference = collector._run_solver_reference(env=solver_env, solve=solve_route, seed=env_seed)
                except Exception as exc:
                    reference = None
                    result_box["exception"] = f"{type(exc).__name__}: {exc}"
                result = result_box.get("result", {})
                attempt_row = {
                    "env_seed": env_seed,
                    "recovery_variant": recovery_variant,
                    "recovery_variant_name": recovery_spec["variant_name"],
                    "route_attempt": route_attempt,
                    "expert_route_attempt": expert_route_attempt,
                    "reference_success": reference is not None,
                    "replay_success": False,
                    "reference_failure_stage": result.get("failure_stage"),
                    "reference_error": result.get("error", result_box.get("exception")),
                    "reference_metrics": result.get("metrics"),
                    "reference_diagnostics": result.get("grasp_diagnostics"),
                    "reference_elapsed_steps": result.get("elapsed_steps"),
                }
                attempt_rows.append(attempt_row)
                if reference is None:
                    continue
                _reference_records, solver_actions = reference
                replay = _replay_complete_reference(
                    collector=collector,
                    env=replay_env,
                    seed=env_seed,
                    solver_actions=solver_actions,
                    arm_delta_lower=arm_delta_lower,
                    arm_delta_upper=arm_delta_upper,
                )
                if replay is None:
                    continue
                replay_records, replay_actions, replay_diagnostics = replay
                attempt_row["replay_success"] = True
                training_start_step = int((result.get("grasp_diagnostics") or {}).get("training_start_step", 0))
                if not 0 <= training_start_step < len(replay_actions):
                    raise RuntimeError(f"Invalid training_start_step={training_start_step}")
                training_records = replay_records[training_start_step:]
                training_actions = replay_actions[training_start_step:]

                if not main_camera:
                    main_camera = collector._select_camera(
                        training_records[0].obs,
                        args.main_camera,
                        collector.MAIN_CAMERA_CANDIDATES,
                        "main",
                    )
                    wrist_camera = collector._select_camera(
                        training_records[0].obs,
                        args.wrist_camera,
                        collector.WRIST_CAMERA_CANDIDATES,
                        "wrist",
                    )
                frames = collector._build_frames(
                    records=training_records,
                    actions=training_actions,
                    task=args.task,
                    main_camera=main_camera,
                    wrist_camera=wrist_camera,
                )
                if dataset is None:
                    dataset = collector._create_dataset(
                        repo_id=args.repo_id,
                        image_shape=tuple(frames[0]["image"].shape),
                        wrist_image_shape=tuple(frames[0]["wrist_image"].shape),
                        fps=args.fps,
                        image_writer_threads=args.image_writer_threads,
                        image_writer_processes=args.image_writer_processes,
                    )
                for frame in frames:
                    dataset.add_frame(frame)
                dataset.save_episode()

                video_path = None
                seed_index = list(args.env_seeds).index(env_seed)
                if base_collector._should_save_video(args, seed_index):
                    collector._write_episode_video(
                        frames,
                        video_dir=video_dir,
                        episode_index=len(accepted_rows),
                        seed=env_seed,
                        fps=args.fps,
                    )
                    video_path = video_dir / f"episode_{len(accepted_rows):06d}_seed_{env_seed:06d}.mp4"
                accepted_row = {
                    "episode_index": len(accepted_rows),
                    "env_seed": env_seed,
                    "recovery_variant": recovery_variant,
                    "recovery_variant_name": recovery_spec["variant_name"],
                    "route_attempt": route_attempt,
                    "expert_route_attempt": expert_route_attempt,
                    "training_start_step": training_start_step,
                    "num_frames": len(frames),
                    "video_path": str(video_path) if video_path is not None else None,
                    "reference_metrics": result.get("metrics"),
                    **replay_diagnostics,
                }
                accepted_rows.append(accepted_row)
                base_collector._append_jsonl(manifest_path, accepted_row)
                write_summary(complete=False)
                LOG.info(
                    "Saved episode=%d seed=%d variant=%d frames=%d full_replay=%d open_tail=%d",
                    len(accepted_rows) - 1,
                    env_seed,
                    recovery_variant,
                    len(frames),
                    replay_diagnostics["full_replay_frames"],
                    replay_diagnostics["terminal_open_frames"],
                )
                pair_accepted = True
                break

            if not pair_accepted:
                blocked_pair = (env_seed, recovery_variant)
                write_summary(complete=False)
                raise RuntimeError(
                    f"Fixed Kit seed={env_seed} variant={recovery_variant} exhausted "
                    f"{len(expert_route_candidates)} routes; refusing to skip or substitute it"
                )

        write_summary(complete=True)
        LOG.info("Saved complete Kit recovery100x4 dataset to %s", output_path)
    finally:
        if dataset is not None and getattr(dataset, "image_writer", None) is not None:
            dataset.image_writer.wait_until_done()
        solver_env.close()
        replay_env.close()


if __name__ == "__main__":
    main()
