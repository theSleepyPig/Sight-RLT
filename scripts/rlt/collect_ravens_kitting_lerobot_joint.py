#!/usr/bin/env python3
"""Collect replay-verified RavensKitting 1xN demonstrations as LeRobot data.

This is an independent adapter for ``RavensKitting-v1``. It reuses RLinf's
tested Panda joint-position to normalized joint-delta conversion and LeRobot
writer, without changing the Peg, PlugCharger, or other task collectors.
"""

# The upstream collector intentionally exposes no public adapter API. Reusing
# its tested private conversion/writer helpers keeps this dataset byte-compatible
# with the existing RLT ManiSkill joint datasets.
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

from scripts.rlt import collect_centeredpeg_lerobot_joint as upstream_adapter  # noqa: E402
from scripts.rlt import collect_ravens_kitting_pilot as expert  # noqa: E402

LOG = logging.getLogger("collect_ravens_kitting_lerobot_joint")

DEFAULT_REPO_ID = "maniskill_ravens_kitting_lshape_c1mm_depth20_1x100"
DEFAULT_ENV_SEEDS = tuple(range(7, 107))
DEFAULT_TASK = "pick up the L-shaped piece and place it completely into the matching slot"
DEFAULT_SHAPE_ID = 15


def _short_error(value: object, *, limit: int = 240) -> str | None:
    """Keep terminal retries concise; the complete diagnostics remain in metadata."""
    if value is None:
        return None
    text = str(value)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}..."


def _parse_env_seeds(raw: str) -> tuple[int, ...]:
    """Parse comma-separated integers and inclusive ranges such as ``7-10,20``."""
    seeds: list[int] = []
    for raw_token in raw.split(","):
        token = raw_token.strip()
        if not token:
            continue
        if "-" in token:
            start_raw, end_raw = token.split("-", 1)
            start, end = int(start_raw), int(end_raw)
            if end < start:
                raise argparse.ArgumentTypeError(f"Descending seed range is invalid: {token}")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(token))
    if not seeds:
        raise argparse.ArgumentTypeError("At least one environment seed is required")
    if len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("Environment seeds must be unique")
    return tuple(seeds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument(
        "--env-seeds",
        type=_parse_env_seeds,
        default=DEFAULT_ENV_SEEDS,
        help="Strict fixed environment seeds (default: 7-106).",
    )
    parser.add_argument("--shape-id", type=int, default=DEFAULT_SHAPE_ID)
    parser.add_argument("--asset-root", type=Path, default=RLT_ROOT / "assets" / "ravens_kitting")
    parser.add_argument("--max-route-attempts", type=int, default=56)
    parser.add_argument(
        "--motion-profile",
        choices=(
            "legacy", "lowalign_drop_v1", "lowalign_release_v2", "rim_only_release_v4",
            "rim_release_4mm_v5", "rim_release_1mm_capped_v6", "rim_release_2mm_capped_v7",
            "mouth_align6_release1_v8", "mouth_align8_release1_v9", "mouth_align8_loose_release1_v10",
            "mouth_align8_gate1p5_release1_v11",
        ),
        default="legacy",
    )
    parser.add_argument("--same-side-only", action="store_true")
    parser.add_argument("--full-tail", action="store_true")
    parser.add_argument("--ravens-clearance-m", type=float, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append after the strict completed-seed prefix in an incomplete Kit dataset.",
    )
    parser.add_argument("--task", default=DEFAULT_TASK)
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
    parser.add_argument(
        "--save-videos",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write a labelled base+wrist MP4 beside the LeRobot repository.",
    )
    parser.add_argument("--video-dir", default="")
    parser.add_argument(
        "--video-seed-limit",
        type=int,
        default=0,
        help="Save videos for the first N seeds; 0 saves every accepted seed.",
    )
    args = parser.parse_args()
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if args.shape_id != DEFAULT_SHAPE_ID:
        parser.error(f"The 1x100 contract is fixed to L-shape ID {DEFAULT_SHAPE_ID}")
    if args.max_route_attempts <= 0:
        parser.error("--max-route-attempts must be positive")
    if args.ravens_clearance_m is not None and (
        not np.isfinite(args.ravens_clearance_m) or args.ravens_clearance_m <= 0
    ):
        parser.error("--ravens-clearance-m must be positive and finite")
    if args.control_freq <= 0 or args.sim_freq < args.control_freq:
        parser.error("Simulation/control frequencies must be positive and sim-freq >= control-freq")
    if args.sim_freq % args.control_freq:
        parser.error("--sim-freq must be divisible by --control-freq")
    if args.max_episode_steps <= 0:
        parser.error("--max-episode-steps must be positive")
    if args.video_seed_limit < 0:
        parser.error("--video-seed-limit must be non-negative")
    if args.solver_control_mode != "pd_joint_pos":
        parser.error("The Kit expert requires --solver-control-mode=pd_joint_pos")
    if args.target_control_mode != "pd_joint_delta_pos":
        parser.error("The training contract requires --target-control-mode=pd_joint_delta_pos")
    args.asset_root = args.asset_root.resolve()
    if not (args.asset_root / "manifest.json").is_file():
        parser.error(f"Ravens asset manifest is missing: {args.asset_root / 'manifest.json'}")
    return args


def _load_upstream_collector():
    collector_path = upstream_adapter._prepare_paths()
    collector = upstream_adapter._load_rlinf_collector(collector_path)
    collector.MAIN_CAMERA_CANDIDATES = ("base_camera",)
    collector.WRIST_CAMERA_CANDIDATES = ("hand_camera",)
    return collector


def _build_env(args: argparse.Namespace, *, control_mode: str):
    import gymnasium as gym

    from openpi.rlt import ravens_kitting_env

    ravens_kitting_env.register_ravens_kitting_env()
    env_kwargs = {
        "obs_mode": "rgb",
        "control_mode": control_mode,
        "reward_mode": args.reward_mode,
        "render_mode": None,
        "sim_backend": args.sim_backend,
        "sim_config": {"sim_freq": args.sim_freq, "control_freq": args.control_freq},
        "sensor_configs": {
            "shader_pack": args.shader_pack,
            "width": args.image_width,
            "height": args.image_height,
        },
        "max_episode_steps": args.max_episode_steps,
        "robot_uids": "panda_wristcam",
        "asset_root": str(args.asset_root),
        "shape_ids": [args.shape_id],
    }
    if args.ravens_clearance_m is not None:
        env_kwargs["ravens_clearance"] = args.ravens_clearance_m
    return gym.make(ravens_kitting_env.ENV_ID, **env_kwargs)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating | np.integer):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonable(payload), sort_keys=True) + "\n")


def _should_save_video(args: argparse.Namespace, seed_index: int) -> bool:
    return args.save_videos and (args.video_seed_limit == 0 or seed_index < args.video_seed_limit)


def _resume_dataset(
    args: argparse.Namespace,
    *,
    output_path: Path,
) -> tuple[Any, list[int], list[dict[str, Any]], list[dict[str, Any]], str, str]:
    """Load and validate an interrupted strict-prefix LeRobot collection."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    summary_path = output_path / "meta" / "ravens_collection_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Cannot resume without {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_contract = {
        "repo_id": args.repo_id,
        "task": args.task,
        "shape_id": args.shape_id,
        "requested_environment_seeds": list(args.env_seeds),
        "solver_control_mode": args.solver_control_mode,
        "target_control_mode": args.target_control_mode,
        "sim_freq": args.sim_freq,
        "control_freq": args.control_freq,
        "image_size": [args.image_height, args.image_width],
    }
    for key, expected in expected_contract.items():
        if summary.get(key) != expected:
            raise ValueError(
                f"Cannot resume: summary {key}={summary.get(key)!r}, expected {expected!r}"
            )
    for key, expected, legacy_default in (
        ("motion_profile", args.motion_profile, "legacy"),
        ("same_side_only", args.same_side_only, False),
        ("full_tail", args.full_tail, False),
        ("ravens_clearance_m", args.ravens_clearance_m, None),
    ):
        if summary.get(key, legacy_default) != expected:
            raise ValueError(
                f"Cannot resume: summary {key}={summary.get(key, legacy_default)!r}, expected {expected!r}"
            )

    completed_seeds = [int(seed) for seed in summary.get("completed_environment_seeds", [])]
    expected_prefix = list(args.env_seeds[: len(completed_seeds)])
    if completed_seeds != expected_prefix:
        raise ValueError(
            "Cannot resume a non-prefix seed set: "
            f"completed={completed_seeds}, expected_prefix={expected_prefix}"
        )
    accepted_rows = list(summary.get("accepted", []))
    attempt_rows = list(summary.get("attempts", []))
    if len(accepted_rows) != len(completed_seeds):
        raise ValueError("Cannot resume: accepted rows do not match completed seeds")

    dataset = LeRobotDataset(repo_id=args.repo_id)
    if dataset.meta.total_episodes != len(completed_seeds):
        raise ValueError(
            "Cannot resume: LeRobot episode count does not match summary: "
            f"{dataset.meta.total_episodes} != {len(completed_seeds)}"
        )
    expected_features = {
        "image": [args.image_height, args.image_width, 3],
        "wrist_image": [args.image_height, args.image_width, 3],
        "state": [9],
        "actions": [8],
    }
    for key, expected_shape in expected_features.items():
        if list(dataset.features[key]["shape"]) != expected_shape:
            raise ValueError(
                f"Cannot resume: feature {key} shape={dataset.features[key]['shape']}, "
                f"expected {expected_shape}"
            )
    dataset.start_image_writer(args.image_writer_processes, args.image_writer_threads)
    LOG.info(
        "Resuming Kit dataset at episode=%d after env_seed=%s",
        len(completed_seeds),
        completed_seeds[-1] if completed_seeds else None,
    )
    return (
        dataset,
        completed_seeds,
        accepted_rows,
        attempt_rows,
        str(summary.get("main_camera", "")),
        str(summary.get("wrist_camera", "")),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    collector = _load_upstream_collector()
    output_path = collector._resolve_output_path(args.repo_id)
    video_dir = collector._video_output_dir(args.repo_id, args.video_dir)
    if output_path.exists():
        if args.overwrite:
            LOG.info("Removing existing Kit dataset at %s", output_path)
            shutil.rmtree(output_path)
        elif not args.resume:
            raise FileExistsError(
                f"Dataset already exists at {output_path}; pass --resume or --overwrite"
            )
    elif args.resume:
        raise FileNotFoundError(f"Cannot resume missing dataset: {output_path}")
    if video_dir.exists():
        if args.overwrite:
            shutil.rmtree(video_dir)
        elif args.save_videos and not args.resume:
            raise FileExistsError(
                f"Video directory already exists at {video_dir}; pass --resume or --overwrite"
            )

    solver_env = _build_env(args, control_mode=args.solver_control_mode)
    replay_env = _build_env(args, control_mode=args.target_control_mode)
    arm_delta_lower, arm_delta_upper = collector._joint_delta_arm_bounds(replay_env)
    dataset = None
    selected_main_camera = ""
    selected_wrist_camera = ""
    completed_seeds: list[int] = []
    accepted_rows: list[dict[str, Any]] = []
    attempt_rows: list[dict[str, Any]] = []
    if args.resume:
        (
            dataset,
            completed_seeds,
            accepted_rows,
            attempt_rows,
            selected_main_camera,
            selected_wrist_camera,
        ) = _resume_dataset(args, output_path=output_path)
    blocked_seed: int | None = None
    summary_path = output_path / "meta" / "ravens_collection_summary.json"
    manifest_path = output_path / "meta" / "ravens_collection_manifest.jsonl"

    def write_summary(*, complete: bool) -> None:
        _write_json(
            summary_path,
            {
                "complete": complete,
                "repo_id": args.repo_id,
                "task": args.task,
                "shape_id": args.shape_id,
                "asset_root": str(args.asset_root),
                "requested_environment_seeds": list(args.env_seeds),
                "completed_environment_seeds": completed_seeds,
                "blocked_environment_seed": blocked_seed,
                "trajectories_per_seed": 1,
                "total_episodes": len(completed_seeds),
                "max_route_attempts_per_seed": args.max_route_attempts,
                "motion_profile": args.motion_profile,
                "same_side_only": args.same_side_only,
                "full_tail": args.full_tail,
                "ravens_clearance_m": args.ravens_clearance_m,
                "solver_control_mode": args.solver_control_mode,
                "target_control_mode": args.target_control_mode,
                "sim_freq": args.sim_freq,
                "control_freq": args.control_freq,
                "image_size": [args.image_height, args.image_width],
                "main_camera": selected_main_camera,
                "wrist_camera": selected_wrist_camera,
                "accepted": accepted_rows,
                "attempts": attempt_rows,
            },
        )

    try:
        for seed_index, env_seed in enumerate(args.env_seeds):
            if seed_index < len(completed_seeds):
                continue
            seed_accepted = False
            for route_attempt in range(args.max_route_attempts):
                expert_route_attempt = 2 * route_attempt if args.same_side_only else route_attempt
                LOG.info(
                    "Kit env_seed=%d route=%d/%d expert_route=%d reference planning",
                    env_seed,
                    route_attempt,
                    args.max_route_attempts - 1,
                    expert_route_attempt,
                )
                result_box: dict[str, Any] = {}

                def solve_route(
                    env,
                    *,
                    seed=None,
                    debug=False,
                    vis=False,
                    _env_seed=env_seed,
                    _route_attempt=expert_route_attempt,
                    _result_box=result_box,
                ):
                    del debug, vis
                    result = expert.solve_one(
                        env,
                        seed=_env_seed if seed is None else int(seed),
                        shape_id=args.shape_id,
                        route_attempt=_route_attempt,
                        motion_profile=args.motion_profile,
                    )
                    _result_box["result"] = result
                    return result

                try:
                    reference = collector._run_solver_reference(
                        env=solver_env,
                        solve=solve_route,
                        seed=env_seed,
                    )
                except Exception as exc:
                    reference = None
                    result_box["exception"] = f"{type(exc).__name__}: {exc}"
                result = result_box.get("result", {})
                attempt_row = {
                    "env_seed": env_seed,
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
                    LOG.info(
                        "Kit env_seed=%d route=%d rejected stage=%s error=%s",
                        env_seed,
                        route_attempt,
                        attempt_row["reference_failure_stage"],
                        _short_error(attempt_row["reference_error"]),
                    )
                    continue
                reference_records, solver_actions = reference

                if args.full_tail:
                    # The shared Peg adapter stops at the first success. A
                    # direct-drop demonstration needs the complete open/settle
                    # tail or it may contain only one supervised open action.
                    from scripts.rlt import collect_ravens_kitting_recovery_lerobot_joint as recovery_collector

                    replay = recovery_collector._replay_complete_reference(
                        collector=collector,
                        env=replay_env,
                        seed=env_seed,
                        solver_actions=solver_actions,
                        arm_delta_lower=arm_delta_lower,
                        arm_delta_upper=arm_delta_upper,
                    )
                else:
                    replay = collector._replay_joint_delta_episode(
                        env=replay_env,
                        seed=env_seed,
                        reference_records=reference_records,
                        solver_actions=solver_actions,
                        arm_delta_lower=arm_delta_lower,
                        arm_delta_upper=arm_delta_upper,
                    )
                if replay is None:
                    LOG.info("Kit env_seed=%d route=%d joint-delta replay failed", env_seed, route_attempt)
                    continue
                if args.full_tail:
                    replay_records, replay_actions, replay_diagnostics = replay
                else:
                    replay_records, replay_actions = replay
                    replay_diagnostics = {}
                attempt_row["replay_success"] = True
                attempt_row["replay_diagnostics"] = replay_diagnostics

                if not selected_main_camera:
                    selected_main_camera = collector._select_camera(
                        replay_records[0].obs,
                        args.main_camera,
                        collector.MAIN_CAMERA_CANDIDATES,
                        "main",
                    )
                    selected_wrist_camera = collector._select_camera(
                        replay_records[0].obs,
                        args.wrist_camera,
                        collector.WRIST_CAMERA_CANDIDATES,
                        "wrist",
                    )
                frames = collector._build_frames(
                    records=replay_records,
                    actions=replay_actions,
                    task=args.task,
                    main_camera=selected_main_camera,
                    wrist_camera=selected_wrist_camera,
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
                if _should_save_video(args, seed_index):
                    collector._write_episode_video(
                        frames,
                        video_dir=video_dir,
                        episode_index=len(completed_seeds),
                        seed=env_seed,
                        fps=args.fps,
                    )
                    video_path = video_dir / f"episode_{len(completed_seeds):06d}_seed_{env_seed:06d}.mp4"

                accepted_row = {
                    "episode_index": len(completed_seeds),
                    "env_seed": env_seed,
                    "route_attempt": route_attempt,
                    "expert_route_attempt": expert_route_attempt,
                    "num_frames": len(frames),
                    "video_path": str(video_path) if video_path is not None else None,
                    "reference_metrics": result.get("metrics"),
                    "replay_diagnostics": replay_diagnostics,
                }
                completed_seeds.append(env_seed)
                accepted_rows.append(accepted_row)
                _append_jsonl(manifest_path, accepted_row)
                write_summary(complete=False)
                LOG.info(
                    "Saved Kit episode=%d env_seed=%d route=%d frames=%d",
                    len(completed_seeds) - 1,
                    env_seed,
                    route_attempt,
                    len(frames),
                )
                seed_accepted = True
                break

            if not seed_accepted:
                blocked_seed = env_seed
                write_summary(complete=False)
                raise RuntimeError(
                    f"Fixed Kit env_seed={env_seed} exhausted {args.max_route_attempts} routes; "
                    "refusing to skip it or substitute an easier seed"
                )

        write_summary(complete=True)
        LOG.info("Saved complete Kit 1x%d dataset to %s", len(args.env_seeds), output_path)
    finally:
        if dataset is not None and getattr(dataset, "image_writer", None) is not None:
            dataset.image_writer.wait_until_done()
        solver_env.close()
        replay_env.close()


if __name__ == "__main__":
    main()
