#!/usr/bin/env python3
"""Collect fixed CenteredPeg scenes with nominal + recovery trajectories.

This is a separate data-generation setting.  It reuses RLinf's upstream
pd_joint_pos -> pd_joint_delta_pos conversion and replay-success filter, while
holding ``env_seed`` fixed across all variants of one scene.
"""

# This adapter deliberately reuses RLinf's tested private collector helpers so
# that conversion and replay semantics stay byte-for-byte aligned upstream.
# ruff: noqa: SLF001

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np

LOG = logging.getLogger("collect_centeredpeg_recovery_lerobot_joint")

RECOVERY_MODULE = "scripts.rlt.centeredpeg_recovery_motionplan"
DEFAULT_REPO_ID = "maniskill_peginsertionside_centered3mm_joint_recovery40x10"
DEFAULT_ENV_SEEDS = tuple(range(7, 47))
DEFAULT_VARIANT_IDS = tuple(range(10))
DEFAULT_VIDEO_VARIANT_IDS = (0, 1, 9)
DEFAULT_TASK = "insert the peg in the hole"
COLLECTOR_DESCRIPTION = "Collect fixed-scene CenteredPeg nominal + local recovery demonstrations."
INTERLEAVE_SELECTION_AND_COLLECTION = False
_VALIDATED_ROLLOUTS: dict[tuple[int, int, int, int, int], VariantRollout] = {}


@dataclasses.dataclass(frozen=True)
class VariantRollout:
    env_seed: int
    traj_seed: int
    route_seed: int
    planner_attempt: int
    variant: Any
    reference_records: list[Any]
    solver_actions: list[np.ndarray]
    replay_records: list[Any]
    replay_actions: list[np.ndarray]


@dataclasses.dataclass(frozen=True)
class SelectedTrajectory:
    """A replay-validated trajectory choice for one fixed environment seed."""

    env_seed: int
    variant_id: int
    traj_seed: int
    route_seed: int
    planner_attempt: int


def _trajectory_key(choice: SelectedTrajectory) -> tuple[int, int, int, int, int]:
    return (
        choice.env_seed,
        choice.variant_id,
        choice.traj_seed,
        choice.route_seed,
        choice.planner_attempt,
    )


def _prepare_paths() -> tuple[Path, Path, Path]:
    workspace_root = Path(__file__).resolve().parents[2]
    openpi_root = Path(os.environ.get("RLT_ROOT", workspace_root)).resolve()
    rlinf_root = Path(os.environ.get("RLINF_ROOT", workspace_root / "third_party" / "rlinf_collection")).resolve()
    collector_path = rlinf_root / "toolkits" / "lerobot" / "collect_maniskill_peg_lerobot_joint.py"
    if not collector_path.is_file():
        raise FileNotFoundError(f"RLinf joint collector not found: {collector_path}")
    preferred_paths = [str(openpi_root / "src"), str(openpi_root), str(rlinf_root)]
    sys.path[:] = preferred_paths + [path for path in sys.path if path not in preferred_paths]
    return openpi_root, rlinf_root, collector_path


def _load_rlinf_collector(collector_path: Path):
    spec = importlib.util.spec_from_file_location("_rlinf_centeredpeg_recovery_collector", collector_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load collector module from {collector_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _configure_collector(collector, widepeg_env) -> None:
    def register_centeredpeg_collection_env() -> None:
        import mani_skill.envs  # noqa: F401

        widepeg_env.register_widepeg_envs()

    collector.ENV_ID = widepeg_env.CENTEREDPEG_ENV_ID
    collector.CAMERA_ENV_ID = widepeg_env.CENTEREDPEG_CAMERA_ENV_ID
    collector.CAMERA_ROBOT_UID = widepeg_env.WIDEPEG_ROBOT_UID
    collector._register_camera_collection_env = register_centeredpeg_collection_env


def _parse_variant_ids(raw: str) -> tuple[int, ...]:
    recovery = importlib.import_module(RECOVERY_MODULE)
    all_variant_ids = tuple(recovery.ALL_VARIANT_IDS)

    result = tuple(int(value.strip()) for value in raw.split(",") if value.strip())
    if not result:
        raise argparse.ArgumentTypeError("At least one variant ID is required")
    unknown = sorted(set(result) - set(all_variant_ids))
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown variant IDs {unknown}; expected {all_variant_ids}")
    if len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("Variant IDs must be unique")
    return result


def _parse_video_variant_ids(raw: str) -> tuple[int, ...]:
    try:
        return _parse_variant_ids(raw)
    except argparse.ArgumentTypeError as exc:
        raise argparse.ArgumentTypeError(f"Invalid --video-variant-ids: {exc}") from exc


def _parse_env_seeds(raw: str) -> tuple[int, ...]:
    """Parse comma-separated seeds and inclusive ranges such as ``7-26,31``."""

    seeds: list[int] = []
    try:
        for token in (value.strip() for value in raw.split(",")):
            if not token:
                continue
            if "-" in token:
                start_raw, end_raw = token.split("-", maxsplit=1)
                start, end = int(start_raw), int(end_raw)
                if end < start:
                    raise argparse.ArgumentTypeError(f"Descending env-seed range is not allowed: {token}")
                seeds.extend(range(start, end + 1))
            else:
                seeds.append(int(token))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid environment seed expression: {raw}") from exc
    if not seeds:
        raise argparse.ArgumentTypeError("At least one environment seed is required")
    if min(seeds) < 0:
        raise argparse.ArgumentTypeError("Environment seeds must be non-negative")
    if len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("Environment seeds must be unique")
    return tuple(seeds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=COLLECTOR_DESCRIPTION)
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
    )
    parser.add_argument(
        "--env-seeds",
        type=_parse_env_seeds,
        default=DEFAULT_ENV_SEEDS,
        help="Fixed environment seeds; accepts comma-separated values/ranges (default: 7-46).",
    )
    parser.add_argument("--traj-seed-base", type=int, default=1_000_000)
    parser.add_argument(
        "--max-traj-attempts-per-variant",
        type=int,
        default=100,
        help="Maximum traj_seed candidates tried for each recovery bucket of each fixed env seed.",
    )
    parser.add_argument("--variant-ids", type=_parse_variant_ids, default=DEFAULT_VARIANT_IDS)
    parser.add_argument("--min-trajectory-distance", type=float, default=1e-4)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--main-camera", default="")
    parser.add_argument("--wrist-camera", default="")
    parser.add_argument("--image-width", type=int, default=384)
    parser.add_argument("--image-height", type=int, default=384)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--control-freq", type=int, default=10)
    parser.add_argument("--sim-freq", type=int, default=100)
    parser.add_argument("--sim-backend", default="physx_cpu")
    parser.add_argument("--shader-pack", default="default")
    parser.add_argument("--reward-mode", default="sparse")
    parser.add_argument(
        "--charger-clearance",
        type=float,
        default=None,
        help="Optional PlugCharger single-side physical hole clearance in meters.",
    )
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--robot-uids", default="")
    parser.add_argument("--solver-control-mode", default="pd_joint_pos")
    parser.add_argument("--target-control-mode", default="pd_joint_delta_pos")
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--image-writer-processes", type=int, default=4)
    parser.add_argument(
        "--save-videos",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--video-dir", default="")
    parser.add_argument(
        "--video-variant-ids",
        type=_parse_video_variant_ids,
        default=DEFAULT_VIDEO_VARIANT_IDS,
        help="Variants saved as videos for each selected env seed (default: nominal, 1mm Y, mixed).",
    )
    parser.add_argument(
        "--video-seed-limit",
        type=int,
        default=0,
        help="Save videos for only the first N selected env seeds; 0 means all seeds.",
    )
    args = parser.parse_args()
    if 0 not in args.variant_ids:
        parser.error("--variant-ids must include variant 0 so every seed has a shared nominal base route")
    if args.max_traj_attempts_per_variant <= 0:
        parser.error("--max-traj-attempts-per-variant must be positive")
    if args.solver_control_mode not in {"pd_joint_pos", "pd_joint_pos_vel"}:
        parser.error("The ManiSkill expert requires pd_joint_pos or pd_joint_pos_vel")
    if args.target_control_mode != "pd_joint_delta_pos":
        parser.error("This dataset contract requires --target-control-mode=pd_joint_delta_pos")
    missing_video_variants = sorted(set(args.video_variant_ids) - set(args.variant_ids))
    if args.save_videos and missing_video_variants:
        parser.error(f"Video variants {missing_video_variants} are not present in --variant-ids")
    if args.video_seed_limit < 0:
        parser.error("--video-seed-limit must be non-negative")
    if args.charger_clearance is not None and (
        not np.isfinite(args.charger_clearance) or args.charger_clearance <= 0
    ):
        parser.error("--charger-clearance must be a positive finite value")
    return args


def _traj_seed(args: argparse.Namespace, env_seed: int, variant_id: int, attempt: int) -> int:
    return args.traj_seed_base + env_seed * 100_000 + variant_id * 1_000 + attempt


def _resampled_arm_path(records: list[Any], samples: int = 64) -> np.ndarray:
    path = np.stack([np.asarray(record.qpos[:7], dtype=np.float64) for record in records])
    source = np.linspace(0.0, 1.0, num=len(path))
    target = np.linspace(0.0, 1.0, num=samples)
    return np.stack([np.interp(target, source, path[:, joint]) for joint in range(path.shape[1])], axis=1)


def _minimum_path_distance(signature: np.ndarray, previous: list[np.ndarray]) -> float | None:
    if not previous:
        return None
    return min(float(np.sqrt(np.mean(np.square(signature - other)))) for other in previous)


def _run_variant(
    *,
    collector,
    solver_env,
    replay_env,
    args: argparse.Namespace,
    env_seed: int,
    variant_id: int,
    traj_seed: int,
    route_seed: int,
    planner_attempt: int,
    arm_delta_lower: np.ndarray,
    arm_delta_upper: np.ndarray,
) -> VariantRollout | None:
    recovery = importlib.import_module(RECOVERY_MODULE)
    get_recovery_variant = recovery.get_recovery_variant
    solve = recovery.solve

    variant = get_recovery_variant(
        variant_id,
        traj_seed=traj_seed,
        route_seed=route_seed,
        planner_attempt=planner_attempt,
    )

    def solve_variant(env, *, seed=None, debug=False, vis=False):
        return solve(
            env,
            seed=seed,
            debug=debug,
            vis=vis,
            traj_seed=traj_seed,
            route_seed=route_seed,
            variant_id=variant_id,
            planner_attempt=planner_attempt,
        )

    try:
        reference = collector._run_solver_reference(env=solver_env, solve=solve_variant, seed=env_seed)
    except Exception as exc:
        LOG.info("env_seed=%d variant=%s solver exception: %s", env_seed, variant.name, exc)
        return None
    if reference is None:
        LOG.info("env_seed=%d variant=%s solver failed", env_seed, variant.name)
        return None
    reference_records, solver_actions = reference
    replay = collector._replay_joint_delta_episode(
        env=replay_env,
        seed=env_seed,
        reference_records=reference_records,
        solver_actions=solver_actions,
        arm_delta_lower=arm_delta_lower,
        arm_delta_upper=arm_delta_upper,
    )
    if replay is None:
        LOG.info("env_seed=%d variant=%s replay failed", env_seed, variant.name)
        return None
    replay_records, replay_actions = replay
    return VariantRollout(
        env_seed=env_seed,
        traj_seed=traj_seed,
        route_seed=route_seed,
        planner_attempt=planner_attempt,
        variant=variant,
        reference_records=reference_records,
        solver_actions=solver_actions,
        replay_records=replay_records,
        replay_actions=replay_actions,
    )


def _find_trajectories_for_fixed_seed(
    *,
    collector,
    solver_env,
    replay_env,
    args: argparse.Namespace,
    env_seed: int,
    arm_delta_lower: np.ndarray,
    arm_delta_upper: np.ndarray,
) -> list[SelectedTrajectory]:
    signatures: list[np.ndarray] = []
    selected: list[SelectedTrajectory] = []
    for variant_id in args.variant_ids:
        for attempt in range(args.max_traj_attempts_per_variant):
            traj_seed = _traj_seed(args, env_seed, variant_id, attempt)
            route_seed = traj_seed
            # Preserve one exact upstream baseline: nominal attempt zero. Every
            # recovery trajectory samples an independent bounded route from its
            # first attempt; retries resample both route and local offset.
            planner_attempt = attempt if variant_id == 0 else attempt + 1
            LOG.info(
                "Fixed env_seed=%d variant=%d traj attempt=%d/%d traj_seed=%d",
                env_seed,
                variant_id,
                attempt + 1,
                args.max_traj_attempts_per_variant,
                traj_seed,
            )
            rollout = _run_variant(
                collector=collector,
                solver_env=solver_env,
                replay_env=replay_env,
                args=args,
                env_seed=env_seed,
                variant_id=variant_id,
                traj_seed=traj_seed,
                route_seed=route_seed,
                planner_attempt=planner_attempt,
                arm_delta_lower=arm_delta_lower,
                arm_delta_upper=arm_delta_upper,
            )
            if rollout is None:
                continue
            signature = _resampled_arm_path(rollout.replay_records)
            min_distance = _minimum_path_distance(signature, signatures)
            if min_distance is not None and min_distance < args.min_trajectory_distance:
                LOG.info(
                    "env_seed=%d variant=%s traj_seed=%d duplicate distance %.3g < %.3g",
                    env_seed,
                    rollout.variant.name,
                    traj_seed,
                    min_distance,
                    args.min_trajectory_distance,
                )
                continue
            signatures.append(signature)
            selected.append(
                SelectedTrajectory(
                    env_seed=env_seed,
                    variant_id=variant_id,
                    traj_seed=traj_seed,
                    route_seed=route_seed,
                    planner_attempt=planner_attempt,
                )
            )
            if INTERLEAVE_SELECTION_AND_COLLECTION:
                _VALIDATED_ROLLOUTS[_trajectory_key(selected[-1])] = rollout
            break
        else:
            raise RuntimeError(
                f"Fixed env_seed={env_seed} could not produce variant={variant_id} after "
                f"{args.max_traj_attempts_per_variant} independent traj_seed attempts; refusing to replace "
                "it with an easier environment seed"
            )
    return selected


def _select_fixed_seed_trajectories(
    *,
    collector,
    solver_env,
    replay_env,
    args: argparse.Namespace,
    arm_delta_lower: np.ndarray,
    arm_delta_upper: np.ndarray,
) -> dict[int, list[SelectedTrajectory]]:
    selected: dict[int, list[SelectedTrajectory]] = {}
    for env_seed in args.env_seeds:
        LOG.info("Searching traj_seed candidates inside fixed env_seed=%d", env_seed)
        selected[env_seed] = _find_trajectories_for_fixed_seed(
            collector=collector,
            solver_env=solver_env,
            replay_env=replay_env,
            args=args,
            env_seed=env_seed,
            arm_delta_lower=arm_delta_lower,
            arm_delta_upper=arm_delta_upper,
        )
    return selected


def _append_manifest(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, sort_keys=True) + "\n")


def _should_save_video(*, args: argparse.Namespace, selected_seed_index: int, variant_id: int) -> bool:
    if not args.save_videos or variant_id not in args.video_variant_ids:
        return False
    return args.video_seed_limit == 0 or selected_seed_index < args.video_seed_limit


def _write_named_variant_video(
    *,
    collector,
    frames: list[dict[str, Any]],
    video_dir: Path,
    episode_index: int,
    env_seed: int,
    variant,
    fps: int,
) -> Path:
    collector._write_episode_video(
        frames,
        video_dir=video_dir,
        episode_index=episode_index,
        seed=env_seed,
        fps=fps,
    )
    generated_path = video_dir / f"episode_{episode_index:06d}_seed_{env_seed:06d}.mp4"
    named_path = video_dir / f"env_seed_{env_seed:06d}_variant_{variant.variant_id:02d}_{variant.name}.mp4"
    generated_path.replace(named_path)
    return named_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    _, _, collector_path = _prepare_paths()
    # Import the local task before RLinf loads any other ``openpi`` namespace;
    # this matches the canonical CenteredPeg collector wrapper's import order.
    from openpi.rlt import widepeg_env

    collector = _load_rlinf_collector(collector_path)
    _configure_collector(collector, widepeg_env)

    output_path = collector._resolve_output_path(args.repo_id)
    video_dir = collector._video_output_dir(args.repo_id, args.video_dir)
    if output_path.exists():
        if not args.overwrite:
            raise FileExistsError(f"Dataset already exists at {output_path}; pass --overwrite to replace it")
        shutil.rmtree(output_path)
    if args.save_videos and video_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Video directory already exists at {video_dir}; pass --overwrite to replace it")
        shutil.rmtree(video_dir)

    solver_env = collector._build_env(args, control_mode=args.solver_control_mode)
    replay_env = collector._build_env(args, control_mode=args.target_control_mode)
    arm_delta_lower, arm_delta_upper = collector._joint_delta_arm_bounds(replay_env)
    dataset = None
    main_camera = ""
    wrist_camera = ""
    episode_index = 0
    manifest_path = output_path / "meta" / "recovery_manifest.jsonl"

    try:
        selected_trajectories: dict[int, list[SelectedTrajectory]] = {}
        if not INTERLEAVE_SELECTION_AND_COLLECTION:
            selected_trajectories = _select_fixed_seed_trajectories(
                collector=collector,
                solver_env=solver_env,
                replay_env=replay_env,
                args=args,
                arm_delta_lower=arm_delta_lower,
                arm_delta_upper=arm_delta_upper,
            )
            LOG.info("Validated all fixed environment seeds: %s", list(selected_trajectories))

        for selected_seed_index, env_seed in enumerate(args.env_seeds):
            if INTERLEAVE_SELECTION_AND_COLLECTION:
                selected_trajectories[env_seed] = _find_trajectories_for_fixed_seed(
                    collector=collector,
                    solver_env=solver_env,
                    replay_env=replay_env,
                    args=args,
                    env_seed=env_seed,
                    arm_delta_lower=arm_delta_lower,
                    arm_delta_upper=arm_delta_upper,
                )
                LOG.info("Validated fixed environment seed %d; writing its accepted rollouts", env_seed)
            signatures: list[np.ndarray] = []
            for trajectory_choice in selected_trajectories[env_seed]:
                variant_id = trajectory_choice.variant_id
                if INTERLEAVE_SELECTION_AND_COLLECTION:
                    rollout = _VALIDATED_ROLLOUTS.pop(_trajectory_key(trajectory_choice))
                else:
                    rollout = _run_variant(
                        collector=collector,
                        solver_env=solver_env,
                        replay_env=replay_env,
                        args=args,
                        env_seed=env_seed,
                        variant_id=variant_id,
                        traj_seed=trajectory_choice.traj_seed,
                        route_seed=trajectory_choice.route_seed,
                        planner_attempt=trajectory_choice.planner_attempt,
                        arm_delta_lower=arm_delta_lower,
                        arm_delta_upper=arm_delta_upper,
                    )
                if rollout is None:
                    raise RuntimeError(
                        f"Previously validated env_seed={env_seed} variant={variant_id} failed during collection"
                    )
                signature = _resampled_arm_path(rollout.replay_records)
                min_distance = _minimum_path_distance(signature, signatures)
                if min_distance is not None and min_distance < args.min_trajectory_distance:
                    raise RuntimeError(
                        f"env_seed={env_seed} variant={variant_id} became a duplicate during collection: "
                        f"distance={min_distance}"
                    )
                signatures.append(signature)

                if not main_camera:
                    main_camera = collector._select_camera(
                        rollout.reference_records[0].obs,
                        args.main_camera,
                        collector.MAIN_CAMERA_CANDIDATES,
                        "main",
                    )
                    wrist_camera = collector._select_camera(
                        rollout.reference_records[0].obs,
                        args.wrist_camera,
                        collector.WRIST_CAMERA_CANDIDATES,
                        "wrist",
                    )
                frames = collector._build_frames(
                    records=rollout.replay_records,
                    actions=rollout.replay_actions,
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
                if _should_save_video(
                    args=args,
                    selected_seed_index=selected_seed_index,
                    variant_id=variant_id,
                ):
                    video_path = _write_named_variant_video(
                        collector=collector,
                        frames=frames,
                        video_dir=video_dir,
                        episode_index=episode_index,
                        env_seed=env_seed,
                        variant=rollout.variant,
                        fps=args.fps,
                    )

                manifest_item = {
                    "episode_index": episode_index,
                    "env_seed": env_seed,
                    "traj_seed": rollout.traj_seed,
                    "route_seed": rollout.route_seed,
                    "planner_attempt": rollout.planner_attempt,
                    "num_frames": len(frames),
                    "min_previous_path_distance": min_distance,
                    "video_path": str(video_path) if video_path is not None else None,
                    **rollout.variant.as_dict(),
                }
                _append_manifest(manifest_path, manifest_item)
                LOG.info(
                    "Saved episode=%d env_seed=%d variant=%s frames=%d",
                    episode_index,
                    env_seed,
                    rollout.variant.name,
                    len(frames),
                )
                episode_index += 1

        expected = len(args.env_seeds) * len(args.variant_ids)
        if episode_index != expected:
            raise RuntimeError(f"Saved {episode_index} episodes, expected {expected}")
        summary = {
            "num_environment_seeds": len(args.env_seeds),
            "trajectories_per_seed": len(args.variant_ids),
            "total_episodes": episode_index,
            "fixed_env_seeds": list(args.env_seeds),
            "variant_ids": list(args.variant_ids),
            "traj_seed_base": args.traj_seed_base,
            "max_traj_attempts_per_variant": args.max_traj_attempts_per_variant,
            "selected_trajectories": {
                str(env_seed): [
                    {
                        "variant_id": choice.variant_id,
                        "traj_seed": choice.traj_seed,
                        "route_seed": choice.route_seed,
                        "planner_attempt": choice.planner_attempt,
                    }
                    for choice in choices
                ]
                for env_seed, choices in selected_trajectories.items()
            },
            "min_trajectory_distance": args.min_trajectory_distance,
            "video_variant_ids": list(args.video_variant_ids) if args.save_videos else [],
            "video_seed_limit": args.video_seed_limit,
            "charger_clearance_m": args.charger_clearance,
        }
        with (output_path / "meta" / "recovery_collection_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        LOG.info("Saved complete %dx%d recovery dataset to %s", len(args.env_seeds), len(args.variant_ids), output_path)
    finally:
        if dataset is not None and getattr(dataset, "image_writer", None) is not None:
            dataset.image_writer.wait_until_done()
        solver_env.close()
        replay_env.close()


if __name__ == "__main__":
    main()
