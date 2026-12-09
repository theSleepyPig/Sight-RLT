"""Collect complete, short, near-mouth Kit 100x4 joint-delta trajectories.

All four variants must pass reference and complete replay before committing a
seed. Failed grouped attempts change the common same-side grasp, never seed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys

RLT_ROOT = Path(__file__).resolve().parents[2]
if str(RLT_ROOT) not in sys.path:
    sys.path.insert(0, str(RLT_ROOT))

from scripts.rlt import collect_ravens_kitting_lerobot_joint as base
from scripts.rlt import collect_ravens_kitting_recovery_lerobot_joint as replay_helpers
from scripts.rlt import ravens_kitting_nearalign_v13 as expert

LOG = logging.getLogger("kit_nearalign_v13")
REPO = "maniskill_ravens_kitting_lshape_c1p5mm_depth20_nearalign_v13_100x4"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=REPO)
    parser.add_argument("--env-seeds", type=base._parse_env_seeds, default=tuple(range(7, 107)))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-route-attempts", type=int, default=28)
    parser.add_argument("--asset-root", type=Path, default=RLT_ROOT / "assets/ravens_kitting")
    parser.add_argument("--image-writer-processes", type=int, default=4)
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--video-seed-limit", type=int, default=0)
    args = parser.parse_args()
    if REPO not in args.repo_id or ".." in Path(args.repo_id).parts or Path(args.repo_id).is_absolute():
        parser.error("Use this version's isolated repo identity, optionally under smoke/")
    if args.max_route_attempts < 1 or args.video_seed_limit < 0:
        parser.error("Invalid attempt count/video limit")
    args.asset_root = args.asset_root.resolve()
    if not (args.asset_root / "manifest.json").is_file():
        parser.error("Asset manifest missing")
    args.shape_id = 15
    args.task = base.DEFAULT_TASK
    args.image_width = args.image_height = 384
    args.fps = args.control_freq = 10
    args.sim_freq = 100
    args.sim_backend = "physx_cpu"
    args.reward_mode = "sparse"
    args.shader_pack = "default"
    args.max_episode_steps = 950
    args.solver_control_mode = "pd_joint_pos"
    args.target_control_mode = "pd_joint_delta_pos"
    return args


def contract(args):
    result = {k: str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v
              for k, v in vars(args).items() if k != "resume"}
    paths = [Path(__file__), Path(expert.__file__), Path(expert.parent.__file__),
             Path(base.__file__), Path(replay_helpers.__file__)]
    result.update(profile=expert.PROFILE, clearance_m=0.0015, variants=list(expert.VARIANT_NAMES),
                  training_segments="all_full", trajectories_per_seed=4,
                  align_clearance_m=expert.ALIGN_CLEARANCE_M,
                  alignment_budget_seconds=expert.ALIGN_BUDGET_SECONDS,
                  max_corrections=expert.MAX_CORRECTIONS,
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    return result


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
    args = parse_args()
    collector = base._load_upstream_collector()
    output = collector._resolve_output_path(args.repo_id)
    preview_root = collector._resolve_output_path("smoke/ravens_kitting_nearalign_v13/previews") / output.name
    expected = contract(args)
    accepted = []
    attempts = []
    dataset = None
    main_camera, wrist_camera = "base_camera", "hand_camera"
    intended = [(s, v) for s in args.env_seeds for v in range(4)]
    summary_path = output / "meta/ravens_nearalign_collection_summary.json"
    args_path = output / "meta/nearalign_v13_args.json"
    manifest_path = output / "meta/ravens_collection_manifest.jsonl"
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"Output exists; use --resume, never overwrite: {output}")
        if json.loads(args_path.read_text()) != expected:
            raise ValueError("Cannot resume a different source/collection contract; use a new fix identity")
        summary = json.loads(summary_path.read_text())
        accepted, attempts = summary["accepted"], summary["attempts"]
        if [(r["env_seed"], r["recovery_variant"]) for r in accepted] != intended[:len(accepted)]:
            raise ValueError("Accepted episodes are not a strict seed/variant prefix")
        if summary["complete"]:
            LOG.info("Already complete: %s", output)
            return
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        dataset = LeRobotDataset(repo_id=args.repo_id)
        if dataset.meta.total_episodes != len(accepted):
            raise ValueError("Dataset/manifest count mismatch; refusing unsafe resume")
        dataset.start_image_writer(args.image_writer_processes, args.image_writer_threads)
    elif args.resume:
        raise FileNotFoundError(output)

    solver_env = replay_helpers._build_env(args, control_mode=args.solver_control_mode)
    replay_env = replay_helpers._build_env(args, control_mode=args.target_control_mode)
    lo, hi = collector._joint_delta_arm_bounds(replay_env)
    blocked = None

    def write_summary(complete=False):
        base._write_json(summary_path, {
            "complete": complete, "profile": expert.PROFILE, "repo_id": args.repo_id,
            "requested_environment_seeds": list(args.env_seeds), "trajectories_per_seed": 4,
            "total_episodes": len(accepted), "blocked_seed": blocked,
            "accepted": accepted, "attempts": attempts,
        })

    try:
        if dataset is None:
            dataset = collector._create_dataset(
                repo_id=args.repo_id, image_shape=(384, 384, 3), wrist_image_shape=(384, 384, 3),
                fps=10, image_writer_threads=args.image_writer_threads,
                image_writer_processes=args.image_writer_processes,
            )
            base._write_json(args_path, expected)
            write_summary()
        for seed in args.env_seeds:
            saved = [r for r in accepted if r["env_seed"] == seed]
            if len(saved) == 4:
                continue
            # If a process was interrupted mid-commit, preserve the accepted
            # common grasp; otherwise choose one grasp that works for all four.
            routes = [saved[0]["expert_route_attempt"]] if saved else [2 * r for r in range(args.max_route_attempts)]
            pending = None
            for route in routes:
                group = []
                for variant in range(len(saved), 4):
                    LOG.info("seed=%s common_grasp_route=%s variant=%s planning", seed, route, variant)
                    box = {}

                    def solve(env, *, seed=seed, debug=False, vis=False):
                        del debug, vis
                        result = expert.solve_one(env, seed=seed, shape_id=15, route_attempt=route, variant=variant)
                        box["result"] = result
                        return result

                    try:
                        reference = collector._run_solver_reference(env=solver_env, solve=solve, seed=seed)
                    except Exception as exc:
                        reference = None
                        box.setdefault("result", {})["error"] = f"{type(exc).__name__}: {exc}"
                    result = box.get("result", {})
                    row = {"env_seed": seed, "recovery_variant": variant,
                           "expert_route_attempt": route, "reference": result, "replay_success": False}
                    attempts.append(row)
                    if reference is None:
                        LOG.info("rejected stage=%s error=%s", result.get("failure_stage"), base._short_error(result.get("error")))
                        break
                    _, absolute_actions = reference
                    replay = replay_helpers._replay_complete_reference(
                        collector=collector, env=replay_env, seed=seed, solver_actions=absolute_actions,
                        arm_delta_lower=lo, arm_delta_upper=hi,
                    )
                    if replay is None:
                        LOG.info("rejected complete normalized-delta replay")
                        break
                    records, actions, replay_diagnostics = replay
                    row["replay_success"] = True
                    frames = collector._build_frames(
                        records=records, actions=actions, task=args.task,
                        main_camera=main_camera, wrist_camera=wrist_camera,
                    )
                    group.append((variant, frames, result, replay_diagnostics))
                if len(group) == 4 - len(saved):
                    pending = group
                    break
                write_summary()
            if pending is None:
                blocked = seed
                write_summary()
                raise RuntimeError(f"seed {seed} has no common successful four-variant grasp; no seed skipped")
            for variant, frames, result, replay_diagnostics in pending:
                diag = result["grasp_diagnostics"][expert.PROFILE]
                video = None
                if not args.video_seed_limit or list(args.env_seeds).index(seed) < args.video_seed_limit:
                    # LeRobot save_episode counts every MP4 beneath its root,
                    # even for image-only features. Keep previews outside it.
                    video_dir = preview_root
                    collector._write_episode_video(frames, video_dir=video_dir,
                                                   episode_index=len(accepted), seed=seed, fps=10)
                    video = str(video_dir / f"episode_{len(accepted):06d}_seed_{seed:06d}.mp4")
                for frame in frames:
                    dataset.add_frame(frame)
                dataset.save_episode()
                row = {"episode_index": len(accepted), "env_seed": seed, "recovery_variant": variant,
                       "recovery_variant_name": expert.VARIANT_NAMES[variant], "expert_route_attempt": route,
                       "training_start_step": 0, "num_frames": len(frames), "video_path": video,
                       "nearalign": diag, "reference_metrics": result["metrics"], **replay_diagnostics}
                accepted.append(row)
                base._append_jsonl(manifest_path, row)
                write_summary()
                LOG.info("Saved seed=%s variant=%s frames=%s alignment=%.1fs corrections=%s",
                         seed, variant, len(frames), diag["alignment_seconds"], diag["correction_count"])
        write_summary(complete=True)
        LOG.info("Complete: %s episodes at %s", len(accepted), output)
    finally:
        if dataset is not None and getattr(dataset, "image_writer", None) is not None:
            dataset.image_writer.wait_until_done()
        solver_env.close()
        replay_env.close()


if __name__ == "__main__":
    main()
