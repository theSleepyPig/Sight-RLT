"""Collect resumable per-seed blocks and validate a LeRobot dataset."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.rlt.charger_kitmatched_env import ENV_ID
from openpi.rlt.charger_kitmatched_env import LAYOUT

ROOT = Path(__file__).resolve().parents[2]
REPO = "maniskill_plugcharger_kitmatched_sidezoom_v1_recovery100x4"
DM05 = Path(os.environ.get("HF_LEROBOT_HOME", ROOT / "data/lerobot"))
VARIANTS = (0, 10, 11, 12)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def validate_part(path, seed):
    info = json.loads((path / "meta/info.json").read_text())
    report = json.loads((path / "meta/replay_validation.json").read_text())
    contract = json.loads((path / "meta/kitmatched_contract.json").read_text())
    manifest = read_rows(path / "meta/recovery_manifest.jsonl")
    if contract["env_id"] != ENV_ID or contract["layout"] != LAYOUT or contract["clearance_m"] != 0.001:
        raise ValueError(f"Different environment contract: {path}")
    if contract["camera_env"]["OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_FOV"] != "0.45":
        raise ValueError("Wrong side camera")
    if info["total_episodes"] != 4 or info["fps"] != 10 or not report["complete"] or report["episodes"] != 4:
        raise ValueError(f"Incomplete seed block: {path}")
    if [(r["env_seed"], r["variant_id"]) for r in manifest] != [(seed, v) for v in VARIANTS]:
        raise ValueError(f"Wrong seed/variant sequence: {path}")
    if not report["same_seed_identical_initial_state_and_images"] or not all(r["success"] for r in report["rows"]):
        raise ValueError("Unverified reset or insertion")
    for ep, row in enumerate(manifest):
        if pq.read_metadata(path / f"data/chunk-000/episode_{ep:06d}.parquet").num_rows != row["num_frames"]:
            raise ValueError("Frame count mismatch")
    if sum(r["num_frames"] for r in manifest) != info["total_frames"] or report["frames"] != info["total_frames"]:
        raise ValueError("Metadata frame count mismatch")
    return info, manifest, report


def collect_seed(seed, parts, logs, attempts):
    repo = f"{REPO}_seed{seed:06d}"
    path = parts / repo
    if path.exists():
        validate_part(path, seed)
        return path
    cmd = [
        sys.executable,
        "-m",
        "scripts.rlt.collect_charger_kitmatched_v1",
        "--repo-id",
        repo,
        "--env-seeds",
        str(seed),
        "--variant-ids",
        "0,10,11,12",
        "--video-variant-ids",
        "0,10,11,12",
        "--video-seed-limit",
        "0",
        "--max-traj-attempts-per-variant",
        str(attempts),
        "--charger-clearance",
        "0.001",
        "--main-camera",
        "base_camera",
        "--wrist-camera",
        "hand_camera",
        "--image-width",
        "384",
        "--image-height",
        "384",
        "--fps",
        "10",
        "--control-freq",
        "10",
        "--sim-freq",
        "100",
        "--max-episode-steps",
        "500",
        "--image-writer-processes",
        "0",
        "--image-writer-threads",
        "4",
        "--save-videos" if seed in (*range(7, 17), 59, 106) else "--no-save-videos",
    ]
    env = {
        **os.environ,
        "HF_LEROBOT_HOME": str(parts),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
    }
    with (logs / f"seed{seed:06d}.log").open("w") as stream:
        result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"seed{seed} failed; inspect {logs / f'seed{seed:06d}.log'}")
    validate_part(path, seed)
    return path


def publish(output, paths, seeds):
    manifest, episodes, stats, audits, files = [], [], [], [], []
    frame_offset = 0
    info = None
    selected = {}
    for seed in seeds:
        part = paths[seed]
        part_info, rows, report = validate_part(part, seed)
        if info is None:
            info = copy.deepcopy(part_info)
            shutil.copyfile(part / "meta/tasks.jsonl", output / "meta/tasks.jsonl")
            shutil.copyfile(part / "meta/kitmatched_contract.json", output / "meta/kitmatched_contract.json")
        elif info["features"] != part_info["features"]:
            raise ValueError("Different part schemas")
        episode_rows = read_rows(part / "meta/episodes.jsonl")
        stat_rows = read_rows(part / "meta/episodes_stats.jsonl")
        summary = json.loads((part / "meta/recovery_collection_summary.json").read_text())
        selected.update(summary["selected_trajectories"])
        for local_ep, row in enumerate(rows):
            ep = len(manifest)
            table = pq.read_table(part / f"data/chunk-000/episode_{local_ep:06d}.parquet")
            source_index = np.asarray(table["index"])
            offset = frame_offset - int(source_index[0])
            for key, array in (
                ("episode_index", np.full(len(table), ep, dtype=np.int64)),
                ("index", source_index + offset),
            ):
                idx = table.column_names.index(key)
                table = table.set_column(idx, table.schema.field(key), pa.array(array))
            dest = output / f"data/chunk-000/episode_{ep:06d}.parquet"
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".parquet.tmp")
            pq.write_table(table, temp)
            temp.replace(dest)
            item = {**row, "episode_index": ep}
            if item["video_path"]:
                source_video = Path(item["video_path"])
                dest_video = output / "previews" / source_video.name
                dest_video.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_video, dest_video)
                item["video_path"] = str(dest_video)
            manifest.append(item)
            episodes.append({**episode_rows[local_ep], "episode_index": ep})
            stat = copy.deepcopy(stat_rows[local_ep])
            stat["episode_index"] = ep
            for key, shift in (("episode_index", ep - local_ep), ("index", offset)):
                for moment in ("min", "max", "mean"):
                    stat["stats"][key][moment] = (np.asarray(stat["stats"][key][moment]) + shift).tolist()
            stats.append(stat)
            audits.append({**report["rows"][local_ep], "episode_index": ep})
            files.append({"episode_index": ep, "sha256": sha(dest), "frames": len(table)})
            frame_offset += len(table)
    for name, rows in (("episodes", episodes), ("episodes_stats", stats), ("recovery_manifest", manifest)):
        (output / f"meta/{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = {
        "complete": True,
        "episodes": len(audits),
        "frames": frame_offset,
        "same_seed_identical_initial_state_and_images": True,
        "rows": audits,
    }
    write_json(output / "meta/replay_validation.json", report)
    write_json(
        output / "meta/recovery_collection_summary.json",
        {
            "num_environment_seeds": len(seeds),
            "trajectories_per_seed": 4,
            "total_episodes": len(manifest),
            "fixed_env_seeds": seeds,
            "variant_ids": list(VARIANTS),
            "charger_clearance_m": 0.001,
            "selected_trajectories": selected,
        },
    )
    info.update(total_episodes=len(manifest), total_frames=frame_offset, splits={"train": f"0:{len(manifest)}"})
    write_json(output / "meta/info.json", info)
    ready = {
        "complete": True,
        "dataset": str(output),
        "env_id": ENV_ID,
        "layout": LAYOUT,
        "env_seeds": seeds,
        "variant_ids": list(VARIANTS),
        "episodes": len(manifest),
        "frames": frame_offset,
        "successful_replays": len(audits),
        "files": files,
        "max_qpos_error": max(r["max_qpos_error"] for r in audits),
        "sampled_max_rgb_mae": max(r["sampled_max_rgb_mae"] for r in audits),
        "max_final_position_error_m": max(r["final_position_error_m"] for r in audits),
    }
    write_json(output / "meta/collection_ready.json", ready)
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=DM05 / REPO)
    parser.add_argument("--max-attempts", type=int, default=900)
    parser.add_argument("--seed-stop", type=int, default=106, help="Use 7 for a separate one-seed smoke output")
    args = parser.parse_args()
    if args.workers < 1 or not 7 <= args.seed_stop <= 106:
        raise ValueError("Invalid worker count or seed range")
    if args.seed_stop != 106 and args.output == DM05 / REPO:
        raise ValueError("Smoke outputs must be independent of the full dataset")
    output = args.output.resolve()
    seeds = list(range(7, args.seed_stop + 1))
    output.mkdir(parents=True, exist_ok=True)
    (output / "meta").mkdir(exist_ok=True)
    with (output / "collection.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "meta/collection_ready.json").exists():
            raise FileExistsError("Complete dataset already published; do not overwrite")
        parts = output.parent / "_collection_parts" / output.name
        logs = output / "collection_logs"
        parts.mkdir(parents=True, exist_ok=True)
        logs.mkdir(exist_ok=True)
        contract = {
            "seeds": seeds,
            "variants": list(VARIANTS),
            "layout": LAYOUT,
            "workers": args.workers,
            "max_attempts": args.max_attempts,
            "parts": str(parts),
            "collector_sha256": sha(ROOT / "scripts/rlt/collect_charger_kitmatched_v1.py"),
            "env_sha256": sha(ROOT / "src/openpi/rlt/charger_kitmatched_env.py"),
            "audit_sha256": sha(ROOT / "scripts/rlt/audit_charger_kitmatched_v1.py"),
        }
        contract_path = output / "meta/collection_args.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("Collection source/parameters changed; use a fresh output")
        write_json(contract_path, contract)
        paths = {}
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(collect_seed, seed, parts, logs, args.max_attempts): seed for seed in seeds}
            for future in as_completed(futures):
                seed = futures[future]
                paths[seed] = future.result()
                print(
                    f"VERIFIED {len(paths)}/{len(seeds)} seeds: seed{seed} elapsed={time.monotonic() - start:.1f}s",
                    flush=True,
                )
        ready = publish(output, paths, seeds)
        print(json.dumps({k: v for k, v in ready.items() if k != "files"}), flush=True)


if __name__ == "__main__":
    main()
