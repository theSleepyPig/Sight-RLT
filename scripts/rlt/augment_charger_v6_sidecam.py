"""Replay saved v6 actions and append a validated third view to a new dataset.

No motion planning, trajectory replacement, or changes to source columns. An
episode is committed only after frame alignment and final insertion checks.
Partial runs deliberately have no meta/info.json and are not training datasets.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_REPO = "maniskill_plugcharger_joint_recovery100x4_slowalign_v6"
DEST_REPO = "maniskill_plugcharger_joint_recovery100x4_slowalign_v7_sidecam"
SOURCE_CONFIG = "pi05_maniskill_full_charger_joint_recovery100x4_slowalign_v6"
DEST_CONFIG = "pi05_maniskill_full_charger_joint_recovery100x4_slowalign_v7_sidecam"
BLACKPIN_DEST_REPO = "maniskill_plugcharger_joint_recovery100x4_slowalign_v8_sidecam_blackpins"
BLACKPIN_DEST_CONFIG = "pi05_maniskill_full_charger_joint_recovery100x4_slowalign_v8_sidecam_blackpins"
QPOS_ATOL = 1e-4
RGB_MAE_MAX = 2.0  # uint8 units, checked separately for both source cameras
CAMERA_ENV = {
    "OPENPI_MANISKILL_SIDE_CAMERA": "1",
    "OPENPI_MANISKILL_CAMERA_SIZE": "384",
    "OPENPI_MANISKILL_BASE_CAMERA_EYE": "-0.28 -0.33 0.26",
    "OPENPI_MANISKILL_BASE_CAMERA_TARGET": "-0.02 0 0.075",
    "OPENPI_MANISKILL_BASE_CAMERA_FOV": "1.20",
    "OPENPI_MANISKILL_HAND_CAMERA": "default",
    "OPENPI_MANISKILL_HAND_CAMERA_POS": "0 0 0",
    "OPENPI_MANISKILL_HAND_CAMERA_QUAT": "1 0 0 0",
    "OPENPI_MANISKILL_HAND_CAMERA_FOV": str(np.pi / 2),
    "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_EYE": "0.060 -0.120 -0.030",
    "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_TARGET": "0 0 0.005",
    "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_FOV": "1.0",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def rgb(obs, name):
    value = array(obs["sensor_data"][name]["rgb"])
    if value.ndim == 4:
        value = value[0]
    return value[..., :3].astype(np.uint8)


def decode_image(cell):
    if not cell["bytes"]:
        raise ValueError("Source images must be embedded in parquet, not external paths")
    with Image.open(io.BytesIO(cell["bytes"])) as image:
        return np.asarray(image.convert("RGB"))


def encode_image(image):
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": None}


def append_side_column(table, cells):
    if "side_image" in table.column_names or len(cells) != len(table):
        raise ValueError("Invalid side-image column or frame count")
    metadata = dict(table.schema.metadata or {})
    hf = json.loads(metadata[b"huggingface"])
    hf["info"]["features"]["side_image"] = {"_type": "Image"}
    metadata[b"huggingface"] = json.dumps(hf).encode()
    return table.append_column(
        "side_image", pa.array(cells, type=table.schema.field("image").type)
    ).replace_schema_metadata(metadata)


def replace_images_and_append_side(table, cells):
    if set(cells) != {"image", "wrist_image", "side_image"}:
        raise ValueError(f"Expected three rendered image columns, got {sorted(cells)}")
    if any(len(value) != len(table) for value in cells.values()):
        raise ValueError("Rendered image frame count differs from source table")
    result = table
    image_type = table.schema.field("image").type
    for key in ("image", "wrist_image"):
        index = result.column_names.index(key)
        result = result.set_column(index, key, pa.array(cells[key], type=image_type))
    return append_side_column(result, cells["side_image"])


def _new_image_stats():
    return {
        "sums": np.zeros(3),
        "squares": np.zeros(3),
        "minimum": np.full(3, 255.0),
        "maximum": np.zeros(3),
        "pixels": 0,
    }


def _update_image_stats(accumulator, image):
    flat = image.reshape(-1, 3).astype(np.float64) / 255.0
    accumulator["sums"] += flat.sum(axis=0)
    accumulator["squares"] += (flat * flat).sum(axis=0)
    accumulator["minimum"] = np.minimum(accumulator["minimum"], flat.min(axis=0))
    accumulator["maximum"] = np.maximum(accumulator["maximum"], flat.max(axis=0))
    accumulator["pixels"] += len(flat)


def _finish_image_stats(accumulator, frames):
    mean = accumulator["sums"] / accumulator["pixels"]
    result = {
        key: value.reshape(3, 1, 1).tolist()
        for key, value in {
            "min": accumulator["minimum"],
            "max": accumulator["maximum"],
            "mean": mean,
            "std": np.sqrt(np.maximum(0.0, accumulator["squares"] / accumulator["pixels"] - mean * mean)),
        }.items()
    }
    result["count"] = [frames]
    return result


def replay_episode(env, table, seed, preview_path=None, *, rerender_all_images=False):
    """Pair observation t with saved action t; execute ALL actions after capture."""
    obs, _ = env.reset(seed=seed)
    states = np.asarray(table["state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
    if states.shape != (len(table), 9) or actions.shape != (len(table), 8):
        raise ValueError("Expected state9/action8")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Non-finite source state/actions")
    rendered = {key: [] for key in ("image", "wrist_image", "side_image")}
    image_stats = {key: _new_image_stats() for key in rendered}
    preview = []
    max_qpos, max_rgb = 0.0, 0.0
    for frame, action in enumerate(actions):
        qpos = array(obs["agent"]["qpos"]).reshape(-1)[:9]
        error = float(np.max(np.abs(qpos - states[frame])))
        if not np.isfinite(error) or error > QPOS_ATOL:
            raise ValueError(f"seed={seed} frame={frame}: qpos mismatch {error:g} > {QPOS_ATOL}")
        max_qpos = max(max_qpos, error)
        displayed_views = []
        for key, camera in (("image", "base_camera"), ("wrist_image", "hand_camera")):
            expected = decode_image(table[key][frame].as_py())
            actual = rgb(obs, camera)
            if actual.shape != expected.shape:
                raise ValueError(f"seed={seed} frame={frame}: {camera} shape mismatch")
            if rerender_all_images:
                rendered[key].append(encode_image(actual))
                _update_image_stats(image_stats[key], actual)
                displayed_views.append(actual)
            else:
                mae = float(np.abs(actual.astype(np.float32) - expected).mean())
                if not np.isfinite(mae) or mae > RGB_MAE_MAX:
                    raise ValueError(
                        f"seed={seed} frame={frame}: {camera} RGB MAE={mae:.3f} > {RGB_MAE_MAX}; inspect camera/render/replay contract"
                    )
                max_rgb = max(max_rgb, mae)
                displayed_views.append(expected)
        side = rgb(obs, "side_camera")
        if side.shape != displayed_views[0].shape:
            raise ValueError("Side camera resolution differs from source")
        rendered["side_image"].append(encode_image(side))
        _update_image_stats(image_stats["side_image"], side)
        if preview_path is not None:
            preview.append(np.concatenate([*displayed_views, side], axis=1))
        obs, _, terminated, truncated, info = env.step(action)
        success = bool(array(info.get("success", False)).reshape(-1)[0])
        if bool(array(truncated).any()) or (bool(array(terminated).any()) and not success):
            raise ValueError(f"seed={seed} frame={frame}: early termination/truncation")
        # Success can precede the v6 final pose; do not truncate the trajectory.
    pose = env.unwrapped.goal_pose.sp.inv() * env.unwrapped.charger.pose.sp
    pos_error = float(np.abs(array(pose.p)).max())
    quat_error = float(np.linalg.norm(array(pose.q)[1:]))
    if not success or not np.isfinite([pos_error, quat_error]).all() or pos_error > 0.0015 or quat_error > 0.01:
        raise ValueError(
            f"seed={seed}: final insertion invalid: success={success}, pos={pos_error:g}, quat_vec={quat_error:g}"
        )
    stats = {
        key: _finish_image_stats(accumulator, len(table))
        for key, accumulator in image_stats.items()
        if rerender_all_images or key == "side_image"
    }
    if preview_path is not None:
        import imageio.v2 as iio

        preview_path.parent.mkdir(parents=True, exist_ok=True)
        iio.mimwrite(str(preview_path), preview, fps=10, codec="libx264", quality=8)
    return (
        rendered if rerender_all_images else rendered["side_image"],
        stats if rerender_all_images else stats["side_image"],
        {
            "frames": len(table),
            "max_qpos_error": max_qpos,
            "max_source_rgb_mae": max_rgb,
            "final_position_error": pos_error,
            "final_quat_vector_error": quat_error,
            "success": success,
        },
    )


def make_env():
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    return gym.make(
        "PlugCharger-v1",
        robot_uids="panda_wristcam",
        obs_mode="rgb",
        control_mode="pd_joint_delta_pos",
        reward_mode="sparse",
        render_mode="rgb_array",
        sim_backend="physx_cpu",
        sim_config={"sim_freq": 100, "control_freq": 10},
        sensor_configs={"shader_pack": "default", "width": 384, "height": 384},
        max_episode_steps=500,
    )


def validate_source(source):
    info = json.loads((source / "meta/info.json").read_text())
    manifest = read_jsonl(source / "meta/recovery_manifest.jsonl")
    if info["total_episodes"] != 400 or info["fps"] != 10 or len(manifest) != 400:
        raise ValueError("Expected complete v6 400-episode / 10Hz source")
    if info["features"]["image"]["shape"] != [384, 384, 3] or "side_image" in info["features"]:
        raise ValueError("Expected v6 two-view 384px source")
    if [(m["env_seed"], m["variant_id"]) for m in manifest] != [(s, v) for s in range(7, 107) for v in (0, 10, 11, 12)]:
        raise ValueError("Source seed/variant order differs from v6")
    for ep, item in enumerate(manifest):
        path = source / info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)
        if item["episode_index"] != ep or pq.read_metadata(path).num_rows != item["num_frames"]:
            raise ValueError(f"Invalid source episode {ep}: {path}")
    if sum(m["num_frames"] for m in manifest) != info["total_frames"]:
        raise ValueError("Source total frame count mismatch")
    return info, manifest


def run(args):
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate, non-nested directories")
    info, manifest = validate_source(source)
    print(f"SOURCE OK: {len(manifest)} episodes / {info['total_frames']} frames", flush=True)
    if args.check_only:
        return
    root = Path(__file__).resolve().parents[2]
    norm_path = root / "assets" / SOURCE_CONFIG / SOURCE_REPO / "norm_stats.json"
    norm = norm_path.read_bytes()
    metadata_files = sorted((source / "meta").glob("*.json*"))
    camera_env = dict(CAMERA_ENV)
    if args.black_pins:
        camera_env["OPENPI_MANISKILL_CHARGER_PEG_COLOR"] = "0.02 0.02 0.02 1.0"
    contract = {
        "version": 1,
        "source": str(source),
        "camera_env": camera_env,
        "metadata_sha256": {p.name: digest(p) for p in metadata_files},
        "norm_sha256": digest(norm_path),
        "qpos_atol": QPOS_ATOL,
        "rgb_mae_max": RGB_MAE_MAX,
    }
    if args.rerender_all_images or args.black_pins or args.dest_repo != DEST_REPO or args.dest_config != DEST_CONFIG:
        contract.update(
            dest_repo=args.dest_repo,
            dest_config=args.dest_config,
            rerender_all_images=args.rerender_all_images,
            black_pins=args.black_pins,
        )
    if output.exists() and not (output / "augmentation_contract.json").exists():
        raise ValueError(f"Output exists without augmentation contract: {output}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".augmentation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract_path = output / "augmentation_contract.json"
        if contract_path.exists() and json.loads(contract_path.read_text()) != contract:
            raise ValueError("Resume contract changed; use a separate output dataset")
        write_json(contract_path, contract)
        if not args.black_pins:
            os.environ.pop("OPENPI_MANISKILL_CHARGER_PEG_COLOR", None)
        os.environ.update(camera_env)
        limit = args.max_episodes or len(manifest)
        reports = []
        for ep, item in enumerate(manifest[:limit]):
            rel = info["data_path"].format(episode_chunk=ep // info["chunks_size"], episode_index=ep)
            src, dst = source / rel, output / rel
            report_path = output / "augmentation_reports" / f"episode_{ep:06d}.json"
            src_hash = digest(src)
            if report_path.exists():
                report = json.loads(report_path.read_text())
                if report["source_sha256"] != src_hash or not dst.exists() or digest(dst) != report["output_sha256"]:
                    raise ValueError(f"Source/output changed for completed episode {ep}")
                reports.append(report)
                print(f"RESUME {ep + 1}/{len(manifest)}", flush=True)
                continue
            table = pq.read_table(src)
            preview = (
                output / "preview_videos" / f"episode_{ep:06d}_seed{item['env_seed']}.mp4"
                if ep < 4 or item["env_seed"] == 59
                else None
            )
            env = make_env()  # v6 used a fresh physics scene for every episode
            try:
                cells, stats, report = replay_episode(
                    env,
                    table,
                    item["env_seed"],
                    preview,
                    rerender_all_images=args.rerender_all_images,
                )
            finally:
                env.close()
            augmented = (
                replace_images_and_append_side(table, cells)
                if args.rerender_all_images
                else append_side_column(table, cells)
            )
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            pq.write_table(augmented, tmp)
            # Black-pin datasets intentionally re-render all RGB. State,
            # actions, time and index columns remain byte-for-byte equivalent.
            saved = pq.read_table(tmp)
            preserved_columns = (
                [name for name in table.column_names if name not in {"image", "wrist_image"}]
                if args.rerender_all_images
                else table.column_names
            )
            if not saved.select(preserved_columns).equals(table.select(preserved_columns), check_metadata=False):
                raise ValueError(f"Preserved columns changed in episode {ep}")
            tmp.replace(dst)
            report.update(
                episode_index=ep,
                source_sha256=src_hash,
                output_sha256=digest(dst),
                side_stats=stats,
                preview_video=str(preview) if preview else None,
            )
            write_json(report_path, report)
            reports.append(report)
            print(
                f"SAVED {ep + 1}/{len(manifest)} seed={item['env_seed']} variant={item['variant_id']} frames={len(table)} qpos={report['max_qpos_error']:.2g} rgb_mae={report['max_source_rgb_mae']:.3f}",
                flush=True,
            )
        if len(reports) != len(manifest):
            print(
                f"PILOT COMPLETE: {len(reports)}/400. Inspect {output / 'preview_videos'}. Rerun without --max-episodes to resume.",
                flush=True,
            )
            return
        stats = read_jsonl(source / "meta/episodes_stats.jsonl")
        if [s["episode_index"] for s in stats] != list(range(len(manifest))):
            raise ValueError("Invalid source episode statistics order")
        for row, report in zip(stats, reports, strict=True):
            if args.rerender_all_images:
                row["stats"].update(report["side_stats"])
            else:
                row["stats"]["side_image"] = report["side_stats"]
        for path in metadata_files:
            if path.name not in {"info.json", "episodes_stats.jsonl", "recovery_manifest.jsonl"}:
                atomic_bytes(output / "meta" / path.name, path.read_bytes())
        new_manifest = copy.deepcopy(manifest)
        for row, report in zip(new_manifest, reports, strict=True):
            row["source_video_path"] = row.get("video_path")
            row["video_path"] = report["preview_video"]
        for name, rows in (("episodes_stats.jsonl", stats), ("recovery_manifest.jsonl", new_manifest)):
            atomic_bytes(output / "meta" / name, ("".join(json.dumps(row) + "\n" for row in rows)).encode())
        info["features"]["side_image"] = copy.deepcopy(info["features"]["image"])
        dest_norm = root / "assets" / args.dest_config / args.dest_repo / "norm_stats.json"
        if dest_norm.exists() and dest_norm.read_bytes() != norm:
            raise ValueError("Destination norm stats already exist with different contents")
        atomic_bytes(dest_norm, norm)  # exact same state/actions and horizon as v6
        write_json(
            output / "meta/sidecam_augmentation_summary.json",
            {
                "complete": True,
                "episodes": len(reports),
                "frames": sum(r["frames"] for r in reports),
                "source": str(source),
                "original_columns_preserved": not args.rerender_all_images,
                "non_image_columns_preserved": True,
                "rerendered_image_columns": ["image", "wrist_image", "side_image"]
                if args.rerender_all_images
                else ["side_image"],
                "black_pins": args.black_pins,
                "camera_mount": "receptacle",
                "max_qpos_error": max(r["max_qpos_error"] for r in reports),
                "max_source_rgb_mae": max(r["max_source_rgb_mae"] for r in reports),
                "norm_stats": str(dest_norm),
            },
        )
        write_json(output / "meta/info.json", info)  # publish only after all 400 pass
        print(f"COMPLETE: {output}\nCONFIG: {args.dest_config}\nNORM: {dest_norm}", flush=True)


def main():
    home = Path(os.environ.get("HF_LEROBOT_HOME", str(Path(__file__).resolve().parents[2] / "data/lerobot")))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=home / SOURCE_REPO)
    parser.add_argument("--output", type=Path, default=home / DEST_REPO)
    parser.add_argument("--dest-repo", default=DEST_REPO)
    parser.add_argument("--dest-config", default=DEST_CONFIG)
    parser.add_argument("--rerender-all-images", action="store_true")
    parser.add_argument("--black-pins", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=0, help="0=all; 4=seed7 pilot; completed episodes resume")
    parser.add_argument("--check-only", action="store_true", help="Validate source files without rendering/writing")
    args = parser.parse_args()
    if not 0 <= args.max_episodes <= 400:
        parser.error("--max-episodes must be between 0 and 400")
    if args.black_pins and not args.rerender_all_images:
        parser.error("--black-pins requires --rerender-all-images so train/eval RGB stays consistent")
    run(args)


if __name__ == "__main__":
    main()
