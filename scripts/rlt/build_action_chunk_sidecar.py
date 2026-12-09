"""Attach future action chunks to an existing frozen-prefix dataset.

The expensive frozen-VLA extraction deliberately stores only prefix features.
This script joins those samples back to the original LeRobot demonstrations by
``(episode_id, frame_index)`` and writes small, index-aligned action shards.
No prefix feature is copied or recomputed.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib

import numpy as np
import pyarrow.parquet as pq
import tyro


@dataclasses.dataclass
class Args:
    feature_data_dir: str
    lerobot_data_dir: str
    out_dir: str
    horizon: int = 10
    action_dim: int = 8


def _episode_files(root: pathlib.Path) -> dict[int, pathlib.Path]:
    files = sorted(root.glob("data/chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no LeRobot parquet episodes under {root}")
    result: dict[int, pathlib.Path] = {}
    for path in files:
        table = pq.read_table(path, columns=["episode_index"])
        ids = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
        unique = np.unique(ids)
        if len(unique) != 1:
            raise ValueError(f"expected one episode per parquet: {path}, ids={unique}")
        episode_id = int(unique[0])
        if episode_id in result:
            raise ValueError(f"duplicate episode_id={episode_id}: {path} and {result[episode_id]}")
        result[episode_id] = path
    return result


def main(args: Args) -> None:
    if args.horizon <= 0 or args.action_dim <= 0:
        raise ValueError("horizon and action_dim must be positive")
    feature_dir = pathlib.Path(args.feature_data_dir)
    source_dir = pathlib.Path(args.lerobot_data_dir)
    out_dir = pathlib.Path(args.out_dir)
    feature_meta = json.loads((feature_dir / "meta.json").read_text(encoding="utf-8"))
    feature_shards = sorted(feature_dir.glob("shard_*.npz"))
    if not feature_shards:
        raise FileNotFoundError(f"no prefix shards under {feature_dir}")
    if out_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {out_dir}")

    episode_files = _episode_files(source_dir)
    episode_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def load_episode(episode_id: int) -> tuple[np.ndarray, np.ndarray]:
        if episode_id not in episode_cache:
            try:
                path = episode_files[episode_id]
            except KeyError as exc:
                raise KeyError(f"prefix dataset references missing episode_id={episode_id}") from exc
            table = pq.read_table(path, columns=["actions", "frame_index"])
            actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
            frames = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
            if actions.ndim != 2 or actions.shape[1] != args.action_dim:
                raise ValueError(f"invalid actions in {path}: {actions.shape}")
            if not np.array_equal(frames, np.arange(len(frames), dtype=np.int64)):
                raise ValueError(f"non-contiguous frame_index in {path}")
            episode_cache[episode_id] = actions, frames
        return episode_cache[episode_id]

    out_dir.mkdir(parents=True)
    total = 0
    for feature_shard in feature_shards:
        with np.load(feature_shard) as data:
            for key in ("episode_id", "frame_index"):
                if key not in data:
                    raise ValueError(f"{feature_shard} lacks required key {key}")
            episode_ids = np.asarray(data["episode_id"], dtype=np.int64)
            frame_indices = np.asarray(data["frame_index"], dtype=np.int64)
        n = len(episode_ids)
        if len(frame_indices) != n:
            raise ValueError(f"metadata length mismatch in {feature_shard}")
        chunks = np.zeros((n, args.horizon, args.action_dim), dtype=np.float16)
        masks = np.zeros((n, args.horizon), dtype=np.uint8)
        for row, (episode_id, frame_index) in enumerate(zip(episode_ids, frame_indices, strict=True)):
            actions, _ = load_episode(int(episode_id))
            start = int(frame_index)
            if start < 0 or start >= len(actions):
                raise IndexError(f"invalid frame_index={start} for episode_id={episode_id} length={len(actions)}")
            take = min(args.horizon, len(actions) - start)
            chunks[row, :take] = actions[start : start + take].astype(np.float16)
            masks[row, :take] = 1
        np.savez(
            out_dir / feature_shard.name,
            action_chunk=chunks,
            action_mask=masks,
            episode_id=episode_ids,
            frame_index=frame_indices,
        )
        total += n
        print(f"wrote {feature_shard.name}: n={n} total={total}", flush=True)

    expected = int(feature_meta.get("n_samples", total))
    if total != expected:
        raise RuntimeError(f"sample count mismatch: wrote={total}, feature meta={expected}")
    meta = {
        "format": "rlt_action_chunk_sidecar_v1",
        "n_samples": total,
        "n_shards": len(feature_shards),
        "horizon": args.horizon,
        "action_dim": args.action_dim,
        "alignment_keys": ["episode_id", "frame_index"],
        "tail_policy": "zero_pad_with_action_mask",
        "feature_data_dir": str(feature_dir),
        "lerobot_data_dir": str(source_dir),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    tyro.cli(main)
