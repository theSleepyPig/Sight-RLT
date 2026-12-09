"""Validated successful SFT suffixes for a matched image-only MeanPool ablation."""

import hashlib
import json
from pathlib import Path

import numpy as np

from openpi.rlt.replay_buffer import ChunkTransition


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def training_replay_ready(buffer, args):
    # Preloaded examples must not advance the first online update. Once the
    # original online batch threshold is reached, sample the entire mixed pool.
    from math import ceil

    stride = getattr(args, "online_replay_stride", 0)
    required = args.batch_size * (ceil(args.chunk_size / stride) if stride > 0 else 1)
    return buffer.size - getattr(buffer, "sft_preload_count", 0) >= required


def load_sft_replay(buffer, args):
    root = Path(args.sft_npz_dir)
    meta = json.loads((root / "complete.json").read_text())
    if meta["schema"] != "centeredpeg_sft_suffix_v1":
        raise ValueError("Unrecognized SFT replay schema")
    for key, expected in meta["expected_args"].items():
        if getattr(args, key) != expected:
            raise ValueError(f"SFT replay contract mismatch: {key}: {getattr(args, key)!r} != {expected!r}")
    if file_sha256(Path(args.base_policy_dir) / "model.safetensors") != meta["base_sha256"]:
        raise ValueError("SFT replay was encoded by a different frozen Base checkpoint")
    files = sorted(root.glob("ep_*.npz"))
    if len(files) != 400 or set(meta["shards"]) != {p.name for p in files}:
        raise ValueError("SFT replay requires all 400 validated trajectories")
    if meta["transitions"] + args.batch_size > buffer.capacity:
        raise ValueError("SFT preload leaves insufficient room for the original update threshold")
    # Validate all shards before mutating replay. No inference or RNG draws here.
    validated_count = 0
    episode_ids = set()
    for path in files:
        if file_sha256(path) != meta["shards"][path.name]:
            raise ValueError(f"Corrupt SFT replay shard: {path}")
        with np.load(path) as data:
            validate_rows(data)
            ids = set(data["episode_id"].tolist())
            if len(ids) != 1 or episode_ids.intersection(ids):
                raise ValueError("SFT shards must have distinct episode identities")
            episode_ids.update(ids)
            validated_count += len(data["reward"])
    if validated_count != meta["transitions"] or episode_ids != set(range(400)):
        raise ValueError("SFT transition/episode counts do not match completion manifest")
    added = 0
    for path in files:
        with np.load(path) as data:
            for i in range(len(data["reward"])):
                buffer.add(
                    ChunkTransition(
                        state=data["state"][i],
                        action=data["action"][i],
                        reference_action=data["reference_action"][i],
                        next_reference_action=data["next_reference_action"][i],
                        reward=float(data["reward"][i]),
                        next_state=data["next_state"][i],
                        terminated=bool(data["terminated"][i]),
                        truncated=bool(data["truncated"][i]),
                        bootstrap=bool(data["bootstrap"][i]),
                        discount=float(data["discount"][i]),
                        executed_steps=int(data["executed_steps"][i]),
                        # V539 anchors BC to Base reference, even when the critic
                        # observes a different behavior action. Keep that objective.
                        bc_target=data["reference_action"][i],
                        actor_bc_weight=1.0,
                        episode_id=-1 - int(data["episode_id"][i]),
                        is_warmup=True,
                        source="sft_demo",
                        episode_success=True,
                    )
                )
                added += 1
    buffer.sft_preload_count = added
    return {
        "npz_dir": str(root),
        "added_transitions": added,
        "trajectories": 400,
        "terminal_reward_transitions": 400,
        "bc_target": "reference",
        "readiness": "original_online_batch_threshold",
        "base_sha256": meta["base_sha256"],
    }


def validate_rows(data):
    n = len(data["reward"])
    if n == 0:
        raise ValueError("Empty post-handoff trajectory")
    for key, shape in {
        "state": (n, 2057),
        "next_state": (n, 2057),
        "action": (n, 10, 8),
        "reference_action": (n, 10, 8),
        "next_reference_action": (n, 10, 8),
    }.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid SFT array {key}: expected {shape}")
    for key in ("reward", "discount", "executed_steps", "terminated", "truncated", "bootstrap", "episode_id"):
        if data[key].shape != (n,) or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid SFT boundary field {key}")
    steps = data["executed_steps"]
    if np.any(steps < 1) or np.any(steps > 10) or np.any(steps[:-1] != 10):
        raise ValueError("Invalid SFT chunk execution lengths")
    if np.max(np.abs(data["action"])) > 1.0:
        raise ValueError("SFT behavior actions must use normalized joint-delta units")
    if (
        not bool(data["terminated"][-1])
        or np.any(data["terminated"][:-1])
        or np.any(data["truncated"])
        or bool(data["bootstrap"][-1])
        or not np.all(data["bootstrap"][:-1])
    ):
        raise ValueError("SFT suffix must end at the first true success, without timeout bootstrap")
    if np.any(data["reward"][:-1] != 0) or not np.isclose(data["reward"][-1], 0.99 ** (steps[-1] - 1)):
        raise ValueError("SFT sparse reward must occur only at the actual discounted success step")
    if not np.allclose(data["discount"], 0.99**steps):
        raise ValueError("SFT discount must account for actually executed steps")
    if not np.allclose(data["next_state"][:-1], data["state"][1:]):
        raise ValueError("SFT next states must match the next chunk boundary")
    if not np.allclose(data["next_reference_action"][:-1], data["reference_action"][1:]):
        raise ValueError("SFT next reference must match the next chunk boundary")
    if np.any(data["next_reference_action"][-1] != 0):
        raise ValueError("Terminal next reference must be zero")
