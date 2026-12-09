"""Collect trajectory-labelled full-prefix hidden states for ManiSkill AE training.

This collector is intentionally separate from the older B2 extractor.  It is
the data boundary for the PPU workflow:

* ``source=demo`` reads successful SFT trajectories from a local LeRobot
  dataset and runs the frozen task checkpoint on evenly spaced observations.
* ``source=rollout`` lets the same frozen checkpoint act autonomously in the
  simulator and records chunk-boundary observations (no intervention).

Each shard stores ``episode_id`` and ``source_id`` next to the prefix tensor, so
the offline trainer can split train/validation by whole trajectories rather
than leaking adjacent frames between the two sets.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
import time
from typing import Any

import numpy as np
from openpi_client import image_tools
import torch
import tqdm
import tyro

from openpi.rlt import maniskill_env as _maniskill_env
from openpi.rlt import openpi_adapter as _openpi_adapter

logger = logging.getLogger("openpi.rlt.extract_fullprefix_maniskill")


@dataclasses.dataclass
class Args:
    base_policy_config: str = "pi05_maniskill_full_lift_c1_200"
    base_policy_dir: str = ""
    skip_norm_stats: bool = False

    source: str = "demo"  # demo | rollout
    env_id: str = "LiftPegUpright-v1"
    task_description: str = ""
    state_mode: str = "ee"
    resize_size: int = 224
    seed: int = 7
    seed_torch: int = 0
    max_steps: int = 500

    # Successful SFT trajectories.
    lerobot_repo_id: str = "maniskill/lift_peg_upright_256_200"
    lerobot_root: str = ""
    max_demo_episodes: int = 200
    # Positive: evenly sample that many frames per episode. Zero or negative:
    # retain every frame (useful when brief contact states must not be skipped).
    demo_samples_per_episode: int = 15
    # Optional JSONL mapping with ``episode_index`` and ``env_seed``.  Recovery
    # datasets contain several trajectories for the same randomized initial
    # condition; using env_seed as group_id keeps all variants on one side of
    # the train/validation split.
    demo_group_manifest: str = ""

    # Autonomous Base rollout.
    num_episodes: int = 60
    chunk_size: int = 5
    chunk_stride: int = 1

    # Full prefix is the clean comparison to the current masked mean-pool.
    drop_language: bool = False
    # Other sources are explicitly separate from the historical final hidden.
    feature_source: str = "hidden"  # also action_structured_last / action_structured_allsteps

    out_dir: str = "data/rlt/maniskill_fullprefix_source"
    max_per_shard: int = 64
    max_total_samples: int = 3000
    log_every: int = 100


class ShardWriter:
    def __init__(self, out_dir: pathlib.Path, max_per_shard: int, source_id: int):
        self._out_dir = out_dir
        self._max = max_per_shard
        self._source_id = source_id
        self._x: list[np.ndarray] = []
        self._m: list[np.ndarray] = []
        self._episode: list[int] = []
        self._group: list[int] = []
        self._frame: list[int] = []
        self._shard_idx = 0
        self._total = 0
        self._episodes: set[int] = set()
        self._groups: set[int] = set()

    @property
    def total(self) -> int:
        return self._total

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    @property
    def num_groups(self) -> int:
        return len(self._groups)

    def add(
        self,
        prefix: np.ndarray,
        mask: np.ndarray,
        *,
        episode_id: int,
        frame_index: int,
        group_id: int | None = None,
    ) -> None:
        group_id = int(episode_id if group_id is None else group_id)
        self._x.append(np.asarray(prefix, dtype=np.float16))
        self._m.append(np.asarray(mask, dtype=np.bool_))
        self._episode.append(int(episode_id))
        self._group.append(group_id)
        self._frame.append(int(frame_index))
        self._episodes.add(int(episode_id))
        self._groups.add(group_id)
        self._total += 1
        if len(self._x) >= self._max:
            self.flush()

    def flush(self) -> None:
        if not self._x:
            return
        x = np.stack(self._x)
        path = self._out_dir / f"shard_{self._shard_idx:04d}.npz"
        np.savez_compressed(
            path,
            prefix_out=x,
            prefix_mask=np.stack(self._m),
            episode_id=np.asarray(self._episode, dtype=np.int32),
            group_id=np.asarray(self._group, dtype=np.int32),
            frame_index=np.asarray(self._frame, dtype=np.int32),
            source_id=np.full(len(self._episode), self._source_id, dtype=np.uint8),
        )
        logger.info("wrote %s n=%d shape=%s", path.name, x.shape[0], tuple(x.shape))
        self._shard_idx += 1
        self._x.clear()
        self._m.clear()
        self._episode.clear()
        self._group.clear()
        self._frame.clear()


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _image(value: Any, size: int) -> np.ndarray:
    arr = _to_numpy(value)
    if np.issubdtype(arr.dtype, np.floating):
        arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] in (3, 4):
        arr = np.transpose(arr[:3], (1, 2, 0))
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return image_tools.convert_to_uint8(image_tools.resize_with_pad(arr, size, size))


def _slice_prefix(
    prefix: np.ndarray,
    mask: np.ndarray,
    *,
    max_token_len: int,
    drop_language: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    n_image = int(prefix.shape[0] - max_token_len)
    if n_image <= 0:
        raise ValueError(f"invalid prefix layout: prefix_len={prefix.shape[0]} max_token_len={max_token_len}")
    keep = n_image if drop_language else int(prefix.shape[0])
    dims = {
        "emb_dim": int(prefix.shape[1]),
        "prefix_len": int(prefix.shape[0]),
        "max_token_len": int(max_token_len),
        "n_image_tokens": n_image,
        "max_tokens": keep,
    }
    return prefix[:keep], mask[:keep], dims


def _read_episode_records(root: pathlib.Path) -> list[dict[str, Any]]:
    path = root / "meta" / "episodes.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"LeRobot episode metadata not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_demo_groups(path: str) -> dict[int, int]:
    manifest = pathlib.Path(path)
    if not manifest.is_file():
        raise FileNotFoundError(f"demo group manifest not found: {manifest}")
    groups: dict[int, int] = {}
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if "episode_index" not in record or "env_seed" not in record:
            raise ValueError(
                f"{manifest}:{line_no} must contain episode_index and env_seed"
            )
        episode_id = int(record["episode_index"])
        env_seed = int(record["env_seed"])
        previous = groups.setdefault(episode_id, env_seed)
        if previous != env_seed:
            raise ValueError(f"episode {episode_id} maps to multiple env_seed values")
    if not groups:
        raise ValueError(f"demo group manifest is empty: {manifest}")
    return groups


def _extract_demo(
    args: Args,
    adapter: _openpi_adapter.RLTBaseAdapter,
    writer: ShardWriter,
    meta: dict[str, Any],
) -> None:
    try:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    except Exception as exc:
        raise RuntimeError("demo extraction requires the repository's lerobot environment") from exc

    if not args.lerobot_root:
        raise ValueError("--args.lerobot-root must point to a local LeRobot dataset")
    root = pathlib.Path(args.lerobot_root)
    records = _read_episode_records(root)
    demo_groups = _read_demo_groups(args.demo_group_manifest) if args.demo_group_manifest else None
    if args.max_demo_episodes > 0 and len(records) > args.max_demo_episodes:
        # Span the whole dataset instead of taking only the first trajectories.
        chosen = np.linspace(0, len(records) - 1, args.max_demo_episodes, dtype=np.int64)
        records = [records[int(i)] for i in np.unique(chosen)]
    logger.info("loading %d successful demo trajectories from %s", len(records), root)
    ds = LeRobotDataset(args.lerobot_repo_id, root=root)

    # This dataset is stored one episode per parquet and has globally contiguous
    # frame indices.  Build explicit ranges from metadata so trajectory identity
    # remains available even if the LeRobot API changes.
    all_records = _read_episode_records(root)
    offsets: dict[int, tuple[int, int]] = {}
    cursor = 0
    for rec in all_records:
        length = int(rec["length"])
        offsets[int(rec["episode_index"])] = (cursor, cursor + length)
        cursor += length

    dims: dict[str, int] | None = None
    max_token_len = int(adapter.base_policy.max_token_len)
    for rec in tqdm.tqdm(records, desc="demo-hidden"):
        episode_id = int(rec["episode_index"])
        if demo_groups is not None and episode_id not in demo_groups:
            raise ValueError(f"episode {episode_id} is missing from {args.demo_group_manifest}")
        group_id = episode_id if demo_groups is None else demo_groups[episode_id]
        start, end = offsets[episode_id]
        length = end - start
        if args.demo_samples_per_episode <= 0:
            local_indices = np.arange(length, dtype=np.int64)
        else:
            n_take = min(args.demo_samples_per_episode, length)
            local_indices = np.unique(np.linspace(0, length - 1, n_take, dtype=np.int64))
        prompt = str(rec.get("tasks", [args.task_description])[0])
        for local_idx in local_indices:
            item = ds[start + int(local_idx)]
            obs = {
                "observation/image": _image(item["image"], args.resize_size),
                "observation/wrist_image": _image(item["wrist_image"], args.resize_size),
                "observation/state": _to_numpy(item["state"]).astype(np.float32).reshape(-1),
                "prompt": prompt,
            }
            image_keys = ["image", "wrist_image"]
            if "side_image" in item:
                # Three-view ManiSkill configs map this observation into pi0's
                # otherwise-unused right-wrist image slot.  Omitting it here
                # silently masks the third 256-token block, which cannot be
                # repaired later by a task-specific offline readout.
                obs["observation/side_image"] = _image(item["side_image"], args.resize_size)
                image_keys.append("side_image")
            if "demo_image_keys" not in meta:
                meta["demo_image_keys"] = image_keys
                meta["demo_has_side_image"] = "side_image" in image_keys
            elif meta["demo_image_keys"] != image_keys:
                raise RuntimeError(
                    "demo image columns changed within the dataset: "
                    f"{meta['demo_image_keys']} -> {image_keys}"
                )
            if args.feature_source == "native_kv":
                out = adapter.base_policy.extract_native_vlm_kv(obs)
            elif args.feature_source == "action_kv_attention":
                out = adapter.base_policy.extract_action_kv_attention(obs)
            elif args.feature_source in {"action_structured_last", "action_structured_allsteps"}:
                out = adapter.base_policy.infer_with_action_ablation(obs, mode=args.feature_source)
            else:
                out = adapter.base_policy.extract_embeddings(obs)
            prefix, mask, cur_dims = _slice_prefix(
                np.asarray(out["prefix_embeddings"], dtype=np.float32),
                np.asarray(out["prefix_mask"], dtype=bool),
                max_token_len=max_token_len,
                drop_language=args.drop_language,
            )
            if dims is None:
                dims = cur_dims
                meta.update(dims)
            elif cur_dims != dims:
                raise RuntimeError(f"prefix shape changed within demo dataset: {dims} -> {cur_dims}")
            writer.add(
                prefix,
                mask,
                episode_id=episode_id,
                frame_index=int(local_idx),
                group_id=group_id,
            )
            if args.log_every and writer.total % args.log_every == 0:
                logger.info("collected %d demo samples", writer.total)
            if args.max_total_samples > 0 and writer.total >= args.max_total_samples:
                return


def _extract_rollout(
    args: Args,
    adapter: _openpi_adapter.RLTBaseAdapter,
    writer: ShardWriter,
    meta: dict[str, Any],
) -> tuple[int, int]:
    env = _maniskill_env.ManiSkillEnv(
        args.env_id,
        obs_mode="rgb",
        control_mode="pd_ee_delta_pose",
        state_mode=args.state_mode,
        render_mode="rgb_array",
        reward_mode="sparse",
        task_description=args.task_description or None,
        resize_size=args.resize_size,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    dims: dict[str, int] | None = None
    max_token_len = int(adapter.base_policy.max_token_len)
    successes = 0
    episodes_ran = 0
    try:
        for episode_id in tqdm.tqdm(range(args.num_episodes), desc="base-rollout-hidden"):
            episodes_ran += 1
            obs = env.reset(episode_idx=episode_id)
            chunk_idx = 0
            while not env.done and not env.timeout():
                step = adapter.infer_reference(obs)
                prefix, mask, cur_dims = _slice_prefix(
                    np.asarray(step.prefix_embeddings, dtype=np.float32),
                    np.asarray(step.prefix_mask, dtype=bool),
                    max_token_len=max_token_len,
                    drop_language=args.drop_language,
                )
                if dims is None:
                    dims = cur_dims
                    meta.update(dims)
                elif cur_dims != dims:
                    raise RuntimeError(f"prefix shape changed within rollout: {dims} -> {cur_dims}")
                if chunk_idx % max(1, args.chunk_stride) == 0:
                    writer.add(prefix, mask, episode_id=episode_id, frame_index=env.control_steps)
                    if args.log_every and writer.total % args.log_every == 0:
                        logger.info("collected %d rollout samples", writer.total)
                    if args.max_total_samples > 0 and writer.total >= args.max_total_samples:
                        return successes, episodes_ran
                actions = np.asarray(step.reference_action[: args.chunk_size], dtype=np.float32)
                for action in actions:
                    obs, _, done, _ = env.step(np.clip(action, -1.0, 1.0))
                    if done or env.timeout():
                        break
                chunk_idx += 1
            successes += int(env.done)
    finally:
        env.close()
    return successes, episodes_ran


def main(args: Args) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    if args.source not in {"demo", "rollout"}:
        raise ValueError("--args.source must be demo or rollout")
    if args.feature_source not in {
        "hidden", "native_kv", "action_kv_attention", "action_structured_last", "action_structured_allsteps"
    }:
        raise ValueError(f"Unsupported --args.feature-source={args.feature_source}")
    if args.feature_source != "hidden" and (
        args.source != "demo" or args.drop_language
    ):
        raise ValueError("K/V-based extraction requires demo frames and the full prefix")
    if args.drop_language:
        logger.warning("drop_language=True is not the full-prefix mean-pool comparison")
    if not args.base_policy_dir:
        raise ValueError("--args.base-policy-dir is required")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed_torch)
    out_dir = pathlib.Path(args.out_dir)
    if any(out_dir.glob("shard_*.npz")):
        raise FileExistsError(f"refusing to overwrite existing shards in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = _openpi_adapter.RLTBaseAdapter.from_checkpoint(
        args.base_policy_config,
        args.base_policy_dir,
        embedding_mode="direct_pool",
        skip_norm_stats=args.skip_norm_stats,
    )
    if args.feature_source == "native_kv" and not hasattr(adapter.base_policy, "extract_native_vlm_kv"):
        raise TypeError("native_kv extraction requires a PyTorch Base checkpoint")
    if args.feature_source == "action_kv_attention" and not hasattr(
        adapter.base_policy, "extract_action_kv_attention"
    ):
        raise TypeError("action_kv_attention extraction requires a PyTorch Base checkpoint")
    source_id = 0 if args.source == "demo" else 1
    writer = ShardWriter(out_dir, args.max_per_shard, source_id)
    meta: dict[str, Any] = {
        "source": args.source,
        "base_policy_dir": str(pathlib.Path(args.base_policy_dir).resolve()),
        "source_id": source_id,
        "trajectory_labels": True,
        "group_key": "env_seed" if args.source == "demo" and args.demo_group_manifest else "episode_id",
        "env_id": args.env_id,
        "base_policy_config": args.base_policy_config,
        "drop_language": bool(args.drop_language),
        "dropped_language": bool(args.drop_language),
        "feature_source": args.feature_source,
        "native_kv_format": (
            "final_vlm_layer_rope_key_256_plus_value_256" if args.feature_source == "native_kv" else ""
        ),
        "action_attention_format": (
            "t01_final_ae_q0q9_to_vlm_kv_value256_plus_attention80"
            if args.feature_source == "action_kv_attention"
            else ""
        ),
        "seed": int(args.seed),
        "seed_torch": int(args.seed_torch),
        "intervention": False,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    t0 = time.perf_counter()
    if args.feature_source in {"action_structured_last", "action_structured_allsteps"}:
        from openpi.rlt.action_ablation import packed_format

        meta["action_attention_format"] = packed_format(args.feature_source.endswith("allsteps"))
        meta["base_policy_dir"] = str(pathlib.Path(args.base_policy_dir).resolve())
    successes = 0
    episodes_ran = 0
    if args.source == "demo":
        _extract_demo(args, adapter, writer, meta)
        episodes_ran = writer.num_episodes
        successes = episodes_ran
    else:
        successes, episodes_ran = _extract_rollout(args, adapter, writer, meta)
    writer.flush()
    meta.update(
        n_samples=int(writer.total),
        n_episodes_ran=int(episodes_ran),
        n_groups=int(writer.num_groups),
        n_success=int(successes),
        wall_time_sec=time.perf_counter() - t0,
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("done: source=%s samples=%d episodes=%d", args.source, writer.total, episodes_ran)


if __name__ == "__main__":
    tyro.cli(main)
