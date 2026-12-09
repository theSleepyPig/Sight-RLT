"""Distributed offline RL-token AE training for labelled full-prefix shards.

Designed for a 16-card PPU pod.  Each rank loads only its own sample subset,
train/validation are split by whole trajectory (stratified by data source), and
gradient accumulation defines an explicit global batch size.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import pathlib
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import tqdm
import tyro

from openpi.rlt import rl_token as _rl_token

logger = logging.getLogger("openpi.rlt.train_ae_distributed")


@dataclasses.dataclass
class Args:
    data_dir: str = ""
    out_dir: str = "data/rlt/ae_runs_distributed"
    max_samples: int = 6000
    val_frac: float = 0.1
    split_mode: str = "trajectory"  # trajectory only for this pipeline
    feature_memmap_dir: str = ""  # Optional disk-backed rank arrays for single-GPU large datasets.
    # Zero keeps every stored prefix token. A positive value keeps only the
    # leading tokens while loading each shard. In OpenPI the prefix layout is
    # [image_tokens || language_tokens], so setting this to n_image_tokens
    # provides the paper-faithful image-token-only RLT objective without
    # duplicating the large full-prefix dataset on disk.
    prefix_token_limit: int = 0
    # Zero reconstructs every token retained by prefix_token_limit. A positive
    # value reconstructs only the leading target tokens while the encoder still
    # consumes the complete retained prefix. This supports a full-prefix input /
    # image-only target without creating unsupervised decoder query positions.
    recon_token_limit: int = 0

    arch: str = "transformer"
    decoder_mode: str = "self_attention"
    rl_token_dim: int = 0
    d_model: int = 2048
    n_heads: int = 8
    ff_dim: int = 8192
    enc_layers: int = 2
    dec_layers: int = 2
    dropout: float = 0.0
    query_num_queries: int = 4
    query_hidden_dim: int = 512
    query_num_heads: int = 8
    query_ff_multiplier: int = 4
    query_num_layers: int = 1
    query_num_self_attention_layers: int = 0
    query_global_cosine_mixing: bool = False
    query_global_cosine_temperature: float = 0.1
    query_group_mode: str = "all"
    query_tokens_per_image: int = 256

    # Optional action-grounding auxiliary. Empty action_data_dir preserves the
    # historical reconstruction-only trainer exactly.
    action_data_dir: str = ""
    action_hidden_dim: int = 384
    action_depth: int = 6
    action_heads: int = 4
    # Default 1.0 preserves every historical reconstruction/joint objective.
    # Set to 0.0 for the matched action-only encoder ablation.
    recon_loss_weight: float = 1.0
    action_loss_weight: float = 0.5
    action_grad_diagnostics_every: int = 250
    action_val_rollout_samples_per_rank: int = 32
    action_val_rollout_steps: int = 10

    # Optional observed future-state auxiliary, aligned by the same
    # (episode_id, frame_index) keys as the action sidecar. Targets are already
    # RMS-normalized by build_future_delta_sidecar.py.
    future_data_dir: str = ""
    future_hidden_dim: int = 512
    future_depth: int = 6
    future_heads: int = 12
    future_loss_weight: float = 0.1

    lr: float = 2.5e-5
    lr_warmup_steps: int = 500
    lr_decay_steps: int = 2000
    lr_decay_end: float = 2.5e-6
    adam_b1: float = 0.9
    adam_b2: float = 0.95
    weight_decay: float = 1e-10
    grad_clip: float = 1.0
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    num_steps: int = 2000

    log_every: int = 25
    val_every: int = 250
    # Zero disables periodic snapshots; objective-selected best and final remain.
    ckpt_every: int = 250
    # Expensive zero/shuffle diagnostics use this fixed prefix of each rank's
    # validation partition. Zero means the complete local validation set.
    val_diagnostic_samples_per_rank: int = 32
    # Strict causal rollout for AR models. This is intentionally a small,
    # fixed held-out subset because generating all 968 tokens is sequential.
    # Zero disables the metric (and ae_best_free_running.pt).
    val_free_running_samples_per_rank: int = 0
    # Run strict free-running only on validation steps divisible by this value.
    # Zero is valid only when free-running samples are also zero.
    val_free_running_every: int = 0
    seed: int = 0
    bf16: bool = True
    device: str = "cuda"

    # Empty project disables W&B. Only rank 0 creates and writes the run.
    wandb_project: str = ""
    wandb_entity: str = ""
    wandb_run_name: str = ""
    wandb_mode: str = "online"
    prefix_hidden_source: str = "final_norm"


class TimestepEmbedder(torch.nn.Module):
    """WoG/DiT-style sinusoidal embedding for fractional flow time."""

    def __init__(self, hidden_dim: int, frequency_dim: int = 256):
        super().__init__()
        self.frequency_dim = frequency_dim
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(frequency_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.frequency_dim // 2
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=time.device) / half)
        angles = time.float().unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat([torch.cos(angles), torch.sin(angles)], dim=1)
        if self.frequency_dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=1)
        return self.mlp(embedding.to(self.mlp[0].weight.dtype))


class FlowActionExpert(torch.nn.Module):
    """Training-only WoG-S-scale flow expert; TD3 loads only the AE."""

    def __init__(
        self,
        z_dim: int,
        hidden_dim: int,
        depth: int,
        heads: int,
        horizon: int,
        action_dim: int,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError(f"action hidden_dim={hidden_dim} must be divisible by heads={heads}")
        self.horizon = horizon
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.depth = depth
        self.heads = heads
        self.action_projection = torch.nn.Linear(action_dim, hidden_dim)
        self.z_projection = torch.nn.Sequential(torch.nn.LayerNorm(z_dim), torch.nn.Linear(z_dim, hidden_dim))
        self.time_embedding = TimestepEmbedder(hidden_dim)
        self.position_embedding = torch.nn.Parameter(hidden_dim**-0.5 * torch.randn(1, horizon + 1, hidden_dim))
        layer = torch.nn.TransformerEncoderLayer(
            hidden_dim,
            heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = torch.nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.output = torch.nn.Sequential(torch.nn.LayerNorm(hidden_dim), torch.nn.Linear(hidden_dim, action_dim))
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
        # Unlike WoG's zero output initialization, a small non-zero head sends
        # an action gradient into z_rl from the first optimizer step.
        torch.nn.init.normal_(self.output[-1].weight, std=0.02)

    def forward(self, noisy_action: torch.Tensor, time: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if noisy_action.shape[1:] != (self.horizon, self.action_dim):
            raise ValueError(f"unexpected noisy action shape {noisy_action.shape}")
        condition = self.z_projection(z) + self.time_embedding(time)
        tokens = torch.cat([condition.unsqueeze(1), self.action_projection(noisy_action)], dim=1)
        tokens = self.transformer(tokens + self.position_embedding)
        return self.output(tokens[:, 1:])

    @torch.no_grad()
    def sample(self, z: torch.Tensor, noise: torch.Tensor, steps: int) -> torch.Tensor:
        if steps <= 0:
            raise ValueError("flow rollout steps must be positive")
        action = noise
        dt = 1.0 / steps
        for index in range(steps):
            time = torch.full((len(z),), index * dt, device=z.device, dtype=z.dtype)
            action = action + self(action, time, z) * dt
        return action


class FutureDeltaHead(torch.nn.Module):
    """Small deterministic SC-VLA-style future-state readout from z_rl."""

    def __init__(self, z_dim: int, hidden_dim: int, target_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.target_dim = target_dim
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(z_dim),
            torch.nn.Linear(z_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, target_dim),
        )
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class DinoPooledPairHead(torch.nn.Module):
    """Shared MLP with separate current/future pooled-DINO outputs."""

    def __init__(self, z_dim: int, hidden_dim: int, target_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.target_dim = target_dim
        self.target_names = ("current", "future")
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(z_dim),
            torch.nn.Linear(z_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, len(self.target_names) * target_dim),
        )
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                torch.nn.init.zeros_(module.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).reshape(len(z), len(self.target_names), self.target_dim)


class FutureHiddenSequenceHead(torch.nn.Module):
    """Predict frozen future RL tokens from z_rl and learned horizon queries."""

    def __init__(
        self,
        z_dim: int,
        hidden_dim: int,
        horizons: tuple[int, ...],
        depth: int,
        heads: int,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError(f"future hidden_dim={hidden_dim} must be divisible by heads={heads}")
        self.hidden_dim = hidden_dim
        self.target_dim = z_dim
        self.horizons = horizons
        self.depth = depth
        self.heads = heads
        self.input = torch.nn.Sequential(torch.nn.LayerNorm(z_dim), torch.nn.Linear(z_dim, hidden_dim))
        self.queries = torch.nn.Parameter(torch.randn(1, len(horizons), hidden_dim) * hidden_dim**-0.5)
        layer = torch.nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal = torch.nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.output = torch.nn.Sequential(torch.nn.LayerNorm(hidden_dim), torch.nn.Linear(hidden_dim, z_dim))
        for module in self.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        tokens = self.input(z).unsqueeze(1) + self.queries
        return self.output(self.temporal(tokens))


def _reconstruction_view(
    prefix_out: torch.Tensor,
    mask: torch.Tensor,
    token_limit: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the leading reconstruction target without changing encoder input."""
    if prefix_out.ndim != 3 or mask.shape != prefix_out.shape[:2]:
        raise ValueError(f"invalid reconstruction inputs: prefix={prefix_out.shape} mask={mask.shape}")
    if token_limit < 0:
        raise ValueError(f"recon_token_limit must be non-negative, got {token_limit}")
    target_tokens = prefix_out.shape[1] if token_limit == 0 else token_limit
    if target_tokens > prefix_out.shape[1]:
        raise ValueError(f"recon_token_limit={target_tokens} exceeds encoder input length {prefix_out.shape[1]}")
    return prefix_out[:, :target_tokens], mask[:, :target_tokens]


def _forward_reconstruction(
    ae: _rl_token.RLTokenAutoencoder,
    prefix_out: torch.Tensor,
    mask: torch.Tensor,
    token_limit: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode the full input and decode only the requested reconstruction view."""
    target, target_mask = _reconstruction_view(prefix_out, mask, token_limit)
    z = ae.encode(prefix_out, mask)
    z_hat = ae.decode(z, target=target, mask=target_mask)
    return z, z_hat, target, target_mask


class ActionGroundedAutoencoder(torch.nn.Module):
    def __init__(
        self,
        ae: _rl_token.RLTokenAutoencoder,
        action_head: FlowActionExpert | None,
        future_head: FutureDeltaHead | DinoPooledPairHead | FutureHiddenSequenceHead | None = None,
        recon_token_limit: int = 0,
    ):
        super().__init__()
        if action_head is None and future_head is None and recon_token_limit == 0:
            raise ValueError("auxiliary wrapper needs at least one prediction head")
        self.ae = ae
        self.action_head = action_head
        self.future_head = future_head
        self.recon_token_limit = recon_token_limit

    def forward(
        self, prefix_out: torch.Tensor, mask: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        if self.ae.cfg.decoder_mode == "none":
            z = self.ae.encode(prefix_out, mask)
            z_hat = None
        else:
            z, z_hat, _, _ = _forward_reconstruction(self.ae, prefix_out, mask, self.recon_token_limit)
        action_prediction = None
        target_velocity = None
        if self.action_head is not None:
            if action is None:
                raise ValueError("action target is required when the action head is enabled")
            noise = torch.randn_like(action)
            beta = torch.distributions.Beta(
                torch.tensor(1.5, device=action.device), torch.tensor(1.0, device=action.device)
            )
            time = beta.sample((len(action),)).to(action.dtype)
            time = time * (1.0 - 2e-3) + 1e-3
            broadcast_time = time.reshape(-1, 1, 1)
            noisy_action = (1.0 - broadcast_time) * noise + broadcast_time * action
            target_velocity = action - noise
            action_prediction = self.action_head(noisy_action, time, z)
        future_prediction = self.future_head(z) if self.future_head is not None else None
        return z, z_hat, action_prediction, target_velocity, future_prediction


def _future_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    cosine_sequence: bool,
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError(f"future shape mismatch: pred={prediction.shape} target={target.shape}")
    if cosine_sequence:
        if prediction.ndim != 3 or mask.shape != prediction.shape[:2]:
            raise ValueError(f"future-hidden mask mismatch: pred={prediction.shape} mask={mask.shape}")
        distance = 1.0 - torch.nn.functional.cosine_similarity(prediction.float(), target.float(), dim=-1, eps=1e-8)
        valid = mask.float()
        return (distance * valid).sum() / valid.sum().clamp_min(1.0)
    if prediction.ndim == 3:
        if mask.shape != prediction.shape[:2]:
            raise ValueError(f"future-pair mask mismatch: pred={prediction.shape} mask={mask.shape}")
        valid = mask.float().unsqueeze(-1)
        square = (prediction.float() - target.float()).square() * valid
        mse_per_target = square.sum(dim=(0, 2)) / (
            valid.sum(dim=(0, 2)).clamp_min(1.0) * prediction.shape[-1]
        )
        # Preserve the single-target coefficient for both objectives:
        # outer_weight * (L_current + L_future), rather than halving each.
        return mse_per_target.sum()
    if prediction.ndim != 2 or mask.shape != prediction.shape[:1]:
        raise ValueError(f"future-delta mask mismatch: pred={prediction.shape} mask={mask.shape}")
    valid = mask.float().unsqueeze(-1)
    return ((prediction.float() - target.float()).square() * valid).sum() / (
        valid.sum().clamp_min(1.0) * prediction.shape[-1]
    )


def _flow_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked velocity MSE over all continuous normalized action channels."""
    if prediction.shape != target.shape or mask.shape != target.shape[:2]:
        raise ValueError(f"action shape mismatch: pred={prediction.shape} target={target.shape} mask={mask.shape}")
    valid = mask.float().unsqueeze(-1)
    return ((prediction.float() - target.float()).square() * valid).sum() / (
        valid.sum().clamp_min(1.0) * prediction.shape[-1]
    )


def _flow_metric_sums(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.float().unsqueeze(-1)
    square = (prediction.float() - target.float()).square() * valid
    return torch.stack([square.sum(), valid.sum() * prediction.shape[-1]]).to(torch.float64)


def _action_checkpoint_extra(
    step: int,
    metrics: dict[str, float],
    action_head: FlowActionExpert | None,
    args: Args,
    future_head: FutureDeltaHead | DinoPooledPairHead | FutureHiddenSequenceHead | None = None,
) -> dict[str, Any]:
    extra: dict[str, Any] = {
        "step": step,
        "recon_loss_weight": args.recon_loss_weight,
        "encoder_token_limit": args.prefix_token_limit,
        "recon_token_limit": args.recon_token_limit,
        **metrics,
    }
    if action_head is not None:
        extra["action_aux"] = {
            "hidden_dim": args.action_hidden_dim,
            "loss_weight": args.action_loss_weight,
            "kind": "wog_s_scale_flow_matching",
            "depth": args.action_depth,
            "heads": args.action_heads,
            "horizon": action_head.horizon,
            "action_dim": action_head.action_dim,
            "time_sampling": "Beta(1.5,1.0), eps=1e-3",
            "path": "x_t=(1-t)*noise+t*action; velocity=action-noise",
        }
        # Four-query checkpoints store the deployment readout only.
        # The action head supplies offline gradients and is omitted from these checkpoints.
        if args.arch not in (
            "four_query_readout", "four_query_siglip_prompt", "four_query_native_kv", "four_query_action_attention", "four_query_action_attention_v2"
        ):
            extra["action_aux"]["state_dict"] = {
                k: v.detach().cpu() for k, v in action_head.state_dict().items()
            }
        else:
            extra["action_aux"]["state_dict_saved"] = False
    if future_head is not None:
        future_aux: dict[str, Any] = {
            "hidden_dim": future_head.hidden_dim,
            "target_dim": future_head.target_dim,
            "loss_weight": args.future_loss_weight,
            "data_dir": args.future_data_dir,
            "state_dict": {k: v.detach().cpu() for k, v in future_head.state_dict().items()},
        }
        if isinstance(future_head, FutureHiddenSequenceHead):
            future_aux.update(
                {
                    "kind": "temporal_query_transformer_cosine",
                    "horizons": list(future_head.horizons),
                    "depth": future_head.depth,
                    "heads": future_head.heads,
                }
            )
        elif isinstance(future_head, DinoPooledPairHead):
            future_aux.update(
                {
                    "kind": "shared_mlp_pooled_dino_pair_mse",
                    "target_names": list(future_head.target_names),
                }
            )
        else:
            future_aux["kind"] = "two_layer_mlp_mse"
        extra["future_aux"] = future_aux
    return extra


def _distributed_context(device_spec: str) -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device_spec.startswith("cuda"):
        visible_devices = torch.cuda.device_count()
        if visible_devices <= local_rank:
            raise RuntimeError(
                f"CUDA-compatible PPU local rank {local_rank} is unavailable; visible_devices={visible_devices}"
            )
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(device_spec)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo", init_method="env://")
    return rank, local_rank, world_size, device


def _broadcast_run_dir(out_dir: str, rank: int) -> pathlib.Path:
    value: list[str | None] = [None]
    if rank == 0:
        value[0] = str(pathlib.Path(out_dir) / time.strftime("%Y%m%d_%H%M%S"))
    if dist.is_initialized():
        dist.broadcast_object_list(value, src=0)
    assert value[0] is not None
    run_dir = pathlib.Path(value[0])
    if rank == 0:
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=False)
    if dist.is_initialized():
        dist.barrier()
    return run_dir


def _split_groups(
    groups: np.ndarray,
    sources: np.ndarray,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac must be in (0,1), got {val_frac}")
    rng = np.random.default_rng(seed)
    val_groups: set[int] = set()
    split_summary: dict[str, Any] = {"sources": {}}
    for source in sorted(np.unique(sources).tolist()):
        source_groups = np.unique(groups[sources == source])
        shuffled = rng.permutation(source_groups)
        n_val = max(1, round(len(shuffled) * val_frac)) if len(shuffled) > 1 else 0
        n_val = min(n_val, max(0, len(shuffled) - 1))
        chosen = shuffled[:n_val]
        val_groups.update(int(x) for x in chosen)
        split_summary["sources"][str(int(source))] = {
            "n_groups": len(shuffled),
            "n_train_groups": int(len(shuffled) - n_val),
            "n_val_groups": int(n_val),
            "val_groups": [int(x) for x in sorted(chosen.tolist())],
        }
    val = np.isin(groups, np.asarray(sorted(val_groups), dtype=groups.dtype))
    train = ~val
    if not train.any() or not val.any():
        raise ValueError("trajectory split produced an empty train or validation set")
    return train, val, split_summary


def _rank_assign(partition: np.ndarray, world_size: int) -> np.ndarray:
    order = np.cumsum(partition, dtype=np.int64) - 1
    return np.where(partition, order % world_size, -1)


def _load_rank_partition(
    data_dir: pathlib.Path,
    max_samples: int,
    val_frac: float,
    seed: int,
    rank: int,
    world_size: int,
    action_data_dir: pathlib.Path | None = None,
    prefix_token_limit: int = 0,
    future_data_dir: pathlib.Path | None = None,
    feature_memmap_dir: pathlib.Path | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    dict[str, Any],
    dict[str, Any],
]:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))








    shards = sorted(data_dir.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shard_*.npz in {data_dir}")
    action_shards: list[pathlib.Path] = []
    action_meta: dict[str, Any] | None = None
    if action_data_dir is not None:
        action_meta = json.loads((action_data_dir / "meta.json").read_text(encoding="utf-8"))
        action_shards = sorted(action_data_dir.glob("shard_*.npz"))
        if [p.name for p in action_shards] != [p.name for p in shards]:
            raise ValueError("action sidecar shard names do not exactly match prefix shard names")
    future_shards: list[pathlib.Path] = []
    future_meta: dict[str, Any] | None = None
    future_array_key = "future_delta"
    if future_data_dir is not None:
        future_meta = json.loads((future_data_dir / "meta.json").read_text(encoding="utf-8"))
        if future_meta.get("format") == "rlt_future_hidden_sequence_sidecar_v1":
            future_array_key = "future_hidden"
        elif future_meta.get("format") == "rlt_dino_pooled_sidecar_v1":
            future_array_key = "dino_pooled"
        elif future_meta.get("format") == "rlt_dino_pooled_pair_sidecar_v1":
            future_array_key = "dino_pooled_pair"
        elif future_meta.get("format") == "rlt_privileged_pose_sidecar_v1":
            # The dedicated pose-only trainer reuses this partition/alignment
            # loader.  Pose is stored as one structured target per frame so its
            # [1, D] shape follows the existing masked sidecar contract.
            future_array_key = "privileged_pose"
        elif future_meta.get("format") != "rlt_future_delta_sidecar_v1":
            raise ValueError(f"unsupported future sidecar format: {future_meta.get('format')}")
        future_shards = sorted(future_data_dir.glob("shard_*.npz"))
        if [p.name for p in future_shards] != [p.name for p in shards]:
            raise ValueError("future sidecar shard names do not exactly match prefix shard names")

    group_parts: list[np.ndarray] = []
    source_parts: list[np.ndarray] = []
    shard_sizes: list[int] = []
    total = 0
    for shard in shards:
        with np.load(shard) as data:
            if "group_id" not in data or "source_id" not in data:
                raise ValueError(f"{shard} lacks group_id/source_id; use the labelled v2 collector")
            n = len(data["group_id"])
            take = n if max_samples <= 0 else min(n, max_samples - total)
            if take <= 0:
                break
            group_parts.append(np.asarray(data["group_id"][:take], dtype=np.int64))
            source_parts.append(np.asarray(data["source_id"][:take], dtype=np.int64))
            shard_sizes.append(take)
            total += take
    groups = np.concatenate(group_parts)
    sources = np.concatenate(source_parts)
    train_mask, val_mask, split_summary = _split_groups(groups, sources, val_frac, seed)
    train_rank = _rank_assign(train_mask, world_size)
    val_rank = _rank_assign(val_mask, world_size)

    local_train_count = int(np.count_nonzero(train_rank == rank))
    local_val_count = int(np.count_nonzero(val_rank == rank))
    if local_train_count == 0 or local_val_count == 0:
        raise RuntimeError(f"rank {rank} received an empty train or validation partition")

    # Preallocate the local partition once. Accumulating per-shard arrays and
    # calling concatenate temporarily doubles host RAM, which OOMs for the 24k
    # full-prefix dataset when all distributed ranks concatenate together.
    with np.load(shards[0]) as first:
        source_sample_shape = tuple(first["prefix_out"].shape[1:])
        source_mask_shape = tuple(first["prefix_mask"].shape[1:])
        x_dtype = first["prefix_out"].dtype
        mask_dtype = first["prefix_mask"].dtype
    if len(source_sample_shape) != 2 or source_mask_shape != source_sample_shape[:1]:
        raise ValueError(f"invalid source shard shapes: prefix={source_sample_shape} mask={source_mask_shape}")
    if prefix_token_limit < 0:
        raise ValueError(f"prefix_token_limit must be non-negative, got {prefix_token_limit}")
    source_max_tokens = int(source_sample_shape[0])
    kept_tokens = source_max_tokens if prefix_token_limit == 0 else int(prefix_token_limit)
    if kept_tokens > source_max_tokens:
        raise ValueError(f"prefix_token_limit={kept_tokens} exceeds stored prefix length {source_max_tokens}")
    sample_shape = (kept_tokens, int(source_sample_shape[1]))
    mask_shape = (kept_tokens,)
    def allocate_features(name: str, count: int) -> np.ndarray:
        shape = (count, *sample_shape)
        if feature_memmap_dir is None:
            return np.empty(shape, dtype=x_dtype)
        feature_memmap_dir.mkdir(parents=True, exist_ok=True)
        path = feature_memmap_dir / f"rank{rank}_{name}.npy"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite feature cache: {path}")
        return np.lib.format.open_memmap(path, mode="w+", dtype=x_dtype, shape=shape)

    x_tr = allocate_features("train", local_train_count)
    m_tr = np.empty((local_train_count, *mask_shape), dtype=mask_dtype)
    x_va = allocate_features("val", local_val_count)
    m_va = np.empty((local_val_count, *mask_shape), dtype=mask_dtype)
    a_tr: np.ndarray | None = None
    am_tr: np.ndarray | None = None
    a_va: np.ndarray | None = None
    am_va: np.ndarray | None = None
    if action_shards:
        with np.load(action_shards[0]) as first_action:
            action_shape = tuple(first_action["action_chunk"].shape[1:])
            action_mask_shape = tuple(first_action["action_mask"].shape[1:])
        if len(action_shape) != 2 or action_mask_shape != action_shape[:1]:
            raise ValueError(f"invalid action sidecar shapes: action={action_shape}, mask={action_mask_shape}")
        a_tr = np.empty((local_train_count, *action_shape), dtype=np.float16)
        am_tr = np.empty((local_train_count, *action_mask_shape), dtype=np.uint8)
        a_va = np.empty((local_val_count, *action_shape), dtype=np.float16)
        am_va = np.empty((local_val_count, *action_mask_shape), dtype=np.uint8)
    f_tr: np.ndarray | None = None
    fm_tr: np.ndarray | None = None
    f_va: np.ndarray | None = None
    fm_va: np.ndarray | None = None
    if future_shards:
        with np.load(future_shards[0]) as first_future:
            future_shape = tuple(first_future[future_array_key].shape[1:])
            future_mask_shape = tuple(first_future["future_mask"].shape[1:])
        if len(future_shape) != 2 or future_mask_shape != future_shape[:1]:
            raise ValueError(f"invalid future sidecar shapes: target={future_shape}, mask={future_mask_shape}")
        f_tr = np.empty((local_train_count, *future_shape), dtype=np.float16)
        fm_tr = np.empty((local_train_count, *future_mask_shape), dtype=np.uint8)
        f_va = np.empty((local_val_count, *future_shape), dtype=np.float16)
        fm_va = np.empty((local_val_count, *future_mask_shape), dtype=np.uint8)
    train_cursor = 0
    val_cursor = 0
    cursor = 0
    for shard_index, (shard, take) in enumerate(zip(shards[: len(shard_sizes)], shard_sizes, strict=True)):
        end = cursor + take
        local_train = np.flatnonzero(train_rank[cursor:end] == rank)
        local_val = np.flatnonzero(val_rank[cursor:end] == rank)
        if len(local_train) or len(local_val):
            with np.load(shard) as data:
                x = data["prefix_out"][:take, :kept_tokens]
                mask = data["prefix_mask"][:take, :kept_tokens]
                action_chunk = None
                action_mask = None
                future_delta = None
                future_mask = None
                if action_shards:
                    with np.load(action_shards[shard_index]) as action_data:
                        if len(action_data["action_chunk"]) != len(data["prefix_out"]):
                            raise ValueError(f"sidecar length mismatch for {shard.name}")
                        if not np.array_equal(action_data["episode_id"], data["episode_id"]):
                            raise ValueError(f"sidecar episode alignment mismatch for {shard.name}")
                        if not np.array_equal(action_data["frame_index"], data["frame_index"]):
                            raise ValueError(f"sidecar frame alignment mismatch for {shard.name}")
                        action_chunk = action_data["action_chunk"][:take]
                        action_mask = action_data["action_mask"][:take]
                if future_shards:
                    with np.load(future_shards[shard_index]) as future_data:
                        if len(future_data[future_array_key]) != len(data["prefix_out"]):
                            raise ValueError(f"future sidecar length mismatch for {shard.name}")
                        if not np.array_equal(future_data["episode_id"], data["episode_id"]):
                            raise ValueError(f"future sidecar episode alignment mismatch for {shard.name}")
                        if not np.array_equal(future_data["frame_index"], data["frame_index"]):
                            raise ValueError(f"future sidecar frame alignment mismatch for {shard.name}")
                        future_delta = future_data[future_array_key][:take]
                        future_mask = future_data["future_mask"][:take]
                if len(local_train):
                    next_train = train_cursor + len(local_train)
                    x_tr[train_cursor:next_train] = x[local_train]
                    m_tr[train_cursor:next_train] = mask[local_train]
                    if a_tr is not None and am_tr is not None:
                        assert action_chunk is not None
                        assert action_mask is not None
                        a_tr[train_cursor:next_train] = action_chunk[local_train]
                        am_tr[train_cursor:next_train] = action_mask[local_train]
                    if f_tr is not None and fm_tr is not None:
                        assert future_delta is not None
                        assert future_mask is not None
                        f_tr[train_cursor:next_train] = future_delta[local_train]
                        fm_tr[train_cursor:next_train] = future_mask[local_train]
                    train_cursor = next_train
                if len(local_val):
                    next_val = val_cursor + len(local_val)
                    x_va[val_cursor:next_val] = x[local_val]
                    m_va[val_cursor:next_val] = mask[local_val]
                    if a_va is not None and am_va is not None:
                        assert action_chunk is not None
                        assert action_mask is not None
                        a_va[val_cursor:next_val] = action_chunk[local_val]
                        am_va[val_cursor:next_val] = action_mask[local_val]
                    if f_va is not None and fm_va is not None:
                        assert future_delta is not None
                        assert future_mask is not None
                        f_va[val_cursor:next_val] = future_delta[local_val]
                        fm_va[val_cursor:next_val] = future_mask[local_val]
                    val_cursor = next_val
        cursor = end

    if train_cursor != local_train_count or val_cursor != local_val_count:
        raise RuntimeError(
            f"rank {rank} partition fill mismatch: "
            f"train={train_cursor}/{local_train_count}, val={val_cursor}/{local_val_count}"
        )
    if x_tr.ndim != 3 or m_tr.shape != x_tr.shape[:2]:
        raise ValueError(f"invalid shard shapes: x={x_tr.shape} mask={m_tr.shape}")
    meta = {
        **meta,
        "emb_dim": int(x_tr.shape[2]),
        "source_max_tokens": source_max_tokens,
        "max_tokens": int(x_tr.shape[1]),
        "prefix_token_limit": int(prefix_token_limit),
        "token_scope": "full_prefix" if kept_tokens == source_max_tokens else f"leading_{kept_tokens}",
    }
    if action_meta is not None:
        meta["action_sidecar"] = action_meta
    if future_meta is not None:
        meta["future_sidecar"] = future_meta
    counts = {
        "global_total": int(total),
        "global_train": int(train_mask.sum()),
        "global_val": int(val_mask.sum()),
        "local_train": len(x_tr),
        "local_val": len(x_va),
    }
    return (
        x_tr,
        m_tr,
        x_va,
        m_va,
        a_tr,
        am_tr,
        a_va,
        am_va,
        f_tr,
        fm_tr,
        f_va,
        fm_va,
        meta,
        {**split_summary, **counts},
    )


def _lr_at_step(step: int, args: Args) -> float:
    t = step - 1
    if args.lr_warmup_steps > 0 and t < args.lr_warmup_steps:
        initial = args.lr / (args.lr_warmup_steps + 1)
        return initial + (args.lr - initial) * (t / args.lr_warmup_steps)
    span = max(1, args.lr_decay_steps - args.lr_warmup_steps)
    progress = min(1.0, max(0.0, (t - args.lr_warmup_steps) / span))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return args.lr_decay_end + (args.lr - args.lr_decay_end) * cosine


@torch.no_grad()
def _evaluate(
    ae: _rl_token.RLTokenAutoencoder,
    x: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    micro_batch_size: int,
    *,
    bf16: bool,
    recon_token_limit: int = 0,
    diagnostic_samples_per_rank: int = 0,
    free_running_samples_per_rank: int = 0,
    n_image_tokens: int = 0,
    action_head: FlowActionExpert | None = None,
    action_target: np.ndarray | None = None,
    action_mask: np.ndarray | None = None,
    action_rollout_samples_per_rank: int = 0,
    action_rollout_steps: int = 10,
) -> dict[str, float]:
    """Evaluate reconstruction and information-throughput diagnostics.

    The primary MSE/EV always use the complete held-out split. For no-GT
    decoders this is latent-only reconstruction; for AR decoders it is
    teacher-forced reconstruction. Zero/shuffle measure whether an AR decoder
    is ignoring z_rl in favour of its previous GT tokens. A small fixed subset
    additionally receives strict free-running causal rollout.
    """
    ae.eval()
    action_enabled = action_head is not None
    if action_enabled != (action_target is not None and action_mask is not None):
        raise ValueError("action_head, action_target, and action_mask must be supplied together")
    if action_head is not None:
        action_head.eval()
    if recon_token_limit < 0:
        raise ValueError(f"recon_token_limit must be non-negative, got {recon_token_limit}")
    reconstruction_enabled = ae.cfg.decoder_mode != "none"
    reconstruction_tokens = x.shape[1] if recon_token_limit == 0 else recon_token_limit
    if reconstruction_tokens > x.shape[1]:
        raise ValueError(f"recon_token_limit={reconstruction_tokens} exceeds encoder input length {x.shape[1]}")
    rank = dist.get_rank() if dist.is_initialized() else 0
    action_rng = np.random.default_rng(20260826 + rank)
    # real_sse, target_sum, target_sq, valid_values, norm_sum, norm_sq,
    # n_samples, shuffled_sse, zero_sse, diagnostic_real_sse,
    # diagnostic_values, pair_cos_sum, pair_cos_count
    sums = torch.zeros(13, dtype=torch.float64, device=device)
    z_sum = torch.zeros(ae.cfg.rl_token_dim, dtype=torch.float64, device=device)
    z_sq_sum = torch.zeros_like(z_sum)
    position_sse = torch.zeros(
        reconstruction_tokens if reconstruction_enabled else 0, dtype=torch.float64, device=device
    )
    position_count = torch.zeros_like(position_sse)
    # sse, target_sum, target_sq, valid_values, samples,
    # image_sse, image_values, nonimage_sse, nonimage_values
    free_sums = torch.zeros(9, dtype=torch.float64, device=device)
    # Full flow SSE/count; diagnostic real/shuffled/zero SSE/count; generated
    # action SSE/count and gripper sign accuracy/count.
    action_sums = torch.zeros(12, dtype=torch.float64, device=device)
    diagnostic_limit = len(x) if diagnostic_samples_per_rank <= 0 else min(len(x), diagnostic_samples_per_rank)
    partner_shift = max(1, len(x) // 2)
    for start in range(0, len(x), micro_batch_size):
        xb = torch.as_tensor(x[start : start + micro_batch_size], dtype=torch.float32, device=device)
        mb = torch.as_tensor(mask[start : start + micro_batch_size], dtype=torch.float32, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            if reconstruction_enabled:
                z, z_hat, reconstruction_xb, reconstruction_mb = _forward_reconstruction(ae, xb, mb, recon_token_limit)
            else:
                z = ae.encode(xb, mb)
                z_hat = None
                reconstruction_xb = None
                reconstruction_mb = None
        z_float = z.float()
        norms = z_float.norm(dim=-1)
        if reconstruction_enabled:
            assert z_hat is not None
            assert reconstruction_xb is not None
            assert reconstruction_mb is not None
            valid = reconstruction_mb.to(torch.float32).unsqueeze(-1)
            target = reconstruction_xb.float()
            sq = (z_hat.float() - target).square() * valid
            valid_values = valid.sum() * target.shape[-1]
            position_sse += sq.sum(dim=(0, 2)).to(torch.float64)
            position_count += (reconstruction_mb.sum(dim=0) * target.shape[-1]).to(torch.float64)
            sums[0] += sq.sum().to(torch.float64)
            sums[1] += (target * valid).sum().to(torch.float64)
            sums[2] += (target.square() * valid).sum().to(torch.float64)
            sums[3] += valid_values.to(torch.float64)
        sums[4] += norms.sum().to(torch.float64)
        sums[5] += norms.square().sum().to(torch.float64)
        sums[6] += len(xb)
        z_sum += z_float.to(torch.float64).sum(dim=0)
        z_sq_sum += z_float.to(torch.float64).square().sum(dim=0)
        if action_head is not None:
            assert action_target is not None
            assert action_mask is not None
            ab = torch.as_tensor(action_target[start : start + len(xb)], dtype=torch.float32, device=device)
            amb = torch.as_tensor(action_mask[start : start + len(xb)], dtype=torch.float32, device=device)
            noise = torch.as_tensor(action_rng.standard_normal(ab.shape), dtype=torch.float32, device=device)
            time = torch.as_tensor(
                action_rng.beta(1.5, 1.0, size=len(ab)) * (1.0 - 2e-3) + 1e-3,
                dtype=torch.float32,
                device=device,
            )
            broadcast_time = time.reshape(-1, 1, 1)
            noisy_action = (1.0 - broadcast_time) * noise + broadcast_time * ab
            target_velocity = ab - noise
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                action_prediction = action_head(noisy_action, time, z)
            action_sums[:2] += _flow_metric_sums(action_prediction, target_velocity, amb)

        if start < diagnostic_limit:
            take = min(len(xb), diagnostic_limit - start)
            current_z = z[:take]
            partner_indices = (np.arange(start, start + take) + partner_shift) % len(x)
            partner_x = torch.as_tensor(x[partner_indices], dtype=torch.float32, device=device)
            partner_m = torch.as_tensor(mask[partner_indices], dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                shuffled_z = ae.encode(partner_x, partner_m)
                if reconstruction_enabled:
                    assert reconstruction_xb is not None
                    assert reconstruction_mb is not None
                    assert z_hat is not None
                    current_x = reconstruction_xb[:take]
                    current_m = reconstruction_mb[:take]
                    shuffled_hat = ae.decode(shuffled_z, target=current_x, mask=current_m)
                    zero_hat = ae.decode(torch.zeros_like(current_z), target=current_x, mask=current_m)
            if reconstruction_enabled:
                diagnostic_valid = current_m.to(torch.float32).unsqueeze(-1)
                diagnostic_count = diagnostic_valid.sum() * current_x.shape[-1]
                sums[7] += (
                    ((shuffled_hat.float() - current_x.float()).square() * diagnostic_valid).sum().to(torch.float64)
                )
                sums[8] += ((zero_hat.float() - current_x.float()).square() * diagnostic_valid).sum().to(torch.float64)
                sums[9] += (
                    ((z_hat[:take].float() - current_x.float()).square() * diagnostic_valid).sum().to(torch.float64)
                )
                sums[10] += diagnostic_count.to(torch.float64)
            pair_cos = torch.nn.functional.cosine_similarity(current_z.float(), shuffled_z.float(), dim=-1, eps=1e-8)
            sums[11] += pair_cos.sum().to(torch.float64)
            sums[12] += len(pair_cos)
            if action_head is not None:
                assert action_target is not None
                assert action_mask is not None
                diagnostic_action_target = torch.as_tensor(
                    action_target[start : start + take], dtype=torch.float32, device=device
                )
                diagnostic_action_mask = torch.as_tensor(
                    action_mask[start : start + take], dtype=torch.float32, device=device
                )
                diagnostic_noise = noise[:take]
                diagnostic_time = time[:take]
                diagnostic_noisy_action = noisy_action[:take]
                diagnostic_velocity = diagnostic_action_target - diagnostic_noise
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                    diagnostic_action_real = action_head(diagnostic_noisy_action, diagnostic_time, current_z)
                    diagnostic_action_shuffled = action_head(diagnostic_noisy_action, diagnostic_time, shuffled_z)
                    diagnostic_action_zero = action_head(
                        diagnostic_noisy_action, diagnostic_time, torch.zeros_like(current_z)
                    )
                real_stats = _flow_metric_sums(diagnostic_action_real, diagnostic_velocity, diagnostic_action_mask)
                shuffled_stats = _flow_metric_sums(
                    diagnostic_action_shuffled, diagnostic_velocity, diagnostic_action_mask
                )
                zero_stats = _flow_metric_sums(diagnostic_action_zero, diagnostic_velocity, diagnostic_action_mask)
                action_sums[2] += real_stats[0]
                action_sums[3] += shuffled_stats[0]
                action_sums[4] += zero_stats[0]
                action_sums[5] += real_stats[1]

    rollout_limit = min(len(x), max(0, action_rollout_samples_per_rank))
    if action_head is not None and rollout_limit:
        assert action_target is not None
        assert action_mask is not None
        rollout_rng = np.random.default_rng(20260826 + 100000 + rank)
        for start in range(0, rollout_limit, micro_batch_size):
            end = min(rollout_limit, start + micro_batch_size)
            xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=device)
            mb = torch.as_tensor(mask[start:end], dtype=torch.float32, device=device)
            ab = torch.as_tensor(action_target[start:end], dtype=torch.float32, device=device)
            amb = torch.as_tensor(action_mask[start:end], dtype=torch.float32, device=device)
            noise = torch.as_tensor(rollout_rng.standard_normal(ab.shape), dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                rollout_z = ae.encode(xb, mb)
                generated_action = action_head.sample(rollout_z, noise, action_rollout_steps)
            valid = amb.float().unsqueeze(-1)
            square = (generated_action.float() - ab).square() * valid
            action_sums[6] += square.sum().to(torch.float64)
            action_sums[7] += (valid.sum() * ab.shape[-1]).to(torch.float64)
            arm_square = square[..., :-1]
            action_sums[8] += arm_square.sum().to(torch.float64)
            action_sums[9] += (valid.sum() * (ab.shape[-1] - 1)).to(torch.float64)
            grip_correct = ((generated_action[..., -1] > 0) == (ab[..., -1] > 0)).float()
            action_sums[10] += (grip_correct * amb).sum().to(torch.float64)
            action_sums[11] += amb.sum().to(torch.float64)

    free_limit = min(len(x), max(0, free_running_samples_per_rank))
    if ae.cfg.decoder_mode == "autoregressive" and free_limit:
        for start in range(0, free_limit, micro_batch_size):
            end = min(free_limit, start + micro_batch_size)
            xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=device)
            mb = torch.as_tensor(mask[start:end], dtype=torch.float32, device=device)
            target, target_mask = _reconstruction_view(xb, mb, recon_token_limit)
            valid_positions = torch.nonzero(target_mask.to(torch.bool), as_tuple=False)
            generated_len = int(valid_positions[:, 1].max().item()) + 1 if len(valid_positions) else 1
            target = target[:, :generated_len]
            target_mask = target_mask[:, :generated_len]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                z = ae.encode(xb, mb)
                generated = ae.decode_free_running(z, generated_len)
            target_float = target.float()
            valid = target_mask.float().unsqueeze(-1)
            sq = (generated.float() - target_float).square() * valid
            values = valid.sum() * target_float.shape[-1]
            image_end = min(max(0, int(n_image_tokens)), generated_len)
            image_values = valid[:, :image_end].sum() * target_float.shape[-1]
            nonimage_values = valid[:, image_end:].sum() * target_float.shape[-1]
            free_sums[0] += sq.sum().to(torch.float64)
            free_sums[1] += (target_float * valid).sum().to(torch.float64)
            free_sums[2] += (target_float.square() * valid).sum().to(torch.float64)
            free_sums[3] += values.to(torch.float64)
            free_sums[4] += len(xb)
            free_sums[5] += sq[:, :image_end].sum().to(torch.float64)
            free_sums[6] += image_values.to(torch.float64)
            free_sums[7] += sq[:, image_end:].sum().to(torch.float64)
            free_sums[8] += nonimage_values.to(torch.float64)
    if dist.is_initialized():
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(z_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(z_sq_sum, op=dist.ReduceOp.SUM)
        if reconstruction_enabled:
            dist.all_reduce(position_sse, op=dist.ReduceOp.SUM)
            dist.all_reduce(position_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(free_sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(action_sums, op=dist.ReduceOp.SUM)
    n = max(1.0, float(sums[6]))
    norm_mean = float(sums[4]) / n
    norm_var = max(0.0, float(sums[5]) / n - norm_mean**2)
    feature_var = (z_sq_sum / n - (z_sum / n).square()).clamp_min(0.0)
    pair_cosine = float(sums[11]) / max(1.0, float(sums[12]))
    metrics = {
        "val_diagnostic_samples": float(sums[12]),
        "val_z_rl_norm_mean": norm_mean,
        "val_z_rl_norm_std": math.sqrt(norm_var),
        "val_z_feature_std_mean": float(feature_var.sqrt().mean()),
        "val_z_pair_cosine_mean": pair_cosine,
        "val_reconstruction_enabled": float(reconstruction_enabled),
    }
    if reconstruction_enabled:
        valid_values = max(1.0, float(sums[3]))
        real_mse = float(sums[0]) / valid_values
        target_mean = float(sums[1]) / valid_values
        target_var = max(1e-8, float(sums[2]) / valid_values - target_mean**2)
        real_ev = 1.0 - real_mse / target_var
        diagnostic_values = max(1.0, float(sums[10]))
        shuffled_mse = float(sums[7]) / diagnostic_values
        zero_mse = float(sums[8]) / diagnostic_values
        diagnostic_real_mse = float(sums[9]) / diagnostic_values
        position_mse = position_sse / position_count.clamp_min(1.0)
        valid_position_mse = position_mse[position_count > 0]
        image_end = min(max(0, int(n_image_tokens)), len(position_mse))
        image_sse = position_sse[:image_end].sum() if image_end else torch.zeros((), device=device)
        image_count = position_count[:image_end].sum() if image_end else torch.ones((), device=device)
        nonimage_sse = position_sse[image_end:].sum()
        nonimage_count = position_count[image_end:].sum().clamp_min(1.0)
        metrics.update(
            {
                # Backward-compatible aliases.
                "val_recon_loss": real_mse,
                "val_explained_variance": real_ev,
                "val_real_z_mse": real_mse,
                "val_real_z_explained_variance": real_ev,
                "val_diagnostic_real_z_mse": diagnostic_real_mse,
                "val_shuffled_z_mse": shuffled_mse,
                "val_zero_z_mse": zero_mse,
                "val_shuffled_z_mse_ratio": shuffled_mse / max(diagnostic_real_mse, 1e-12),
                "val_zero_z_mse_ratio": zero_mse / max(diagnostic_real_mse, 1e-12),
                "val_position_mse_mean": float(valid_position_mse.mean()),
                "val_position_mse_std": float(valid_position_mse.std(unbiased=False)),
                "val_position_mse_p90": float(torch.quantile(valid_position_mse, 0.9)),
                "val_position_mse_max": float(valid_position_mse.max()),
                "val_image_token_mse": float(image_sse / image_count.clamp_min(1.0)),
                "val_nonimage_token_mse": float(nonimage_sse / nonimage_count),
                "val_reconstruction_tokens": float(reconstruction_tokens),
            }
        )
        if ae.cfg.decoder_mode == "autoregressive":
            metrics["val_teacher_forced_mse"] = real_mse
            metrics["val_teacher_forced_explained_variance"] = real_ev
    if float(free_sums[4]) > 0:
        free_values = max(1.0, float(free_sums[3]))
        free_mse = float(free_sums[0]) / free_values
        free_mean = float(free_sums[1]) / free_values
        free_var = max(1e-8, float(free_sums[2]) / free_values - free_mean**2)
        metrics.update(
            {
                "val_free_running_mse": free_mse,
                "val_free_running_explained_variance": 1.0 - free_mse / free_var,
                "val_free_running_samples": float(free_sums[4]),
                "val_free_running_image_token_mse": float(free_sums[5]) / max(1.0, float(free_sums[6])),
                "val_free_running_nonimage_token_mse": float(free_sums[7]) / max(1.0, float(free_sums[8])),
            }
        )
    if action_head is not None:
        flow_mse = float(action_sums[0]) / max(1.0, float(action_sums[1]))
        diagnostic_count = max(1.0, float(action_sums[5]))
        diagnostic_real = float(action_sums[2]) / diagnostic_count
        diagnostic_shuffled = float(action_sums[3]) / diagnostic_count
        diagnostic_zero = float(action_sums[4]) / diagnostic_count
        metrics.update(
            {
                "val_action_loss": flow_mse,
                "val_flow_velocity_mse": flow_mse,
                "val_flow_diagnostic_real_z_mse": diagnostic_real,
                "val_flow_shuffled_z_mse": diagnostic_shuffled,
                "val_flow_zero_z_mse": diagnostic_zero,
                "val_flow_shuffled_z_mse_ratio": diagnostic_shuffled / max(diagnostic_real, 1e-12),
                "val_flow_zero_z_mse_ratio": diagnostic_zero / max(diagnostic_real, 1e-12),
            }
        )
        if float(action_sums[7]) > 0:
            metrics.update(
                {
                    "val_flow_rollout_action_mse": float(action_sums[6]) / float(action_sums[7]),
                    "val_flow_rollout_arm_mse": float(action_sums[8]) / max(1.0, float(action_sums[9])),
                    "val_flow_rollout_gripper_accuracy": float(action_sums[10]) / max(1.0, float(action_sums[11])),
                    "val_flow_rollout_samples": float(action_rollout_samples_per_rank),
                }
            )
        action_head.train()
    ae.train()
    return metrics


@torch.no_grad()
def _evaluate_future_delta(
    ae: _rl_token.RLTokenAutoencoder,
    future_head: FutureDeltaHead,
    x: np.ndarray,
    mask: np.ndarray,
    target_candidates: np.ndarray,
    target_masks: np.ndarray,
    device: torch.device,
    micro_batch_size: int,
    *,
    bf16: bool,
    diagnostic_samples_per_rank: int,
) -> dict[str, float]:
    """Evaluate the central horizon plus z shuffle/zero dependence checks."""
    if target_candidates.ndim != 3 or target_masks.shape != target_candidates.shape[:2]:
        raise ValueError(
            f"invalid future validation arrays: target={target_candidates.shape} mask={target_masks.shape}"
        )
    ae.eval()
    future_head.eval()
    center = target_candidates.shape[1] // 2
    target = target_candidates[:, center]
    valid_mask = target_masks[:, center]
    diagnostic_limit = len(x) if diagnostic_samples_per_rank <= 0 else min(len(x), diagnostic_samples_per_rank)
    partner_shift = max(1, len(x) // 2)
    # real SSE/count, target sum/square/count, diagnostic real/shuffle/zero SSE/count
    sums = torch.zeros(9, dtype=torch.float64, device=device)
    for start in range(0, len(x), micro_batch_size):
        end = min(len(x), start + micro_batch_size)
        xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=device)
        mb = torch.as_tensor(mask[start:end], dtype=torch.float32, device=device)
        fb = torch.as_tensor(target[start:end], dtype=torch.float32, device=device)
        fmb = torch.as_tensor(valid_mask[start:end], dtype=torch.float32, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            z = ae.encode(xb, mb)
            prediction = future_head(z)
        valid = fmb.unsqueeze(-1)
        square = (prediction.float() - fb).square() * valid
        count = valid.sum() * fb.shape[-1]
        sums[0] += square.sum().to(torch.float64)
        sums[1] += (fb * valid).sum().to(torch.float64)
        sums[2] += (fb.square() * valid).sum().to(torch.float64)
        sums[3] += count.to(torch.float64)
        if start < diagnostic_limit:
            take = min(end - start, diagnostic_limit - start)
            partner = (np.arange(start, start + take) + partner_shift) % len(x)
            partner_x = torch.as_tensor(x[partner], dtype=torch.float32, device=device)
            partner_m = torch.as_tensor(mask[partner], dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                shuffled = future_head(ae.encode(partner_x, partner_m))
                zero = future_head(torch.zeros_like(z[:take]))
            diagnostic_target = fb[:take]
            diagnostic_valid = fmb[:take].unsqueeze(-1)
            diagnostic_count = diagnostic_valid.sum() * fb.shape[-1]
            sums[4] += (
                ((prediction[:take].float() - diagnostic_target).square() * diagnostic_valid).sum().to(torch.float64)
            )
            sums[5] += ((shuffled.float() - diagnostic_target).square() * diagnostic_valid).sum().to(torch.float64)
            sums[6] += ((zero.float() - diagnostic_target).square() * diagnostic_valid).sum().to(torch.float64)
            sums[7] += diagnostic_count.to(torch.float64)
            sums[8] += fmb[:take].sum().to(torch.float64)
    if dist.is_initialized():
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    count = max(1.0, float(sums[3]))
    mse = float(sums[0]) / count
    mean = float(sums[1]) / count
    variance = max(1e-8, float(sums[2]) / count - mean**2)
    diagnostic_count = max(1.0, float(sums[7]))
    diagnostic_real = float(sums[4]) / diagnostic_count
    diagnostic_shuffled = float(sums[5]) / diagnostic_count
    diagnostic_zero = float(sums[6]) / diagnostic_count
    future_head.train()
    ae.train()
    return {
        "val_future_loss": mse,
        "val_future_mse": mse,
        "val_future_explained_variance": 1.0 - mse / variance,
        "val_future_diagnostic_real_z_mse": diagnostic_real,
        "val_future_shuffled_z_mse": diagnostic_shuffled,
        "val_future_zero_z_mse": diagnostic_zero,
        "val_future_shuffled_z_mse_ratio": diagnostic_shuffled / max(diagnostic_real, 1e-12),
        "val_future_zero_z_mse_ratio": diagnostic_zero / max(diagnostic_real, 1e-12),
        "val_future_diagnostic_samples": float(sums[8]),
    }


@torch.no_grad()
def _evaluate_future_hidden(
    ae: _rl_token.RLTokenAutoencoder,
    future_head: FutureHiddenSequenceHead,
    x: np.ndarray,
    mask: np.ndarray,
    targets: np.ndarray,
    target_masks: np.ndarray,
    device: torch.device,
    micro_batch_size: int,
    *,
    bf16: bool,
    diagnostic_samples_per_rank: int,
) -> dict[str, float]:
    if targets.ndim != 3 or target_masks.shape != targets.shape[:2]:
        raise ValueError(f"invalid future-hidden arrays: target={targets.shape} mask={target_masks.shape}")
    if targets.shape[1] != len(future_head.horizons) or targets.shape[2] != future_head.target_dim:
        raise ValueError(
            f"future-hidden target/head mismatch: target={targets.shape[1:]} "
            f"head={(len(future_head.horizons), future_head.target_dim)}"
        )
    ae.eval()
    future_head.eval()
    horizon_sums = torch.zeros((3, len(future_head.horizons)), dtype=torch.float64, device=device)
    # diagnostic real/shuffled/zero cosine sums and valid count.
    diagnostics = torch.zeros(4, dtype=torch.float64, device=device)
    diagnostic_limit = len(x) if diagnostic_samples_per_rank <= 0 else min(len(x), diagnostic_samples_per_rank)
    partner_shift = max(1, len(x) // 2)
    for start in range(0, len(x), micro_batch_size):
        end = min(len(x), start + micro_batch_size)
        xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=device)
        mb = torch.as_tensor(mask[start:end], dtype=torch.float32, device=device)
        fb = torch.as_tensor(targets[start:end], dtype=torch.float32, device=device)
        fmb = torch.as_tensor(target_masks[start:end], dtype=torch.float32, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            z = ae.encode(xb, mb)
            prediction = future_head(z)
        cosine = torch.nn.functional.cosine_similarity(prediction.float(), fb, dim=-1, eps=1e-8)
        copy_cosine = torch.nn.functional.cosine_similarity(z.float().unsqueeze(1).expand_as(fb), fb, dim=-1, eps=1e-8)
        horizon_sums[0] += (cosine * fmb).sum(dim=0).to(torch.float64)
        horizon_sums[1] += (copy_cosine * fmb).sum(dim=0).to(torch.float64)
        horizon_sums[2] += fmb.sum(dim=0).to(torch.float64)
        if start < diagnostic_limit:
            take = min(end - start, diagnostic_limit - start)
            partner = (np.arange(start, start + take) + partner_shift) % len(x)
            partner_x = torch.as_tensor(x[partner], dtype=torch.float32, device=device)
            partner_m = torch.as_tensor(mask[partner], dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                shuffled = future_head(ae.encode(partner_x, partner_m))
                zero = future_head(torch.zeros_like(z[:take]))
            valid = fmb[:take]
            target = fb[:take]
            real_cosine = cosine[:take]
            shuffled_cosine = torch.nn.functional.cosine_similarity(shuffled.float(), target, dim=-1, eps=1e-8)
            zero_cosine = torch.nn.functional.cosine_similarity(zero.float(), target, dim=-1, eps=1e-8)
            diagnostics[0] += (real_cosine * valid).sum().to(torch.float64)
            diagnostics[1] += (shuffled_cosine * valid).sum().to(torch.float64)
            diagnostics[2] += (zero_cosine * valid).sum().to(torch.float64)
            diagnostics[3] += valid.sum().to(torch.float64)
    if dist.is_initialized():
        dist.all_reduce(horizon_sums, op=dist.ReduceOp.SUM)
        dist.all_reduce(diagnostics, op=dist.ReduceOp.SUM)
    counts = horizon_sums[2].clamp_min(1.0)
    cosine_by_horizon = horizon_sums[0] / counts
    copy_by_horizon = horizon_sums[1] / counts
    total_count = float(horizon_sums[2].sum().clamp_min(1.0))
    cosine_mean = float(horizon_sums[0].sum()) / total_count
    copy_mean = float(horizon_sums[1].sum()) / total_count
    diagnostic_count = max(1.0, float(diagnostics[3]))
    diagnostic_real = float(diagnostics[0]) / diagnostic_count
    diagnostic_shuffled = float(diagnostics[1]) / diagnostic_count
    diagnostic_zero = float(diagnostics[2]) / diagnostic_count
    metrics = {
        "val_future_loss": 1.0 - cosine_mean,
        "val_future_cosine_mean": cosine_mean,
        "val_future_copy_cosine_mean": copy_mean,
        "val_future_gain_over_copy": cosine_mean - copy_mean,
        "val_future_diagnostic_real_z_cosine": diagnostic_real,
        "val_future_shuffled_z_cosine": diagnostic_shuffled,
        "val_future_zero_z_cosine": diagnostic_zero,
        "val_future_shuffled_z_distance_ratio": (1.0 - diagnostic_shuffled) / max(1e-12, 1.0 - diagnostic_real),
        "val_future_zero_z_distance_ratio": (1.0 - diagnostic_zero) / max(1e-12, 1.0 - diagnostic_real),
        "val_future_diagnostic_samples": float(diagnostics[3]),
    }
    for index, horizon in enumerate(future_head.horizons):
        metrics[f"val_future_h{horizon}_cosine"] = float(cosine_by_horizon[index])
        metrics[f"val_future_h{horizon}_copy_cosine"] = float(copy_by_horizon[index])
        metrics[f"val_future_h{horizon}_valid"] = float(horizon_sums[2, index])
    future_head.train()
    ae.train()
    return metrics


@torch.no_grad()
def _evaluate_dino_pooled_pair(
    ae: _rl_token.RLTokenAutoencoder,
    future_head: DinoPooledPairHead,
    x: np.ndarray,
    mask: np.ndarray,
    targets: np.ndarray,
    target_masks: np.ndarray,
    device: torch.device,
    micro_batch_size: int,
    *,
    bf16: bool,
    diagnostic_samples_per_rank: int,
) -> dict[str, float]:
    """Evaluate equal-weight current/future DINO reconstruction and dependence on z."""
    if targets.ndim != 3 or targets.shape[1:] != (2, future_head.target_dim):
        raise ValueError(f"invalid DINO-pair validation target: {targets.shape}")
    if target_masks.shape != targets.shape[:2]:
        raise ValueError(f"invalid DINO-pair validation mask: {target_masks.shape}")
    ae.eval()
    future_head.eval()
    diagnostic_limit = len(x) if diagnostic_samples_per_rank <= 0 else min(len(x), diagnostic_samples_per_rank)
    partner_shift = max(1, len(x) // 2)
    # total SSE, target sum/square/value count, shuffled/zero SSE and diagnostic
    # value count, followed by current and future SSE/value count pairs.
    sums = torch.zeros(13, dtype=torch.float64, device=device)
    for start in range(0, len(x), micro_batch_size):
        end = min(len(x), start + micro_batch_size)
        xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=device)
        mb = torch.as_tensor(mask[start:end], dtype=torch.float32, device=device)
        target = torch.as_tensor(targets[start:end], dtype=torch.float32, device=device)
        target_mask = torch.as_tensor(target_masks[start:end], dtype=torch.float32, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            z = ae.encode(xb, mb)
            prediction = future_head(z)
        valid = target_mask.unsqueeze(-1)
        square = (prediction.float() - target).square() * valid
        value_count = valid.sum() * target.shape[-1]
        sums[0] += square.sum().to(torch.float64)
        sums[1] += (target * valid).sum().to(torch.float64)
        sums[2] += (target.square() * valid).sum().to(torch.float64)
        sums[3] += value_count.to(torch.float64)
        for target_index, offset in enumerate((8, 10)):
            target_valid = valid[:, target_index]
            sums[offset] += square[:, target_index].sum().to(torch.float64)
            sums[offset + 1] += (target_valid.sum() * target.shape[-1]).to(torch.float64)
        if start < diagnostic_limit:
            take = min(end - start, diagnostic_limit - start)
            partner = (np.arange(start, start + take) + partner_shift) % len(x)
            partner_x = torch.as_tensor(x[partner], dtype=torch.float32, device=device)
            partner_m = torch.as_tensor(mask[partner], dtype=torch.float32, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                shuffled = future_head(ae.encode(partner_x, partner_m))
                zero = future_head(torch.zeros_like(z[:take]))
            diagnostic_target = target[:take]
            diagnostic_valid = valid[:take]
            sums[12] += (square[:take]).sum().to(torch.float64)
            sums[4] += (
                ((shuffled.float() - diagnostic_target).square() * diagnostic_valid).sum().to(torch.float64)
            )
            sums[5] += ((zero.float() - diagnostic_target).square() * diagnostic_valid).sum().to(torch.float64)
            sums[6] += (diagnostic_valid.sum() * target.shape[-1]).to(torch.float64)
            sums[7] += target_mask[:take].sum().to(torch.float64)
    if dist.is_initialized():
        dist.all_reduce(sums, op=dist.ReduceOp.SUM)
    count = max(1.0, float(sums[3]))
    mse = float(sums[0]) / count
    current_mse = float(sums[8]) / max(1.0, float(sums[9]))
    future_mse = float(sums[10]) / max(1.0, float(sums[11]))
    target_mean = float(sums[1]) / count
    target_variance = max(1e-8, float(sums[2]) / count - target_mean**2)
    diagnostic_count = max(1.0, float(sums[6]))
    diagnostic_real_mse = float(sums[12]) / diagnostic_count
    shuffled_mse = float(sums[4]) / diagnostic_count
    zero_mse = float(sums[5]) / diagnostic_count
    future_head.train()
    ae.train()
    return {
        "val_future_loss": current_mse + future_mse,
        "val_future_mse": mse,
        "val_future_explained_variance": 1.0 - mse / target_variance,
        "val_future_shuffled_z_mse": shuffled_mse,
        "val_future_zero_z_mse": zero_mse,
        "val_future_diagnostic_real_z_mse": diagnostic_real_mse,
        "val_future_shuffled_z_mse_ratio": shuffled_mse / max(diagnostic_real_mse, 1e-12),
        "val_future_zero_z_mse_ratio": zero_mse / max(diagnostic_real_mse, 1e-12),
        "val_future_diagnostic_samples": float(sums[7]),
        "val_dino_current_mse": current_mse,
        "val_dino_future_mse": future_mse,
    }


def _evaluate_future(
    ae: _rl_token.RLTokenAutoencoder,
    future_head: FutureDeltaHead | DinoPooledPairHead | FutureHiddenSequenceHead,
    x: np.ndarray,
    mask: np.ndarray,
    targets: np.ndarray,
    target_masks: np.ndarray,
    device: torch.device,
    micro_batch_size: int,
    *,
    bf16: bool,
    diagnostic_samples_per_rank: int,
) -> dict[str, float]:
    if isinstance(future_head, FutureHiddenSequenceHead):
        return _evaluate_future_hidden(
            ae,
            future_head,
            x,
            mask,
            targets,
            target_masks,
            device,
            micro_batch_size,
            bf16=bf16,
            diagnostic_samples_per_rank=diagnostic_samples_per_rank,
        )
    if isinstance(future_head, DinoPooledPairHead):
        return _evaluate_dino_pooled_pair(
            ae,
            future_head,
            x,
            mask,
            targets,
            target_masks,
            device,
            micro_batch_size,
            bf16=bf16,
            diagnostic_samples_per_rank=diagnostic_samples_per_rank,
        )
    return _evaluate_future_delta(
        ae,
        future_head,
        x,
        mask,
        targets,
        target_masks,
        device,
        micro_batch_size,
        bf16=bf16,
        diagnostic_samples_per_rank=diagnostic_samples_per_rank,
    )


def validate_hidden_source(args: Args, meta: dict) -> None:
    if args.prefix_hidden_source not in (
        "final_norm", "h17_input_norm", "siglip_last_hidden_state", "siglip_native_plus_input_language",
        "resnet10_layer4_spatial",
    ):
        raise ValueError("Unknown AE prefix_hidden_source")
    actual = meta.get("prefix_hidden_source", "final_norm")
    if actual != args.prefix_hidden_source:
        raise ValueError(f"AE hidden source mismatch: data={actual}, requested={args.prefix_hidden_source}")
    if actual == "resnet10_layer4_spatial":
        from openpi.rlt.resnet_spatial_fourq import validate_training_contract

        validate_training_contract(args, meta)
    if actual == "h17_input_norm" and meta.get("feature_source") != "hidden":
        raise ValueError("h17 action/reconstruction AE requires actual prefix hidden tensors")






def main(args: Args) -> None:
    rank, local_rank, world_size, device = _distributed_context(args.device)
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s %(levelname)s rank={rank} %(name)s: %(message)s",
        force=True,
    )
    if not args.data_dir:
        raise ValueError("--args.data-dir is required")
    validate_hidden_source(args, json.loads((pathlib.Path(args.data_dir) / "meta.json").read_text()))
    if args.split_mode != "trajectory":
        raise ValueError("this trainer intentionally supports only --args.split-mode trajectory")
    if args.micro_batch_size <= 0 or args.gradient_accumulation_steps <= 0:
        raise ValueError("micro batch and gradient accumulation must be positive")
    if args.val_every <= 0 or args.ckpt_every < 0:
        raise ValueError("val_every must be positive and ckpt_every must be non-negative")
    if args.recon_loss_weight < 0:
        raise ValueError("reconstruction loss weight must be non-negative")
    if args.recon_token_limit < 0:
        raise ValueError("reconstruction token limit must be non-negative")
    if args.action_data_dir:
        if min(args.action_hidden_dim, args.action_depth, args.action_heads) <= 0 or args.action_loss_weight <= 0:
            raise ValueError("flow expert dimensions and loss weight must be positive")
        if args.action_grad_diagnostics_every < 0:
            raise ValueError("action gradient interval must be non-negative")
        if args.action_val_rollout_samples_per_rank < 0 or args.action_val_rollout_steps <= 0:
            raise ValueError("flow rollout sample count must be non-negative and steps positive")
    if args.future_data_dir and (
        min(args.future_hidden_dim, args.future_depth, args.future_heads) <= 0 or args.future_loss_weight <= 0
    ):
        raise ValueError("future head dimension and loss weight must be positive")
    if args.recon_loss_weight == 0 and not args.action_data_dir and not args.future_data_dir:
        raise ValueError("at least one of reconstruction, action, or future supervision must be enabled")
    if args.arch in (
        "four_query_readout", "four_query_siglip_prompt", "four_query_native_kv", "four_query_action_attention", "four_query_action_attention_v2"
    ):
        allowed_modes = ("none", "autoregressive") if args.arch == "four_query_readout" else ("none",)
        if args.decoder_mode not in allowed_modes:
            raise ValueError(f"{args.arch} requires decoder mode in {allowed_modes}")
        if args.decoder_mode == "none" and args.recon_loss_weight != 0:
            raise ValueError("encoder-only four-query readouts require reconstruction loss weight 0")
        if args.decoder_mode == "autoregressive" and args.recon_loss_weight <= 0:
            raise ValueError("four_query_readout AR-GT requires a positive reconstruction loss weight")
        if (
            min(
                args.query_num_queries,
                args.query_hidden_dim,
                args.query_num_heads,
                args.query_ff_multiplier,
                args.query_num_layers,
            )
            <= 0
        ):
            raise ValueError("four-query readout dimensions must be positive")
        if args.query_num_self_attention_layers < 0:
            raise ValueError("query_num_self_attention_layers must be non-negative")
        if args.query_global_cosine_temperature <= 0:
            raise ValueError("query_global_cosine_temperature must be positive")
        if args.query_global_cosine_mixing and (
            args.query_num_queries != 4
            or args.query_num_layers != 1
            or args.query_num_self_attention_layers != 0
        ):
            raise ValueError(
                "query_global_cosine_mixing requires four queries, one cross layer, and no self-attention blocks"
            )
    if (
        args.val_diagnostic_samples_per_rank < 0
        or args.val_free_running_samples_per_rank < 0
        or args.val_free_running_every < 0
    ):
        raise ValueError("validation diagnostic sample counts must be non-negative")
    if args.decoder_mode != "autoregressive" and args.val_free_running_samples_per_rank:
        raise ValueError("free-running validation is only valid for autoregressive decoders")
    if args.val_free_running_samples_per_rank > 0 and args.val_free_running_every <= 0:
        raise ValueError("positive free-running samples require val_free_running_every > 0")
    if args.val_free_running_every % args.val_every != 0:
        raise ValueError("val_free_running_every must be divisible by val_every")
    if args.bf16 and device.type == "cuda":
        try:
            torch.empty(1, dtype=torch.bfloat16, device=device)
        except RuntimeError as exc:
            raise RuntimeError("BF16 allocation failed on this device/runtime") from exc

    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)
    rng = np.random.default_rng(args.seed + rank)

    (
        x_tr,
        m_tr,
        x_va,
        m_va,
        a_tr,
        am_tr,
        a_va,
        am_va,
        f_tr,
        fm_tr,
        f_va,
        fm_va,
        meta,
        split,
    ) = _load_rank_partition(
        pathlib.Path(args.data_dir),
        args.max_samples,
        args.val_frac,
        args.seed,
        rank,
        world_size,
        pathlib.Path(args.action_data_dir) if args.action_data_dir else None,
        args.prefix_token_limit,
        pathlib.Path(args.future_data_dir) if args.future_data_dir else None,
        pathlib.Path(args.feature_memmap_dir) if args.feature_memmap_dir else None,
    )
    logger.warning(
        "rank %d/%d loaded train=%d val=%d host_RAM=%.2fGB",
        rank,
        world_size,
        len(x_tr),
        len(x_va),
        (x_tr.nbytes + x_va.nbytes) / 1e9,
    )
    if args.arch == "four_query_native_kv":
        if (
            int(meta["emb_dim"]) != 512
            or int(meta["max_tokens"]) != 968
            or meta.get("native_kv_format") != "final_vlm_layer_rope_key_256_plus_value_256"
        ):
            raise ValueError("four_query_native_kv requires the full 968-token native VLM K/V dataset")
    if args.arch == "four_query_action_attention_v2":
        from openpi.rlt.action_ablation import packed_format

        if (int(meta["emb_dim"]) not in (336, 1056) or int(meta["max_tokens"]) != 968
                or meta.get("action_attention_format") != packed_format(int(meta["emb_dim"]) == 1056)):
            raise ValueError("v2 action readout requires matching last/all10 packed full-prefix data")
    if args.arch == "four_query_action_attention":
        if (
            int(meta["emb_dim"]) != 336
            or int(meta["max_tokens"]) != 968
            or meta.get("action_attention_format")
            != "t01_final_ae_q0q9_to_vlm_kv_value256_plus_attention80"
        ):
            raise ValueError("four_query_action_attention requires packed t≈0.1 AE-to-VLM attention data")
    reconstruction_tokens = int(meta["max_tokens"]) if args.recon_token_limit == 0 else args.recon_token_limit
    if reconstruction_tokens > int(meta["max_tokens"]):
        raise ValueError(
            f"recon_token_limit={reconstruction_tokens} exceeds retained encoder prefix length {meta['max_tokens']}"
        )
    meta["recon_token_limit"] = int(args.recon_token_limit)
    meta["reconstruction_tokens"] = reconstruction_tokens
    meta["reconstruction_scope"] = (
        meta["token_scope"]
        if reconstruction_tokens == int(meta["max_tokens"])
        else f"leading_{reconstruction_tokens}_from_{meta['token_scope']}"
    )

    cfg = _rl_token.RLTokenConfig(
        emb_dim=int(meta["emb_dim"]),
        prefix_hidden_source=args.prefix_hidden_source,
        max_tokens=int(meta["max_tokens"]),
        rl_token_dim=args.rl_token_dim if args.rl_token_dim > 0 else int(meta["emb_dim"]),
        arch=args.arch,  # type: ignore[arg-type]
        decoder_mode=args.decoder_mode,  # type: ignore[arg-type]
        d_model=args.d_model,
        n_heads=args.n_heads,
        ff_dim=args.ff_dim,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dropout=args.dropout,
        query_num_queries=args.query_num_queries,
        query_hidden_dim=args.query_hidden_dim,
        query_num_heads=args.query_num_heads,
        query_ff_multiplier=args.query_ff_multiplier,
        query_num_layers=args.query_num_layers,
        query_num_self_attention_layers=args.query_num_self_attention_layers,
        query_global_cosine_mixing=args.query_global_cosine_mixing,
        query_global_cosine_temperature=args.query_global_cosine_temperature,
        query_group_mode=args.query_group_mode,  # type: ignore[arg-type]
        query_image_token_count=int(meta.get("n_image_tokens", 0)),
        query_tokens_per_image=args.query_tokens_per_image,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    ae = _rl_token.RLTokenAutoencoder(cfg).to(device)
    action_head: FlowActionExpert | None = None
    future_head: FutureDeltaHead | DinoPooledPairHead | FutureHiddenSequenceHead | None = None
    train_model: torch.nn.Module = ae
    if args.action_data_dir:
        if a_tr is None or am_tr is None or a_va is None or am_va is None:
            raise RuntimeError("action sidecar was requested but no aligned action arrays were loaded")
        action_meta = meta["action_sidecar"]
        action_head = FlowActionExpert(
            cfg.rl_token_dim,
            args.action_hidden_dim,
            args.action_depth,
            args.action_heads,
            int(action_meta["horizon"]),
            int(action_meta["action_dim"]),
        ).to(device)
    if args.future_data_dir:
        if f_tr is None or fm_tr is None or f_va is None or fm_va is None:
            raise RuntimeError("future sidecar was requested but no aligned future arrays were loaded")
        future_meta = meta["future_sidecar"]
        if future_meta.get("format") == "rlt_future_hidden_sequence_sidecar_v1":
            if int(future_meta["target_dim"]) != cfg.rl_token_dim:
                raise ValueError(f"future-hidden target dim {future_meta['target_dim']} != z_rl dim {cfg.rl_token_dim}")
            future_head = FutureHiddenSequenceHead(
                cfg.rl_token_dim,
                args.future_hidden_dim,
                tuple(int(value) for value in future_meta["horizons"]),
                args.future_depth,
                args.future_heads,
            ).to(device)
        elif future_meta.get("format") == "rlt_dino_pooled_pair_sidecar_v1":
            if tuple(future_meta.get("target_names", ())) != ("current", "future"):
                raise ValueError(f"invalid DINO-pair target order: {future_meta.get('target_names')}")
            future_head = DinoPooledPairHead(
                cfg.rl_token_dim,
                args.future_hidden_dim,
                int(future_meta["target_dim"]),
            ).to(device)
        else:
            future_head = FutureDeltaHead(
                cfg.rl_token_dim,
                args.future_hidden_dim,
                int(future_meta["target_dim"]),
            ).to(device)
    uses_wrapper = action_head is not None or future_head is not None or args.recon_token_limit > 0
    if uses_wrapper:
        train_model = ActionGroundedAutoencoder(
            ae,
            action_head,
            future_head,
            recon_token_limit=args.recon_token_limit,
        )
    n_params = sum(p.numel() for p in train_model.parameters())
    if world_size > 1:
        if device.type == "cuda":
            train_model = DistributedDataParallel(train_model, device_ids=[local_rank], output_device=local_rank)
        else:
            train_model = DistributedDataParallel(train_model)

    opt = torch.optim.AdamW(
        train_model.parameters(),
        lr=_lr_at_step(1, args),
        betas=(args.adam_b1, args.adam_b2),
        weight_decay=args.weight_decay,
    )
    run_dir = _broadcast_run_dir(args.out_dir, rank)
    log_path = run_dir / "train_log.jsonl"
    wandb_run: Any | None = None
    if rank == 0:
        (run_dir / "args.json").write_text(
            json.dumps(dataclasses.asdict(args), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        log_path.write_text("", encoding="utf-8")
        effective_batch = args.micro_batch_size * args.gradient_accumulation_steps * world_size
        if args.wandb_project:
            try:
                import wandb
            except ImportError as exc:
                raise RuntimeError(
                    "W&B logging was requested but wandb is not installed in the PPU Python environment"
                ) from exc
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                name=args.wandb_run_name or run_dir.name,
                mode=args.wandb_mode,
                dir=str(run_dir),
                config={
                    "args": dataclasses.asdict(args),
                    "model": dataclasses.asdict(cfg),
                    "data_meta": meta,
                    "split": split,
                    "world_size": world_size,
                    "global_batch_size": effective_batch,
                    "n_params": n_params,
                },
            )
            logger.info("wandb run: %s", wandb_run.url or f"mode={args.wandb_mode}")
        logger.info(
            "AE params=%.2fM d_model=%d ff=%d decoder=%s | micro=%d accum=%d world=%d global_batch=%d presentations=%d",
            n_params / 1e6,
            cfg.d_model,
            cfg.ff_dim,
            cfg.decoder_mode,
            args.micro_batch_size,
            args.gradient_accumulation_steps,
            world_size,
            effective_batch,
            effective_batch * args.num_steps,
        )
        logger.info(
            "token scopes: encoder=%d reconstruction=%d (%s)",
            cfg.max_tokens,
            reconstruction_tokens,
            meta["reconstruction_scope"],
        )
        if action_head is not None:
            logger.info(
                "flow action expert: horizon=%d dim=%d hidden=%d depth=%d heads=%d recon_weight=%.4g action_weight=%.4g",
                action_head.horizon,
                action_head.action_dim,
                args.action_hidden_dim,
                args.action_depth,
                args.action_heads,
                args.recon_loss_weight,
                args.action_loss_weight,
            )
        if future_head is not None:
            if isinstance(future_head, FutureHiddenSequenceHead):
                logger.info(
                    "future hidden sequence: horizons=%s target_dim=%d hidden=%d depth=%d heads=%d weight=%.4g",
                    future_head.horizons,
                    future_head.target_dim,
                    future_head.hidden_dim,
                    future_head.depth,
                    future_head.heads,
                    args.future_loss_weight,
                )
            elif isinstance(future_head, DinoPooledPairHead):
                logger.info(
                    "pooled DINO pair reconstruction: targets=%s horizons=%s dim=%d hidden=%d weight=%.4g",
                    future_head.target_names,
                    meta["future_sidecar"]["horizons"],
                    future_head.target_dim,
                    future_head.hidden_dim,
                    args.future_loss_weight,
                )
            elif meta["future_sidecar"].get("format") == "rlt_dino_pooled_sidecar_v1":
                logger.info(
                    "pooled DINO reconstruction: mode=%s horizons=%s target=%s dim=%d hidden=%d weight=%.4g",
                    meta["future_sidecar"]["mode"],
                    meta["future_sidecar"]["horizons"],
                    meta["future_sidecar"]["target"],
                    future_head.target_dim,
                    future_head.hidden_dim,
                    args.future_loss_weight,
                )
            else:
                logger.info(
                    "future delta head: target=%s horizon=%s jitter=%s dim=%d hidden=%d weight=%.4g",
                    meta["future_sidecar"]["target"],
                    meta["future_sidecar"]["horizon"],
                    meta["future_sidecar"]["jitter"],
                    future_head.target_dim,
                    future_head.hidden_dim,
                    args.future_loss_weight,
                )
        logger.info("trajectory split: %s", split)

    best_val = float("inf")
    best_teacher_forced = float("inf")
    best_free_running = float("inf")
    best_action = float("inf")
    best_future = float("inf")
    best_joint = float("inf")
    future_is_hidden = isinstance(future_head, FutureHiddenSequenceHead)
    future_is_dino_pair = isinstance(future_head, DinoPooledPairHead)
    future_is_dino = (
        future_head is not None
        and meta.get("future_sidecar", {}).get("format")
        in {"rlt_dino_pooled_sidecar_v1", "rlt_dino_pooled_pair_sidecar_v1"}
    )
    final_val: dict[str, float] = {}
    t0 = time.perf_counter()
    iterator = tqdm.trange(1, args.num_steps + 1, desc="ae-opt-steps", disable=rank != 0)
    train_model.train()
    for step in iterator:
        lr = _lr_at_step(step, args)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss = torch.zeros((), dtype=torch.float32, device=device)
        step_total_loss = torch.zeros((), dtype=torch.float32, device=device)
        step_action_loss = torch.zeros((), dtype=torch.float32, device=device)
        step_future_loss = torch.zeros((), dtype=torch.float32, device=device)
        step_ev = torch.zeros((), dtype=torch.float32, device=device)
        step_norm = torch.zeros((), dtype=torch.float32, device=device)
        grad_diagnostic: torch.Tensor | None = None
        for micro in range(args.gradient_accumulation_steps):
            idx = rng.integers(0, len(x_tr), size=args.micro_batch_size)
            xb = torch.as_tensor(x_tr[idx], dtype=torch.float32, device=device)
            mb = torch.as_tensor(m_tr[idx], dtype=torch.float32, device=device)
            reconstruction_xb, reconstruction_mb = _reconstruction_view(xb, mb, args.recon_token_limit)
            ab = torch.as_tensor(a_tr[idx], dtype=torch.float32, device=device) if a_tr is not None else None
            amb = torch.as_tensor(am_tr[idx], dtype=torch.float32, device=device) if am_tr is not None else None
            fb = None
            fmb = None
            if f_tr is not None and fm_tr is not None:
                if future_is_hidden or future_is_dino_pair:
                    fb = torch.as_tensor(f_tr[idx], dtype=torch.float32, device=device)
                    fmb = torch.as_tensor(fm_tr[idx], dtype=torch.float32, device=device)
                else:
                    candidate = rng.integers(0, f_tr.shape[1], size=len(idx))
                    fb = torch.as_tensor(f_tr[idx, candidate], dtype=torch.float32, device=device)
                    fmb = torch.as_tensor(fm_tr[idx, candidate], dtype=torch.float32, device=device)
            sync = micro == args.gradient_accumulation_steps - 1
            sync_ctx = contextlib.nullcontext()
            if isinstance(train_model, DistributedDataParallel) and not sync:
                sync_ctx = train_model.no_sync()
            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16):
                    if uses_wrapper:
                        if action_head is not None:
                            assert ab is not None
                        z, z_hat, action_prediction, action_velocity, future_prediction = train_model(xb, mb, ab)
                    else:
                        z, z_hat = train_model(xb, mb)
                        action_prediction = None
                        action_velocity = None
                        future_prediction = None
                    raw_loss = (
                        _rl_token.RLTokenAutoencoder.recon_loss(z_hat, reconstruction_xb, reconstruction_mb)
                        if z_hat is not None
                        else z.sum() * 0.0
                    )
                    raw_action_loss = raw_loss.new_zeros(())
                    if action_prediction is not None:
                        assert action_velocity is not None
                        assert amb is not None
                        raw_action_loss = _flow_loss(action_prediction, action_velocity, amb)
                    raw_future_loss = raw_loss.new_zeros(())
                    if future_prediction is not None:
                        assert fb is not None
                        assert fmb is not None
                        raw_future_loss = _future_loss(
                            future_prediction,
                            fb,
                            fmb,
                            cosine_sequence=future_is_hidden,
                        )
                    raw_total_loss = (
                        args.recon_loss_weight * raw_loss
                        + args.action_loss_weight * raw_action_loss
                        + args.future_loss_weight * raw_future_loss
                    )
                    loss = raw_total_loss / args.gradient_accumulation_steps
                if (
                    action_prediction is not None
                    and micro == 0
                    and args.action_grad_diagnostics_every > 0
                    and step % args.action_grad_diagnostics_every == 0
                ):
                    recon_z_grad = (
                        torch.autograd.grad(args.recon_loss_weight * raw_loss, z, retain_graph=True)[0].float()
                        if z_hat is not None
                        else torch.zeros_like(z, dtype=torch.float32)
                    )
                    action_z_grad = torch.autograd.grad(
                        args.action_loss_weight * raw_action_loss, z, retain_graph=True
                    )[0].float()
                    recon_norm = recon_z_grad.flatten(1).norm(dim=1).mean()
                    action_norm = action_z_grad.flatten(1).norm(dim=1).mean()
                    cosine = torch.nn.functional.cosine_similarity(
                        recon_z_grad.flatten(1), action_z_grad.flatten(1), dim=1, eps=1e-12
                    ).mean()
                    total_norm = (recon_z_grad + action_z_grad).flatten(1).norm(dim=1).mean()
                    cancellation = 1.0 - total_norm / (recon_norm + action_norm).clamp_min(1e-12)
                    grad_values = [recon_norm, action_norm, cosine, cancellation]
                    if future_prediction is not None:
                        future_z_grad = torch.autograd.grad(
                            args.future_loss_weight * raw_future_loss, z, retain_graph=True
                        )[0].float()
                        future_norm = future_z_grad.flatten(1).norm(dim=1).mean()
                        action_future_cosine = torch.nn.functional.cosine_similarity(
                            action_z_grad.flatten(1), future_z_grad.flatten(1), dim=1, eps=1e-12
                        ).mean()
                        action_future_total = (action_z_grad + future_z_grad).flatten(1).norm(dim=1).mean()
                        action_future_cancellation = 1.0 - action_future_total / (action_norm + future_norm).clamp_min(
                            1e-12
                        )
                        grad_values.extend([future_norm, action_future_cosine, action_future_cancellation])
                    grad_diagnostic = torch.stack(grad_values).detach()
                loss.backward()
            with torch.no_grad():
                step_loss += raw_loss.detach().float() / args.gradient_accumulation_steps
                step_total_loss += raw_total_loss.detach().float() / args.gradient_accumulation_steps
                step_action_loss += raw_action_loss.detach().float() / args.gradient_accumulation_steps
                step_future_loss += raw_future_loss.detach().float() / args.gradient_accumulation_steps
                if z_hat is not None:
                    step_ev += (
                        _rl_token.RLTokenAutoencoder.explained_variance(z_hat, reconstruction_xb, reconstruction_mb)
                        .detach()
                        .float()
                        / args.gradient_accumulation_steps
                    )
                step_norm += z.detach().float().norm(dim=-1).mean() / args.gradient_accumulation_steps
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.grad_clip)
        opt.step()

        if grad_diagnostic is not None:
            if dist.is_initialized():
                dist.all_reduce(grad_diagnostic, op=dist.ReduceOp.SUM)
                grad_diagnostic /= world_size
            if rank == 0:
                grad_record = {
                    "step": step,
                    "action_grad_z_recon_norm": float(grad_diagnostic[0]),
                    "action_grad_z_weighted_action_norm": float(grad_diagnostic[1]),
                    "action_grad_z_recon_action_cosine": float(grad_diagnostic[2]),
                    "action_grad_z_cancellation": float(grad_diagnostic[3]),
                }
                if len(grad_diagnostic) > 4:
                    grad_record.update(
                        {
                            "action_grad_z_weighted_future_norm": float(grad_diagnostic[4]),
                            "action_grad_z_action_future_cosine": float(grad_diagnostic[5]),
                            "action_grad_z_action_future_cancellation": float(grad_diagnostic[6]),
                        }
                    )
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(grad_record, ensure_ascii=False) + "\n")
                if wandb_run is not None:
                    wandb_run.log(
                        {f"grad/{k.removeprefix('action_grad_z_')}": v for k, v in grad_record.items() if k != "step"},
                        step=step,
                    )

        if step % args.log_every == 0:
            metrics = torch.stack(
                [
                    step_loss,
                    step_total_loss,
                    step_action_loss,
                    step_future_loss,
                    step_ev,
                    step_norm,
                ]
            )
            if dist.is_initialized():
                dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
                metrics /= world_size
            if rank == 0:
                record = {
                    "step": step,
                    "lr": lr,
                    "recon_loss": float(metrics[0]),
                    "total_loss": float(metrics[1]),
                    "flow_velocity_mse": float(metrics[2]),
                    "future_loss": float(metrics[3]),
                    "explained_variance": float(metrics[4]),
                    "z_rl_norm_mean": float(metrics[5]),
                    "optimizer_steps_per_sec": step / (time.perf_counter() - t0),
                }
                if future_head is not None:
                    metric_name = (
                        "future_hidden_cosine_distance"
                        if future_is_hidden
                        else "dino_pooled_recon_mse"
                        if future_is_dino
                        else "future_delta_mse"
                    )
                    record[metric_name] = float(metrics[3])
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "train/recon_loss": record["recon_loss"],
                            "train/total_loss": record["total_loss"],
                            "train/flow_velocity_mse": record["flow_velocity_mse"],
                            "train/future_loss": record["future_loss"],
                            "train/explained_variance": record["explained_variance"],
                            "train/z_rl_norm_mean": record["z_rl_norm_mean"],
                            "train/lr": record["lr"],
                            "perf/optimizer_steps_per_sec": record["optimizer_steps_per_sec"],
                        },
                        step=step,
                    )

        if step % args.val_every == 0:
            final_val = _evaluate(
                ae,
                x_va,
                m_va,
                device,
                args.micro_batch_size,
                bf16=args.bf16,
                recon_token_limit=args.recon_token_limit,
                diagnostic_samples_per_rank=args.val_diagnostic_samples_per_rank,
                free_running_samples_per_rank=(
                    args.val_free_running_samples_per_rank
                    if args.val_free_running_every and step % args.val_free_running_every == 0
                    else 0
                ),
                n_image_tokens=int(meta.get("n_image_tokens", 0)),
                action_head=action_head,
                action_target=a_va,
                action_mask=am_va,
                action_rollout_samples_per_rank=args.action_val_rollout_samples_per_rank,
                action_rollout_steps=args.action_val_rollout_steps,
            )
            if future_head is not None:
                assert f_va is not None
                assert fm_va is not None
                final_val.update(
                    _evaluate_future(
                        ae,
                        future_head,
                        x_va,
                        m_va,
                        f_va,
                        fm_va,
                        device,
                        args.micro_batch_size,
                        bf16=args.bf16,
                        diagnostic_samples_per_rank=args.val_diagnostic_samples_per_rank,
                    )
                )
            if args.query_global_cosine_mixing:
                gate = ae.global_query_mix_gate
                assert gate is not None
                final_val["val_global_query_mix_gate_raw"] = float(gate.detach().float().cpu())
                final_val["val_global_query_mix_strength"] = float(
                    torch.tanh(gate.detach().float()).cpu()
                )
            if rank == 0:
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"step": step, **final_val}, ensure_ascii=False) + "\n")
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "val/z_rl_norm_mean": final_val["val_z_rl_norm_mean"],
                            "val/z_rl_norm_std": final_val["val_z_rl_norm_std"],
                            "val/z_feature_std_mean": final_val["val_z_feature_std_mean"],
                            "val/z_pair_cosine_mean": final_val["val_z_pair_cosine_mean"],
                            **(
                                {
                                    "val/global_query_mix_gate_raw": final_val[
                                        "val_global_query_mix_gate_raw"
                                    ],
                                    "val/global_query_mix_strength": final_val[
                                        "val_global_query_mix_strength"
                                    ],
                                }
                                if "val_global_query_mix_gate_raw" in final_val
                                else {}
                            ),
                            **(
                                {
                                    "val/real_z_mse": final_val["val_real_z_mse"],
                                    "val/real_z_explained_variance": final_val["val_real_z_explained_variance"],
                                    "val/shuffled_z_mse": final_val["val_shuffled_z_mse"],
                                    "val/zero_z_mse": final_val["val_zero_z_mse"],
                                    "val/shuffled_z_mse_ratio": final_val["val_shuffled_z_mse_ratio"],
                                    "val/zero_z_mse_ratio": final_val["val_zero_z_mse_ratio"],
                                    "val/image_token_mse": final_val["val_image_token_mse"],
                                    "val/nonimage_token_mse": final_val["val_nonimage_token_mse"],
                                }
                                if "val_real_z_mse" in final_val
                                else {}
                            ),
                            **(
                                {
                                    "val/teacher_forced_mse": final_val["val_teacher_forced_mse"],
                                    "val/teacher_forced_explained_variance": final_val[
                                        "val_teacher_forced_explained_variance"
                                    ],
                                }
                                if "val_teacher_forced_mse" in final_val
                                else {}
                            ),
                            **(
                                {
                                    "val/future_loss": final_val["val_future_loss"],
                                    "val/future_cosine_mean": final_val["val_future_cosine_mean"],
                                    "val/future_copy_cosine_mean": final_val["val_future_copy_cosine_mean"],
                                    "val/future_gain_over_copy": final_val["val_future_gain_over_copy"],
                                    "val/future_shuffled_z_distance_ratio": final_val[
                                        "val_future_shuffled_z_distance_ratio"
                                    ],
                                    "val/future_zero_z_distance_ratio": final_val["val_future_zero_z_distance_ratio"],
                                    **{
                                        f"val/future_h{horizon}_cosine": final_val[f"val_future_h{horizon}_cosine"]
                                        for horizon in future_head.horizons
                                    },
                                }
                                if isinstance(future_head, FutureHiddenSequenceHead)
                                else {
                                    "val/future_mse": final_val["val_future_mse"],
                                    "val/future_explained_variance": final_val["val_future_explained_variance"],
                                    "val/future_shuffled_z_mse_ratio": final_val["val_future_shuffled_z_mse_ratio"],
                                    "val/future_zero_z_mse_ratio": final_val["val_future_zero_z_mse_ratio"],
                                }
                                if future_head is not None
                                else {}
                            ),
                            **(
                                {
                                    "val/free_running_mse": final_val["val_free_running_mse"],
                                    "val/free_running_explained_variance": final_val[
                                        "val_free_running_explained_variance"
                                    ],
                                    "val/free_running_image_token_mse": final_val["val_free_running_image_token_mse"],
                                    "val/free_running_nonimage_token_mse": final_val[
                                        "val_free_running_nonimage_token_mse"
                                    ],
                                }
                                if "val_free_running_mse" in final_val
                                else {}
                            ),
                            **(
                                {
                                    "val/flow_velocity_mse": final_val["val_flow_velocity_mse"],
                                    "val/flow_shuffled_z_mse_ratio": final_val["val_flow_shuffled_z_mse_ratio"],
                                    "val/flow_zero_z_mse_ratio": final_val["val_flow_zero_z_mse_ratio"],
                                    **(
                                        {
                                            "val/flow_rollout_action_mse": final_val["val_flow_rollout_action_mse"],
                                            "val/flow_rollout_arm_mse": final_val["val_flow_rollout_arm_mse"],
                                            "val/flow_rollout_gripper_accuracy": final_val[
                                                "val_flow_rollout_gripper_accuracy"
                                            ],
                                        }
                                        if "val_flow_rollout_action_mse" in final_val
                                        else {}
                                    ),
                                }
                                if "val_action_loss" in final_val
                                else {}
                            ),
                        },
                        step=step,
                    )
                logger.info("step=%d train=%.5f val=%s", step, float(step_loss), final_val)
                if args.recon_loss_weight > 0 and args.decoder_mode == "autoregressive":
                    if final_val["val_teacher_forced_mse"] < best_teacher_forced:
                        best_teacher_forced = final_val["val_teacher_forced_mse"]
                        _rl_token.save_rl_token(
                            ae,
                            str(run_dir / "checkpoints" / "ae_best_teacher_forced.pt"),
                            extra=_action_checkpoint_extra(step, final_val, action_head, args, future_head),
                        )
                    if "val_free_running_mse" in final_val and final_val["val_free_running_mse"] < best_free_running:
                        best_free_running = final_val["val_free_running_mse"]
                        _rl_token.save_rl_token(
                            ae,
                            str(run_dir / "checkpoints" / "ae_best_free_running.pt"),
                            extra=_action_checkpoint_extra(step, final_val, action_head, args, future_head),
                        )
                elif args.recon_loss_weight > 0 and final_val["val_real_z_mse"] < best_val:
                    best_val = final_val["val_real_z_mse"]
                    _rl_token.save_rl_token(
                        ae,
                        str(run_dir / "checkpoints" / "ae_best.pt"),
                        extra=_action_checkpoint_extra(step, final_val, action_head, args, future_head),
                    )
                if "val_action_loss" in final_val and final_val["val_action_loss"] < best_action:
                    best_action = final_val["val_action_loss"]
                    _rl_token.save_rl_token(
                        ae,
                        str(run_dir / "checkpoints" / "ae_best_action.pt"),
                        extra=_action_checkpoint_extra(step, final_val, action_head, args, future_head),
                    )
                if "val_future_loss" in final_val and final_val["val_future_loss"] < best_future:
                    best_future = final_val["val_future_loss"]
                    _rl_token.save_rl_token(
                        ae,
                        str(run_dir / "checkpoints" / "ae_best_future.pt"),
                        extra=_action_checkpoint_extra(step, final_val, action_head, args, future_head),
                    )
                if "val_future_loss" in final_val and "val_action_loss" in final_val:
                    joint_objective = (
                        args.action_loss_weight * final_val["val_action_loss"]
                        + args.future_loss_weight * final_val["val_future_loss"]
                    )
                    if joint_objective < best_joint:
                        best_joint = joint_objective
                        _rl_token.save_rl_token(
                            ae,
                            str(run_dir / "checkpoints" / "ae_best_joint.pt"),
                            extra=_action_checkpoint_extra(step, final_val, action_head, args, future_head),
                        )
        if rank == 0 and args.ckpt_every > 0 and step % args.ckpt_every == 0:
            _rl_token.save_rl_token(
                ae,
                str(run_dir / "checkpoints" / f"ae_step{step:06d}.pt"),
                extra=_action_checkpoint_extra(step, {}, action_head, args, future_head),
            )

    if not final_val or args.num_steps % args.val_every != 0:
        final_val = _evaluate(
            ae,
            x_va,
            m_va,
            device,
            args.micro_batch_size,
            bf16=args.bf16,
            recon_token_limit=args.recon_token_limit,
            diagnostic_samples_per_rank=args.val_diagnostic_samples_per_rank,
            free_running_samples_per_rank=args.val_free_running_samples_per_rank,
            n_image_tokens=int(meta.get("n_image_tokens", 0)),
            action_head=action_head,
            action_target=a_va,
            action_mask=am_va,
            action_rollout_samples_per_rank=args.action_val_rollout_samples_per_rank,
            action_rollout_steps=args.action_val_rollout_steps,
        )
        if future_head is not None:
            assert f_va is not None
            assert fm_va is not None
            final_val.update(
                _evaluate_future(
                    ae,
                    future_head,
                    x_va,
                    m_va,
                    f_va,
                    fm_va,
                    device,
                    args.micro_batch_size,
                    bf16=args.bf16,
                    diagnostic_samples_per_rank=args.val_diagnostic_samples_per_rank,
                )
            )
        if args.query_global_cosine_mixing:
            gate = ae.global_query_mix_gate
            assert gate is not None
            final_val["val_global_query_mix_gate_raw"] = float(gate.detach().float().cpu())
            final_val["val_global_query_mix_strength"] = float(
                torch.tanh(gate.detach().float()).cpu()
            )
    if rank == 0 and future_head is None:
        _rl_token.save_rl_token(
            ae,
            str(run_dir / "checkpoints" / "ae_final.pt"),
            extra=_action_checkpoint_extra(args.num_steps, final_val, action_head, args, future_head),
        )
    if rank == 0:
        summary = {
            "args": dataclasses.asdict(args),
            "config": dataclasses.asdict(cfg),
            "meta": meta,
            "split": split,
            "world_size": world_size,
            "global_batch_size": args.micro_batch_size * args.gradient_accumulation_steps * world_size,
            "sample_presentations": args.micro_batch_size
            * args.gradient_accumulation_steps
            * world_size
            * args.num_steps,
            "n_params": n_params,
            "best_val_real_z_mse": (
                best_teacher_forced
                if args.decoder_mode == "autoregressive" and math.isfinite(best_teacher_forced)
                else best_val
                if math.isfinite(best_val)
                else None
            ),
            "best_val_recon_loss": (
                best_teacher_forced
                if args.decoder_mode == "autoregressive" and math.isfinite(best_teacher_forced)
                else best_val
                if math.isfinite(best_val)
                else None
            ),
            "best_val_teacher_forced_mse": (best_teacher_forced if math.isfinite(best_teacher_forced) else None),
            "best_val_free_running_mse": (best_free_running if math.isfinite(best_free_running) else None),
            "best_val_action_loss": best_action if math.isfinite(best_action) else None,
            "best_val_future_loss": best_future if math.isfinite(best_future) else None,
            "best_val_joint_objective": best_joint if math.isfinite(best_joint) else None,
            "final_val": final_val,
            "wall_time_sec": time.perf_counter() - t0,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        if wandb_run is not None:
            wandb_run.summary["best_val_real_z_mse"] = summary["best_val_real_z_mse"]
            wandb_run.summary["best_val_recon_loss"] = summary["best_val_recon_loss"]
            wandb_run.summary["best_val_teacher_forced_mse"] = summary["best_val_teacher_forced_mse"]
            wandb_run.summary["best_val_free_running_mse"] = summary["best_val_free_running_mse"]
            wandb_run.summary["best_val_action_loss"] = summary["best_val_action_loss"]
            wandb_run.summary["best_val_future_loss"] = summary["best_val_future_loss"]
            wandb_run.summary["best_val_joint_objective"] = summary["best_val_joint_objective"]
            wandb_run.summary["final_val"] = final_val
            wandb_run.summary["wall_time_sec"] = summary["wall_time_sec"]
            wandb_run.finish()
        if future_head is not None and action_head is not None:
            selected_checkpoint = "ae_best_joint.pt"
        elif future_head is not None:
            selected_checkpoint = "ae_best_future.pt"
        else:
            selected_checkpoint = "ae_final.pt"
        print(f"AE_CHECKPOINT={run_dir / 'checkpoints' / selected_checkpoint}", flush=True)
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    tyro.cli(main)
