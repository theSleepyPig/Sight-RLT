"""Duplicate the historical frozen Full Action-4Q output into independent TD3 branches."""

import dataclasses
from pathlib import Path

import numpy as np

MODE = "full_actionq_pair"


def contract(checkpoint):
    if not checkpoint:
        raise ValueError("Full Action-Q pair requires the historical frozen readout")
    return {
        "version": 1,
        "embedding_mode": MODE,
        "pooling_mode": "mean",
        "direct_pool_token_limit": 0,
        "direct_pool_token_start": 0,
        "prefix_hidden_source": "final_norm",
        "readout_checkpoint": str(Path(checkpoint).resolve()),
        "readout_scope": "full_final_vlm_prefix",
        "readout_token_count": 968,
        "fusion_source_order": ["full_action_fourq", "full_action_fourq"],
        "fusion_source_dimensions": [2048, 2048],
        "duplicate_same_actionq_vector": True,
        "independent_branch_parameters": True,
    }


def validate_runtime_readout(args):
    if (
        args.embedding_mode != MODE
        or args.pooling != "mean"
        or args.direct_pool_token_limit
        or args.direct_pool_token_start
        or not args.rl_token_ckpt
        or args.image_encoder_name
        or args.rl_state_norm_path
        or getattr(args, "online_token_readout", False)
        or getattr(args, "prefix_hidden_source", "final_norm") not in ("", "final_norm")
    ):
        raise ValueError("Full Action-Q pair requires frozen Full final-prefix Action-4Q without other readouts")


class FullActionQPairAdapter:
    def __init__(self, native, *, checkpoint):
        from openpi.rlt.fourq_global_siglip import validate_ae_config

        if native.embedding_mode != "rl_token":
            raise ValueError("Full Action-Q pair requires a native rl_token adapter")
        cfg = native._ae_cfg  # noqa: SLF001 -- frozen readout architecture contract
        validate_ae_config(cfg, threeview=cfg.query_group_mode == "base_wrist_side_all")
        self.native = native
        self.checkpoint = str(Path(checkpoint).resolve())

    def __getattr__(self, name):
        return getattr(self.native, name)

    @property
    def embedding_mode(self):
        return MODE

    @property
    def representation_spec(self):
        return contract(self.checkpoint)

    @classmethod
    def from_checkpoint(cls, config_name, checkpoint_dir, *, embedding_mode, **options):
        from openpi.rlt.openpi_adapter import RLTBaseAdapter

        if (
            embedding_mode != MODE
            or options.get("pooling_mode", "mean") != "mean"
            or options.get("direct_pool_token_limit", 0)
            or options.get("direct_pool_token_start", 0)
            or options.get("prefix_hidden_source", "final_norm") != "final_norm"
            or not options.get("rl_token_ckpt")
            or options.get("image_encoder_name")
            or options.get("rl_state_norm_path")
            or options.get("rl_state_norm_payload") is not None
        ):
            raise ValueError("Invalid Full Action-Q pair adapter configuration")
        native = RLTBaseAdapter.from_checkpoint(config_name, checkpoint_dir, embedding_mode="rl_token", **options)
        return cls(native, checkpoint=options["rl_token_ckpt"])

    def infer_reference(self, obs, *, noise=None, advance_readout_history=True):
        step = self.native.infer_reference(obs, noise=noise, advance_readout_history=advance_readout_history)
        readout = step.pooled_embedding
        if readout.shape != (2048,) or not np.isfinite(readout).all():
            raise ValueError("Full Action-Q pair requires a finite 2048D readout")
        return dataclasses.replace(
            step, pooled_embedding=np.concatenate((readout, readout)).astype(np.float32, copy=False)
        )

    def state_dim(self, *, emb_dim, proprio_dim):
        if emb_dim != 2048:
            raise ValueError("Full Action-Q pair expects the original 2048D VLA")
        return 4096 + proprio_dim


def restore_from_checkpoint(args, payload):
    spec = payload.get("representation_spec", {})
    if spec.get("embedding_mode") != MODE:
        return
    if args.embedding_mode not in ("direct_pool", MODE):
        raise ValueError("Full Action-Q pair checkpoint conflicts with requested representation")
    for key, value in contract(spec.get("readout_checkpoint")).items():
        if spec.get(key) != value:
            raise ValueError(f"Full Action-Q pair saved contract mismatch: {key}")
    saved = spec["readout_checkpoint"]
    if args.rl_token_ckpt and Path(args.rl_token_ckpt).resolve() != Path(saved).resolve():
        raise ValueError("Full Action-Q pair checkpoint conflicts with requested readout")
    args.embedding_mode = MODE
    args.rl_token_ckpt = saved
    validate_runtime_readout(args)
