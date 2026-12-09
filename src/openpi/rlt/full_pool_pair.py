"""Duplicate one frozen Full-prefix mean into two independently learned TD3 branches."""

import dataclasses

import numpy as np

MODE = "full_pool_pair"


def contract():
    return {
        "version": 1,
        "embedding_mode": MODE,
        "pooling_mode": "mean",
        "direct_pool_token_limit": 0,
        "direct_pool_token_start": 0,
        "prefix_hidden_source": "final_norm",
        "fusion_source_order": ["full_pooling", "full_pooling"],
        "fusion_source_dimensions": [2048, 2048],
        "duplicate_same_pooled_vector": True,
        "independent_branch_parameters": True,
    }


def validate_runtime_readout(args):
    if (
        args.embedding_mode != MODE
        or args.pooling != "mean"
        or args.direct_pool_token_limit
        or args.direct_pool_token_start
        or args.rl_token_ckpt
        or args.image_encoder_name
        or args.rl_state_norm_path
        or getattr(args, "online_token_readout", False)
        or getattr(args, "prefix_hidden_source", "final_norm") not in ("", "final_norm")
    ):
        raise ValueError("Full Pool pair requires fixed Full mean/final-prefix without AE or external readout")


class FullPoolPairAdapter:
    def __init__(self, native):
        if native.embedding_mode != "direct_pool":
            raise ValueError("Full Pool pair requires a native direct_pool adapter")
        spec = native.representation_spec
        if (
            spec.get("pooling_mode") != "mean"
            or spec.get("direct_pool_token_limit") != 0
            or spec.get("direct_pool_token_start", 0) != 0
            or spec.get("prefix_hidden_source", "final_norm") != "final_norm"
        ):
            raise ValueError("Native adapter must use Full-prefix mean pooling")
        self.native = native

    def __getattr__(self, name):
        return getattr(self.native, name)

    @property
    def embedding_mode(self):
        return MODE

    @property
    def representation_spec(self):
        return contract()

    @classmethod
    def from_checkpoint(cls, config_name, checkpoint_dir, *, embedding_mode, **options):
        from openpi.rlt.openpi_adapter import RLTBaseAdapter

        if (
            embedding_mode != MODE
            or options.get("pooling_mode", "mean") != "mean"
            or options.get("direct_pool_token_limit", 0)
            or options.get("direct_pool_token_start", 0)
            or options.get("prefix_hidden_source", "final_norm") != "final_norm"
            or options.get("rl_token_ckpt")
            or options.get("image_encoder_name")
            or options.get("rl_state_norm_path")
            or options.get("rl_state_norm_payload") is not None
        ):
            raise ValueError("Invalid Full Pool pair adapter configuration")
        native = RLTBaseAdapter.from_checkpoint(config_name, checkpoint_dir, embedding_mode="direct_pool", **options)
        return cls(native)

    def infer_reference(self, obs, *, noise=None):
        step = self.native.infer_reference(obs, noise=noise)
        pooled = step.pooled_embedding
        if pooled.shape != (2048,) or not np.isfinite(pooled).all():
            raise ValueError("Full Pool pair requires a finite 2048D pooled vector")
        return dataclasses.replace(
            step, pooled_embedding=np.concatenate((pooled, pooled)).astype(np.float32, copy=False)
        )

    def state_dim(self, *, emb_dim, proprio_dim):
        if emb_dim != 2048:
            raise ValueError("Full Pool pair expects the original 2048D VLA")
        return 4096 + proprio_dim


def restore_from_checkpoint(args, payload):
    spec = payload.get("representation_spec", {})
    if spec.get("embedding_mode") != MODE:
        return
    if args.embedding_mode not in ("direct_pool", MODE):
        raise ValueError("Full Pool pair checkpoint conflicts with requested representation")
    for key, value in contract().items():
        if spec.get(key) != value:
            raise ValueError(f"Full Pool pair saved contract mismatch: {key}")
    args.embedding_mode = MODE
    validate_runtime_readout(args)
