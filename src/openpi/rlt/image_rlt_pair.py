"""Duplicate the historical frozen Image RLT output into independent TD3 branches."""

import dataclasses
from pathlib import Path

import numpy as np

MODE = "image_rlt_pair"


def contract(checkpoint):
    if not checkpoint:
        raise ValueError("Image RLT pair requires the historical frozen readout")
    return {
        "version": 1,
        "embedding_mode": MODE,
        "pooling_mode": "mean",
        "direct_pool_token_limit": 0,
        "direct_pool_token_start": 0,
        "prefix_hidden_source": "final_norm",
        "readout_checkpoint": str(Path(checkpoint).resolve()),
        "readout_scope": "image_final_vlm_prefix",
        "readout_token_count": 768,
        "fusion_source_order": ["image_rlt_recon", "image_rlt_recon"],
        "fusion_source_dimensions": [2048, 2048],
        "duplicate_same_rlt_vector": True,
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
        raise ValueError("Image RLT pair requires frozen Image768 reconstruction RLT without other readouts")


def validate_encoder_config(cfg):
    expected = {
        "arch": "rlinf_transformer",
        "decoder_mode": "autoregressive",
        "emb_dim": 2048,
        "rl_token_dim": 2048,
        "max_tokens": 768,
        "prefix_hidden_source": "final_norm",
        "d_model": 2048,
        "n_heads": 8,
        "ff_dim": 8192,
        "enc_layers": 2,
        "dec_layers": 2,
        "dropout": 0.0,
    }
    wrong = {k: (getattr(cfg, k, None), v) for k, v in expected.items() if getattr(cfg, k, None) != v}
    if wrong:
        raise ValueError(f"Image RLT reconstruction encoder contract mismatch: {wrong}")


class ImageRLTPairAdapter:
    def __init__(self, native, *, checkpoint):
        if native.embedding_mode != "rl_token":
            raise ValueError("Image RLT pair requires a native rl_token adapter")
        cfg = native._ae_cfg  # noqa: SLF001 -- frozen readout architecture contract
        validate_encoder_config(cfg)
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
            raise ValueError("Invalid Image RLT pair adapter configuration")
        native = RLTBaseAdapter.from_checkpoint(config_name, checkpoint_dir, embedding_mode="rl_token", **options)
        return cls(native, checkpoint=options["rl_token_ckpt"])

    def infer_reference(self, obs, *, noise=None, advance_readout_history=True):
        step = self.native.infer_reference(obs, noise=noise, advance_readout_history=advance_readout_history)
        readout = step.pooled_embedding
        if readout.shape != (2048,) or not np.isfinite(readout).all():
            raise ValueError("Image RLT pair requires a finite 2048D readout")
        return dataclasses.replace(
            step, pooled_embedding=np.concatenate((readout, readout)).astype(np.float32, copy=False)
        )

    def state_dim(self, *, emb_dim, proprio_dim):
        if emb_dim != 2048:
            raise ValueError("Image RLT pair expects the original 2048D VLA")
        return 4096 + proprio_dim


def restore_from_checkpoint(args, payload):
    spec = payload.get("representation_spec", {})
    if spec.get("embedding_mode") != MODE:
        return
    if args.embedding_mode not in ("direct_pool", MODE):
        raise ValueError("Image RLT pair checkpoint conflicts with requested representation")
    for key, value in contract(spec.get("readout_checkpoint")).items():
        if spec.get(key) != value:
            raise ValueError(f"Image RLT pair saved contract mismatch: {key}")
    saved = spec["readout_checkpoint"]
    if args.rl_token_ckpt and Path(args.rl_token_ckpt).resolve() != Path(saved).resolve():
        raise ValueError("Image RLT pair checkpoint conflicts with requested readout")
    args.embedding_mode = MODE
    args.rl_token_ckpt = saved
    validate_runtime_readout(args)
