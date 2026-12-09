"""Opt-in DINOv2-L substitutions preserving Sight's branch positions."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from openpi.rlt.openpi_adapter import RLTBaseAdapter

MODES = ("dino_actionq", "pool_dino")
NAMES = ("dinov2_vitl14", "dinov2_vitl14_threeview")


def validate_runtime_readout(args):
    if args.embedding_mode not in MODES:
        return
    if (
        args.image_encoder_name not in NAMES
        or not args.image_encoder_source
        or not args.image_encoder_local_files_only
        or args.image_encoder_dtype != "bfloat16"
        or args.pooling != "mean"
        or args.direct_pool_token_limit
        or args.direct_pool_token_start
        or args.rl_state_norm_path
        or getattr(args, "online_token_readout", False)
        or getattr(args, "prefix_hidden_source", "final_norm") not in ("", "final_norm")
        or bool(args.rl_token_ckpt) != (args.embedding_mode == "dino_actionq")
    ):
        raise ValueError("DINO fusion requires frozen local DINOv2-L/bfloat16, Full final-prefix and correct AE branch")


def contract(mode, name, source, checkpoint=""):
    if mode not in MODES or name not in NAMES:
        raise ValueError("Unknown DINO fusion mode/view contract")
    width = 3072 if name.endswith("_threeview") else 2048
    spec = {
        "version": 1,
        "embedding_mode": mode,
        "pooling_mode": "mean",
        "direct_pool_token_limit": 0,
        "prefix_hidden_source": "final_norm",
        "image_encoder_name": name,
        "image_encoder_source": str(Path(source).resolve()),
        "image_encoder_dtype": "bfloat16",
        "image_encoder_local_files_only": True,
        "image_encoder_image_size": 224,
        "image_encoder_feature": "pooler_output_or_cls",
        "image_encoder_view_reduction": "concat",
        "image_encoder_view_order": ["base", "wrist", "side"][: width // 1024],
        "fusion_source_order": ["dinov2", "full_action_fourq"]
        if mode == "dino_actionq"
        else ["full_pooling", "dinov2"],
        "fusion_source_dimensions": [width, 2048] if mode == "dino_actionq" else [2048, width],
    }
    if mode == "dino_actionq":
        if not checkpoint:
            raise ValueError("DINO + Action-Q needs its frozen readout")
        spec.update(
            readout_checkpoint=str(Path(checkpoint).resolve()),
            readout_scope="full_final_vlm_prefix",
            readout_token_count=968,
        )
    elif checkpoint:
        raise ValueError("Pooling + DINO cannot contain an Action-Q readout")
    return spec


class DinoFusionAdapter:
    def __init__(self, native, image_encoder, *, mode, checkpoint=""):
        self.native = native
        self.image_encoder = image_encoder
        self.mode = mode
        if native.embedding_mode != ("rl_token" if mode == "dino_actionq" else "direct_pool"):
            raise ValueError("Wrong native branch for DINO fusion")
        self.spec = contract(mode, image_encoder.name, image_encoder.source, checkpoint)
        if image_encoder.output_dim != (3072 if image_encoder.name.endswith("_threeview") else 2048):
            raise ValueError("Wrong DINO output width")
        if mode == "dino_actionq":
            from openpi.rlt.fourq_global_siglip import validate_ae_config

            validate_ae_config(native._ae_cfg, threeview=image_encoder.name.endswith("_threeview"))  # noqa: SLF001 -- shared adapter contract

    def __getattr__(self, name):
        return getattr(self.native, name)

    @property
    def embedding_mode(self):
        return self.mode

    @property
    def representation_spec(self):
        return self.spec.copy()

    @classmethod
    def from_checkpoint(
        cls,
        config_name,
        checkpoint_dir,
        *,
        embedding_mode,
        rl_token_ckpt=None,
        image_encoder_name="",
        image_encoder_source="",
        image_encoder_device=None,
        image_encoder_dtype="bfloat16",
        image_encoder_local_files_only=False,
        **options,
    ):
        if (
            embedding_mode not in MODES
            or image_encoder_name not in NAMES
            or not image_encoder_local_files_only
            or image_encoder_dtype != "bfloat16"
            or bool(rl_token_ckpt) != (embedding_mode == "dino_actionq")
            or options.get("pooling_mode", "mean") != "mean"
            or options.get("direct_pool_token_limit", 0)
            or options.get("direct_pool_token_start", 0)
            or options.get("prefix_hidden_source", "final_norm") != "final_norm"
            or options.get("rl_state_norm_path")
            or options.get("rl_state_norm_payload") is not None
        ):
            raise ValueError("Invalid frozen DINO fusion configuration")
        from openpi.rlt.image_readout import load_frozen_image_readout

        image = load_frozen_image_readout(
            image_encoder_name,
            source=image_encoder_source,
            device=image_encoder_device or "cpu",
            dtype=image_encoder_dtype,
            local_files_only=True,
        )
        native = RLTBaseAdapter.from_checkpoint(
            config_name,
            checkpoint_dir,
            embedding_mode="rl_token" if embedding_mode == "dino_actionq" else "direct_pool",
            rl_token_ckpt=rl_token_ckpt,
            **options,
        )
        return cls(native, image, mode=embedding_mode, checkpoint=rl_token_ckpt or "")

    def infer_reference(self, obs, *, noise=None):
        step = self.native.infer_reference(obs, noise=noise)
        image = self.image_encoder.encode_observation(obs)
        if step.pooled_embedding.shape != (2048,) or image.shape != (self.image_encoder.output_dim,):
            raise ValueError("DINO fusion branch width mismatch")
        parts = (image, step.pooled_embedding) if self.mode == "dino_actionq" else (step.pooled_embedding, image)
        fused = np.concatenate(parts).astype(np.float32, copy=False)
        if not np.isfinite(fused).all():
            raise ValueError("Nonfinite DINO fusion representation")
        return dataclasses.replace(step, pooled_embedding=fused)

    def state_dim(self, *, emb_dim, proprio_dim):
        if emb_dim != 2048:
            raise ValueError("DINO fusion expects the original 2048D VLA")
        return sum(self.spec["fusion_source_dimensions"]) + proprio_dim


def restore_from_checkpoint(args, payload):
    spec = payload.get("representation_spec", {})
    mode = spec.get("embedding_mode")
    if mode not in MODES:
        return
    if args.embedding_mode not in ("direct_pool", mode):
        raise ValueError("DINO fusion checkpoint conflicts with requested mode")
    expected = contract(
        mode, spec["image_encoder_name"], spec["image_encoder_source"], spec.get("readout_checkpoint", "")
    )
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"DINO fusion saved contract mismatch: {key}")
    for field, key in [("image_encoder_source", "image_encoder_source"), ("rl_token_ckpt", "readout_checkpoint")]:
        saved = spec.get(key, "")
        explicit = getattr(args, field)
        if explicit and (not saved or Path(explicit).resolve() != Path(saved).resolve()):
            raise ValueError(f"DINO fusion checkpoint conflicts with {field}")
        setattr(args, field, saved)
    if args.image_encoder_name and args.image_encoder_name != spec["image_encoder_name"]:
        raise ValueError("DINO fusion camera count mismatch")
    args.embedding_mode = mode
    args.image_encoder_name = spec["image_encoder_name"]
    args.image_encoder_dtype = spec["image_encoder_dtype"]
    args.image_encoder_local_files_only = True
    validate_runtime_readout(args)
