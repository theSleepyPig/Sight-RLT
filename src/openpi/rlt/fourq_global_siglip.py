"""Frozen Full 4Q + native global SigLIP from one shared task Base prefill."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from openpi.rlt.openpi_adapter import ReferenceStep
from openpi.rlt.openpi_adapter import RLTBaseAdapter

MODE = "rl_token_image_encoder"
GLOBAL_NAMES = ("base_siglip_global", "base_siglip_global_threeview")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_runtime_readout(args: Any) -> None:
    if args.embedding_mode != MODE:
        return
    if (
        not args.rl_token_ckpt
        or args.image_encoder_name not in GLOBAL_NAMES
        or args.pooling != "mean"
        or args.direct_pool_token_limit != 0
        or args.direct_pool_token_start != 0
        or args.rl_state_norm_path
        or not args.image_encoder_local_files_only
    ):
        raise ValueError("Full4Q + global SigLIP requires both frozen sources, mean/limit0/start0 and no old RL norm")
    if Path(args.image_encoder_source).resolve() != Path(args.base_policy_dir).resolve():
        raise ValueError("Full4Q + global SigLIP must share the reference task Base")
    if getattr(args, "online_token_readout", False):
        raise ValueError("Full4Q + global SigLIP cannot update the frozen readout")


def validate_ae_config(cfg: Any, *, threeview: bool) -> None:
    expected = {
        "arch": "four_query_readout",
        "prefix_hidden_source": "final_norm",
        "decoder_mode": "none",
        "emb_dim": 2048,
        "rl_token_dim": 2048,
        "max_tokens": 968,
        "query_num_queries": 4,
        "query_hidden_dim": 512,
        "query_num_layers": 1,
        "query_num_self_attention_layers": 0,
        "query_global_cosine_mixing": False,
        "query_group_mode": "base_wrist_side_all" if threeview else "base_wrist_prompt_all",
    }
    wrong = {k: (getattr(cfg, k, None), v) for k, v in expected.items() if getattr(cfg, k, None) != v}
    if wrong:
        raise ValueError(f"Full action-4Q asset contract mismatch: {wrong}")


class FullFourQGlobalSiglipAdapter(RLTBaseAdapter):
    def __init__(self, native: RLTBaseAdapter, encoder: Any, *, checkpoint: str, device: str | None = None):
        # Keep the native adapter's normal Base and SigLIP hook; attach one frozen encoder.
        super().__init__(native._policy, embedding_mode="image_encoder", image_encoder=native._image_encoder)  # noqa: SLF001
        self._attach_encoder(encoder, device)
        self._resolved_rl_token_ckpt = str(Path(checkpoint).resolve())
        validate_ae_config(self._ae_cfg, threeview=self._image_encoder.name.endswith("threeview"))
        if self._image_encoder.output_dim != 1152:
            raise ValueError("Global SigLIP must retain native 1152D width")
        self._readout_sha = file_sha256(checkpoint)

    @classmethod
    def from_checkpoint(cls, config_name, checkpoint_dir, *, rl_token_ckpt, rl_token_device=None, **options):
        if options.pop("embedding_mode", MODE) != MODE or not rl_token_ckpt:
            raise ValueError("Full4Q + SigLIP requires its explicit mode and frozen Full4Q checkpoint")
        if options.get("image_encoder_name") not in GLOBAL_NAMES:
            raise ValueError("Only native global SigLIP is valid for this fusion")
        if (
            options.get("pooling_mode", "mean") != "mean"
            or options.get("direct_pool_token_limit", 0)
            or options.get("direct_pool_token_start", 0)
            or options.get("prefix_hidden_source", "final_norm") != "final_norm"
            or options.get("rl_state_norm_path")
            or options.get("rl_state_norm_payload") is not None
        ):
            raise ValueError("Full4Q + SigLIP fixes full final-prefix scope and raw feature scaling")
        from openpi.rlt.rl_token import load_rl_token

        encoder, cfg = load_rl_token(str(rl_token_ckpt), device=rl_token_device or "cpu")
        validate_ae_config(cfg, threeview=options["image_encoder_name"].endswith("threeview"))
        native = RLTBaseAdapter.from_checkpoint(config_name, checkpoint_dir, embedding_mode="image_encoder", **options)
        return cls(native, encoder, checkpoint=str(rl_token_ckpt), device=rl_token_device)

    @property
    def embedding_mode(self):
        return MODE

    @property
    def representation_spec(self):
        spec = super().representation_spec
        spec.update(
            embedding_mode=MODE,
            direct_pool_token_limit=0,
            readout_checkpoint=self._resolved_rl_token_ckpt,
            readout_checkpoint_sha256=self._readout_sha,
            readout_architecture="four_query_readout",
            readout_scope="full_final_vlm_prefix",
            readout_token_count=968,
            readout_query_group_mode=self._ae_cfg.query_group_mode,
            fusion_source_order=["full_action_fourq", "global_siglip"],
            fusion_source_dimensions=[2048, 1152],
        )
        return spec

    def infer_reference(self, obs: dict, *, noise=None):
        output = self._image_encoder.infer_with_embeddings(obs, noise=noise)
        prefix = np.asarray(output["prefix_embeddings"], dtype=np.float32)
        mask = np.asarray(output["prefix_mask"], dtype=bool)
        fourq = self._encode_rl_token(prefix, mask)
        vision = np.asarray(output["siglip_pool"], dtype=np.float32)
        if fourq.shape != (2048,) or vision.shape != (1152,) or not np.isfinite(fourq).all():
            raise ValueError("Full4Q/global SigLIP output dimensions or finite values disagree")
        return ReferenceStep(
            reference_action=np.asarray(output["actions"], dtype=np.float32),
            pooled_embedding=np.concatenate((fourq, vision)),
            prefix_embeddings=prefix,
            prefix_mask=mask,
            raw_proprio_state=np.asarray(obs["observation/state"], dtype=np.float32).copy(),
            policy_timing=output.get("policy_timing", {}),
        )

    def state_dim(self, *, emb_dim: int, proprio_dim: int):
        return 3200 + proprio_dim


def restore_from_checkpoint(args: Any, payload: dict) -> None:
    spec = payload.get("representation_spec", {})
    if spec.get("embedding_mode") != MODE:
        return
    if spec.get("version") != 1 or args.embedding_mode not in ("direct_pool", MODE):
        raise ValueError("Full4Q + SigLIP checkpoint conflicts with requested mode/version")
    if (
        spec.get("fusion_source_order") != ["full_action_fourq", "global_siglip"]
        or spec.get("fusion_source_dimensions") != [2048, 1152]
        or spec.get("readout_scope") != "full_final_vlm_prefix"
        or spec.get("readout_token_count") != 968
    ):
        raise ValueError("Full4Q + SigLIP checkpoint source order/scope is invalid")
    if args.pooling != "mean" or args.direct_pool_token_limit or args.direct_pool_token_start:
        raise ValueError("Full4Q + SigLIP checkpoint requires mean/limit0/start0")
    for key, field in (("readout_checkpoint", "rl_token_ckpt"), ("image_encoder_source", "image_encoder_source")):
        saved = spec.get(key)
        explicit = getattr(args, field)
        if not saved or (explicit and Path(explicit).resolve() != Path(saved).resolve()):
            raise ValueError(f"Full4Q + SigLIP checkpoint conflicts with {field}")
        setattr(args, field, str(saved))
    if args.image_encoder_name and args.image_encoder_name != spec["image_encoder_name"]:
        raise ValueError("Full4Q + SigLIP camera count conflicts with checkpoint")
    args.embedding_mode = MODE
    args.image_encoder_name = spec["image_encoder_name"]
    args.image_encoder_dtype = spec["image_encoder_dtype"]
    args.image_encoder_local_files_only = spec["image_encoder_local_files_only"]
    if file_sha256(args.rl_token_ckpt) != spec.get("readout_checkpoint_sha256"):
        raise ValueError("Full4Q asset content changed since training")
    validate_runtime_readout(args)
