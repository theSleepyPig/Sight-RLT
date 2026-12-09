"""Native unpooled SigLIP tokens and their frozen action-4Q readout."""

from __future__ import annotations

import pathlib

import numpy as np
import torch

from openpi.rlt.base_siglip import validate_view_masks
from openpi.rlt.fourq_global_siglip import file_sha256
from openpi.rlt.openpi_adapter import ReferenceStep
from openpi.rlt.openpi_adapter import RLTBaseAdapter

SOURCE = "siglip_last_hidden_state"
MODE = "siglip_patch_fourq"


def token_capture(captured):
    def hook(_module, _inputs, output):
        tokens = output.last_hidden_state
        if tokens.shape != (1, 256, 1152) or not torch.isfinite(tokens).all():
            raise ValueError("Native SigLIP must return finite [1,256,1152] patch tokens")
        captured.append(tokens.detach().float().clone())

    return hook


def _tokens(captured, *, threeview):
    if len(captured) != 3:
        raise ValueError("Expected exactly three original Base image slots")
    values = torch.cat(captured, dim=1)[0].cpu().numpy()
    mask = np.repeat([True, True, threeview], 256)
    return values, mask


def extract_tokens(policy, obs, *, threeview, noise=None, reference=False):
    _, observation, _ = policy._prepare_inputs(obs, noise=noise)  # noqa: SLF001
    validate_view_masks(observation.image_masks, threeview=threeview)
    captured = []
    tower = policy._model.paligemma_with_expert.paligemma.vision_tower  # noqa: SLF001
    handle = tower.register_forward_hook(token_capture(captured))
    try:
        if reference:
            result = policy.infer_with_embeddings(obs, noise=noise)
        else:
            # Original image preprocessing + embedding path; no VLM or action denoising.
            model = policy._model  # noqa: SLF001
            images, masks, language, language_masks, _ = model._preprocess_observation(observation, train=False)  # noqa: SLF001
            with torch.no_grad():
                model.embed_prefix(images, masks, language, language_masks)
            result = None
    finally:
        handle.remove()
    tokens, mask = _tokens(captured, threeview=threeview)
    return tokens, mask, result


def validate_config(cfg, *, threeview):
    expected = {
        "arch": "four_query_readout",
        "decoder_mode": "none",
        "emb_dim": 1152,
        "rl_token_dim": 1152,
        "max_tokens": 768,
        "query_num_queries": 4,
        "query_hidden_dim": 288,
        "query_num_heads": 8,
        "query_num_layers": 1,
        "query_num_self_attention_layers": 0,
        "query_global_cosine_mixing": False,
        "prefix_hidden_source": SOURCE,
        "query_group_mode": "base_wrist_side_image_all" if threeview else "base_wrist_image_all",
    }
    wrong = {k: (getattr(cfg, k, None), v) for k, v in expected.items() if getattr(cfg, k, None) != v}
    if wrong:
        raise ValueError(f"Native SigLIP 4Q checkpoint contract mismatch: {wrong}")


class SiglipFourQAdapter(RLTBaseAdapter):
    def __init__(self, native, encoder, *, checkpoint, device=None, threeview=False):
        super().__init__(
            native.base_policy, embedding_mode="rl_token", rl_token_encoder=encoder, rl_token_device=device
        )
        self.threeview = threeview
        self._resolved_rl_token_ckpt = str(pathlib.Path(checkpoint).resolve())
        self._readout_sha = file_sha256(checkpoint)
        validate_config(self._ae_cfg, threeview=threeview)

    @classmethod
    def from_checkpoint(cls, config_name, checkpoint_dir, *, rl_token_ckpt, rl_token_device=None, **kwargs):
        kwargs.pop("embedding_mode", None)
        if (
            not rl_token_ckpt
            or kwargs.get("image_encoder_name")
            or kwargs.get("direct_pool_token_limit", 0)
            or kwargs.get("direct_pool_token_start", 0)
            or kwargs.get("rl_state_norm_path")
            or kwargs.get("rl_state_norm_payload") is not None
        ):
            raise ValueError("SigLIP 4Q requires its frozen AE and native raw token scope")
        from openpi.rlt.rl_token import load_rl_token
        from openpi.training.config import get_config

        side = bool(get_config(config_name).data.use_side_camera)
        unit, cfg = load_rl_token(str(rl_token_ckpt), device=rl_token_device or "cpu")
        validate_config(cfg, threeview=side)
        native = RLTBaseAdapter.from_checkpoint(config_name, checkpoint_dir, embedding_mode="direct_pool", **kwargs)
        return cls(native, unit, checkpoint=rl_token_ckpt, device=rl_token_device, threeview=side)

    @property
    def embedding_mode(self):
        return MODE

    @property
    def representation_spec(self):
        spec = super().representation_spec
        spec.update(
            embedding_mode=MODE,
            readout_checkpoint_sha256=self._readout_sha,
            readout_architecture="four_query_readout",
            readout_scope="all_valid_native_siglip_patch_tokens",
            prefix_hidden_source=SOURCE,
            feature_point="siglip_last_hidden_state_before_multimodal_projector",
            readout_token_count=768,
            readout_valid_token_count=768 if self.threeview else 512,
            readout_input_dim=1152,
            readout_output_dim=1152,
            readout_query_hidden_dim=288,
            readout_query_group_mode=self._ae_cfg.query_group_mode,
            image_weights="shared_with_reference_base",
            image_preprocessing="task_base_native",
        )
        return spec

    def infer_reference(self, obs, *, noise=None):
        tokens, mask, result = extract_tokens(self._policy, obs, threeview=self.threeview, noise=noise, reference=True)
        z = self._encode_rl_token(tokens, mask)
        if z.shape != (1152,) or not np.isfinite(z).all():
            raise ValueError("SigLIP 4Q must produce finite 1152D")
        return ReferenceStep(
            reference_action=np.asarray(result["actions"], dtype=np.float32),
            pooled_embedding=z,
            prefix_embeddings=tokens,
            prefix_mask=mask,
            raw_proprio_state=np.asarray(obs["observation/state"], dtype=np.float32).copy(),
            policy_timing=result.get("policy_timing", {}),
        )


def restore(args, payload):
    spec = payload.get("representation_spec", {})
    if spec.get("embedding_mode") != MODE:
        return
    if spec.get("version") != 1 or args.embedding_mode not in ("direct_pool", MODE) or args.image_encoder_name:
        raise ValueError("SigLIP 4Q checkpoint mode conflict")
    saved = spec.get("readout_checkpoint", "")
    if not saved or (
        args.rl_token_ckpt and pathlib.Path(args.rl_token_ckpt).resolve() != pathlib.Path(saved).resolve()
    ):
        raise ValueError("SigLIP 4Q checkpoint weight path conflict")
    if (
        spec.get("prefix_hidden_source") != SOURCE
        or spec.get("readout_input_dim") != 1152
        or spec.get("readout_output_dim") != 1152
    ):
        raise ValueError("SigLIP 4Q source/dimension conflict")
    if args.direct_pool_token_limit or args.direct_pool_token_start:
        raise ValueError("SigLIP 4Q fixes its own token scope")
    if file_sha256(saved) != spec.get("readout_checkpoint_sha256"):
        raise ValueError("SigLIP 4Q weights changed")
    args.embedding_mode = MODE
    args.rl_token_ckpt = saved
    args.pooling = "mean"
