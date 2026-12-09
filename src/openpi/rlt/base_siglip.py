"""Read the task Base's native SigLIP patch features before its VLM projector.

The vision tower is shared with the reference policy. A temporary hook reads
the normal reference-action prefill, so this adds no model load or vision pass.
Pool each valid camera separately, concatenate base then wrist (and side for
the explicit threeview variant). SigLIP's learned pooling head is unused.
"""

from __future__ import annotations

import pathlib
from typing import Any

import torch


def validate_two_view_masks(masks: dict) -> None:
    validate_view_masks(masks, threeview=False)


def validate_view_masks(masks: dict, *, threeview: bool = False) -> None:
    expected = {"base_0_rgb": True, "left_wrist_0_rgb": True, "right_wrist_0_rgb": threeview}
    for key, valid in expected.items():
        mask = masks.get(key)
        if mask is None or mask.numel() != 1 or bool(mask.item()) != valid:
            raise ValueError(f"base_siglip requires one observation and image_mask[{key!r}]={valid}")


def capture_vision_mean(captured: list):
    def capture(_module, _inputs, output):
        tokens = getattr(output, "last_hidden_state", None)
        if tokens is None or tokens.ndim != 3 or tokens.shape[0] != 1:
            raise ValueError("SigLIP must return last_hidden_state [1, patches, vision_width]")
        pooled = tokens.detach().float().mean(dim=1)
        if not torch.isfinite(pooled).all():
            raise ValueError("Non-finite native SigLIP representation")
        captured.append(pooled)

    return capture


class BaseSiglipReadout:
    name = "base_siglip"
    local_files_only = True

    def __init__(self, policy: Any, *, source: str, threeview: bool = False):
        from openpi.rlt.policy_rlt import PyTorchPolicyRLT

        if not isinstance(policy, PyTorchPolicyRLT):
            raise ValueError("base_siglip requires the same PyTorch task Base as the reference policy")
        self.policy = policy
        self.threeview = threeview
        self.name = "base_siglip_threeview" if threeview else "base_siglip"
        self.source = str(pathlib.Path(source).expanduser().resolve())
        tower = policy._model.paligemma_with_expert.paligemma.vision_tower  # noqa: SLF001
        parameter = next(tower.parameters())
        self.device = parameter.device
        self.dtype = parameter.dtype
        self.per_view_dim = int(tower.config.hidden_size)
        self.view_order = ["base_0_rgb", "left_wrist_0_rgb"] + (["right_wrist_0_rgb"] if threeview else [])
        self.output_dim = len(self.view_order) * self.per_view_dim
        tower.eval()
        for parameter in tower.parameters():
            parameter.requires_grad = False

    def infer_with_embeddings(self, obs: dict, *, noise=None):
        options = {"siglip_threeview": True} if self.threeview else {}
        outputs = self.policy.infer_with_embeddings(obs, noise=noise, include_siglip=True, **options)
        if outputs["siglip_pool"].shape != (self.output_dim,):
            raise ValueError("Native SigLIP feature width disagrees with the task Base")
        return outputs

    def contract(self) -> dict:
        return {
            "image_feature_point": "siglip_last_hidden_state_before_multimodal_projector",
            "image_pooling": "per_view_patch_mean_then_concat",
            "image_view_order": self.view_order,
            "image_per_view_dim": self.per_view_dim,
            "image_output_dim": self.output_dim,
            "image_preprocessing": "task_base_native",
            "image_weights": "shared_with_reference_base",
            "image_precision": "task_base_native_mixed_precision_float32_pool",
        }


class GlobalBaseSiglipReadout(BaseSiglipReadout):
    """Average all valid cameras' native patches; preserve the original width."""

    def __init__(self, policy: Any, *, source: str):
        super().__init__(policy, source=source, threeview=False)
        self.name = "base_siglip_global"
        self.output_dim = self.per_view_dim

    def infer_with_embeddings(self, obs: dict, *, noise=None):
        # The native Base applies the same 256-patch grid to both valid images.
        # Mean of the two patch means equals mean over their 512 image tokens.
        outputs = self.policy.infer_with_embeddings(obs, noise=noise, include_siglip=True)
        values = outputs["siglip_pool"]
        if values.shape != (2 * self.per_view_dim,):
            raise ValueError("Global SigLIP requires exactly two native valid-camera means")
        outputs["siglip_pool"] = values.reshape(2, self.per_view_dim).mean(axis=0)
        return outputs

    def contract(self) -> dict:
        return {
            **super().contract(),
            "image_pooling": "all_valid_image_patch_mean",
            "image_tokens_per_view": 256,
            "image_valid_token_count": 512,
        }


class GlobalThreeViewBaseSiglipReadout(BaseSiglipReadout):
    """Lift's three valid views averaged at the native vision width."""

    def __init__(self, policy: Any, *, source: str):
        super().__init__(policy, source=source, threeview=True)
        self.name = "base_siglip_global_threeview"
        self.output_dim = self.per_view_dim

    def infer_with_embeddings(self, obs: dict, *, noise=None):
        outputs = self.policy.infer_with_embeddings(obs, noise=noise, include_siglip=True, siglip_threeview=True)
        values = outputs["siglip_pool"]
        if values.shape != (3 * self.per_view_dim,):
            raise ValueError("Threeview global SigLIP requires three native valid-camera means")
        outputs["siglip_pool"] = values.reshape(3, self.per_view_dim).mean(axis=0)
        return outputs

    def contract(self) -> dict:
        return {
            **super().contract(),
            "image_pooling": "all_valid_image_patch_mean",
            "image_tokens_per_view": 256,
            "image_valid_token_count": 768,
        }
