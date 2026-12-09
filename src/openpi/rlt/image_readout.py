"""Frozen image-only readouts used as controls for VLA-derived RL state.

The readout consumes base and wrist RGB, or base/wrist/side with explicit
``_threeview`` names. A shared encoder processes all views and their global
features are concatenated in that fixed order. No randomly initialized
projection is part of this module: the existing TD3 modality projector remains
the only trainable adapter between the representation and Actor/Critic.
"""

from __future__ import annotations

from functools import partial
import pathlib
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional
from torchvision.models.resnet import BasicBlock
from torchvision.models.resnet import ResNet

ImageEncoderName = Literal[
    "resnet10",
    "dinov2_vitl14",
    "resnet10_threeview",
    "dinov2_vitl14_threeview",
    "vc1_vitl16",
    "vc1_vitl16_threeview",
    "resnet10_threeview_mean",
    "resnet10_spatial_fourq512",
    "resnet10_spatial_mean_fourq512",
    "resnet10_spatial_fourq2048",
    "resnet10_spatial_concat1536_fourq2048",
]

_VIEW_KEYS = ("observation/image", "observation/wrist_image")
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class _GroupNormByChannels(nn.GroupNorm):
    """GroupNorm with torchvision ResNet's ``norm_layer(channels)`` API."""

    def __init__(self, num_channels: int, num_groups: int = 4, eps: float = 1e-5):
        super().__init__(num_groups, num_channels, eps=eps)


class ResNet10(nn.Module):
    """RLinf/SeRL-compatible ResNet-10 backbone returning a feature map."""

    def __init__(self):
        super().__init__()
        backbone = ResNet(
            block=BasicBlock,
            layers=[1, 1, 1, 1],
            num_classes=1000,
            norm_layer=partial(_GroupNormByChannels, num_groups=4, eps=1e-5),
        )
        # Keep the original parameter names so the published RLinf checkpoint
        # loads strictly, while removing only the classifier from the forward.
        self.backbone = backbone

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(pixels)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        return self.backbone.layer4(x)


class FrozenImageReadout:
    """Shared frozen encoder with explicit concatenation or equal view averaging."""

    def __init__(
        self,
        *,
        name: ImageEncoderName,
        model: nn.Module,
        per_view_dim: int,
        device: str,
        dtype: torch.dtype,
        image_size: int = 224,
        source: str = "",
        local_files_only: bool = False,
    ):
        self.name = name
        self.device = torch.device(device)
        self.dtype = dtype
        self.image_size = int(image_size)
        self.source = source
        self.local_files_only = bool(local_files_only)
        self.per_view_dim = int(per_view_dim)
        # Explicit names preserve the historical two-view checkpoint contract.
        self.view_mean = name == "resnet10_threeview_mean"
        threeview = name.endswith("_threeview") or self.view_mean
        self.view_keys = _VIEW_KEYS + (("observation/side_image",) if threeview else ())
        self.output_dim = self.per_view_dim if self.view_mean else len(self.view_keys) * self.per_view_dim
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self._mean = torch.tensor(_IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _pixels(self, obs):
        pixels = torch.stack([self._image_to_chw(obs[key], key=key) for key in self.view_keys])
        pixels = functional.interpolate(
            pixels,
            size=(self.image_size, self.image_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        pixels = (pixels - self._mean) / self._std
        return pixels.to(dtype=self.dtype)

    @torch.inference_mode()
    def encode_spatial(self, obs):
        """Original FP32 layer4 memory [147,512] plus exact production GAP512."""
        if self.name not in ("resnet10_threeview", "resnet10_threeview_mean") or self.per_view_dim != 512:
            raise ValueError("Spatial readout requires the original three-view ResNet-10")
        feature_map = self.model(self._pixels(obs)).float()
        if feature_map.shape != (3, 512, 7, 7):
            raise ValueError(f"Expected ResNet layer4 [3,512,7,7], got {feature_map.shape}")
        tokens = feature_map.permute(0, 2, 3, 1).reshape(147, 512)
        mean = feature_map.mean(dim=(-2, -1)).mean(dim=0)
        return tokens.cpu().numpy(), mean.cpu().numpy()

    @torch.inference_mode()
    def encode_observation(self, obs: dict[str, Any]) -> np.ndarray:
        pixels = self._pixels(obs)

        if self.name in ("resnet10", "resnet10_threeview", "resnet10_threeview_mean"):
            feature_map = self.model(pixels)
            features = feature_map.mean(dim=(-2, -1))
        elif self.name in ("vc1_vitl16", "vc1_vitl16_threeview"):
            features = self.model(pixels)
        else:
            outputs = self.model(pixel_values=pixels)
            features = getattr(outputs, "pooler_output", None)
            if features is None:
                features = outputs.last_hidden_state[:, 0]

        if features.shape != (len(self.view_keys), self.per_view_dim):
            raise ValueError(
                f"{self.name} returned {tuple(features.shape)}, expected {(len(self.view_keys), self.per_view_dim)}"
            )
        features = features.float()
        if self.view_mean:
            features = features.mean(dim=0)
        return features.reshape(-1).cpu().numpy().astype(np.float32, copy=False)

    def _image_to_chw(self, image: Any, *, key: str) -> torch.Tensor:
        array = np.asarray(image)
        if array.ndim == 4 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 3:
            raise ValueError(f"{key} must be HWC or CHW RGB, got shape={array.shape}")
        if array.shape[-1] == 3:
            array = np.ascontiguousarray(array.transpose(2, 0, 1))
        elif array.shape[0] == 3:
            array = np.ascontiguousarray(array)
        else:
            raise ValueError(f"{key} must have three RGB channels, got shape={array.shape}")
        tensor = torch.as_tensor(array, device=self.device)
        if tensor.dtype == torch.uint8:
            tensor = tensor.float().div_(255.0)
        else:
            tensor = tensor.float()
            if tensor.numel() and float(tensor.max()) > 1.5:
                tensor = tensor.div(255.0)
        return tensor.clamp_(0.0, 1.0)


def load_frozen_image_readout(
    name: ImageEncoderName,
    *,
    source: str = "",
    device: str = "cuda",
    dtype: str = "float32",
    local_files_only: bool = False,
) -> FrozenImageReadout:
    """Load a pretrained frozen image readout.

    ``resnet10`` defaults to the public RLinf checkpoint. ``dinov2_vitl14``
    defaults to Hugging Face's official ``facebook/dinov2-large`` conversion.
    A local checkpoint/file or local Hugging Face model directory can be passed
    through ``source`` for offline servers.
    ``_threeview`` and ``resnet10_threeview_mean`` also require
    ``observation/side_image``; the latter averages per-view GAP vectors in FP32.
    Historical names continue to consume exactly two views.
    """
    if name in (
        "resnet10_spatial_fourq512", "resnet10_spatial_mean_fourq512",
        "resnet10_spatial_fourq2048", "resnet10_spatial_concat1536_fourq2048",
    ):
        from openpi.rlt.resnet_spatial_fourq import SpatialFourQReadout

        return SpatialFourQReadout.load(name, source, device=device, dtype=dtype)
    if name in ("vc1_vitl16", "vc1_vitl16_threeview"):
        from openpi.rlt.vc1_readout import load_vc1_readout

        return load_vc1_readout(name, source=source, device=device, dtype=dtype, local_files_only=local_files_only)
    resolved_dtype = _resolve_dtype(dtype, device=device)
    if name in ("resnet10", "resnet10_threeview", "resnet10_threeview_mean"):
        model = ResNet10()
        checkpoint = _resolve_resnet10_checkpoint(source, local_files_only=local_files_only)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise TypeError(f"ResNet-10 checkpoint must contain a state dict, got {type(state)!r}")
        normalized_state = {}
        for checkpoint_key, value in state.items():
            normalized_key = checkpoint_key
            for prefix in ("module.", "resnet_backbone.", "backbone."):
                normalized_key = normalized_key.removeprefix(prefix)
            normalized_state[normalized_key] = value
        model.backbone.load_state_dict(normalized_state, strict=True)
        return FrozenImageReadout(
            name=name,
            model=model,
            per_view_dim=512,
            device=device,
            dtype=resolved_dtype,
            source=str(checkpoint),
            local_files_only=local_files_only,
        )

    if name in ("dinov2_vitl14", "dinov2_vitl14_threeview"):
        from transformers import AutoModel

        model_source = source or "facebook/dinov2-large"
        local_model_source = pathlib.Path(model_source).expanduser()
        if local_model_source.exists():
            model_source = str(local_model_source.resolve())
        model = AutoModel.from_pretrained(
            model_source,
            local_files_only=local_files_only,
            torch_dtype=resolved_dtype,
        )
        hidden_size = int(model.config.hidden_size)
        if hidden_size != 1024:
            raise ValueError(f"Expected DINOv2 ViT-L/14 hidden_size=1024, got {hidden_size}")
        return FrozenImageReadout(
            name=name,
            model=model,
            per_view_dim=hidden_size,
            device=device,
            dtype=resolved_dtype,
            source=model_source,
            local_files_only=local_files_only,
        )

    raise ValueError(f"Unknown image encoder {name!r}")


def _resolve_dtype(dtype: str, *, device: str) -> torch.dtype:
    aliases = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    try:
        resolved = aliases[dtype.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported image encoder dtype {dtype!r}") from exc
    if str(device).startswith("cpu") and resolved == torch.float16:
        raise ValueError("float16 image inference is not supported on CPU; use float32 or bfloat16")
    return resolved


def _resolve_resnet10_checkpoint(source: str, *, local_files_only: bool) -> pathlib.Path:
    if source:
        candidate = pathlib.Path(source).expanduser()
        if candidate.is_dir():
            candidate = candidate / "resnet10_pretrained.pt"
        if candidate.is_file():
            return candidate.resolve()
        if candidate.is_absolute() or source.startswith((".", "~")):
            raise FileNotFoundError(f"ResNet-10 checkpoint not found: {candidate}")

    from huggingface_hub import hf_hub_download

    repo_id = source or "RLinf/RLinf-ResNet10-pretrained"
    return pathlib.Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="resnet10_pretrained.pt",
            local_files_only=local_files_only,
        )
    ).resolve()
