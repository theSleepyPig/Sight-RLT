"""PLD visual specialist: independent frozen ResNet10 plus raw proprio.

The ResNet-v1 10-layer GroupNorm port and checkpoint are from RLinf/SeRL,
reused through ``openpi.rlt.image_readout`` without changing that module.
https://github.com/RLinf/RLinf/blob/main/rlinf/models/embodiment/modules/resnet_utils.py
https://huggingface.co/RLinf/RLinf-ResNet10-pretrained

This adapter uses a frozen encoder, global pooling and ImageNet preprocessing
on current RGB frames. A separately loaded frozen pi0.5 supplies Base actions.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import hashlib
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch
from torch import nn

_CAMERA_KEYS = ("observation/image", "observation/wrist_image")
_CAMERA_SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
_CAMERA_MASK = (True, True, False)
_DEFAULTS = {
    "mode": "frozen_resnet10",
    "encoder_checkpoint": "resources/resnet10/resnet10_pretrained.pt",
    "encoder_sha256": "f21cf3b90a4febbea4042cc924c25c912a95b61d6542176de079ba6af7987a87",
    "image_size": 224,
    "dtype": "float32",
}


def validate_representation(representation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve settings without touching disk, RNGs, models or the network."""
    if representation is None:
        representation = {}
    if not isinstance(representation, Mapping):
        raise TypeError("PLD representation must be a mapping")
    if representation.get("mode") == "frozen_base_vision":
        if set(representation) != {"mode"}:
            raise ValueError("Base vision has no separate ResNet settings")
        return dict(representation)
    unknown = set(representation) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown PLD representation fields: {sorted(unknown)}")
    settings = {**_DEFAULTS, **representation}
    if settings["mode"] != "frozen_resnet10":
        raise ValueError("PLD Peg v1 requires mode=frozen_resnet10")
    if not isinstance(settings["encoder_checkpoint"], str) or not settings["encoder_checkpoint"].strip():
        raise ValueError("A local encoder_checkpoint path is required")
    digest = settings["encoder_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("encoder_sha256 must be a lowercase 64-character SHA256")
    if type(settings["image_size"]) is not int or settings["image_size"] != 224:
        raise ValueError("PLD Peg v1 fixes image_size=224; change version for different preprocessing")
    if settings["dtype"] != "float32":
        raise ValueError("PLD Peg v1 fixes encoder dtype=float32")
    return settings


resolve_representation = validate_representation


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_path(settings: Mapping[str, Any]) -> Path:
    path = Path(settings["encoder_checkpoint"]).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"PLD encoder must be an existing local checkpoint file: {path}")
    return path.resolve()


def fingerprint_encoder(
    representation: Mapping[str, Any], *, expected: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Identify bytes and preprocessing, independent of checkpoint location."""
    settings = validate_representation(representation)
    if settings["mode"] == "frozen_base_vision":
        identity = {"mode": "frozen_base_vision", "weights_identity": "base_asset_identity"}
        if expected is not None and dict(expected) != identity:
            raise ValueError("Base vision identity mismatch")
        return identity
    path = _checkpoint_path(settings)
    digest = _sha256(path)
    if digest != settings["encoder_sha256"]:
        raise ValueError(f"PLD encoder checkpoint SHA256 mismatch: {digest}")
    from openpi.rlt import image_readout

    identity = {
        "schema_version": 1,
        "mode": settings["mode"],
        "checkpoint_sha256": digest,
        "checkpoint_bytes": path.stat().st_size,
        "architecture": "resnet_v1_basicblock_1_1_1_1_groupnorm4_eps1e-5",
        "implementation_sha256": _sha256(Path(image_readout.__file__)),
        "encoder_frozen": True,
        "dtype": settings["dtype"],
        "camera_input_keys": list(_CAMERA_KEYS),
        "camera_valid_mask": list(_CAMERA_MASK),
        "feature_dim_per_camera": 512,
        "feature_dim": 1024,
        "pooling": "per_camera_global_spatial_mean_then_camera_concat",
        "preprocessing": {
            "input": "uint8_RGB_0_255_or_float_RGB_0_1",
            "layout": "single_HWC_or_CHW_frame",
            "image_size": settings["image_size"],
            "resize": "bicubic_full_frame_align_corners_false_antialias_true",
            "crop": None,
            "augmentation": None,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
    }
    if expected is not None and dict(expected) != identity:
        raise ValueError("PLD encoder identity differs from the checkpoint's saved content/preprocessing contract")
    return identity


def _load_encoder(settings: Mapping[str, Any], *, device: str):
    from openpi.rlt.image_readout import load_frozen_image_readout

    # Module construction initializes parameters before loading them; preserve
    # caller CPU RNG even though every parameter is subsequently overwritten.
    with torch.random.fork_rng(devices=[]):
        return load_frozen_image_readout(
            "resnet10",
            source=str(_checkpoint_path(settings)),
            device=device,
            dtype=settings["dtype"],
            local_files_only=True,
        )


def inspect_encoder(representation: Mapping[str, Any]) -> dict[str, Any]:
    """Hash and strictly load the small local encoder on CPU, without Base."""
    settings = validate_representation(representation)
    identity = fingerprint_encoder(settings)
    if settings["mode"] == "frozen_base_vision":
        return {"identity": identity, "base_loaded": False, "network_access": False}
    encoder = _load_encoder(settings, device="cpu")
    schema = {key: [str(value.dtype), list(value.shape)] for key, value in encoder.model.state_dict().items()}
    return {
        "identity": identity,
        "strict_loaded": True,
        "device": "cpu",
        "state_tensor_count": len(schema),
        "parameter_count": sum(parameter.numel() for parameter in encoder.model.parameters()),
        "state_schema_sha256": hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest(),
        "frozen": all(not parameter.requires_grad for parameter in encoder.model.parameters()),
        "base_loaded": False,
        "network_access": False,
    }


@dataclasses.dataclass(frozen=True)
class VisualReferenceStep:
    reference_action: np.ndarray
    pooled_embedding: np.ndarray
    raw_proprio_state: np.ndarray
    policy_timing: dict[str, float] = dataclasses.field(default_factory=dict)


class FrozenResNetVisualAdapter:
    """Own independent frozen Base and encoder instances; no hooks or patches.

    Direct construction accepts injected test doubles. Production construction
    must use ``build_visual_adapter``, which validates checkpoint identity and
    the Base camera transform before allocating the Base.
    """

    def __init__(self, base_policy: Any, encoder: Any, *, encoder_identity: Mapping[str, Any], seed: int = 0):
        model = getattr(base_policy, "_model", None)
        if not isinstance(model, nn.Module):
            raise TypeError("PLD requires an independently loaded PyTorch Base")
        config = getattr(model, "config", None)
        if not getattr(config, "pi05", False) or getattr(config, "pytorch_compile_mode", None) is not None:
            raise ValueError("PLD Peg v1 requires an eager pi0.5 Base")
        horizon, dimension = getattr(config, "action_horizon", None), getattr(config, "action_dim", None)
        if type(horizon) is not int or type(dimension) is not int or min(horizon, dimension) <= 0:
            raise ValueError("Base needs positive action_horizon and action_dim")
        if not isinstance(getattr(encoder, "model", None), nn.Module):
            raise TypeError("PLD encoder must own an independent torch model")
        if encoder.output_dim != 1024 or encoder.per_view_dim != 512:
            raise ValueError("PLD ResNet encoder must return two 512-dimensional camera features")
        self._policy, self._encoder = base_policy, encoder
        self._encoder_identity = json.loads(json.dumps(dict(encoder_identity)))
        self._lock = threading.Lock()
        self._proprio_dim: int | None = None
        self._action_shape: tuple[int, int] | None = None
        self._noise_shape = (1, horizon, dimension)
        configured_device = getattr(base_policy, "_pytorch_device", None)
        self._device = torch.device(
            configured_device if configured_device is not None else next(model.parameters()).device
        )
        self._noise_generator = torch.Generator(device=self._device)
        model.eval().requires_grad_(requires_grad=False)
        encoder.model.eval().requires_grad_(requires_grad=False)
        self.set_seed(seed)

    @property
    def base_policy(self) -> Any:
        return self._policy

    @property
    def rl_state_norm_payload(self) -> None:
        return None

    @property
    def representation_spec(self) -> dict[str, Any]:
        return {
            **json.loads(json.dumps(self._encoder_identity)),
            "feature_source": "independent_resnet10_layer4",
            "camera_slots": list(_CAMERA_SLOTS),
            "observation_history": 1,
            "proprio_dim": self._proprio_dim,
            "proprio_source": "observation/state_before_Base_normalization",
            "state_normalization": None,
            "base_noise_rng": "independent_torch_generator_float32",
            "base_execution": "eager_no_feature_hooks",
            "encoder_identity": json.loads(json.dumps(self._encoder_identity)),
            "author_verified_freezing_pooling_preprocessing": False,
        }

    def set_seed(self, seed: int) -> None:
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Base noise seed must be an integer in [0, 2**63)")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Cannot reseed Base during inference")
        try:
            self._noise_generator.manual_seed(seed)
        finally:
            self._lock.release()

    def _copy_observation(self, obs: Mapping[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
        # The policy and image reader may use in-place tensor operations. Copy
        # input arrays so neither the environment nor another adapter is altered.
        clean: dict[str, Any] = {}
        for key in _CAMERA_KEYS:
            if key not in obs:
                raise ValueError(f"Missing active PLD RGB camera: {key}")
            pixels = np.asarray(obs[key])
            if pixels.ndim != 3 or min(pixels.shape) <= 0 or (pixels.shape[0] != 3 and pixels.shape[-1] != 3):
                raise ValueError(f"{key} must be one HWC or CHW RGB frame")
            if pixels.dtype != np.uint8 and not np.issubdtype(pixels.dtype, np.floating):
                raise ValueError(f"{key} must use uint8 [0,255] or floating [0,1] RGB")
            if not np.isfinite(pixels).all():
                raise ValueError(f"Nonfinite pixels in {key}")
            if np.issubdtype(pixels.dtype, np.floating) and (pixels.min() < 0 or pixels.max() > 1):
                raise ValueError(f"{key} floating RGB must lie in [0,1]")
            if pixels.shape[-1] != 3:
                pixels = pixels.transpose(1, 2, 0)
            clean[key] = pixels.copy()
        if clean[_CAMERA_KEYS[0]].shape != clean[_CAMERA_KEYS[1]].shape:
            raise ValueError("PLD Peg v1 expects both RGB cameras to have the same raw resolution")
        if "image_mask" in obs:
            masks = obs["image_mask"]
            if not isinstance(masks, Mapping) or any(
                bool(masks.get(slot, active)) != active
                for slot, active in zip(_CAMERA_SLOTS, _CAMERA_MASK, strict=True)
            ):
                raise ValueError("Dynamic camera masks disagree with the fixed two-camera PLD contract")
        if "observation/state" not in obs:
            raise ValueError("Missing raw proprio observation/state")
        proprio = np.asarray(obs["observation/state"], dtype=np.float32)
        if proprio.ndim != 1 or not proprio.size or not np.isfinite(proprio).all():
            raise ValueError("observation/state must be finite raw proprio")
        if self._proprio_dim is not None and proprio.size != self._proprio_dim:
            raise ValueError("Runtime proprio dimension changed")
        proprio = proprio.copy()
        clean["observation/state"] = proprio.copy()
        if "prompt" in obs:
            clean["prompt"] = obs["prompt"]
        return clean, proprio

    @torch.inference_mode()
    def infer_reference(self, obs: dict, *, noise: np.ndarray | None = None) -> VisualReferenceStep:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent inference on a PLD adapter is unsupported")
        try:
            clean, proprio = self._copy_observation(obs)
            # Both cameras pass through one shared encoder batch in base/wrist
            # order. No language, object state, HIL label or masked side enters it.
            features = np.asarray(
                self._encoder.encode_observation({key: clean[key].copy() for key in _CAMERA_KEYS}), dtype=np.float32
            )
            if features.shape != (1024,) or not np.isfinite(features).all():
                raise ValueError("PLD visual encoder returned invalid or nonfinite features")
            features = features.copy()
            if noise is None:
                noise = (
                    torch.normal(
                        mean=0.0,
                        std=1.0,
                        size=self._noise_shape,
                        dtype=torch.float32,
                        device=self._device,
                        generator=self._noise_generator,
                    )
                    .cpu()
                    .numpy()
                )
            outputs = self._policy.infer(clean, noise=noise)
            actions = np.asarray(outputs["actions"], dtype=np.float32)
            if actions.ndim != 2 or min(actions.shape) <= 0 or not np.isfinite(actions).all():
                raise ValueError("Base returned an invalid action chunk")
            if self._action_shape is not None and actions.shape != self._action_shape:
                raise ValueError("Runtime Base action shape changed")
            self._action_shape, self._proprio_dim = actions.shape, proprio.size
            return VisualReferenceStep(actions.copy(), features, proprio, dict(outputs.get("policy_timing", {})))
        finally:
            self._lock.release()

    def build_rl_state(self, pooled_embedding: np.ndarray, raw_proprio_state: np.ndarray) -> np.ndarray:
        feature, proprio = np.asarray(pooled_embedding, np.float32), np.asarray(raw_proprio_state, np.float32)
        if feature.shape != (1024,) or proprio.ndim != 1 or not proprio.size:
            raise ValueError("PLD state requires 1024 image features and a raw proprio vector")
        if not np.isfinite(feature).all() or not np.isfinite(proprio).all():
            raise ValueError("PLD state must be finite")
        if self._proprio_dim is not None and proprio.size != self._proprio_dim:
            raise ValueError("PLD proprio dimension differs from the captured contract")
        return np.concatenate((feature, proprio))


def build_visual_adapter(
    spec: Any, representation: Mapping[str, Any], *, device: str = "cuda"
) -> FrozenResNetVisualAdapter:
    """Load isolated local encoder and Base with the original norm/transforms."""
    from openpi.models_pytorch import preprocessing_pytorch
    from openpi.policies.maniskill_policy import ManiSkillInputs
    from openpi.rlt import policy_config_rlt
    from openpi.training import config

    settings = validate_representation(representation)
    if settings["mode"] == "frozen_base_vision":
        from baselines.policy_decorator.visual_adapter import build_visual_adapter as build_pd_adapter

        return build_pd_adapter(spec, device=device)
    identity = fingerprint_encoder(settings)
    values = spec.values
    original = config.get_config(values["base_policy_config"])
    if not getattr(original.model, "pi05", False):
        raise ValueError("PLD visual adapter requires pi0.5")
    checkpoint = Path(values["base_policy_dir"]).expanduser()
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError("PLD requires a local full-SFT PyTorch Base model.safetensors")
    data = original.data.create(original.assets_dirs, original.model)
    inputs = tuple(data.data_transforms.inputs)
    if len(inputs) != 1 or not isinstance(inputs[0], ManiSkillInputs) or inputs[0].use_side_camera:
        raise ValueError("PLD Peg v1 requires the verified two-camera ManiSkillInputs; side camera unsupported")
    if tuple(preprocessing_pytorch.IMAGE_KEYS) != _CAMERA_SLOTS:
        raise ValueError("Base preprocessing camera order changed")
    encoder = _load_encoder(settings, device=device)
    eager = dataclasses.replace(original, model=dataclasses.replace(original.model, pytorch_compile_mode=None))
    policy = policy_config_rlt.create_trained_policy(
        eager,
        checkpoint,
        skip_norm_stats=values.get("skip_norm_stats", False),
        pytorch_device=device,
    )
    return FrozenResNetVisualAdapter(policy, encoder, encoder_identity=identity, seed=int(values.get("seed", 0)))
