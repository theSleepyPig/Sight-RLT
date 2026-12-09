"""PD's frozen Base-visual-encoder analogue for the local pi0.5 benchmark.

The official PD RGBD residual consumes its frozen DP CNN's current-frame
features, not diffusion hidden states. Here the corresponding frozen encoder
is the Base's SigLIP tower, before its projector and the language transformer.
Pooling each valid camera separately and concatenating them is an explicit
pi0.5 adaptation; it is not the original jointly encoded RGBD CNN.

Only instance-local, temporary forward hooks are used. The Base policy still
owns image preprocessing, action sampling, normalization and output transforms.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch
from torch import nn


@dataclasses.dataclass(frozen=True)
class CameraContract:
    """The verified ManiSkillInputs/PI0Pytorch camera order and fixed masks."""

    use_side_camera: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.use_side_camera, bool):
            raise ValueError("use_side_camera must be a bool")

    @property
    def slots(self) -> tuple[str, ...]:
        return ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

    @property
    def active(self) -> tuple[bool, ...]:
        return (True, True, self.use_side_camera)

    @property
    def input_keys(self) -> tuple[str, ...]:
        keys = ("observation/image", "observation/wrist_image")
        return (*keys, "observation/side_image") if self.use_side_camera else keys


@dataclasses.dataclass(frozen=True)
class VisualReferenceStep:
    reference_action: np.ndarray
    pooled_embedding: np.ndarray
    raw_proprio_state: np.ndarray
    policy_timing: dict[str, float] = dataclasses.field(default_factory=dict)


class FrozenBaseVisualAdapter:
    """Own one independently loaded frozen PyTorch Base; infer a single frame.

    ``base_policy`` must obey the camera contract validated by
    ``build_visual_adapter``. Direct construction is useful for injected test
    policies, but must not be used to wrap another experiment's live model.
    """

    def __init__(self, base_policy: Any, *, camera_contract: CameraContract, seed: int = 0):
        model = getattr(base_policy, "_model", None)
        if not isinstance(model, nn.Module):
            raise TypeError("PD visual capture requires an independently loaded PyTorch Base")
        model_config = getattr(model, "config", None)
        if getattr(model_config, "pytorch_compile_mode", None) is not None:
            raise ValueError("PD visual capture requires an eager Base; load a separate config with compile mode None")
        if not getattr(model_config, "pi05", False):
            raise ValueError("This visual adapter supports pi0.5 only")
        try:
            tower = model.paligemma_with_expert.paligemma.vision_tower
        except AttributeError as exc:
            raise ValueError("Base does not expose the verified SigLIP vision_tower path") from exc
        if not isinstance(tower, nn.Module):
            raise TypeError("Base vision_tower must be a torch module")
        horizon = getattr(model_config, "action_horizon", None)
        dimension = getattr(model_config, "action_dim", None)
        if not isinstance(horizon, int) or not isinstance(dimension, int) or min(horizon, dimension) <= 0:
            raise ValueError("Base config must specify positive action_horizon/action_dim for flow noise")
        self._policy = base_policy
        self._tower = tower
        self._camera_contract = camera_contract
        self._lock = threading.Lock()
        self._feature_shape: tuple[int, int] | None = None
        self._proprio_dim: int | None = None
        self._action_shape: tuple[int, ...] | None = None
        self._noise_shape = (1, horizon, dimension)
        policy_device = getattr(base_policy, "_pytorch_device", None)
        self._device = torch.device(policy_device if policy_device is not None else next(model.parameters()).device)
        self._noise_generator = torch.Generator(device=self._device)
        model.eval()
        model.requires_grad_(requires_grad=False)
        self.set_seed(seed)

    @property
    def base_policy(self) -> Any:
        return self._policy

    @property
    def rl_state_norm_payload(self) -> None:
        return None

    @property
    def representation_spec(self) -> dict[str, Any]:
        width = None if self._feature_shape is None else self._feature_shape[1]
        return {
            "mode": "frozen_base_siglip",
            "version": 1,
            "feature_source": "paligemma_with_expert.paligemma.vision_tower.last_hidden_state",
            "feature_stage": "before_multimodal_projector_and_vlm",
            "encoder_class": type(self._tower).__qualname__,
            "encoder_frozen": True,
            "base_execution": "eager_temporary_forward_hook",
            "pooling": "per_camera_token_mean_then_camera_concat",
            "camera_slots": list(self._camera_contract.slots),
            "camera_valid_mask": list(self._camera_contract.active),
            "camera_input_keys": list(self._camera_contract.input_keys),
            "observation_history": 1,
            "tokens_per_camera": None if self._feature_shape is None else self._feature_shape[0],
            "feature_dim_per_camera": width,
            "feature_dim": None if width is None else width * sum(self._camera_contract.active),
            "proprio_dim": self._proprio_dim,
            "proprio_source": "observation/state_raw",
            "state_normalization": None,
            "base_noise_rng": "independent_torch_generator_float32",
        }

    def set_seed(self, seed: int) -> None:
        """Reset only this Base's flow-noise stream, without global RNG changes."""
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
            raise ValueError("Base noise seed must be an integer in [0, 2**63)")
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Cannot reseed a Base during visual inference")
        try:
            self._noise_generator.manual_seed(seed)
        finally:
            self._lock.release()

    def _validate_observation(self, obs: Mapping[str, Any]) -> np.ndarray:
        for key in self._camera_contract.input_keys:
            if key not in obs:
                raise ValueError(f"Missing required current-frame camera: {key}")
            value = np.asarray(obs[key])
            if value.ndim != 3 or (value.shape[-1] != 3 and value.shape[0] != 3):
                raise ValueError(f"{key} must be one RGB frame, not a frame stack")
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite pixels in {key}")
        if "observation/state" not in obs:
            raise ValueError("Missing raw proprio observation/state")
        proprio = np.asarray(obs["observation/state"], dtype=np.float32)
        if proprio.ndim != 1 or proprio.size == 0 or not np.isfinite(proprio).all():
            raise ValueError("observation/state must be a finite raw proprio vector")
        if self._proprio_dim is not None and proprio.size != self._proprio_dim:
            raise ValueError("Runtime proprio dimension changed")
        return proprio.copy()

    @torch.no_grad()
    def infer_reference(self, obs: dict, *, noise: np.ndarray | None = None) -> VisualReferenceStep:
        """Run Base once and capture only its valid, current-frame vision outputs.

        Explicit ``noise`` is passed through unchanged and does not advance the owned
        RNG. Otherwise, draw the same float32 normal shape as PI0Pytorch.sample_noise.
        Neither language nor arbitrary observation fields enter the residual state.
        """
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent inference on the same visual adapter is unsupported")
        try:
            proprio = self._validate_observation(obs)
            pooled: list[np.ndarray] = []
            feature_shape: tuple[int, int] | None = None
            calls = 0

            def capture(_module, _inputs, output):
                nonlocal calls, feature_shape
                index = calls
                calls += 1
                if index >= len(self._camera_contract.slots):
                    raise RuntimeError("Base called vision_tower more often than the verified camera contract")
                hidden = getattr(output, "last_hidden_state", None)
                if hidden is None and isinstance(output, Mapping):
                    hidden = output.get("last_hidden_state")
                if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[0] != 1:
                    raise RuntimeError("Expected vision_tower.last_hidden_state with shape [1, tokens, channels]")
                shape = tuple(hidden.shape[1:])
                if min(shape) <= 0 or (feature_shape is not None and feature_shape != shape):
                    raise RuntimeError("Vision feature shape differs across camera slots")
                feature_shape = shape
                if self._feature_shape is not None and self._feature_shape != shape:
                    raise RuntimeError("Runtime vision feature shape changed")
                if self._camera_contract.active[index]:
                    features = hidden.detach().float().mean(dim=1).squeeze(0)
                    if not torch.isfinite(features).all():
                        raise ValueError("Nonfinite valid-camera visual features")
                    pooled.append(features.cpu().numpy().copy())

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
            handle = self._tower.register_forward_hook(capture)
            try:
                outputs = self._policy.infer(obs, noise=noise)
            finally:
                handle.remove()
            if calls != len(self._camera_contract.slots) or len(pooled) != sum(self._camera_contract.active):
                raise RuntimeError("Base visual calls do not match the verified camera order/masks")
            actions = np.asarray(outputs["actions"], dtype=np.float32)
            if actions.ndim != 2 or min(actions.shape) <= 0 or not np.isfinite(actions).all():
                raise ValueError("Base returned an invalid action chunk")
            if self._action_shape is not None and self._action_shape != actions.shape:
                raise ValueError("Runtime Base action shape changed")
            self._feature_shape = feature_shape
            self._proprio_dim = proprio.size
            self._action_shape = actions.shape
            return VisualReferenceStep(
                reference_action=actions.copy(),
                pooled_embedding=np.concatenate(pooled),
                raw_proprio_state=proprio,
                policy_timing=dict(outputs.get("policy_timing", {})),
            )
        finally:
            self._lock.release()

    def build_rl_state(self, pooled_embedding: np.ndarray, raw_proprio_state: np.ndarray) -> np.ndarray:
        feature = np.asarray(pooled_embedding, dtype=np.float32)
        proprio = np.asarray(raw_proprio_state, dtype=np.float32)
        if feature.ndim != 1 or proprio.ndim != 1 or not feature.size or not proprio.size:
            raise ValueError("Visual features and raw proprio must be nonempty vectors")
        if not np.isfinite(feature).all() or not np.isfinite(proprio).all():
            raise ValueError("Residual observation must be finite")
        if self._feature_shape is not None:
            expected = self._feature_shape[1] * sum(self._camera_contract.active)
            if feature.size != expected or proprio.size != self._proprio_dim:
                raise ValueError("Residual state dimensions disagree with the captured camera contract")
        return np.concatenate((feature, proprio))


def build_visual_adapter(spec: Any, *, device: str = "cuda") -> FrozenBaseVisualAdapter:
    """Load a separate Base with its original transforms and verified cameras.

    The eager setting is applied to a dataclass copy before loading; neither the
    registered config nor another experiment's Base instance is modified.
    """
    from openpi.models_pytorch import preprocessing_pytorch
    from openpi.policies.maniskill_policy import ManiSkillInputs
    from openpi.rlt import policy_config_rlt
    from openpi.training import config

    values = spec.values
    original = config.get_config(values["base_policy_config"])
    if not getattr(original.model, "pi05", False):
        raise ValueError("PD visual adapter requires a pi0.5 Base config")
    checkpoint = Path(values["base_policy_dir"]).expanduser()
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError("PD visual capture requires a local full-SFT PyTorch model.safetensors checkpoint")
    # Inspect the same transform builder that the policy loader uses. A different
    # image transform must add its own verified contract instead of guessing.
    data = original.data.create(original.assets_dirs, original.model)
    inputs = tuple(data.data_transforms.inputs)
    if len(inputs) != 1 or not isinstance(inputs[0], ManiSkillInputs):
        raise ValueError("Only the verified ManiSkillInputs camera transform is supported")
    contract = CameraContract(use_side_camera=inputs[0].use_side_camera)
    if tuple(preprocessing_pytorch.IMAGE_KEYS) != contract.slots:
        raise ValueError("PI0 preprocessing camera order changed; re-audit the visual hook contract")
    eager_config = dataclasses.replace(original, model=dataclasses.replace(original.model, pytorch_compile_mode=None))
    policy = policy_config_rlt.create_trained_policy(
        eager_config,
        checkpoint,
        skip_norm_stats=values.get("skip_norm_stats", False),
        pytorch_device=device,
    )
    return FrozenBaseVisualAdapter(policy, camera_contract=contract, seed=int(values.get("seed", 0)))
