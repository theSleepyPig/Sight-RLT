"""RLT 版 Policy 封装。

与 `openpi.policies.policy.Policy` 的关系：
- `infer()` 行为完全等价（只采样 action chunk）。
- 额外提供 `infer_with_embeddings()`：一次前向同时返回 reference action chunk 和
  VLA prefix embeddings + mask，给 RLT online RL 用。
- 同时支持 JAX 和 full-SFT PyTorch backbone。
"""

from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.rlt import pi0_rlt as _pi0_rlt
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


def action_attention_context_over_prefix_values(
    attention: torch.Tensor,
    prefix_values: torch.Tensor,
    prefix_mask: torch.Tensor,
    *,
    token_limit: int,
    action_horizon: int,
) -> torch.Tensor:
    """Build per-query 2048-D contexts from frozen Action Expert attention.

    The final Action Expert layer supplies the attention probabilities from its
    action queries to the cached VLM prefix keys.  We retain only the selected
    prefix scope, renormalize each query/head over valid keys, apply those
    weights to the matching cached VLM values, and concatenate heads.  The
    result is before either model's output projection, so for Gemma-2B it is
    8 * 256 = 2048 dimensions.
    """
    if attention.ndim != 4:
        raise ValueError(f"attention must be [B,H,Q,K], got {tuple(attention.shape)}")
    if prefix_values.ndim != 4:
        raise ValueError(f"prefix_values must be [B,KVH,P,D], got {tuple(prefix_values.shape)}")
    if prefix_mask.ndim != 2:
        raise ValueError(f"prefix_mask must be [B,P], got {tuple(prefix_mask.shape)}")
    batch, num_heads, query_count, key_count = attention.shape
    if prefix_values.shape[0] != batch or prefix_mask.shape[0] != batch:
        raise ValueError("attention, prefix values, and prefix mask batch sizes differ")
    prefix_len = prefix_mask.shape[1]
    if token_limit <= 0 or token_limit > prefix_len:
        raise ValueError(f"token_limit must be in [1,{prefix_len}], got {token_limit}")
    if action_horizon <= 0 or query_count < action_horizon:
        raise ValueError(f"attention has {query_count} queries but action_horizon={action_horizon}")
    if key_count < prefix_len + action_horizon:
        raise ValueError(
            f"attention has {key_count} keys; expected at least prefix {prefix_len} + action {action_horizon}"
        )
    if prefix_values.shape[2] < token_limit:
        raise ValueError(
            f"prefix value cache has {prefix_values.shape[2]} tokens but token_limit={token_limit}"
        )
    num_kv_heads = prefix_values.shape[1]
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"attention heads {num_heads} not divisible by KV heads {num_kv_heads}")

    weights = attention[:, :, -action_horizon:, :token_limit].float()
    valid = prefix_mask[:, None, None, :token_limit].bool()
    weights = weights.masked_fill(~valid, 0.0)
    denominator = weights.sum(dim=-1, keepdim=True)
    if torch.any(denominator <= 0):
        raise ValueError("an action query/head has zero attention mass on the selected valid prefix")
    weights = weights / denominator

    values = prefix_values[:, :, :token_limit].float()
    values = values.repeat_interleave(num_heads // num_kv_heads, dim=1)
    context = torch.matmul(weights, values)  # [B,H,A,D]
    return context.transpose(1, 2).contiguous().reshape(batch, action_horizon, -1)


def pool_action_attention_over_prefix_values(
    attention: torch.Tensor,
    prefix_values: torch.Tensor,
    prefix_mask: torch.Tensor,
    *,
    token_limit: int,
    action_horizon: int,
) -> torch.Tensor:
    """Mean q0--q9 after constructing the selected per-query AV contexts."""
    return action_attention_context_over_prefix_values(
        attention,
        prefix_values,
        prefix_mask,
        token_limit=token_limit,
        action_horizon=action_horizon,
    ).mean(dim=1)


def complete_action_expert_final_block(
    context: torch.Tensor,
    residual: torch.Tensor,
    input_gate: torch.Tensor | None,
    adarms_cond: torch.Tensor | None,
    *,
    layer: torch.nn.Module,
    final_norm: torch.nn.Module,
) -> torch.Tensor:
    """Replace final AE attention by ``context`` and complete its residual block."""
    if context.ndim != 3 or residual.ndim != 3 or context.shape[:2] != residual.shape[:2]:
        raise ValueError("context and residual must be [B,Q,D] with matching B,Q")
    update = layer.self_attn.o_proj(context.to(layer.self_attn.o_proj.weight.dtype))
    update = update.to(residual.dtype)
    hidden = residual + update if input_gate is None else residual + update * input_gate
    mlp_input, mlp_gate = layer.post_attention_layernorm(hidden, cond=adarms_cond)
    mlp_output = layer.mlp(mlp_input.to(layer.mlp.up_proj.weight.dtype)).to(hidden.dtype)
    hidden = hidden + mlp_output if mlp_gate is None else hidden + mlp_output * mlp_gate
    hidden, _ = final_norm(hidden, cond=adarms_cond)
    return hidden.float()


def native_vlm_kv_tokens(key: torch.Tensor, value: torch.Tensor, prefix_mask: torch.Tensor) -> torch.Tensor:
    """Pack the final VLM layer's one-KV-head RoPE key and value as [B,P,512]."""
    if key.shape != value.shape or key.ndim != 4 or prefix_mask.ndim != 2:
        raise ValueError("native VLM K/V must have matching [B,1,P,256] tensors and a [B,P] mask")
    if key.shape[1] != 1 or key.shape[-1] != 256 or key.shape[0] != prefix_mask.shape[0]:
        raise ValueError(f"unexpected native VLM K/V shape: {tuple(key.shape)}")
    if key.shape[2] != prefix_mask.shape[1]:
        raise ValueError("native VLM K/V sequence length differs from the prefix mask")
    return torch.cat((key[:, 0], value[:, 0]), dim=-1)


def pack_action_kv_attention_tokens(
    attention: torch.Tensor,
    prefix_values: torch.Tensor,
    prefix_mask: torch.Tensor,
    *,
    action_horizon: int,
) -> torch.Tensor:
    """Pack frozen t≈0.1 Action-Q→VLM-K/V readout without q/position pooling.

    Each prefix row stores native VLM V[256] and the final Action Expert
    attention A[q0:q9,head0:head7] [80]. The K dependence is already in A.
    This is sufficient to reconstruct V580 exactly after visual masking and
    renormalization, while preserving positions for a new structured 4Q.
    """
    if attention.ndim != 4 or prefix_values.ndim != 4 or prefix_mask.ndim != 2:
        raise ValueError("expected attention [B,H,Q,K], VLM V [B,1,P,256], mask [B,P]")
    batch, heads, queries, keys = attention.shape
    prefix_len = prefix_mask.shape[1]
    if (
        heads != 8
        or action_horizon != 10
        or queries < action_horizon
        or keys < prefix_len + action_horizon
        or prefix_values.shape != (batch, 1, prefix_len, 256)
        or prefix_mask.shape[0] != batch
    ):
        raise ValueError("unexpected Base30k Action-Q/VLM-V shapes for H10×8 packed attention")
    weights = attention[:, :, -action_horizon:, :prefix_len].float()
    weights = weights.masked_fill(~prefix_mask[:, None, None, :].bool(), 0.0)
    weights = weights.permute(0, 3, 2, 1).reshape(batch, prefix_len, action_horizon * heads)
    return torch.cat((prefix_values[:, 0].float(), weights), dim=-1)


class PolicyRLT(BasePolicy):
    """JAX-only policy wrapper that exposes both reference actions and VLA embeddings."""

    def __init__(
        self,
        model: _pi0_rlt.Pi0RLT,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ):
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._rng = rng or jax.random.key(0)

        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        self._extract_prefix = nnx_utils.module_jit(model.extract_prefix_embeddings)
        self._sample_and_extract = nnx_utils.module_jit(model.sample_actions_and_extract_prefix)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        inputs, model_obs, sample_kwargs, sample_rng = self._prepare_inputs(obs, noise=noise)

        start_time = time.monotonic()
        actions = self._sample_actions(sample_rng, model_obs, **sample_kwargs)
        model_time = time.monotonic() - start_time

        outputs = {
            "state": inputs["state"],
            "actions": actions,
        }
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {"infer_ms": model_time * 1000}
        return outputs

    def infer_with_embeddings(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        """Run one VLA forward pass and return (reference action chunk, prefix embeddings, prefix mask).

        Output dict layout (numpy, batch dim removed):
            "state":           raw post-transform state (still in model frame, padded to action_dim).
            "actions":         unnormalized reference action chunk, shape [action_horizon, action_dim_env].
            "prefix_embeddings": float32 [M, emb] VLA last-layer prefix token embeddings.
            "prefix_mask":     bool [M] valid-token mask. Use this to mask before pooling.
            "policy_timing":   timing info.
        """
        inputs, model_obs, sample_kwargs, sample_rng = self._prepare_inputs(obs, noise=noise)

        start_time = time.monotonic()
        actions, prefix_out, prefix_mask = self._sample_and_extract(sample_rng, model_obs, **sample_kwargs)
        model_time = time.monotonic() - start_time

        # Output transforms are designed for the action stream only; keep
        # actions on that path, but ship the raw embeddings/mask out untouched.
        action_outputs = {
            "state": inputs["state"],
            "actions": actions,
        }
        action_outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), action_outputs)
        action_outputs = self._output_transform(action_outputs)

        prefix_out_np = np.asarray(prefix_out[0, ...])
        prefix_mask_np = np.asarray(prefix_mask[0, ...])

        return {
            **action_outputs,
            "prefix_embeddings": prefix_out_np,
            "prefix_mask": prefix_mask_np,
            "policy_timing": {"infer_ms": model_time * 1000},
        }

    def extract_embeddings(self, obs: dict) -> dict:
        """Embeddings-only forward pass (no action sampling). Useful for the
        autoencoder training pipeline where we just need `z` over a dataset.
        """
        inputs, model_obs, _, _ = self._prepare_inputs(obs, noise=None)
        start_time = time.monotonic()
        prefix_out, prefix_mask = self._extract_prefix(model_obs)
        model_time = time.monotonic() - start_time
        return {
            "state": np.asarray(inputs["state"][0, ...]) if isinstance(inputs["state"], jnp.ndarray) else inputs["state"],
            "prefix_embeddings": np.asarray(prefix_out[0, ...]),
            "prefix_mask": np.asarray(prefix_mask[0, ...]),
            "policy_timing": {"extract_ms": model_time * 1000},
        }

    # ------------------------------------------------------------------
    # Internals.
    # ------------------------------------------------------------------

    def _prepare_inputs(self, obs: dict, *, noise: np.ndarray | None):
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)

        self._rng, sample_rng = jax.random.split(self._rng)

        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise_arr = jnp.asarray(noise)
            if noise_arr.ndim == 2:
                noise_arr = noise_arr[None, ...]
            sample_kwargs["noise"] = noise_arr

        model_obs = _model.Observation.from_dict(inputs)
        return inputs, model_obs, sample_kwargs, sample_rng

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def max_token_len(self) -> int:
        """Tokenized-prompt length (the trailing language block of the prefix).

        The VLA lays the prefix out as `[image_tokens || tokenized_prompt]`,
        where `tokenized_prompt` is always padded to `max_token_len`. RLT-B2 uses
        this to split off (and optionally drop) the language tokens:
        `n_image_tokens = prefix_len - max_token_len`.
        """
        return int(self._model.max_token_len)


class PyTorchPolicyRLT(BasePolicy):
    """PyTorch policy exposing action and prefix hidden state from one prefill."""

    def __init__(
        self,
        model: Any,
        *,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
    ):
        self._model = model.to(pytorch_device)
        self._model.eval()
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._pytorch_device = pytorch_device

    def _prepare_inputs(self, obs: dict, *, noise: np.ndarray | None):
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(
            lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs
        )
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise_t = torch.as_tensor(noise, device=self._pytorch_device)
            if noise_t.ndim == 2:
                noise_t = noise_t[None, ...]
            sample_kwargs["noise"] = noise_t
        return inputs, _model.Observation.from_dict(inputs), sample_kwargs

    @staticmethod
    def _to_numpy_first(x: torch.Tensor) -> np.ndarray:
        return x[0, ...].detach().to("cpu").numpy()

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        inputs, model_obs, sample_kwargs = self._prepare_inputs(obs, noise=noise)
        start_time = time.monotonic()
        actions = self._model.sample_actions(self._pytorch_device, model_obs, **sample_kwargs)
        model_time = time.monotonic() - start_time
        outputs = {
            "state": self._to_numpy_first(inputs["state"]),
            "actions": self._to_numpy_first(actions),
        }
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {"infer_ms": model_time * 1000}
        return outputs

    def infer_with_embeddings(
        self,
        obs: dict,
        *,
        noise: np.ndarray | None = None,
        include_siglip: bool = False,
        siglip_threeview: bool = False,
    ) -> dict:
        inputs, model_obs, sample_kwargs = self._prepare_inputs(obs, noise=noise)
        captured = []
        handle = None
        if include_siglip:
            from openpi.rlt.base_siglip import capture_vision_mean
            from openpi.rlt.base_siglip import validate_view_masks

            validate_view_masks(model_obs.image_masks, threeview=siglip_threeview)
            tower = self._model.paligemma_with_expert.paligemma.vision_tower
            handle = tower.register_forward_hook(capture_vision_mean(captured))
        start_time = time.monotonic()
        try:
            actions, prefix_out, prefix_mask = self._model.sample_actions_and_extract_prefix(
                self._pytorch_device, model_obs, **sample_kwargs
            )
        finally:
            if handle is not None:
                handle.remove()
        model_time = time.monotonic() - start_time
        action_outputs = {
            "state": self._to_numpy_first(inputs["state"]),
            "actions": self._to_numpy_first(actions),
        }
        action_outputs = self._output_transform(action_outputs)
        outputs = {
            **action_outputs,
            "prefix_embeddings": self._to_numpy_first(prefix_out).astype(np.float32, copy=False),
            "prefix_mask": self._to_numpy_first(prefix_mask).astype(bool, copy=False),
            "policy_timing": {"infer_ms": model_time * 1000},
        }
        if include_siglip:
            if len(captured) != 3:
                raise RuntimeError(f"Expected three native SigLIP image slots, received {len(captured)}")
            view_count = 3 if siglip_threeview else 2
            outputs["siglip_pool"] = torch.cat(captured[:view_count], dim=-1)[0].cpu().numpy()
        return outputs

    def infer_with_h17_embeddings(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        """Read the normalized final-block input without changing the Base forward."""
        layers = self._model.paligemma_with_expert.paligemma.language_model.layers
        if len(layers) != 18:
            raise ValueError("h17_input_norm requires the 18-layer VLM")
        captured = []

        def capture(_module, inputs):
            # This is exactly the input shared by final-layer Q/K/V, after RMSNorm.
            captured.append(inputs[0].detach().float().clone())

        handle = layers[-1].self_attn.k_proj.register_forward_pre_hook(capture)
        try:
            outputs = self.infer_with_embeddings(obs, noise=noise)
        finally:
            handle.remove()
        if len(captured) != 1:
            raise RuntimeError(f"Expected one VLM prefill capture, got {len(captured)}")
        hidden = captured[0]
        if hidden.shape != (1, *outputs["prefix_embeddings"].shape) or hidden.shape[-1] != 2048:
            raise RuntimeError("h17 normalized prefix shape differs from final prefix")
        if not torch.isfinite(hidden).all():
            raise RuntimeError("Non-finite h17 normalized prefix")
        outputs["prefix_embeddings"] = self._to_numpy_first(hidden)
        return outputs

    def infer_with_vlm_attention_output_pool(
        self,
        obs: dict,
        *,
        token_limit: int,
        noise: np.ndarray | None = None,
    ) -> dict:
        """Mean-pool final VLM ``o_proj(AV)`` before the first residual add."""
        inputs, model_obs, sample_kwargs = self._prepare_inputs(obs, noise=noise)
        attention = self._model.paligemma_with_expert.paligemma.language_model.layers[-1].self_attn
        captured: dict[str, torch.Tensor] = {}

        def capture(_module, _args, _kwargs, output):
            if not isinstance(output, tuple) or not output:
                raise RuntimeError("Final VLM attention did not return its projected update.")
            captured["attention_output"] = output[0].detach()

        handle = attention.register_forward_hook(capture, with_kwargs=True)
        start_time = time.monotonic()
        try:
            actions, prefix_out, prefix_mask = self._model.sample_actions_and_extract_prefix(
                self._pytorch_device, model_obs, **sample_kwargs
            )
        finally:
            handle.remove()
        model_time = time.monotonic() - start_time
        if "attention_output" not in captured:
            raise RuntimeError("Failed to capture final VLM o_proj(AV).")
        update = captured["attention_output"]
        if token_limit <= 0 or update.shape[1] < token_limit:
            raise ValueError(f"Invalid token_limit={token_limit} for VLM attention output {tuple(update.shape)}")
        selected_mask = prefix_mask[:, :token_limit].bool()
        denominator = selected_mask.sum(dim=1, keepdim=True)
        if torch.any(denominator <= 0):
            raise ValueError("No valid VLM image tokens in the selected scope.")
        pooled = (update[:, :token_limit].float() * selected_mask.unsqueeze(-1)).sum(dim=1)
        pooled = pooled / denominator
        action_outputs = self._output_transform(
            {"state": self._to_numpy_first(inputs["state"]), "actions": self._to_numpy_first(actions)}
        )
        return {
            **action_outputs,
            "vlm_attn_o_proj_pool": self._to_numpy_first(pooled).astype(np.float32, copy=False),
            "prefix_embeddings": self._to_numpy_first(prefix_out).astype(np.float32, copy=False),
            "prefix_mask": self._to_numpy_first(prefix_mask).astype(bool, copy=False),
            "policy_timing": {"infer_ms": model_time * 1000},
        }

    def infer_with_action_kv_pool(
        self,
        obs: dict,
        *,
        token_limit: int,
        noise: np.ndarray | None = None,
        return_attention_tokens: bool = False,
    ) -> dict:
        """Return actions plus final Action-Q -> VLM-KV context pooling.

        The hook observes the same final denoise call (t ~= 0.1 for the standard
        ten-step sampler) that produced the reference action.  It does not run
        a second model forward or alter frozen model weights.
        """
        inputs, model_obs, sample_kwargs = self._prepare_inputs(obs, noise=noise)
        final_attention = self._model.paligemma_with_expert.gemma_expert.model.layers[-1].self_attn
        captured: dict[str, torch.Tensor] = {}

        def capture(module, _args, kwargs, output):
            if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                raise RuntimeError("Final Action Expert attention did not return attention weights.")
            past_key_value = kwargs.get("past_key_value")
            if past_key_value is None:
                raise RuntimeError("Final Action Expert attention did not receive the VLM KV cache.")
            captured["attention"] = output[1].detach()
            captured["prefix_values"] = past_key_value[module.layer_idx][1].detach()

        handle = final_attention.register_forward_hook(capture, with_kwargs=True)
        start_time = time.monotonic()
        try:
            actions, prefix_out, prefix_mask = self._model.sample_actions_and_extract_prefix(
                self._pytorch_device, model_obs, **sample_kwargs
            )
        finally:
            handle.remove()
        model_time = time.monotonic() - start_time
        if set(captured) != {"attention", "prefix_values"}:
            raise RuntimeError("Failed to capture final Action Expert attention and cached VLM values.")

        action_kv_pool = pool_action_attention_over_prefix_values(
            captured["attention"],
            captured["prefix_values"],
            prefix_mask,
            token_limit=token_limit,
            action_horizon=int(self._model.config.action_horizon),
        )
        if action_kv_pool.shape[-1] != prefix_out.shape[-1]:
            raise ValueError(
                "Action-KV context does not match the VLM representation width: "
                f"context={action_kv_pool.shape[-1]}, VLM={prefix_out.shape[-1]}"
            )

        action_outputs = {
            "state": self._to_numpy_first(inputs["state"]),
            "actions": self._to_numpy_first(actions),
        }
        action_outputs = self._output_transform(action_outputs)
        result = {
            **action_outputs,
            "action_kv_pool": self._to_numpy_first(action_kv_pool).astype(np.float32, copy=False),
            "prefix_embeddings": self._to_numpy_first(prefix_out).astype(np.float32, copy=False),
            "prefix_mask": self._to_numpy_first(prefix_mask).astype(bool, copy=False),
            "policy_timing": {"infer_ms": model_time * 1000},
        }
        if return_attention_tokens:
            packed = pack_action_kv_attention_tokens(
                captured["attention"],
                captured["prefix_values"],
                prefix_mask,
                action_horizon=int(self._model.config.action_horizon),
            )
            result["prefix_embeddings"] = self._to_numpy_first(packed).astype(np.float32, copy=False)
        return result

    def infer_with_action_image_residual_pool(
        self,
        obs: dict,
        *,
        token_limit: int,
        noise: np.ndarray | None = None,
    ) -> dict:
        """V580 image-only attention followed by the original final AE residual block."""
        inputs, model_obs, sample_kwargs = self._prepare_inputs(obs, noise=noise)
        ae_model = self._model.paligemma_with_expert.gemma_expert.model
        layer = ae_model.layers[-1]
        captured: dict[str, torch.Tensor | None] = {}

        def capture_norm(_module, args, kwargs, output):
            captured["residual"] = args[0].detach()
            cond = kwargs.get("cond")
            captured["adarms_cond"] = None if cond is None else cond.detach()
            captured["input_gate"] = None if output[1] is None else output[1].detach()

        def capture_attention(module, _args, kwargs, output):
            if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                raise RuntimeError("Final Action Expert attention did not return attention weights.")
            cache = kwargs.get("past_key_value")
            if cache is None:
                raise RuntimeError("Final Action Expert attention did not receive the VLM KV cache.")
            captured["attention"] = output[1].detach()
            captured["prefix_values"] = cache[module.layer_idx][1].detach()

        handles = [
            layer.input_layernorm.register_forward_hook(capture_norm, with_kwargs=True),
            layer.self_attn.register_forward_hook(capture_attention, with_kwargs=True),
        ]
        start_time = time.monotonic()
        try:
            actions, prefix_out, prefix_mask = self._model.sample_actions_and_extract_prefix(
                self._pytorch_device, model_obs, **sample_kwargs
            )
        finally:
            for handle in handles:
                handle.remove()
        model_time = time.monotonic() - start_time
        required = {"residual", "adarms_cond", "input_gate", "attention", "prefix_values"}
        if set(captured) != required:
            raise RuntimeError(f"Incomplete final Action Expert capture: {sorted(captured)}")
        action_horizon = int(self._model.config.action_horizon)
        context = action_attention_context_over_prefix_values(
            captured["attention"],  # type: ignore[arg-type]
            captured["prefix_values"],  # type: ignore[arg-type]
            prefix_mask,
            token_limit=token_limit,
            action_horizon=action_horizon,
        )
        hidden = complete_action_expert_final_block(
            context,
            captured["residual"],  # type: ignore[arg-type]
            captured["input_gate"],
            captured["adarms_cond"],
            layer=layer,
            final_norm=ae_model.norm,
        )
        if hidden.shape[1] != action_horizon:
            raise RuntimeError(f"Unexpected reconstructed Action Expert hidden shape: {tuple(hidden.shape)}")
        pooled = hidden.mean(dim=1)
        action_outputs = self._output_transform(
            {"state": self._to_numpy_first(inputs["state"]), "actions": self._to_numpy_first(actions)}
        )
        return {
            **action_outputs,
            "action_image_residual_pool": self._to_numpy_first(pooled).astype(np.float32, copy=False),
            "prefix_embeddings": self._to_numpy_first(prefix_out).astype(np.float32, copy=False),
            "prefix_mask": self._to_numpy_first(prefix_mask).astype(bool, copy=False),
            "policy_timing": {"infer_ms": model_time * 1000},
        }

    def infer_with_action_final_hidden_pool(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        """Mean q0--q9 from the native final Action Expert hidden at the last denoise step."""
        inputs, model_obs, sample_kwargs = self._prepare_inputs(obs, noise=noise)
        final_norm = self._model.paligemma_with_expert.gemma_expert.model.norm
        captures: list[torch.Tensor] = []

        def capture(_module, _args, _kwargs, output):
            if not isinstance(output, tuple) or not output:
                raise RuntimeError("Final Action Expert norm did not return its hidden state.")
            captures.append(output[0].detach())

        handle = final_norm.register_forward_hook(capture, with_kwargs=True)
        start_time = time.monotonic()
        try:
            actions, prefix_out, prefix_mask = self._model.sample_actions_and_extract_prefix(
                self._pytorch_device, model_obs, **sample_kwargs
            )
        finally:
            handle.remove()
        model_time = time.monotonic() - start_time
        if len(captures) != 10:
            raise RuntimeError(f"Expected ten final Action Expert hidden states, observed {len(captures)}.")
        action_horizon = int(self._model.config.action_horizon)
        final_hidden = captures[-1].float()
        if final_hidden.shape[1] != action_horizon:
            raise RuntimeError(f"Unexpected final Action Expert hidden shape: {tuple(final_hidden.shape)}")
        pooled = final_hidden.mean(dim=1)
        action_outputs = self._output_transform(
            {"state": self._to_numpy_first(inputs["state"]), "actions": self._to_numpy_first(actions)}
        )
        return {
            **action_outputs,
            "action_final_hidden_pool": self._to_numpy_first(pooled).astype(np.float32, copy=False),
            "prefix_embeddings": self._to_numpy_first(prefix_out).astype(np.float32, copy=False),
            "prefix_mask": self._to_numpy_first(prefix_mask).astype(bool, copy=False),
            "policy_timing": {"infer_ms": model_time * 1000},
        }

    def extract_action_kv_attention(self, obs: dict) -> dict:
        """Offline t≈0.1 frozen Action Expert attention for structured 4Q."""
        return self.infer_with_action_kv_pool(obs, token_limit=768, return_attention_tokens=True)

    def infer_with_action_ablation(self, obs: dict, *, mode: str, noise: np.ndarray | None = None) -> dict:
        """V583--586: observe one unchanged H10/ten-step Base sampling trajectory."""
        from openpi.rlt.action_ablation import MODES
        from openpi.rlt.action_ablation import STRUCTURED_MODES

        if mode not in MODES or int(self._model.config.action_horizon) != 10:
            raise ValueError("Action ablations require a supported mode and H10 Base")
        inputs, model_obs, sample_kwargs = self._prepare_inputs(obs, noise=noise)
        attention_module = self._model.paligemma_with_expert.gemma_expert.model.layers[-1].self_attn
        captures = []
        full_contexts = []

        def capture(module, _args, kwargs, output):
            if mode == "action_full_last":
                return
            if output[1] is None:
                raise RuntimeError("Action ablations require eager attention weights")
            values = kwargs["past_key_value"][module.layer_idx][1].detach()
            # Clone because cache objects may be reused; no autograd graph is retained.
            captures.append((output[1].detach().clone(), values.clone()))

        def capture_context(_module, args):
            # Exact full-prefix+suffix AV as consumed by the original AE o_proj.
            full_contexts.append(args[0].detach().clone())

        handles = [attention_module.register_forward_hook(capture, with_kwargs=True)]
        if mode == "action_full_last":
            handles.append(attention_module.o_proj.register_forward_pre_hook(capture_context))
        start = time.monotonic()
        try:
            actions, prefix, mask = self._model.sample_actions_and_extract_prefix(
                self._pytorch_device, model_obs, **sample_kwargs
            )
        finally:
            for handle in handles:
                handle.remove()
        observed_steps = len(full_contexts) if mode == "action_full_last" else len(captures)
        if observed_steps != 10:
            raise RuntimeError(f"Expected exactly ten denoise calls, observed {observed_steps}")
        outputs = self._output_transform({
            "state": self._to_numpy_first(inputs["state"]),
            "actions": self._to_numpy_first(actions),
        })
        result = {
            **outputs,
            "prefix_embeddings": self._to_numpy_first(prefix.float()),
            "prefix_mask": self._to_numpy_first(mask).astype(bool),
            "policy_timing": {"infer_ms": (time.monotonic() - start) * 1000},
        }
        if mode == "action_full_last":
            context = full_contexts[-1][:, -10:].float()
            if context.shape[1:] != (10, 2048):
                raise RuntimeError(f"Unexpected full AE context {context.shape}")
            result["action_kv_pool"] = self._to_numpy_first(context.mean(dim=1))
        elif mode == "action_image_allsteps":
            pooled = [pool_action_attention_over_prefix_values(a, v, mask, token_limit=768, action_horizon=10)
                      for a, v in captures]
            result["action_kv_pool"] = self._to_numpy_first(torch.stack(pooled).mean(dim=0))
        elif mode in STRUCTURED_MODES:
            selected = captures if mode == "action_structured_allsteps" else captures[-1:]
            packed = [pack_action_kv_attention_tokens(a, v, mask, action_horizon=10) for a, v in selected]
            # Row layout V256 + A[time-major, action-query, head]. V is the shared prefix cache.
            tokens = torch.cat([packed[0][..., :256], *(p[..., 256:] for p in packed)], dim=-1)
            result["prefix_embeddings"] = self._to_numpy_first(tokens.float())
        return result

    def infer_with_native_vlm_kv(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        """Return reference actions and the exact final-layer VLM K/V cache."""
        inputs, model_obs, sample_kwargs = self._prepare_inputs(obs, noise=noise)
        final_vlm_attention = self._model.paligemma_with_expert.paligemma.language_model.layers[-1].self_attn
        captured: dict[str, torch.Tensor] = {}

        def capture(module, _args, kwargs, _output):
            cache = kwargs.get("past_key_value")
            if cache is None or not kwargs.get("use_cache"):
                raise RuntimeError("VLM prefill did not expose its native K/V cache")
            captured["key"], captured["value"] = (tensor.detach() for tensor in cache[module.layer_idx])

        handle = final_vlm_attention.register_forward_hook(capture, with_kwargs=True)
        start_time = time.monotonic()
        try:
            actions, _prefix_out, prefix_mask = self._model.sample_actions_and_extract_prefix(
                self._pytorch_device, model_obs, **sample_kwargs
            )
        finally:
            handle.remove()
        model_time = time.monotonic() - start_time
        if set(captured) != {"key", "value"}:
            raise RuntimeError("Failed to capture the final VLM layer's native K/V")
        tokens = native_vlm_kv_tokens(captured["key"], captured["value"], prefix_mask)
        action_outputs = self._output_transform(
            {
                "state": self._to_numpy_first(inputs["state"]),
                "actions": self._to_numpy_first(actions),
            }
        )
        return {
            **action_outputs,
            "prefix_embeddings": self._to_numpy_first(tokens.float()).astype(np.float32, copy=False),
            "prefix_mask": self._to_numpy_first(prefix_mask).astype(bool, copy=False),
            "policy_timing": {"infer_ms": model_time * 1000},
        }

    def extract_native_vlm_kv(self, obs: dict) -> dict:
        """Prefix-only frozen extraction for action-aligned offline 4Q training."""
        inputs, model_obs, _ = self._prepare_inputs(obs, noise=None)
        start_time = time.monotonic()
        key, value, prefix_mask = self._model.extract_prefix_native_kv(self._pytorch_device, model_obs)
        model_time = time.monotonic() - start_time
        tokens = native_vlm_kv_tokens(key, value, prefix_mask)
        return {
            "state": self._to_numpy_first(inputs["state"]),
            "prefix_embeddings": self._to_numpy_first(tokens.float()).astype(np.float32, copy=False),
            "prefix_mask": self._to_numpy_first(prefix_mask).astype(bool, copy=False),
            "policy_timing": {"extract_ms": model_time * 1000},
        }

    def extract_embeddings(self, obs: dict) -> dict:
        inputs, model_obs, _ = self._prepare_inputs(obs, noise=None)
        start_time = time.monotonic()
        prefix_out, prefix_mask = self._model.extract_prefix_embeddings(
            self._pytorch_device, model_obs
        )
        model_time = time.monotonic() - start_time
        return {
            "state": self._to_numpy_first(inputs["state"]),
            "prefix_embeddings": self._to_numpy_first(prefix_out).astype(np.float32, copy=False),
            "prefix_mask": self._to_numpy_first(prefix_mask).astype(bool, copy=False),
            "policy_timing": {"extract_ms": model_time * 1000},
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def max_token_len(self) -> int:
        return int(self._model.config.max_token_len)


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
