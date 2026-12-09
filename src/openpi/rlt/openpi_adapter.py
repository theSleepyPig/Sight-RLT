"""High-level adapter on top of `PolicyRLT` for RLT online RL.

The TD3 training loop should not care whether we're in direct-pool mode (B1),
AE mode (B3), their feature-level fusion, or an image-only representation
control, nor about transform / unnormalize / padding details. This module
bundles those concerns:

  obs_dict  --[base PolicyRLT]-->  reference_action + prefix_embeddings + prefix_mask
                  --[pooler]-->    pooled_embedding             (B1: direct_pool)
                  --[AE encoder]-> z_rl (stored as pooled_embedding)  (B3: rl_token)
                  --[both]-------> concat(mean_pool, z_rl)       (fusion)
  raw RGB views --[image encoder]-> image-only z_rl              (control)
                  --[both]-------> concat(mean_pool, image_z)     (asymmetric Actor/Critic)
                  --[adapter]-->   x = concat(pooled_embedding, raw_proprio_state)

B3 note on language tokens: the AE is trained on the *image* prefix tokens only
(language dropped), so its `cfg.max_tokens` == number of image tokens. Because
the VLA lays the prefix out as `[image_tokens || tokenized_prompt]`, slicing the
runtime prefix to the first `cfg.max_tokens` rows reproduces exactly the
image-only sequence the AE saw at training time. If the AE was trained on the
full prefix instead, `cfg.max_tokens` equals the full prefix length and the
slice is a no-op. Either way the slice keeps train/inference distributions
aligned.
"""

from __future__ import annotations

import dataclasses
import logging
import pathlib
from typing import Any, Literal

import numpy as np

from openpi.rlt import action_ablation as _action_ablation
from openpi.rlt import attention_residual_ablation as _attention_residual_ablation
from openpi.rlt import embedding_pooler as _pooler
from openpi.rlt import full_dynamic_subset as _full_subset
from openpi.rlt import full_selected_subset as _selected_subset
from openpi.rlt import image_token_subset as _token_subset
from openpi.rlt import policy_config_rlt as _policy_config_rlt
from openpi.rlt import policy_rlt as _policy_rlt
from openpi.training import config as _training_config

logger = logging.getLogger("openpi.rlt")

EmbeddingMode = Literal[
    "direct_pool",
    "action_kv_pool",
    "vlm_attn_o_proj_pool",
    "action_image_residual_pool",
    "action_final_hidden_pool",
    "rl_token",
    "native_kv_4q",
    "action_kv_4q",
    "action_image_allsteps",
    "action_structured_last",
    "action_structured_allsteps",
    "action_full_last",
    "direct_pool_rl_token",
    "image_encoder",
    "direct_pool_image_encoder",
    "rl_token_image_encoder",
    "dino_actionq",
    "pool_dino",
    "full_pool_pair",
    "full_actionq_pair",
    "actionq_rlt_full",
    "image_rlt_pair",
    "siglip_patch_fourq",
]


@dataclasses.dataclass(frozen=True)
class RLStateNorm:
    """Fixed offline statistics for the TD3 state.

    Feature and proprio statistics are kept separate so both mean-pool and AE
    runs can map their representation-specific feature distribution to the
    same zero-mean/unit-variance scale while sharing the exact same proprio
    statistics.  The payload is deliberately made only of lists/scalars so it
    can be embedded in a TD3 checkpoint and reused by evaluation.
    """

    feature_mean: np.ndarray
    feature_std: np.ndarray
    proprio_mean: np.ndarray
    proprio_std: np.ndarray
    clip: float = 10.0
    embedding_mode: str = ""
    pooling_mode: str = ""
    rl_token_checkpoint: str = ""
    source: str = ""

    @classmethod
    def from_npz(cls, path: str | pathlib.Path) -> RLStateNorm:
        path = pathlib.Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"RL state norm file not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            required = {"feature_mean", "feature_std", "proprio_mean", "proprio_std"}
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"{path} is missing RL state norm arrays: {sorted(missing)}")

            def _scalar_string(key: str) -> str:
                if key not in data:
                    return ""
                return str(np.asarray(data[key]).reshape(()).item())

            norm = cls(
                feature_mean=np.asarray(data["feature_mean"], dtype=np.float32).reshape(-1),
                feature_std=np.asarray(data["feature_std"], dtype=np.float32).reshape(-1),
                proprio_mean=np.asarray(data["proprio_mean"], dtype=np.float32).reshape(-1),
                proprio_std=np.asarray(data["proprio_std"], dtype=np.float32).reshape(-1),
                clip=float(np.asarray(data["clip"]).reshape(())) if "clip" in data else 10.0,
                embedding_mode=_scalar_string("embedding_mode"),
                pooling_mode=_scalar_string("pooling_mode"),
                rl_token_checkpoint=_scalar_string("rl_token_checkpoint"),
                source=_scalar_string("source") or str(path),
            )
        norm.validate()
        return norm

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> RLStateNorm:
        norm = cls(
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float32).reshape(-1),
            feature_std=np.asarray(payload["feature_std"], dtype=np.float32).reshape(-1),
            proprio_mean=np.asarray(payload["proprio_mean"], dtype=np.float32).reshape(-1),
            proprio_std=np.asarray(payload["proprio_std"], dtype=np.float32).reshape(-1),
            clip=float(payload.get("clip", 10.0)),
            embedding_mode=str(payload.get("embedding_mode", "")),
            pooling_mode=str(payload.get("pooling_mode", "")),
            rl_token_checkpoint=str(payload.get("rl_token_checkpoint", "")),
            source=str(payload.get("source", "embedded TD3 checkpoint")),
        )
        norm.validate()
        return norm

    def validate(self) -> None:
        for name, value in (
            ("feature_mean", self.feature_mean),
            ("feature_std", self.feature_std),
            ("proprio_mean", self.proprio_mean),
            ("proprio_std", self.proprio_std),
        ):
            if value.ndim != 1 or value.size == 0 or not np.all(np.isfinite(value)):
                raise ValueError(f"invalid {name} in RL state norm: shape={value.shape}")
        if self.feature_mean.shape != self.feature_std.shape:
            raise ValueError("feature mean/std shapes differ in RL state norm")
        if self.proprio_mean.shape != self.proprio_std.shape:
            raise ValueError("proprio mean/std shapes differ in RL state norm")
        if np.any(self.feature_std <= 0) or np.any(self.proprio_std <= 0):
            raise ValueError("RL state norm standard deviations must all be positive")
        if self.clip < 0 or not np.isfinite(self.clip):
            raise ValueError("RL state norm clip must be finite and non-negative")

    def to_payload(self) -> dict[str, Any]:
        return {
            "version": 1,
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "proprio_mean": self.proprio_mean.tolist(),
            "proprio_std": self.proprio_std.tolist(),
            "clip": float(self.clip),
            "embedding_mode": self.embedding_mode,
            "pooling_mode": self.pooling_mode,
            "rl_token_checkpoint": self.rl_token_checkpoint,
            "source": self.source,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "feature_dim": int(self.feature_mean.size),
            "proprio_dim": int(self.proprio_mean.size),
            "feature_std_median": float(np.median(self.feature_std)),
            "proprio_std_median": float(np.median(self.proprio_std)),
            "clip": float(self.clip),
            "embedding_mode": self.embedding_mode,
            "pooling_mode": self.pooling_mode,
            "rl_token_checkpoint": self.rl_token_checkpoint,
            "source": self.source,
        }


@dataclasses.dataclass
class ReferenceStep:
    """One call to `RLTBaseAdapter.infer_reference()`."""

    # Reference action chunk produced by the frozen VLA, already unnormalized
    # back into the environment frame. Shape [action_horizon, action_dim_env].
    reference_action: np.ndarray
    # Compressed VLA prefix feature that feeds the RL state. In direct_pool mode
    # this is the pooled embedding ([emb] or [2*emb]); in rl_token mode this is
    # the AE encoder's `z_rl` ([rl_token_dim]); in image_encoder mode this is
    # the fixed base/wrist image feature concatenation.
    pooled_embedding: np.ndarray
    # Raw VLA prefix token embeddings, shape [M, emb], float32. Stored mainly
    # so that the AE-mode policy can run its own `z_rl` encoder later.
    prefix_embeddings: np.ndarray
    # Valid-token mask for `prefix_embeddings`, shape [M], bool.
    prefix_mask: np.ndarray
    # The raw proprio state we fed into the model, as taken from the obs dict
    # (e.g., concat of pos, axisangle, gripper). Shape [proprio_dim].
    raw_proprio_state: np.ndarray
    # Timing info from the underlying VLA call.
    policy_timing: dict[str, float] = dataclasses.field(default_factory=dict)


class RLTBaseAdapter:
    """Wraps a `PolicyRLT` plus either a fixed pooler (B1) or a trained AE
    encoder (B3).

    Construct once at the start of the training loop, then call
    `infer_reference()` at every chunk boundary.
    """

    def __init__(
        self,
        base_policy: _policy_rlt.PolicyRLT | _policy_rlt.PyTorchPolicyRLT,
        *,
        embedding_mode: EmbeddingMode = "direct_pool",
        pooling_mode: _pooler.PoolingMode = "mean",
        direct_pool_token_limit: int = 0,
        direct_pool_token_start: int = 0,
        prefix_hidden_source: str = "final_norm",
        rl_token_encoder: Any | None = None,
        rl_token_device: str | None = None,
        image_encoder: Any | None = None,
        rl_state_norm: RLStateNorm | None = None,
    ):
        if prefix_hidden_source not in ("final_norm", "h17_input_norm"):
            raise ValueError(f"Unknown prefix_hidden_source={prefix_hidden_source!r}")
        if prefix_hidden_source == "h17_input_norm":
            if not isinstance(base_policy, _policy_rlt.PyTorchPolicyRLT):
                raise ValueError("h17_input_norm requires a PyTorch Base")
            if embedding_mode not in ("direct_pool", "rl_token") or pooling_mode != "mean" or rl_state_norm is not None:
                raise ValueError("h17_input_norm requires MeanPool or its own frozen AE without old state normalization")
            if image_encoder is not None:
                raise ValueError("h17_input_norm cannot use an unrelated image readout")
            if embedding_mode == "direct_pool" and rl_token_encoder is not None:
                raise ValueError("h17 MeanPool cannot attach a frozen AE")
            if embedding_mode == "rl_token" and (
                rl_token_encoder is None
                or getattr(rl_token_encoder.cfg, "prefix_hidden_source", "final_norm") != "h17_input_norm"
            ):
                raise ValueError("h17 RL-token requires an AE trained on the same h17 source")
        if pooling_mode in ("image_view_mean_2", "image_view_mean_3", *_token_subset.MODES) and (
            embedding_mode != "direct_pool"
            or direct_pool_token_limit != 768
            or direct_pool_token_start != 0
            or prefix_hidden_source != "final_norm"
            or rl_state_norm is not None
            or rl_token_encoder is not None
            or image_encoder is not None
        ):
            raise ValueError("Per-view h18 pooling requires native leading image scope768 without another readout")
        if pooling_mode in (*_full_subset.MODES, *_selected_subset.MODES) and (
            embedding_mode != "direct_pool"
            or direct_pool_token_limit != 0
            or direct_pool_token_start != 0
            or prefix_hidden_source != "final_norm"
            or rl_state_norm is not None
            or rl_token_encoder is not None
            or image_encoder is not None
        ):
            raise ValueError("Full dynamic subsets require complete final prefix without another readout")
        self._prefix_hidden_source = prefix_hidden_source
        self._policy = base_policy
        self._embedding_mode = embedding_mode
        self._pooling_mode = pooling_mode
        self._previous_readout_hidden: np.ndarray | None = None
        self._dynamic_readout = (
            _full_subset.DynamicReadout(pooling_mode)
            if pooling_mode in _full_subset.MODES
            else _token_subset.DynamicReadout(pooling_mode)
            if pooling_mode in _token_subset.DYNAMIC_MODES
            else None
        )
        self._direct_pool_token_limit = int(direct_pool_token_limit)
        self._direct_pool_token_start = int(direct_pool_token_start)
        if self._direct_pool_token_start < 0:
            raise ValueError("direct_pool_token_start must be non-negative.")
        if self._direct_pool_token_start and (
            embedding_mode != "direct_pool" or pooling_mode != "mean" or direct_pool_token_limit <= 0
        ):
            raise ValueError("direct_pool_token_start requires direct_pool mean with a positive token limit.")
        if embedding_mode in _action_ablation.MODES:
            if not isinstance(base_policy, _policy_rlt.PyTorchPolicyRLT):
                raise ValueError("Action ablations require a PyTorch Base checkpoint")
            if pooling_mode != "mean" or direct_pool_token_limit != 0 or image_encoder is not None:
                raise ValueError("Action ablations fix their own scope and require mean/limit0/no image encoder")
            if embedding_mode in _action_ablation.POOL_MODES and rl_token_encoder is not None:
                raise ValueError("Action mean ablations cannot use a learned readout")
        if self._direct_pool_token_limit < 0:
            raise ValueError(f"direct_pool_token_limit must be non-negative, got {self._direct_pool_token_limit}.")
        if self._direct_pool_token_limit and embedding_mode not in (
            "direct_pool",
            "action_kv_pool",
            "vlm_attn_o_proj_pool",
            "action_image_residual_pool",
            "action_final_hidden_pool",
            "direct_pool_rl_token",
            "direct_pool_image_encoder",
        ):
            raise ValueError(
                "direct_pool_token_limit is only valid for a direct-pool representation, "
                f"got embedding_mode={embedding_mode!r}."
            )
        if embedding_mode == "action_kv_pool":
            if not isinstance(base_policy, _policy_rlt.PyTorchPolicyRLT):
                raise ValueError("action_kv_pool requires a PyTorch Base checkpoint.")
            if self._direct_pool_token_limit <= 0:
                raise ValueError("action_kv_pool requires a positive direct_pool_token_limit.")
            if pooling_mode != "mean":
                raise ValueError("action_kv_pool fixes q0-q9 mean reduction and requires pooling_mode='mean'.")
        if embedding_mode in _attention_residual_ablation.MODES:
            if not isinstance(base_policy, _policy_rlt.PyTorchPolicyRLT):
                raise ValueError(f"{embedding_mode} requires a PyTorch Base checkpoint.")
            if embedding_mode == "action_final_hidden_pool" and self._direct_pool_token_limit != 0:
                raise ValueError("action_final_hidden_pool uses native full attention and requires token_limit=0.")
            if embedding_mode != "action_final_hidden_pool" and self._direct_pool_token_limit <= 0:
                raise ValueError(f"{embedding_mode} requires a positive direct_pool_token_limit.")
            if pooling_mode != "mean" or rl_token_encoder is not None or image_encoder is not None:
                raise ValueError(f"{embedding_mode} requires mean pooling and no additional encoder.")
        self._rl_state_norm = rl_state_norm
        if rl_state_norm is not None:
            if rl_state_norm.embedding_mode and rl_state_norm.embedding_mode != embedding_mode:
                raise ValueError(
                    "RL state norm embedding_mode mismatch: "
                    f"stats={rl_state_norm.embedding_mode!r}, runtime={embedding_mode!r}"
                )
            if (
                embedding_mode == "direct_pool"
                and rl_state_norm.pooling_mode
                and rl_state_norm.pooling_mode != pooling_mode
            ):
                raise ValueError(
                    "RL state norm pooling_mode mismatch: "
                    f"stats={rl_state_norm.pooling_mode!r}, runtime={pooling_mode!r}"
                )
            logger.info("Using fixed RL state normalization: %s", rl_state_norm.summary())

        self._ae = None
        self._ae_cfg = None
        self._ae_device = None
        if embedding_mode in (
            "rl_token",
            "direct_pool_rl_token",
            "native_kv_4q",
            "action_kv_4q",
            *_action_ablation.STRUCTURED_MODES,
        ):
            if rl_token_encoder is None:
                raise ValueError(f"embedding_mode={embedding_mode!r} requires `rl_token_encoder`.")
            self._attach_encoder(rl_token_encoder, rl_token_device)
            if embedding_mode in _action_ablation.STRUCTURED_MODES:
                expected_width = 1056 if embedding_mode.endswith("allsteps") else 336
                if self._ae_cfg.arch != _action_ablation.ARCH or self._ae_cfg.emb_dim != expected_width:
                    raise ValueError("Action ablation requires matching v2 readout and time selection")
            if embedding_mode == "native_kv_4q":
                if not isinstance(base_policy, _policy_rlt.PyTorchPolicyRLT):
                    raise ValueError("native_kv_4q requires a PyTorch Base checkpoint.")
                if self._ae_cfg.arch != "four_query_native_kv":
                    raise ValueError("native_kv_4q requires a four_query_native_kv readout checkpoint.")
            if embedding_mode == "action_kv_4q":
                if not isinstance(base_policy, _policy_rlt.PyTorchPolicyRLT):
                    raise ValueError("action_kv_4q requires a PyTorch Base checkpoint.")
                if self._ae_cfg.arch != "four_query_action_attention":
                    raise ValueError("action_kv_4q requires a four_query_action_attention checkpoint.")

        self._image_encoder = None
        if embedding_mode in ("image_encoder", "direct_pool_image_encoder"):
            if image_encoder is None:
                raise ValueError(f"embedding_mode={embedding_mode!r} requires `image_encoder`.")
            self._image_encoder = image_encoder
            logger.info(
                "RLTBaseAdapter image_encoder mode: name=%s output_dim=%d device=%s dtype=%s",
                image_encoder.name,
                image_encoder.output_dim,
                image_encoder.device,
                image_encoder.dtype,
            )

    def _attach_encoder(self, encoder: Any, device: str | None) -> None:
        import torch

        self._torch = torch
        self._ae = encoder
        self._ae_cfg = encoder.cfg
        self._ae_device = torch.device(device) if device is not None else next(encoder.parameters()).device
        self._ae.to(self._ae_device)
        self._ae.eval()
        for p in self._ae.parameters():
            p.requires_grad = False
        logger.info(
            "RLTBaseAdapter rl_token mode: arch=%s decoder=%s rl_token_dim=%d max_tokens=%d device=%s",
            self._ae_cfg.arch,
            self._ae_cfg.decoder_mode,
            self._ae_cfg.rl_token_dim,
            self._ae_cfg.max_tokens,
            self._ae_device,
        )

    @classmethod
    def from_checkpoint(
        cls,
        config_name: str,
        checkpoint_dir: str | pathlib.Path,
        *,
        embedding_mode: EmbeddingMode = "direct_pool",
        pooling_mode: _pooler.PoolingMode = "mean",
        direct_pool_token_limit: int = 0,
        direct_pool_token_start: int = 0,
        prefix_hidden_source: str = "final_norm",
        rl_token_ckpt: str | pathlib.Path | None = None,
        rl_token_device: str | None = None,
        image_encoder_name: str = "",
        image_encoder_source: str = "",
        image_encoder_device: str | None = None,
        image_encoder_dtype: str = "float32",
        image_encoder_local_files_only: bool = False,
        rl_state_norm_path: str | pathlib.Path | None = None,
        rl_state_norm_payload: dict[str, Any] | None = None,
        default_prompt: str | None = None,
        sample_kwargs: dict[str, Any] | None = None,
        skip_norm_stats: bool = False,
        pytorch_device: str | None = None,
    ) -> RLTBaseAdapter:
        """Convenience constructor: looks up `config_name` via `_config.get_config`
        and loads its checkpoint as a frozen RLT policy.

        If `rl_token_ckpt` is given (B3), the AE is loaded. For historical
        callers that leave `embedding_mode="direct_pool"`, the mode is forced
        to "rl_token". Explicit `direct_pool_rl_token` keeps both features.
        """
        if embedding_mode == "full_pool_pair":
            from openpi.rlt.full_pool_pair import FullPoolPairAdapter

            return FullPoolPairAdapter.from_checkpoint(
                config_name, checkpoint_dir, embedding_mode=embedding_mode,
                pooling_mode=pooling_mode, direct_pool_token_limit=direct_pool_token_limit,
                direct_pool_token_start=direct_pool_token_start, prefix_hidden_source=prefix_hidden_source,
                rl_token_ckpt=rl_token_ckpt, rl_token_device=rl_token_device,
                image_encoder_name=image_encoder_name, image_encoder_source=image_encoder_source,
                image_encoder_device=image_encoder_device, image_encoder_dtype=image_encoder_dtype,
                image_encoder_local_files_only=image_encoder_local_files_only,
                rl_state_norm_path=rl_state_norm_path, rl_state_norm_payload=rl_state_norm_payload,
                default_prompt=default_prompt, sample_kwargs=sample_kwargs,
                skip_norm_stats=skip_norm_stats, pytorch_device=pytorch_device,
            )
        if embedding_mode == "actionq_rlt_full":
            from openpi.rlt.actionq_rlt_full import ActionQRLTFullAdapter

            return ActionQRLTFullAdapter.from_checkpoint(
                config_name, checkpoint_dir, embedding_mode=embedding_mode,
                pooling_mode=pooling_mode, direct_pool_token_limit=direct_pool_token_limit,
                direct_pool_token_start=direct_pool_token_start, prefix_hidden_source=prefix_hidden_source,
                rl_token_ckpt=rl_token_ckpt, rl_token_device=rl_token_device,
                image_encoder_name=image_encoder_name, image_encoder_source=image_encoder_source,
                image_encoder_device=image_encoder_device, image_encoder_dtype=image_encoder_dtype,
                image_encoder_local_files_only=image_encoder_local_files_only,
                rl_state_norm_path=rl_state_norm_path, rl_state_norm_payload=rl_state_norm_payload,
                default_prompt=default_prompt, sample_kwargs=sample_kwargs,
                skip_norm_stats=skip_norm_stats, pytorch_device=pytorch_device,
            )
        if embedding_mode == "full_actionq_pair":
            from openpi.rlt.full_actionq_pair import FullActionQPairAdapter

            return FullActionQPairAdapter.from_checkpoint(
                config_name, checkpoint_dir, embedding_mode=embedding_mode,
                pooling_mode=pooling_mode, direct_pool_token_limit=direct_pool_token_limit,
                direct_pool_token_start=direct_pool_token_start, prefix_hidden_source=prefix_hidden_source,
                rl_token_ckpt=rl_token_ckpt, rl_token_device=rl_token_device,
                image_encoder_name=image_encoder_name, image_encoder_source=image_encoder_source,
                image_encoder_device=image_encoder_device, image_encoder_dtype=image_encoder_dtype,
                image_encoder_local_files_only=image_encoder_local_files_only,
                rl_state_norm_path=rl_state_norm_path, rl_state_norm_payload=rl_state_norm_payload,
                default_prompt=default_prompt, sample_kwargs=sample_kwargs,
                skip_norm_stats=skip_norm_stats, pytorch_device=pytorch_device,
            )
        if embedding_mode == "image_rlt_pair":
            from openpi.rlt.image_rlt_pair import ImageRLTPairAdapter

            return ImageRLTPairAdapter.from_checkpoint(
                config_name, checkpoint_dir, embedding_mode=embedding_mode,
                pooling_mode=pooling_mode, direct_pool_token_limit=direct_pool_token_limit,
                direct_pool_token_start=direct_pool_token_start, prefix_hidden_source=prefix_hidden_source,
                rl_token_ckpt=rl_token_ckpt, rl_token_device=rl_token_device,
                image_encoder_name=image_encoder_name, image_encoder_source=image_encoder_source,
                image_encoder_device=image_encoder_device, image_encoder_dtype=image_encoder_dtype,
                image_encoder_local_files_only=image_encoder_local_files_only,
                rl_state_norm_path=rl_state_norm_path, rl_state_norm_payload=rl_state_norm_payload,
                default_prompt=default_prompt, sample_kwargs=sample_kwargs,
                skip_norm_stats=skip_norm_stats, pytorch_device=pytorch_device,
            )
        if embedding_mode in ("dino_actionq", "pool_dino"):
            from openpi.rlt.dino_fusion import DinoFusionAdapter

            return DinoFusionAdapter.from_checkpoint(
                config_name, checkpoint_dir, embedding_mode=embedding_mode,
                pooling_mode=pooling_mode, direct_pool_token_limit=direct_pool_token_limit,
                direct_pool_token_start=direct_pool_token_start, prefix_hidden_source=prefix_hidden_source,
                rl_token_ckpt=rl_token_ckpt, rl_token_device=rl_token_device,
                image_encoder_name=image_encoder_name, image_encoder_source=image_encoder_source,
                image_encoder_device=image_encoder_device, image_encoder_dtype=image_encoder_dtype,
                image_encoder_local_files_only=image_encoder_local_files_only,
                rl_state_norm_path=rl_state_norm_path, rl_state_norm_payload=rl_state_norm_payload,
                default_prompt=default_prompt, sample_kwargs=sample_kwargs,
                skip_norm_stats=skip_norm_stats, pytorch_device=pytorch_device,
            )
        if embedding_mode == "siglip_patch_fourq":
            from openpi.rlt.siglip_token_readout import SiglipFourQAdapter

            return SiglipFourQAdapter.from_checkpoint(
                config_name,
                checkpoint_dir,
                embedding_mode=embedding_mode,
                pooling_mode=pooling_mode,
                direct_pool_token_limit=direct_pool_token_limit,
                direct_pool_token_start=direct_pool_token_start,
                prefix_hidden_source=prefix_hidden_source,
                rl_token_ckpt=rl_token_ckpt,
                rl_token_device=rl_token_device,
                image_encoder_name=image_encoder_name,
                image_encoder_source=image_encoder_source,
                image_encoder_device=image_encoder_device,
                image_encoder_dtype=image_encoder_dtype,
                image_encoder_local_files_only=image_encoder_local_files_only,
                rl_state_norm_path=rl_state_norm_path,
                rl_state_norm_payload=rl_state_norm_payload,
                default_prompt=default_prompt,
                sample_kwargs=sample_kwargs,
                skip_norm_stats=skip_norm_stats,
                pytorch_device=pytorch_device,
            )
        if embedding_mode == "rl_token_image_encoder":
            from openpi.rlt.fourq_global_siglip import FullFourQGlobalSiglipAdapter

            return FullFourQGlobalSiglipAdapter.from_checkpoint(
                config_name,
                checkpoint_dir,
                embedding_mode=embedding_mode,
                pooling_mode=pooling_mode,
                direct_pool_token_limit=direct_pool_token_limit,
                direct_pool_token_start=direct_pool_token_start,
                prefix_hidden_source=prefix_hidden_source,
                rl_token_ckpt=rl_token_ckpt,
                rl_token_device=rl_token_device,
                image_encoder_name=image_encoder_name,
                image_encoder_source=image_encoder_source,
                image_encoder_device=image_encoder_device,
                image_encoder_dtype=image_encoder_dtype,
                image_encoder_local_files_only=image_encoder_local_files_only,
                rl_state_norm_path=rl_state_norm_path,
                rl_state_norm_payload=rl_state_norm_payload,
                default_prompt=default_prompt,
                sample_kwargs=sample_kwargs,
                skip_norm_stats=skip_norm_stats,
                pytorch_device=pytorch_device,
            )
        train_config = _training_config.get_config(config_name)
        policy = _policy_config_rlt.create_trained_policy(
            train_config,
            checkpoint_dir,
            default_prompt=default_prompt,
            sample_kwargs=sample_kwargs,
            skip_norm_stats=skip_norm_stats,
            pytorch_device=pytorch_device,
        )

        if rl_state_norm_path and rl_state_norm_payload is not None:
            raise ValueError("Specify either rl_state_norm_path or embedded payload, not both.")
        state_norm = None
        if rl_state_norm_path:
            state_norm = RLStateNorm.from_npz(rl_state_norm_path)
        elif rl_state_norm_payload is not None:
            state_norm = RLStateNorm.from_payload(rl_state_norm_payload)

        encoder = None
        if rl_token_ckpt:
            from openpi.rlt import rl_token as _rl_token

            device = rl_token_device or "cpu"
            resolved_rl_token_ckpt = str(pathlib.Path(rl_token_ckpt).expanduser().resolve())
            if state_norm is not None and state_norm.rl_token_checkpoint:
                stats_ckpt = str(pathlib.Path(state_norm.rl_token_checkpoint).expanduser().resolve())
                if stats_ckpt != resolved_rl_token_ckpt:
                    raise ValueError(
                        "RL state norm was computed for a different AE checkpoint: "
                        f"stats={stats_ckpt}, runtime={resolved_rl_token_ckpt}"
                    )
            encoder, _cfg = _rl_token.load_rl_token(resolved_rl_token_ckpt, device=device)
            if getattr(_cfg, "prefix_hidden_source", "final_norm") != prefix_hidden_source:
                raise ValueError("AE hidden source differs from runtime prefix source; do not mix h17/h18 readouts")
            if embedding_mode == "direct_pool":
                embedding_mode = "rl_token"

        image_encoder = None
        if image_encoder_name:
            if rl_token_ckpt:
                raise ValueError("image_encoder_name and rl_token_ckpt are mutually exclusive.")
            if embedding_mode == "direct_pool":
                embedding_mode = "image_encoder"
            if embedding_mode not in ("image_encoder", "direct_pool_image_encoder"):
                raise ValueError(
                    "image_encoder_name requires embedding_mode='image_encoder' or "
                    f"'direct_pool_image_encoder', got {embedding_mode!r}."
                )
            if image_encoder_name in (
                "base_siglip",
                "base_siglip_threeview",
                "base_siglip_global",
                "base_siglip_global_threeview",
            ):
                from openpi.rlt.base_siglip import BaseSiglipReadout

                if not image_encoder_local_files_only:
                    raise ValueError("base_siglip must reuse local task Base weights")
                if pathlib.Path(image_encoder_source).resolve() != pathlib.Path(checkpoint_dir).resolve():
                    raise ValueError("base_siglip source must equal the reference Base checkpoint directory")
                if image_encoder_name == "base_siglip_global":
                    from openpi.rlt.base_siglip import GlobalBaseSiglipReadout

                    image_encoder = GlobalBaseSiglipReadout(policy, source=image_encoder_source)
                elif image_encoder_name == "base_siglip_global_threeview":
                    from openpi.rlt.base_siglip import GlobalThreeViewBaseSiglipReadout

                    image_encoder = GlobalThreeViewBaseSiglipReadout(policy, source=image_encoder_source)
                else:
                    image_encoder = BaseSiglipReadout(
                        policy, source=image_encoder_source, threeview=image_encoder_name == "base_siglip_threeview"
                    )
                if str(image_encoder.dtype).removeprefix("torch.") != image_encoder_dtype:
                    raise ValueError("base_siglip dtype must match the native task Base vision tower")
            else:
                from openpi.rlt import image_readout as _image_readout

                image_encoder = _image_readout.load_frozen_image_readout(
                    image_encoder_name,  # type: ignore[arg-type]
                    source=image_encoder_source,
                    device=image_encoder_device or rl_token_device or "cpu",
                    dtype=image_encoder_dtype,
                    local_files_only=image_encoder_local_files_only,
                )

        adapter = cls(
            policy,
            embedding_mode=embedding_mode,
            pooling_mode=pooling_mode,
            direct_pool_token_limit=direct_pool_token_limit,
            direct_pool_token_start=direct_pool_token_start,
            prefix_hidden_source=prefix_hidden_source,
            rl_token_encoder=encoder,
            rl_token_device=rl_token_device,
            image_encoder=image_encoder,
            rl_state_norm=state_norm,
        )
        adapter._resolved_rl_token_ckpt = resolved_rl_token_ckpt if rl_token_ckpt else ""
        return adapter

    @property
    def embedding_mode(self) -> EmbeddingMode:
        return self._embedding_mode

    @property
    def pooling_mode(self) -> _pooler.PoolingMode:
        return self._pooling_mode

    @property
    def representation_spec(self) -> dict[str, Any]:
        """Serializable contract needed to reconstruct the RL representation."""
        spec: dict[str, Any] = {
            "version": 1,
            "embedding_mode": self._embedding_mode,
            "pooling_mode": self._pooling_mode,
        }
        if self._embedding_mode in _action_ablation.MODES:
            spec.update(_action_ablation.contract(self._embedding_mode))
            if self._embedding_mode in _action_ablation.STRUCTURED_MODES:
                spec["readout_architecture"] = _action_ablation.ARCH
                spec["readout_checkpoint"] = str(getattr(self, "_resolved_rl_token_ckpt", ""))
        if self._embedding_mode in ("rl_token", "direct_pool_rl_token"):
            spec["readout_checkpoint"] = str(getattr(self, "_resolved_rl_token_ckpt", ""))
        if self._embedding_mode in _attention_residual_ablation.MODES:
            spec.update(_attention_residual_ablation.contract(self._embedding_mode))
        if self._embedding_mode in (
            "direct_pool",
            "action_kv_pool",
            "vlm_attn_o_proj_pool",
            "action_image_residual_pool",
            "action_final_hidden_pool",
            "direct_pool_rl_token",
            "direct_pool_image_encoder",
        ):
            spec["direct_pool_token_limit"] = self._direct_pool_token_limit
        if self._embedding_mode == "direct_pool":
            spec["direct_pool_token_start"] = self._direct_pool_token_start
        if self._pooling_mode in _selected_subset.MODES:
            spec.update(_selected_subset.contract(self._pooling_mode))
        if self._pooling_mode in _full_subset.MODES:
            spec.update(_full_subset.contract(self._pooling_mode))
        if self._pooling_mode in _token_subset.MODES:
            spec.update(_token_subset.contract(self._pooling_mode))
        if self._pooling_mode in ("image_view_mean_2", "image_view_mean_3"):
            views = int(self._pooling_mode[-1])
            spec.update(
                prefix_hidden_source="final_norm",
                image_view_order=["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"][:views],
                image_tokens_per_view=256,
                image_per_view_dim=2048,
                image_pooling="per_view_patch_mean_then_concat",
            )
        if self._prefix_hidden_source != "final_norm":
            spec["prefix_hidden_source"] = self._prefix_hidden_source
        if self._embedding_mode == "action_kv_pool":
            spec.update(
                {
                    "action_kv_layer": "final",
                    "action_kv_flow_time": "last_denoise_t_approx_0.1",
                    "action_query_reduction": "mean_q0_q9",
                    "action_kv_value_space": "pre_output_projection_head_concat",
                    "action_kv_scope_normalization": "per_query_head_over_valid_selected_prefix",
                }
            )
        if self._embedding_mode == "native_kv_4q":
            spec.update(
                {
                    "native_kv_format": "final_vlm_layer_rope_key_256_plus_value_256",
                    "readout_architecture": "four_query_native_kv",
                    "readout_checkpoint": str(getattr(self, "_resolved_rl_token_ckpt", "")),
                }
            )
        if self._embedding_mode == "action_kv_4q":
            spec.update(
                {
                    "action_attention_format": "t01_final_ae_q0q9_to_vlm_kv_value256_plus_attention80",
                    "action_attention_scope": "all_968_prefix_with_v580_visual_768_reconstruction",
                    "readout_architecture": "four_query_action_attention",
                    "readout_checkpoint": str(getattr(self, "_resolved_rl_token_ckpt", "")),
                }
            )
        if self._embedding_mode in ("image_encoder", "direct_pool_image_encoder"):
            assert self._image_encoder is not None
            spec.update(
                {
                    "image_encoder_name": self._image_encoder.name,
                    "image_encoder_source": getattr(self._image_encoder, "source", ""),
                    "image_encoder_dtype": str(self._image_encoder.dtype).removeprefix("torch."),
                    "image_encoder_local_files_only": bool(getattr(self._image_encoder, "local_files_only", False)),
                }
            )
            if self._image_encoder.name in (
                "base_siglip",
                "base_siglip_threeview",
                "base_siglip_global",
                "base_siglip_global_threeview",
            ):
                spec.update(self._image_encoder.contract())
            elif self._image_encoder.name in (
                "resnet10_spatial_fourq512", "resnet10_spatial_mean_fourq512",
                "resnet10_spatial_fourq2048", "resnet10_spatial_concat1536_fourq2048",
            ):
                spec.update(self._image_encoder.contract())
        return spec

    @property
    def rl_token_cfg(self):
        return self._ae_cfg

    @property
    def base_policy(self) -> _policy_rlt.PolicyRLT | _policy_rlt.PyTorchPolicyRLT:
        return self._policy

    @property
    def rl_state_norm_payload(self) -> dict[str, Any] | None:
        if self._rl_state_norm is None:
            return None
        return self._rl_state_norm.to_payload()

    @property
    def rl_state_norm_summary(self) -> dict[str, Any]:
        if self._rl_state_norm is None:
            return {"enabled": False}
        return self._rl_state_norm.summary()

    def reset_readout_history(self) -> None:
        """Start a fresh episode; dimension probes must not seed its history."""
        self._previous_readout_hidden = None

    def reset_dynamic_readout(self, seed: int, episode: int, *, evaluation: bool) -> None:
        if self._dynamic_readout is None:
            raise ValueError("Dynamic reset requires a dynamic random pooling mode")
        self._dynamic_readout.reset(seed, episode, evaluation=evaluation)

    def infer_reference(
        self, obs: dict, *, noise: np.ndarray | None = None, advance_readout_history: bool = True
    ) -> ReferenceStep:
        """One VLA forward pass.

        Args:
            obs: same dict you'd pass to the existing eval client, e.g.::

                {
                    "observation/image": ...,
                    "observation/wrist_image": ...,
                    "observation/state": ...,  # raw proprio
                    "prompt": "...",
                }

            noise: optional flow-matching noise override, mainly for tests.
            advance_readout_history: False for a bootstrap-only next-state
                preview; only actual control readouts advance temporal history.

        Returns:
            ReferenceStep.
        """
        raw_proprio_state = np.asarray(obs["observation/state"], dtype=np.float32).copy()

        if self._embedding_mode in _action_ablation.MODES:
            outputs = self._policy.infer_with_action_ablation(obs, mode=self._embedding_mode, noise=noise)
        elif self._embedding_mode == "action_kv_4q":
            outputs = self._policy.infer_with_action_kv_pool(
                obs, token_limit=768, noise=noise, return_attention_tokens=True
            )
        elif self._embedding_mode == "native_kv_4q":
            outputs = self._policy.infer_with_native_vlm_kv(obs, noise=noise)
        elif self._embedding_mode == "action_kv_pool":
            if not isinstance(self._policy, _policy_rlt.PyTorchPolicyRLT):
                raise RuntimeError("action_kv_pool reached a non-PyTorch policy.")
            outputs = self._policy.infer_with_action_kv_pool(
                obs,
                token_limit=self._direct_pool_token_limit,
                noise=noise,
            )
        elif self._embedding_mode == "vlm_attn_o_proj_pool":
            if not isinstance(self._policy, _policy_rlt.PyTorchPolicyRLT):
                raise RuntimeError("vlm_attn_o_proj_pool reached a non-PyTorch policy.")
            outputs = self._policy.infer_with_vlm_attention_output_pool(
                obs, token_limit=self._direct_pool_token_limit, noise=noise
            )
        elif self._embedding_mode == "action_image_residual_pool":
            if not isinstance(self._policy, _policy_rlt.PyTorchPolicyRLT):
                raise RuntimeError("action_image_residual_pool reached a non-PyTorch policy.")
            outputs = self._policy.infer_with_action_image_residual_pool(
                obs, token_limit=self._direct_pool_token_limit, noise=noise
            )
        elif self._embedding_mode == "action_final_hidden_pool":
            if not isinstance(self._policy, _policy_rlt.PyTorchPolicyRLT):
                raise RuntimeError("action_final_hidden_pool reached a non-PyTorch policy.")
            outputs = self._policy.infer_with_action_final_hidden_pool(obs, noise=noise)
        elif self._image_encoder is not None and self._image_encoder.name in (
            "base_siglip",
            "base_siglip_threeview",
            "base_siglip_global",
            "base_siglip_global_threeview",
        ):
            outputs = self._image_encoder.infer_with_embeddings(obs, noise=noise)
        elif self._prefix_hidden_source == "h17_input_norm":
            outputs = self._policy.infer_with_h17_embeddings(obs, noise=noise)
        else:
            outputs = self._policy.infer_with_embeddings(obs, noise=noise)

        reference_action = np.asarray(outputs["actions"], dtype=np.float32)
        prefix_embeddings = np.asarray(outputs["prefix_embeddings"], dtype=np.float32)
        prefix_mask = np.asarray(outputs["prefix_mask"], dtype=bool)

        if self._embedding_mode in ("action_kv_pool", *_action_ablation.POOL_MODES):
            pooled_embedding = np.asarray(outputs["action_kv_pool"], dtype=np.float32)
        elif self._embedding_mode == "vlm_attn_o_proj_pool":
            pooled_embedding = np.asarray(outputs["vlm_attn_o_proj_pool"], dtype=np.float32)
        elif self._embedding_mode == "action_image_residual_pool":
            pooled_embedding = np.asarray(outputs["action_image_residual_pool"], dtype=np.float32)
        elif self._embedding_mode == "action_final_hidden_pool":
            pooled_embedding = np.asarray(outputs["action_final_hidden_pool"], dtype=np.float32)
        else:
            pool_embeddings = prefix_embeddings
            pool_mask = prefix_mask
            if self._direct_pool_token_limit:
                pool_start = self._direct_pool_token_start
                pool_end = pool_start + self._direct_pool_token_limit
                if prefix_embeddings.shape[0] < pool_end:
                    raise ValueError(
                        f"prefix has {prefix_embeddings.shape[0]} tokens but direct-pool scope is "
                        f"[{pool_start}:{pool_end}]."
                    )
                pool_embeddings = prefix_embeddings[pool_start:pool_end]
                pool_mask = prefix_mask[pool_start:pool_end]
            if self._pooling_mode in (*_token_subset.DYNAMIC_MODES, *_full_subset.MODES):
                mean_pooled = self._dynamic_readout.pool(
                    pool_embeddings, pool_mask, advance=advance_readout_history
                )
            elif self._pooling_mode in _token_subset.TEMPORAL_MODES:
                mean_pooled = _token_subset.pool_temporal(
                    pool_embeddings, pool_mask, self._pooling_mode, self._previous_readout_hidden
                )
                if advance_readout_history:
                    self._previous_readout_hidden = pool_embeddings.copy()
            else:
                mean_pooled = _pooler.pool_prefix(pool_embeddings, pool_mask, mode=self._pooling_mode)
        if self._embedding_mode == "image_encoder":
            pooled_embedding = (
                outputs["siglip_pool"]
                if self._image_encoder.name
                in ("base_siglip", "base_siglip_threeview", "base_siglip_global", "base_siglip_global_threeview")
                else self._image_encoder.encode_observation(obs)
            )
        elif self._embedding_mode == "direct_pool_image_encoder":
            # Stable checkpoint contract: source 1 is the task-conditioned VLA
            # MeanPool; source 2 is the independent two-view image encoder.
            image_embedding = (
                outputs["siglip_pool"]
                if self._image_encoder.name
                in ("base_siglip", "base_siglip_threeview", "base_siglip_global", "base_siglip_global_threeview")
                else self._image_encoder.encode_observation(obs)
            )
            pooled_embedding = np.concatenate([mean_pooled, image_embedding], axis=0)
        elif self._embedding_mode in ("rl_token", "native_kv_4q", "action_kv_4q", *_action_ablation.STRUCTURED_MODES):
            pooled_embedding = self._encode_rl_token(prefix_embeddings, prefix_mask)
        elif self._embedding_mode == "direct_pool_rl_token":
            # Fixed ordering is part of the checkpoint contract: broad VLA
            # mean-pool first, frozen action-grounded AE token second. The
            # trainable TD3 representation projector then learns the fusion.
            rl_token = self._encode_rl_token(prefix_embeddings, prefix_mask)
            pooled_embedding = np.concatenate([mean_pooled, rl_token], axis=0)
        elif self._embedding_mode not in (
            "action_kv_pool",
            *_action_ablation.POOL_MODES,
            *_attention_residual_ablation.MODES,
        ):
            pooled_embedding = mean_pooled

        return ReferenceStep(
            reference_action=reference_action,
            pooled_embedding=pooled_embedding,
            prefix_embeddings=prefix_embeddings,
            prefix_mask=prefix_mask,
            raw_proprio_state=raw_proprio_state,
            policy_timing=outputs.get("policy_timing", {}),
        )

    def _encode_rl_token(self, prefix_embeddings: np.ndarray, prefix_mask: np.ndarray) -> np.ndarray:
        """Run the frozen AE encoder over the (image) prefix tokens -> z_rl."""
        torch = self._torch
        m = int(self._ae_cfg.max_tokens)
        if prefix_embeddings.shape[0] < m:
            raise ValueError(
                f"prefix has {prefix_embeddings.shape[0]} tokens but AE expects >= {m}. "
                "Check that the AE was trained on a compatible VLA / token layout."
            )
        # Image tokens are the leading block of the prefix; slice to match the
        # sequence length the AE was trained on (language dropped or not).
        emb = prefix_embeddings[:m]
        msk = prefix_mask[:m]
        with torch.no_grad():
            emb_t = torch.as_tensor(emb, dtype=torch.float32, device=self._ae_device).unsqueeze(0)
            msk_t = torch.as_tensor(msk.astype(np.float32), dtype=torch.float32, device=self._ae_device).unsqueeze(0)
            z_rl = self._ae.encode(emb_t, msk_t)[0]
        return z_rl.detach().to("cpu").numpy().astype(np.float32)

    def build_rl_state(self, pooled_embedding: np.ndarray, raw_proprio_state: np.ndarray) -> np.ndarray:
        """The RL state `x = concat(z_pool, proprio_state)` used by TD3 actor/critic."""
        pooled_embedding = np.asarray(pooled_embedding, dtype=np.float32).reshape(-1)
        raw_proprio_state = np.asarray(raw_proprio_state, dtype=np.float32).reshape(-1)
        norm = self._rl_state_norm
        if norm is not None:
            if pooled_embedding.shape != norm.feature_mean.shape:
                raise ValueError(
                    "RL feature dimension does not match normalization stats: "
                    f"runtime={pooled_embedding.shape}, stats={norm.feature_mean.shape}"
                )
            if raw_proprio_state.shape != norm.proprio_mean.shape:
                raise ValueError(
                    "proprio dimension does not match normalization stats: "
                    f"runtime={raw_proprio_state.shape}, stats={norm.proprio_mean.shape}"
                )
            pooled_embedding = (pooled_embedding - norm.feature_mean) / norm.feature_std
            raw_proprio_state = (raw_proprio_state - norm.proprio_mean) / norm.proprio_std
            if norm.clip > 0:
                pooled_embedding = np.clip(pooled_embedding, -norm.clip, norm.clip)
                raw_proprio_state = np.clip(raw_proprio_state, -norm.clip, norm.clip)
        return np.concatenate([pooled_embedding, raw_proprio_state], axis=0)

    def state_dim(self, *, emb_dim: int, proprio_dim: int) -> int:
        """Predicted dimensionality of `build_rl_state(...)` output."""
        if self._embedding_mode in ("rl_token", "native_kv_4q", "action_kv_4q", *_action_ablation.STRUCTURED_MODES):
            return int(self._ae_cfg.rl_token_dim) + proprio_dim
        if self._embedding_mode == "image_encoder":
            return int(self._image_encoder.output_dim) + proprio_dim
        if self._embedding_mode == "direct_pool_image_encoder":
            return _pooler.pooled_dim(emb_dim, self._pooling_mode) + int(self._image_encoder.output_dim) + proprio_dim
        if self._embedding_mode == "direct_pool_rl_token":
            return _pooler.pooled_dim(emb_dim, self._pooling_mode) + int(self._ae_cfg.rl_token_dim) + proprio_dim
        if self._embedding_mode == "action_kv_pool":
            return emb_dim + proprio_dim
        if self._embedding_mode in ("action_image_residual_pool", "action_final_hidden_pool"):
            return _attention_residual_ablation.ACTION_EXPERT_HIDDEN_DIM + proprio_dim
        if self._embedding_mode == "vlm_attn_o_proj_pool":
            return emb_dim + proprio_dim
        return _pooler.pooled_dim(emb_dim, self._pooling_mode) + proprio_dim
