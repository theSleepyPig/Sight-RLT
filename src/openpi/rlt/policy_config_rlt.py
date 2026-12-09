"""RLT trained-policy loader.

This reuses the transform / norm-stats / checkpoint loading flow from
`openpi.policies.policy_config.create_trained_policy`, but constructs a
`Pi0RLT` instance via `pi0_rlt.load_pi0_rlt(...)` so the policy can expose
prefix embeddings for the RLT pipeline.

Both Orbax/JAX and full-SFT ``model.safetensors`` checkpoints are supported.
"""

import logging
import os
import pathlib
from typing import Any

import jax.numpy as jnp

import openpi.models.model as _model
from openpi.rlt import pi0_rlt as _pi0_rlt
from openpi.rlt import policy_rlt as _policy_rlt
import openpi.shared.download as download
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config
import openpi.transforms as transforms


def create_trained_policy(
    train_config: _config.TrainConfig,
    checkpoint_dir: pathlib.Path | str,
    *,
    repack_transforms: transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, transforms.NormStats] | None = None,
    skip_norm_stats: bool = False,
    pytorch_device: str | None = None,
) -> _policy_rlt.PolicyRLT | _policy_rlt.PyTorchPolicyRLT:
    """Create an RLT-aware policy from a JAX or full-SFT PyTorch checkpoint.

    Args:
        train_config: The training config used to create the model.
        checkpoint_dir: The directory to load the model from.
        repack_transforms: Optional transforms that will be applied before any
            other transforms.
        sample_kwargs: The kwargs to pass to the `sample_actions` method. If not
            provided, the default kwargs will be used.
        default_prompt: The default prompt to use for the policy. Will inject
            the prompt into the input data if it doesn't already exist.
        norm_stats: The norm stats to use for the policy. If not provided, the
            norm stats will be loaded from the checkpoint directory unless
            `skip_norm_stats` is true.
        skip_norm_stats: If true, do not load normalization stats and run the
            policy with identity state/action normalization. This is useful for
            direct base-checkpoint smoke tests where no robot-specific assets
            exist yet.
    """
    repack_transforms = repack_transforms or transforms.Group()
    checkpoint_dir = download.maybe_download(str(checkpoint_dir))

    weight_path = os.path.join(checkpoint_dir, "model.safetensors")
    is_pytorch = os.path.exists(weight_path)
    logging.info("Loading %s RLT model from %s", "PyTorch" if is_pytorch else "JAX", checkpoint_dir)
    if is_pytorch:
        model = train_config.model.load_pytorch(train_config, weight_path)
        model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
        if pytorch_device is None:
            import torch

            pytorch_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        params = _model.restore_params(checkpoint_dir / "params", dtype=jnp.bfloat16)
        model = _pi0_rlt.load_pi0_rlt(train_config.model, params)

    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    if norm_stats is None and not skip_norm_stats:
        # We are loading the norm stats from the checkpoint instead of the
        # config assets dir to make sure that the policy is using the same
        # normalization stats as the original training process.
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir / "assets", data_config.asset_id)

    policy_cls = _policy_rlt.PyTorchPolicyRLT if is_pytorch else _policy_rlt.PolicyRLT
    policy_kwargs = {"pytorch_device": pytorch_device} if is_pytorch else {}
    return policy_cls(
        model,
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
            *data_config.data_transforms.inputs,
            transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=train_config.policy_metadata,
        **policy_kwargs,
    )
