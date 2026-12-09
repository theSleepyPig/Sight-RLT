"""RLT offline eval: frozen pi05_maniskill VLA + trained TD3 actor on ManiSkill.

Loads a TD3 checkpoint produced by `train_online_td3_maniskill.py` and runs it
purely for inference (NO updates, NO intervention). By default it executes the
actor mean. `--args.rollout-exploration` instead samples the checkpoint's actor
distribution, which is useful for a separate stochastic-robustness evaluation.

`--policy-mode`:
  * "td3"       : VLA reference -> TD3 actor refinement (the trained policy).
  * "reference" : VLA reference executed as-is (re-run of the frozen VLA on the
    SAME seeds/initial states -> baseline to compare drift against).

The TD3 network architecture (hidden dims / layernorm / stochastic / std) is
rebuilt from the `config` stored inside the checkpoint, so old/new nets load
correctly without re-specifying anything on the CLI.

For versioned Charger recovery policies, the policy config name automatically
restores the matching camera and object-appearance contract before env creation.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import pathlib
import secrets
import time
from typing import Any, Literal

import numpy as np
import torch
import tqdm
import tyro

from openpi.rlt import action_ablation as _action_ablation
from openpi.rlt import attention_residual_ablation as _attention_residual_ablation
from openpi.rlt import charger_handoff as _charger_handoff
from openpi.rlt import full_dynamic_subset as _full_subset
from openpi.rlt import full_selected_subset as _selected_subset
from openpi.rlt import image_token_subset as _token_subset
from openpi.rlt import lift_stable_handoff as _lift_stable_handoff
from openpi.rlt import maniskill_env as _maniskill_env
from openpi.rlt import openpi_adapter as _openpi_adapter
from openpi.rlt import rlt_policy as _rlt_policy
from openpi.rlt import td3 as _td3
from openpi.rlt import resource_identity as _resource_identity

logger = logging.getLogger("openpi.rlt.eval_td3_maniskill")

TD3ActivationMode = Literal[
    "immediate", "distance", "lift_height", "lift_upright", "rlinf", "mouth_gap", "charger_pose"
]
VideoLayout = Literal["base", "wrist", "both", "all"]
RepresentationSourceMode = Literal["both", "first_only", "second_only"]


@dataclasses.dataclass
class Args:
    # ---- VLA / checkpoint ----
    base_policy_config: str = "pi05_maniskill_lora_lift_c1_100"
    base_policy_dir: str = ""
    # TD3 checkpoint (e.g. .../checkpoints/td3_final.pt). Required for td3 mode.
    checkpoint: str = ""
    skip_norm_stats: bool = False

    # ---- RLT mode (MUST match training) ----
    rl_state_source: Literal[
        "vla_embedding",
        "peg_privileged_pose",
        "charger_privileged_pose",
        "lift_privileged_state",
        "lift_privileged_pose",
    ] = "vla_embedding"
    embedding_mode: str = "direct_pool"
    pooling: str = "mean"
    direct_pool_token_limit: int = 0
    direct_pool_token_start: int = 0
    prefix_hidden_source: str = ""
    rl_token_ckpt: str = ""
    rl_token_device: str = ""
    image_encoder_name: str = ""
    image_encoder_source: str = ""
    image_encoder_device: str = ""
    image_encoder_dtype: str = "float32"
    image_encoder_local_files_only: bool = False
    # Optional override for legacy checkpoints. New normalized checkpoints
    # embed the exact transform and evaluation restores it automatically.
    rl_state_norm_path: str = ""
    # Deterministic inference ablation for checkpoints trained with two-source
    # fusion. Masking happens after each source-specific projector, exactly at
    # the same location as training-time modality dropout.
    representation_source_mode: RepresentationSourceMode = "both"

    # ---- What drives the env ----
    policy_mode: Literal["td3", "reference"] = "td3"
    # "immediate" runs the trained actor from the first chunk. "distance" matches
    # the charger intervention recipe. "rlinf" uses WidePeg's official hole-frame
    # actor-entry gate. "mouth_gap" measures the physical axial gap from the
    # CenteredPeg front face or Charger prong-tip midpoint to the near hole mouth
    # and checks it after every VLA control step.
    # In all gated modes the frozen VLA carries first, then TD3 latches until done.
    td3_activation_mode: TD3ActivationMode = "immediate"
    td3_handoff_distance_threshold: float = 0.08
    # Require grasp only for the first distance-gate crossing. Activation then
    # remains latched so TD3 can release the object to finish the task.
    td3_distance_require_grasp: bool = False
    td3_lift_height_threshold: float = 0.09
    td3_lift_require_grasp: bool = True
    td3_lift_upright_angle_deg: float = 10.0
    td3_lift_upright_min_clearance: float = 0.04
    td3_lift_upright_hold_steps: int = 3
    td3_lift_upright_max_goal_xy_distance: float = 0.0  # Match the saved training gate; zero disables.
    td3_charger_angle_threshold: float = 0.05  # full relative rotation, radians
    # Optional per-axis |y|/|z| charger-origin limit in the receptacle goal
    # frame. Zero preserves historical checkpoints/evaluations.
    td3_charger_pose_lateral_threshold: float = 0.0
    # Optional closer fallback stage for charger_pose. Zero distance disables
    # it and preserves historical evaluation semantics.
    td3_charger_fallback_distance_threshold: float = 0.0
    td3_charger_fallback_angle_threshold: float = 0.0
    td3_charger_fallback_pose_lateral_threshold: float = 0.0
    td3_rlinf_actor_x_min: float = -0.16
    td3_rlinf_actor_yz_margin: float = 1.5
    td3_rlinf_require_grasp: bool = True
    td3_mouth_gap_threshold: float = 0.03
    td3_mouth_yz_margin: float = 1.5
    td3_mouth_require_grasp: bool = True
    # Charger-only absolute per-axis approach-region threshold.
    td3_charger_mouth_lateral_threshold: float = 0.035
    # 0 means no extra cap beyond env timeout.
    max_td3_steps_after_handoff: int = 0

    # ---- ManiSkill env ----
    env_id: str = "LiftPegUpright-v1"
    obs_mode: str = _maniskill_env.DEFAULT_OBS_MODE
    control_mode: str = _maniskill_env.DEFAULT_CONTROL_MODE
    state_mode: str = _maniskill_env.DEFAULT_STATE_MODE
    render_mode: str = _maniskill_env.DEFAULT_RENDER_MODE
    reward_mode: str = "sparse"
    task_description: str = ""
    resize_size: int = 224
    seed: int = 7
    max_steps: int = 500
    num_episodes: int = 50
    # Optional explicit rates; zero keeps the task default. Recovery evaluations
    # pin these to the data/training contract (currently 100/10 Hz).
    sim_freq: int = 0
    control_freq: int = 0
    # Optional PlugCharger single-side physical clearance in metres. None keeps
    # the native 0.5 mm geometry.
    charger_clearance: float | None = None
    charger_socket_yaw_half_range_deg: float | None = None

    # Execute actor samples rather than the deterministic mean. For the current
    # Pipeline-1 checkpoints this applies their stored fixed std=0.002. The
    # environment reset seed remains unchanged, so repeated runs isolate policy
    # noise robustness on exactly the same initial states.
    rollout_exploration: bool = False
    # None chooses a fresh OS-random seed and records the realized value. Set an
    # integer to pair the same action-noise stream across different checkpoints.
    policy_noise_seed: int | None = None

    # ---- Action / chunk (overridden by checkpoint config in td3 mode) ----
    chunk_size: int = 5
    action_dim: int = 7
    action_low: float = -1.0
    action_high: float = 1.0

    # ---- Output ----
    out_dir: str = "data/maniskill/runs/rlt_td3_eval"
    save_video_every_n_episodes: int = 5
    save_success_videos: int = -1
    save_failure_videos: int = -1
    video_layout: VideoLayout = "base"
    # Save one JSONL row per control step for geometry/release diagnostics.
    # Disabled by default because full benchmark sweeps do not need it.
    save_step_metrics: bool = False

    # ---- Runtime ----
    td3_device: str = "cuda"
    # None chooses and records a fresh PyTorch seed. This is separate from the
    # actor's rollout noise, which is sampled by NumPy in TD3Agent.select_action.
    seed_torch: int | None = None
    # Re-key the PyTorch RNG from (seed_torch, actual reset seed) before every
    # episode. This keeps the VLA flow-matching noise paired across policies:
    # a shorter episode for one policy can no longer shift every later
    # episode's reference-action random stream. Disabled for legacy results.
    episode_keyed_torch_seed: bool = False


def _restore_image_representation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    """Restore an image readout contract saved by the training checkpoint.

    An explicit source remains a relocation override; all semantic settings
    (encoder family, pooling and dtype) must continue to match training.
    """
    spec = payload.get("representation_spec")
    if not isinstance(spec, dict) or spec.get("embedding_mode") not in (
        "image_encoder",
        "direct_pool_image_encoder",
    ):
        return
    if spec.get("version") != 1:
        raise ValueError(f"Unsupported representation_spec version: {spec.get('version')!r}")

    saved_name = str(spec.get("image_encoder_name", ""))
    if not saved_name:
        raise ValueError("Image representation checkpoint is missing image_encoder_name.")
    if saved_name in (
        "resnet10_spatial_fourq512", "resnet10_spatial_mean_fourq512",
        "resnet10_spatial_fourq2048", "resnet10_spatial_concat1536_fourq2048",
    ):
        from openpi.rlt.resnet_spatial_fourq import validate_saved_contract

        validate_saved_contract(spec, args.image_encoder_source)
    if args.rl_token_ckpt:
        raise ValueError("Image representation checkpoint cannot be evaluated with --args.rl-token-ckpt.")
    saved_embedding_mode = str(spec.get("embedding_mode"))
    if args.embedding_mode not in ("direct_pool", "image_encoder", "direct_pool_image_encoder"):
        raise ValueError(
            f"Checkpoint requires embedding_mode={saved_embedding_mode!r}, "
            f"but evaluation requested {args.embedding_mode!r}."
        )
    if args.image_encoder_name and args.image_encoder_name != saved_name:
        raise ValueError(
            f"Checkpoint requires image_encoder_name={saved_name!r}, "
            f"but evaluation requested {args.image_encoder_name!r}."
        )

    explicit_source = bool(args.image_encoder_source)
    args.embedding_mode = saved_embedding_mode
    args.pooling = str(spec.get("pooling_mode", args.pooling))
    args.direct_pool_token_limit = int(spec.get("direct_pool_token_limit", 0))
    args.image_encoder_name = saved_name
    if not explicit_source:
        args.image_encoder_source = str(spec.get("image_encoder_source", ""))
        args.image_encoder_local_files_only = bool(spec.get("image_encoder_local_files_only", False))
    args.image_encoder_dtype = str(spec.get("image_encoder_dtype", args.image_encoder_dtype))
    logger.info(
        "Restored image representation from TD3 checkpoint: %s source=%s dtype=%s local_only=%s",
        args.image_encoder_name,
        args.image_encoder_source or "default",
        args.image_encoder_dtype,
        args.image_encoder_local_files_only,
    )


def _restore_direct_pool_representation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    """Restore the exact direct-pool token scope saved during TD3 training."""
    spec = payload.get("representation_spec")
    if not isinstance(spec, dict) or spec.get("embedding_mode") != "direct_pool":
        return
    if spec.get("version") != 1:
        raise ValueError(f"Unsupported representation_spec version: {spec.get('version')!r}")

    saved_source = str(spec.get("prefix_hidden_source", "final_norm"))
    if saved_source not in ("final_norm", "h17_input_norm"):
        raise ValueError("Unsupported checkpoint prefix_hidden_source")
    if args.prefix_hidden_source not in ("", saved_source):
        raise ValueError("Evaluation prefix_hidden_source conflicts with checkpoint")
    args.prefix_hidden_source = saved_source
    saved_limit = int(spec.get("direct_pool_token_limit", 0))
    saved_start = int(spec.get("direct_pool_token_start", 0))
    if saved_limit < 0:
        raise ValueError(f"Invalid saved direct_pool_token_limit={saved_limit}.")
    if saved_start < 0 or (saved_start and (saved_limit <= 0 or spec.get("pooling_mode", "mean") != "mean")):
        raise ValueError(f"Invalid saved direct_pool_token_start={saved_start}.")
    if args.embedding_mode != "direct_pool" or args.rl_token_ckpt or args.image_encoder_name:
        raise ValueError("Direct-pool checkpoint must be evaluated with embedding_mode='direct_pool'.")
    if args.direct_pool_token_limit not in (0, saved_limit):
        raise ValueError(
            "Evaluation direct_pool_token_limit conflicts with checkpoint: "
            f"requested={args.direct_pool_token_limit}, saved={saved_limit}."
        )
    args.direct_pool_token_limit = saved_limit
    if args.direct_pool_token_start not in (0, saved_start):
        raise ValueError("Evaluation direct_pool_token_start conflicts with checkpoint.")
    args.direct_pool_token_start = saved_start
    saved_pooling = str(spec.get("pooling_mode", args.pooling))
    per_view_modes = ("image_view_mean_2", "image_view_mean_3", *_token_subset.MODES, *_full_subset.MODES, *_selected_subset.MODES)
    if (saved_pooling in per_view_modes or args.pooling in per_view_modes) and args.pooling not in (
        "mean", saved_pooling
    ):
        raise ValueError("Evaluation per-view pooling conflicts with checkpoint")
    if saved_pooling in _selected_subset.MODES:
        _selected_subset.validate_contract(spec)
    if saved_pooling in _full_subset.MODES:
        _full_subset.validate_contract(spec)
    if saved_pooling in _token_subset.MODES:
        _token_subset.validate_contract(spec)
    args.pooling = saved_pooling
    logger.info(
        "Restored direct-pool contract from TD3 checkpoint: pooling=%s token_limit=%d token_start=%d",
        args.pooling,
        saved_limit,
        saved_start,
    )


def _restore_rl_token_representation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    """Restore the frozen AE used by an ordinary RL-token TD3 run."""
    spec = payload.get("representation_spec")
    if not isinstance(spec, dict) or spec.get("embedding_mode") != "rl_token":
        return
    if spec.get("version") != 1:
        raise ValueError(f"Unsupported representation_spec version: {spec.get('version')!r}")
    if args.embedding_mode not in ("direct_pool", "rl_token") or args.image_encoder_name:
        raise ValueError("RL-token checkpoint conflicts with the requested representation.")
    if args.direct_pool_token_limit != 0:
        raise ValueError("RL-token checkpoint requires direct_pool_token_limit=0.")
    saved_source = str(spec.get("prefix_hidden_source", "final_norm"))
    if saved_source not in ("final_norm", "h17_input_norm"):
        raise ValueError("Unsupported AE prefix source in TD3 checkpoint")
    if args.prefix_hidden_source not in ("", saved_source):
        raise ValueError("Evaluation AE prefix source conflicts with TD3 checkpoint")
    args.prefix_hidden_source = saved_source
    saved_pooling = str(spec.get("pooling_mode", "mean"))
    if args.pooling not in ("mean", saved_pooling):
        raise ValueError("RL-token checkpoint conflicts with the requested pooling mode.")
    saved_ckpt = str(spec.get("readout_checkpoint", ""))
    if not saved_ckpt and not args.rl_token_ckpt:
        raise ValueError("Legacy RL-token checkpoint requires --args.rl-token-ckpt for evaluation.")
    if (
        saved_ckpt
        and args.rl_token_ckpt
        and not _resource_identity.same_readout(saved_ckpt, args.rl_token_ckpt, spec.get("readout_sha256"))
    ):
        raise ValueError("RL-token AE checkpoint differs from the TD3 training checkpoint.")
    args.embedding_mode = "rl_token"
    args.pooling = saved_pooling
    args.rl_token_ckpt = args.rl_token_ckpt or saved_ckpt
    logger.info("Restored RL-token AE checkpoint: %s", args.rl_token_ckpt)


def _restore_direct_pool_rl_token_representation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    """Restore the two-source MeanPool plus frozen AE training contract."""
    spec = payload.get("representation_spec")
    if not isinstance(spec, dict) or spec.get("embedding_mode") != "direct_pool_rl_token":
        return
    if spec.get("version") != 1:
        raise ValueError(f"Unsupported representation_spec version: {spec.get('version')!r}")
    if args.embedding_mode not in ("direct_pool", "direct_pool_rl_token") or args.image_encoder_name:
        raise ValueError("Dual representation checkpoint conflicts with requested embedding mode.")
    saved_limit = int(spec.get("direct_pool_token_limit", -1))
    if saved_limit < 0 or args.direct_pool_token_limit not in (0, saved_limit):
        raise ValueError("Dual representation direct_pool_token_limit differs from training.")
    saved_ckpt = str(spec.get("readout_checkpoint", ""))
    if not saved_ckpt and not args.rl_token_ckpt:
        raise ValueError("Dual representation checkpoint requires an AE checkpoint for evaluation.")
    if (
        saved_ckpt
        and args.rl_token_ckpt
        and not _resource_identity.same_readout(saved_ckpt, args.rl_token_ckpt, spec.get("readout_sha256"))
    ):
        raise ValueError("Dual representation AE checkpoint differs from training.")
    args.embedding_mode = "direct_pool_rl_token"
    args.direct_pool_token_limit = saved_limit
    args.pooling = str(spec.get("pooling_mode", "mean"))
    args.rl_token_ckpt = args.rl_token_ckpt or saved_ckpt


def _restore_action_kv_pool_representation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    """Restore the frozen Action-Q -> VLM-KV pooling contract."""
    spec = payload.get("representation_spec")
    if not isinstance(spec, dict) or spec.get("embedding_mode") != "action_kv_pool":
        return
    if spec.get("version") != 1:
        raise ValueError(f"Unsupported representation_spec version: {spec.get('version')!r}")
    saved_limit = int(spec.get("direct_pool_token_limit", 0))
    if saved_limit <= 0:
        raise ValueError(f"Invalid saved action_kv_pool token limit={saved_limit}.")
    if args.embedding_mode not in ("direct_pool", "action_kv_pool"):
        raise ValueError("Action-KV checkpoint conflicts with the requested embedding mode.")
    if args.rl_token_ckpt or args.image_encoder_name:
        raise ValueError("Action-KV checkpoint cannot be combined with another representation readout.")
    if args.direct_pool_token_limit not in (0, saved_limit):
        raise ValueError(
            "Evaluation Action-KV token limit conflicts with checkpoint: "
            f"requested={args.direct_pool_token_limit}, saved={saved_limit}."
        )
    expected = {
        "action_kv_layer": "final",
        "action_kv_flow_time": "last_denoise_t_approx_0.1",
        "action_query_reduction": "mean_q0_q9",
        "action_kv_value_space": "pre_output_projection_head_concat",
        "action_kv_scope_normalization": "per_query_head_over_valid_selected_prefix",
    }
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"Unsupported Action-KV checkpoint contract {key}={spec.get(key)!r}.")
    args.embedding_mode = "action_kv_pool"
    args.pooling = "mean"
    args.direct_pool_token_limit = saved_limit
    logger.info("Restored Action-Q -> VLM-KV pooling contract: token_limit=%d", saved_limit)


def _restore_attention_residual_ablation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    """Restore V590/V591 without relying on evaluator shell defaults."""
    spec = payload.get("representation_spec", {})
    if not isinstance(spec, dict) or spec.get("embedding_mode") not in _attention_residual_ablation.MODES:
        return
    mode = spec["embedding_mode"]
    expected = {"version": 1, "pooling_mode": "mean", **_attention_residual_ablation.contract(mode)}
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"Attention/residual ablation contract mismatch: {key}")
    saved_limit = int(spec.get("direct_pool_token_limit", 0))
    if mode == "action_final_hidden_pool" and saved_limit != 0:
        raise ValueError("action_final_hidden_pool checkpoint must use token_limit=0.")
    if mode != "action_final_hidden_pool" and saved_limit <= 0:
        raise ValueError(f"Invalid saved {mode} token limit={saved_limit}.")
    if args.embedding_mode not in ("direct_pool", mode) or args.rl_token_ckpt or args.image_encoder_name:
        raise ValueError("Attention/residual ablation conflicts with requested representation.")
    if args.direct_pool_token_limit not in (0, saved_limit):
        raise ValueError("Attention/residual ablation token limit conflicts with checkpoint.")
    args.embedding_mode = mode
    args.pooling = "mean"
    args.direct_pool_token_limit = saved_limit
    logger.info("Restored %s contract: token_limit=%d", mode, saved_limit)


def _restore_action_ablation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    spec = payload.get("representation_spec", {})
    if not isinstance(spec, dict) or spec.get("embedding_mode") not in _action_ablation.MODES:
        return
    mode = spec["embedding_mode"]
    expected = {"version": 1, "pooling_mode": "mean", **_action_ablation.contract(mode)}
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"Action ablation contract mismatch: {key}")
    if args.embedding_mode not in ("direct_pool", mode) or args.image_encoder_name:
        raise ValueError("Action ablation conflicts with requested representation")
    if args.direct_pool_token_limit != 0 or args.pooling != "mean":
        raise ValueError("Action ablations fix their own scope and mean reduction")
    if mode in _action_ablation.STRUCTURED_MODES:
        saved = spec.get("readout_checkpoint", "")
        if not saved or spec.get("readout_architecture") != _action_ablation.ARCH:
            raise ValueError("Missing v2 action readout contract")
        if args.rl_token_ckpt and pathlib.Path(args.rl_token_ckpt).resolve() != pathlib.Path(saved).resolve():
            raise ValueError("Action ablation readout checkpoint mismatch")
        args.rl_token_ckpt = args.rl_token_ckpt or saved
    elif args.rl_token_ckpt:
        raise ValueError("Mean action ablation must not use a readout checkpoint")
    args.embedding_mode = mode


def _restore_native_kv_4q_representation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    """Restore a frozen structured 4Q readout over native Base VLM K/V."""
    spec = payload.get("representation_spec")
    if not isinstance(spec, dict) or spec.get("embedding_mode") != "native_kv_4q":
        return
    expected = {
        "version": 1,
        "native_kv_format": "final_vlm_layer_rope_key_256_plus_value_256",
        "readout_architecture": "four_query_native_kv",
    }
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"Unsupported native 4Q checkpoint contract {key}={spec.get(key)!r}.")
    if args.embedding_mode not in ("direct_pool", "native_kv_4q") or args.image_encoder_name:
        raise ValueError("Native 4Q checkpoint conflicts with the requested representation.")
    saved_ckpt = str(spec.get("readout_checkpoint", ""))
    if not saved_ckpt:
        raise ValueError("Native 4Q checkpoint is missing its readout checkpoint path.")
    if args.rl_token_ckpt and not _resource_identity.same_readout(saved_ckpt, args.rl_token_ckpt, spec.get("readout_sha256")):
        raise ValueError("Native 4Q readout checkpoint differs from the TD3 training checkpoint.")
    args.embedding_mode = "native_kv_4q"
    args.rl_token_ckpt = args.rl_token_ckpt or saved_ckpt


def _restore_action_kv_4q_representation_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    """Restore the frozen t≈0.1 Action-Q→VLM-K/V structured 4Q contract."""
    spec = payload.get("representation_spec")
    if not isinstance(spec, dict) or spec.get("embedding_mode") != "action_kv_4q":
        return
    expected = {
        "version": 1,
        "action_attention_format": "t01_final_ae_q0q9_to_vlm_kv_value256_plus_attention80",
        "action_attention_scope": "all_968_prefix_with_v580_visual_768_reconstruction",
        "readout_architecture": "four_query_action_attention",
    }
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"Unsupported Action-KV 4Q checkpoint contract {key}={spec.get(key)!r}.")
    if args.embedding_mode not in ("direct_pool", "action_kv_4q") or args.image_encoder_name:
        raise ValueError("Action-KV 4Q checkpoint conflicts with the requested representation.")
    saved_ckpt = str(spec.get("readout_checkpoint", ""))
    if not saved_ckpt:
        raise ValueError("Action-KV 4Q checkpoint is missing its readout checkpoint path.")
    if args.rl_token_ckpt and not _resource_identity.same_readout(saved_ckpt, args.rl_token_ckpt, spec.get("readout_sha256")):
        raise ValueError("Action-KV 4Q readout checkpoint differs from the TD3 training checkpoint.")
    args.embedding_mode = "action_kv_4q"
    args.rl_token_ckpt = args.rl_token_ckpt or saved_ckpt


def _restore_rl_state_source_from_checkpoint(args: Args, payload: dict[str, Any]) -> None:
    spec = payload.get("representation_spec")
    if not isinstance(spec, dict):
        return
    saved_source = str(spec.get("rl_state_source", "vla_embedding"))
    if saved_source not in (
        "vla_embedding",
        "peg_privileged_pose",
        "charger_privileged_pose",
        "lift_privileged_state",
        "lift_privileged_pose",
    ):
        raise ValueError(f"Unsupported checkpoint rl_state_source={saved_source!r}.")
    if args.rl_state_source not in ("vla_embedding", saved_source):
        raise ValueError(
            f"Evaluation rl_state_source={args.rl_state_source!r} conflicts with checkpoint {saved_source!r}."
        )
    if saved_source == "peg_privileged_pose":
        saved_dim = int(spec.get("privileged_representation_dim", -1))
        if saved_dim != _maniskill_env.PEG_PRIVILEGED_POSE_DIM:
            raise ValueError(
                "Peg privileged representation dimension mismatch: "
                f"checkpoint={saved_dim}, runtime={_maniskill_env.PEG_PRIVILEGED_POSE_DIM}."
            )
    elif saved_source == "charger_privileged_pose":
        saved_dim = int(spec.get("privileged_representation_dim", -1))
        if saved_dim != _maniskill_env.CHARGER_PRIVILEGED_POSE_DIM:
            raise ValueError(
                "Charger privileged representation dimension mismatch: "
                f"checkpoint={saved_dim}, runtime={_maniskill_env.CHARGER_PRIVILEGED_POSE_DIM}."
            )
    elif saved_source == "lift_privileged_state":
        saved_dim = int(spec.get("privileged_representation_dim", -1))
        if saved_dim != _maniskill_env.LIFT_PRIVILEGED_STATE_DIM:
            raise ValueError(f"Lift privileged representation dimension mismatch: checkpoint={saved_dim}.")
    elif saved_source == "lift_privileged_pose":
        saved_dim = int(spec.get("privileged_representation_dim", -1))
        if saved_dim != _maniskill_env.LIFT_PRIVILEGED_POSE_DIM:
            raise ValueError(f"Lift privileged pose dimension mismatch: checkpoint={saved_dim}.")
    args.rl_state_source = saved_source


def _privileged_pose_representation(env: _maniskill_env.ManiSkillEnv, rl_state_source: str) -> np.ndarray | None:
    if rl_state_source == "peg_privileged_pose":
        return env.peg_privileged_pose_representation()
    if rl_state_source == "charger_privileged_pose":
        return env.charger_privileged_pose_representation()
    if rl_state_source == "lift_privileged_pose":
        return env.lift_privileged_pose_representation()
    if rl_state_source == "lift_privileged_state":
        return env.lift_privileged_state_representation()
    return None


def main(args: Args) -> None:
    from openpi.rlt.charger_kitmatched_env import socket_yaw_kwargs

    socket_kwargs = socket_yaw_kwargs(args.env_id, args.base_policy_config, args.charger_socket_yaw_half_range_deg)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    if args.sim_freq < 0 or args.control_freq < 0:
        raise ValueError("sim_freq and control_freq must be non-negative.")
    if (args.sim_freq == 0) != (args.control_freq == 0):
        raise ValueError("sim_freq and control_freq must either both be zero or both be positive.")
    if args.sim_freq > 0 and args.sim_freq % args.control_freq != 0:
        raise ValueError("sim_freq must be divisible by control_freq.")
    if args.charger_clearance is not None:
        if args.env_id != "PlugCharger-v1":
            raise ValueError("charger_clearance is only valid for PlugCharger-v1.")
        if not math.isfinite(args.charger_clearance) or args.charger_clearance <= 0:
            raise ValueError("charger_clearance must be a positive finite value.")
    if args.td3_mouth_gap_threshold < 0:
        raise ValueError("td3_mouth_gap_threshold must be non-negative.")
    if args.td3_lift_height_threshold < 0:
        raise ValueError("td3_lift_height_threshold must be non-negative.")
    if args.td3_charger_pose_lateral_threshold < 0:
        raise ValueError("td3_charger_pose_lateral_threshold must be non-negative.")
    if args.td3_charger_fallback_distance_threshold < 0:
        raise ValueError("td3_charger_fallback_distance_threshold must be non-negative.")
    if args.td3_charger_fallback_angle_threshold < 0:
        raise ValueError("td3_charger_fallback_angle_threshold must be non-negative.")
    if args.td3_charger_fallback_pose_lateral_threshold < 0:
        raise ValueError("td3_charger_fallback_pose_lateral_threshold must be non-negative.")
    if args.td3_mouth_yz_margin <= 0:
        raise ValueError("td3_mouth_yz_margin must be positive.")
    if args.td3_distance_require_grasp and args.td3_activation_mode != "distance":
        raise ValueError("td3_distance_require_grasp requires distance activation.")
    if args.td3_activation_mode == "lift_height" and args.env_id != "StackCube-v1":
        raise ValueError("lift_height activation requires StackCube-v1.")
    if args.td3_activation_mode == "lift_upright":
        _lift_stable_handoff.validate_args(args, evaluation=True)
    if args.td3_activation_mode == "mouth_gap" and args.env_id == "PlugCharger-v1":
        _charger_handoff.validate_mouth_gap_gate(
            max_gap=args.td3_mouth_gap_threshold,
            max_lateral=args.td3_charger_mouth_lateral_threshold,
        )
    if args.td3_activation_mode == "charger_pose":
        if args.env_id != "PlugCharger-v1":
            raise ValueError("charger_pose requires PlugCharger-v1.")
        _charger_handoff.validate_gate(
            max_distance=args.td3_handoff_distance_threshold,
            max_angle_rad=args.td3_charger_angle_threshold,
            max_lateral=(
                args.td3_charger_pose_lateral_threshold if args.td3_charger_pose_lateral_threshold > 0 else None
            ),
        )
        if args.td3_charger_fallback_distance_threshold > 0:
            _charger_handoff.validate_gate(
                max_distance=args.td3_charger_fallback_distance_threshold,
                max_angle_rad=args.td3_charger_fallback_angle_threshold,
                max_lateral=(
                    args.td3_charger_fallback_pose_lateral_threshold
                    if args.td3_charger_fallback_pose_lateral_threshold > 0
                    else None
                ),
            )
            if args.td3_charger_fallback_distance_threshold > args.td3_handoff_distance_threshold:
                raise ValueError("charger_pose fallback distance cannot exceed the primary distance.")
    if args.rollout_exploration:
        if args.policy_noise_seed is None:
            args.policy_noise_seed = secrets.randbits(32)
        np.random.seed(args.policy_noise_seed)
    else:
        # Preserve the legacy deterministic evaluator's global NumPy state.
        np.random.seed(args.seed)

    if args.seed_torch is None:
        args.seed_torch = secrets.randbits(63)
    torch.manual_seed(args.seed_torch)

    logger.info(
        "Evaluation randomness: rollout_exploration=%s policy_noise_seed=%s torch_seed=%s "
        "episode_keyed_torch_seed=%s env_seed_start=%d",
        args.rollout_exploration,
        args.policy_noise_seed,
        args.seed_torch,
        args.episode_keyed_torch_seed,
        args.seed,
    )

    if args.policy_mode == "td3" and not args.checkpoint:
        raise ValueError("policy_mode='td3' requires --args.checkpoint to be set.")

    checkpoint_payload: dict[str, Any] | None = None
    embedded_state_norm: dict[str, Any] | None = None
    if args.policy_mode == "td3":
        checkpoint_payload = torch.load(args.checkpoint, map_location="cpu")
        from openpi.rlt.dino_fusion import restore_from_checkpoint as restore_dino
        from openpi.rlt.fourq_global_siglip import restore_from_checkpoint
        from openpi.rlt.full_actionq_pair import restore_from_checkpoint as restore_actionq_pair
        from openpi.rlt.full_pool_pair import restore_from_checkpoint as restore_pool_pair
        from openpi.rlt.image_rlt_pair import restore_from_checkpoint as restore_rlt_pair
        from openpi.rlt.siglip_token_readout import restore as restore_siglip_fourq

        restore_rlt_pair(args, checkpoint_payload)
        from openpi.rlt.actionq_rlt_full import restore_from_checkpoint as restore_actionq_rlt

        restore_actionq_rlt(args, checkpoint_payload)
        restore_actionq_pair(args, checkpoint_payload)
        restore_pool_pair(args, checkpoint_payload)
        restore_dino(args, checkpoint_payload)
        restore_siglip_fourq(args, checkpoint_payload)
        restore_from_checkpoint(args, checkpoint_payload)
        _restore_image_representation_from_checkpoint(args, checkpoint_payload)
        _restore_direct_pool_representation_from_checkpoint(args, checkpoint_payload)
        _restore_rl_token_representation_from_checkpoint(args, checkpoint_payload)
        _restore_direct_pool_rl_token_representation_from_checkpoint(args, checkpoint_payload)
        _restore_action_kv_pool_representation_from_checkpoint(args, checkpoint_payload)
        _restore_attention_residual_ablation_from_checkpoint(args, checkpoint_payload)
        _restore_action_ablation_from_checkpoint(args, checkpoint_payload)
        _restore_native_kv_4q_representation_from_checkpoint(args, checkpoint_payload)
        _restore_action_kv_4q_representation_from_checkpoint(args, checkpoint_payload)
        _restore_rl_state_source_from_checkpoint(args, checkpoint_payload)
        if not args.rl_state_norm_path:
            embedded_state_norm = checkpoint_payload.get("rl_state_norm")

    if args.rl_state_source in (
        "peg_privileged_pose",
        "charger_privileged_pose",
        "lift_privileged_state",
        "lift_privileged_pose",
    ):
        if args.rl_state_source == "peg_privileged_pose" and not args.env_id.startswith("PegInsertionSide"):
            raise ValueError("peg_privileged_pose requires a PegInsertionSide environment.")
        if args.rl_state_source == "charger_privileged_pose" and args.env_id != "PlugCharger-v1":
            raise ValueError("charger_privileged_pose requires PlugCharger-v1.")
        from openpi.rlt import lift_state_oracle

        lift_state_oracle.validate_source_env(args.rl_state_source, args.env_id)
        if args.rl_state_norm_path or embedded_state_norm is not None:
            raise ValueError("privileged pose uses fixed task scaling and cannot use VLA RL-state stats.")
        if args.rl_token_ckpt or args.image_encoder_name:
            raise ValueError("privileged pose cannot be combined with learned/frozen representation readouts.")

    embedding_mode = args.embedding_mode
    if args.rl_token_ckpt and embedding_mode == "direct_pool":
        embedding_mode = "rl_token"
    if args.image_encoder_name and embedding_mode == "direct_pool":
        embedding_mode = "image_encoder"
    if args.image_encoder_name and args.rl_token_ckpt and embedding_mode not in ("rl_token_image_encoder", "dino_actionq"):
        raise ValueError("image_encoder_name and rl_token_ckpt are mutually exclusive.")
    if embedding_mode not in (
        *_action_ablation.MODES,
        "direct_pool",
        "action_kv_pool",
        *_attention_residual_ablation.MODES,
        "rl_token",
        "native_kv_4q",
        "action_kv_4q",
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
    ):
        raise ValueError(f"Unknown embedding_mode={embedding_mode!r}.")
    if embedding_mode == "full_pool_pair":
        from openpi.rlt.full_pool_pair import validate_runtime_readout as validate_pool_pair

        validate_pool_pair(args)
    if embedding_mode == "actionq_rlt_full":
        from openpi.rlt.actionq_rlt_full import validate_runtime_readout as validate_actionq_rlt

        validate_actionq_rlt(args)
    if embedding_mode == "full_actionq_pair":
        from openpi.rlt.full_actionq_pair import validate_runtime_readout as validate_actionq_pair

        validate_actionq_pair(args)
    if embedding_mode == "image_rlt_pair":
        from openpi.rlt.image_rlt_pair import validate_runtime_readout as validate_rlt_pair

        validate_rlt_pair(args)
    if embedding_mode in ("dino_actionq", "pool_dino"):
        from openpi.rlt.dino_fusion import validate_runtime_readout as validate_dino

        validate_dino(args)
    if embedding_mode == "siglip_patch_fourq":
        if not args.rl_token_ckpt or args.image_encoder_name or args.direct_pool_token_limit or args.direct_pool_token_start:
            raise ValueError("SigLIP 4Q requires its AE and fixed native-token scope")
    if embedding_mode == "rl_token_image_encoder":
        from openpi.rlt.fourq_global_siglip import validate_runtime_readout

        validate_runtime_readout(args)
    if embedding_mode == "action_kv_pool":
        if args.direct_pool_token_limit <= 0 or args.pooling != "mean":
            raise ValueError("action_kv_pool requires a positive token limit and pooling=mean.")
        if args.rl_token_ckpt or args.image_encoder_name:
            raise ValueError("action_kv_pool cannot be combined with another representation readout.")
    if embedding_mode in _attention_residual_ablation.MODES:
        if embedding_mode == "action_final_hidden_pool" and args.direct_pool_token_limit != 0:
            raise ValueError("action_final_hidden_pool requires token_limit=0.")
        if embedding_mode != "action_final_hidden_pool" and args.direct_pool_token_limit <= 0:
            raise ValueError(f"{embedding_mode} requires a positive token limit.")
        if args.pooling != "mean":
            raise ValueError(f"{embedding_mode} requires pooling=mean.")
        if args.rl_token_ckpt or args.image_encoder_name:
            raise ValueError(f"{embedding_mode} cannot be combined with another representation readout.")
    if embedding_mode == "native_kv_4q" and not args.rl_token_ckpt:
        raise ValueError("native_kv_4q requires a readout checkpoint.")
    if embedding_mode == "action_kv_4q" and not args.rl_token_ckpt:
        raise ValueError("action_kv_4q requires a readout checkpoint.")
    if embedding_mode in ("image_encoder", "direct_pool_image_encoder") and not args.image_encoder_name:
        raise ValueError(f"embedding_mode={embedding_mode!r} requires --args.image-encoder-name.")
    run_dir = _resolve_run_dir(args.out_dir)
    (run_dir / "videos").mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(
        json.dumps(dataclasses.asdict(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Run dir: %s", run_dir)

    rl_token_device = args.rl_token_device or args.td3_device
    adapter = _openpi_adapter.RLTBaseAdapter.from_checkpoint(
        args.base_policy_config,
        args.base_policy_dir,
        embedding_mode=embedding_mode,  # type: ignore[arg-type]
        pooling_mode=args.pooling,  # type: ignore[arg-type]
        direct_pool_token_limit=args.direct_pool_token_limit,
        direct_pool_token_start=args.direct_pool_token_start,
        prefix_hidden_source=args.prefix_hidden_source or "final_norm",
        rl_token_ckpt=(args.rl_token_ckpt or None),
        rl_token_device=rl_token_device,
        image_encoder_name=args.image_encoder_name,
        image_encoder_source=args.image_encoder_source,
        image_encoder_device=(args.image_encoder_device or args.td3_device),
        image_encoder_dtype=args.image_encoder_dtype,
        image_encoder_local_files_only=args.image_encoder_local_files_only,
        rl_state_norm_path=(args.rl_state_norm_path or None),
        rl_state_norm_payload=embedded_state_norm,
        skip_norm_stats=args.skip_norm_stats,
    )

    gym_kwargs: dict[str, Any] = dict(socket_kwargs)
    if args.sim_freq > 0:
        gym_kwargs["sim_config"] = {
            "sim_freq": int(args.sim_freq),
            "control_freq": int(args.control_freq),
        }
    if args.charger_clearance is not None:
        gym_kwargs["charger_clearance"] = float(args.charger_clearance)

    env = _maniskill_env.make_env(
        args.env_id,
        obs_mode=args.obs_mode,
        control_mode=args.control_mode,
        render_mode=args.render_mode,
        reward_mode=args.reward_mode,
        task_description=args.task_description or None,
        resize_size=args.resize_size,
        seed=args.seed,
        max_steps=args.max_steps,
        state_mode=args.state_mode,
        gym_kwargs=gym_kwargs,
        policy_config_name=args.base_policy_config,
    )

    probe_obs = env.reset(episode_idx=0)
    probe_step = adapter.infer_reference(probe_obs)
    emb_dim = int(probe_step.prefix_embeddings.shape[-1])
    proprio_dim = int(probe_step.raw_proprio_state.shape[0])
    if args.rl_state_source in (
        "peg_privileged_pose",
        "charger_privileged_pose",
        "lift_privileged_state",
        "lift_privileged_pose",
    ):
        probe_representation = _privileged_pose_representation(env, args.rl_state_source)
        assert probe_representation is not None
        probed_state_dim = int(probe_representation.size) + proprio_dim
    else:
        probe_representation = probe_step.pooled_embedding
        probed_state_dim = adapter.state_dim(emb_dim=emb_dim, proprio_dim=proprio_dim)
    probe_rl_state = adapter.build_rl_state(probe_representation, probe_step.raw_proprio_state)
    if probe_rl_state.shape != (probed_state_dim,):
        raise ValueError(f"Probed RL state shape {probe_rl_state.shape} != expected {(probed_state_dim,)}")
    logger.info(
        "Probe RL state: dim=%d mean=%.4f std=%.4f absmax=%.4f norm=%s",
        probed_state_dim,
        float(probe_rl_state.mean()),
        float(probe_rl_state.std()),
        float(np.abs(probe_rl_state).max()),
        adapter.rl_state_norm_summary,
    )

    chunk_size = args.chunk_size
    action_dim = args.action_dim
    device = _resolve_device(args.td3_device)
    rlt_policy: _rlt_policy.RLTPolicy | None = None

    if args.policy_mode == "td3":
        assert checkpoint_payload is not None
        ckpt = checkpoint_payload
        saved_cfg = dict(ckpt.get("config", {}))
        # Keep only fields that TD3Config knows about (forward/back compatible).
        known = {f.name for f in dataclasses.fields(_td3.TD3Config)}
        cfg_kwargs = {k: v for k, v in saved_cfg.items() if k in known}
        cfg_kwargs.setdefault("state_dim", probed_state_dim)
        cfg_kwargs.setdefault("action_dim", action_dim)
        cfg_kwargs.setdefault("chunk_size", chunk_size)
        td3_cfg = _td3.TD3Config(**cfg_kwargs)
        if td3_cfg.state_dim != probed_state_dim:
            logger.warning(
                "Checkpoint state_dim=%d but probed=%d; using checkpoint value.",
                td3_cfg.state_dim,
                probed_state_dim,
            )
        chunk_size = td3_cfg.chunk_size
        action_dim = td3_cfg.action_dim
        agent = _td3.TD3Agent(td3_cfg, device=device)
        agent.load_state_dict(ckpt)
        agent.set_inference_representation_source_mode(args.representation_source_mode)
        logger.info(
            "Loaded TD3 ckpt %s (state_dim=%d action_dim=%d chunk=%d hidden=%dx%d "
            "layernorm=%s modality_projectors=%s[%d/%d/%d] stoch=%s std=%.4f "
            "actor=%s residual_scale=%.3f representation_source_mode=%s "
            "actor_source=%s critic_source=%s)",
            args.checkpoint,
            td3_cfg.state_dim,
            td3_cfg.action_dim,
            td3_cfg.chunk_size,
            td3_cfg.hidden_dim,
            td3_cfg.num_hidden_layers,
            td3_cfg.use_layernorm,
            td3_cfg.use_modality_projectors,
            td3_cfg.representation_proj_dim,
            td3_cfg.proprio_proj_dim,
            td3_cfg.action_proj_dim,
            td3_cfg.stochastic_actor,
            float(np.exp(td3_cfg.log_std_init)),
            td3_cfg.actor_output_mode,
            td3_cfg.residual_scale,
            args.representation_source_mode,
            td3_cfg.actor_representation_source_mode,
            td3_cfg.critic_representation_source_mode,
        )
        rlt_policy = _rlt_policy.RLTPolicy(adapter, agent, chunk_size=chunk_size, action_dim=action_dim)
    else:
        logger.info("policy_mode='reference': pure VLA reference chunks (actor bypassed).")

    episode_metrics_path = run_dir / "episode_metrics.jsonl"
    episode_metrics_path.write_text("", encoding="utf-8")
    summary_path = run_dir / "summary.json"

    records: list[dict[str, Any]] = []
    video_counts = {"success": 0, "failure": 0}
    # When a critical-state pool is provided, cycle through those fixed states.
    # Otherwise drive distinct initial states per episode (reset seeds with
    # seed+episode_idx); using `ep % 1 == 0` would evaluate the SAME scene every
    # episode and give a meaningless success rate.
    n_states = env.num_initial_states
    use_state_pool = n_states > 1

    for ep in tqdm.tqdm(range(args.num_episodes), desc="eval"):
        episode_idx = (ep % n_states) if use_state_pool else ep
        obs_dict = env.reset(episode_idx=episode_idx)
        reset_seed = args.seed + episode_idx
        episode_torch_seed: int | None = None
        if args.episode_keyed_torch_seed:
            # Use the actual reset seed rather than the loop position so the
            # same physical initial state receives the same flow RNG stream
            # even when evaluations are split across processes or machines.
            seed_sequence = np.random.SeedSequence([args.seed_torch, reset_seed])
            raw_seed = int(seed_sequence.generate_state(1, dtype=np.uint64)[0])
            episode_torch_seed = raw_seed % (2**63 - 1)
            torch.manual_seed(episode_torch_seed)
        episode_policy_noise_seed: int | None = None
        if args.rollout_exploration:
            # Restart a deterministic child stream for every reset seed. This
            # prevents a shorter preceding episode from shifting the noise of
            # all later episodes, and permits paired checkpoint comparisons.
            seed_sequence = np.random.SeedSequence([args.policy_noise_seed, episode_idx])
            episode_policy_noise_seed = int(seed_sequence.generate_state(1, dtype=np.uint32)[0])
            np.random.seed(episode_policy_noise_seed)
        record = _run_eval_episode(
            env=env,
            obs_dict=obs_dict,
            adapter=adapter,
            rlt_policy=rlt_policy,
            args=args,
            chunk_size=chunk_size,
            action_dim=action_dim,
            ep=ep,
            run_dir=run_dir,
            video_counts=video_counts,
        )
        # Keep the exact reset seed in the per-episode record so evaluations
        # can be paired across TD3 variants without reverse-engineering it
        # from the episode index.
        record["seed"] = reset_seed
        record["episode_torch_seed"] = episode_torch_seed
        record["policy_noise_seed"] = episode_policy_noise_seed
        records.append(record)
        with episode_metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        succ = sum(r["success"] for r in records)
        logger.info(
            "ep %d (init=%d): success=%s ctrl_steps=%d | running %d/%d = %.1f%%",
            ep,
            episode_idx,
            record["success"],
            record["control_steps"],
            succ,
            len(records),
            100.0 * succ / len(records),
        )

    successes = sum(r["success"] for r in records)
    total = len(records)
    # Average completion length and time over successful episodes only.
    succ_records = [r for r in records if r["success"]]

    def _avg(key: str) -> float:
        vals = [r[key] for r in succ_records]
        return float(np.mean(vals)) if vals else 0.0

    avg_success_control_steps = _avg("control_steps")
    avg_success_env_steps = _avg("env_steps")
    avg_success_wall_time_sec = _avg("wall_time_sec")
    control_steps_mean = float(np.mean([r["control_steps"] for r in records])) if records else 0.0
    errors = sum(r["error"] is not None for r in records)
    task_description = str(records[0]["task_description"]) if records else args.task_description
    summary = {
        "env_id": args.env_id,
        "task_description": task_description,
        "config_name": args.base_policy_config,
        "base_policy_config": args.base_policy_config,
        "base_policy_checkpoint": args.base_policy_dir,
        "policy_mode": args.policy_mode,
        "checkpoint": args.checkpoint,
        "td3_checkpoint": args.checkpoint,
        "episodes": total,
        "num_episodes": total,
        "successes": successes,
        "success_rate": float(successes / total) if total else 0.0,
        "seed_start": args.seed if total else None,
        "seed_end": args.seed + total - 1 if total else None,
        "errors": errors,
        "control_steps_mean": control_steps_mean,
        "success_control_steps_mean": avg_success_control_steps,
        "avg_success_control_steps": avg_success_control_steps,
        "avg_success_env_steps": avg_success_env_steps,
        "avg_success_wall_time_sec": avg_success_wall_time_sec,
        "td3_activation_mode": args.td3_activation_mode,
        "td3_handoff_distance_threshold": args.td3_handoff_distance_threshold,
        "td3_distance_require_grasp": args.td3_distance_require_grasp,
        "td3_lift_height_threshold": args.td3_lift_height_threshold,
        "td3_lift_require_grasp": args.td3_lift_require_grasp,
        "td3_rlinf_actor_x_min": args.td3_rlinf_actor_x_min,
        "td3_rlinf_actor_yz_margin": args.td3_rlinf_actor_yz_margin,
        "td3_rlinf_require_grasp": args.td3_rlinf_require_grasp,
        "td3_mouth_gap_threshold": args.td3_mouth_gap_threshold,
        "td3_charger_angle_threshold": args.td3_charger_angle_threshold,
        "td3_charger_pose_lateral_threshold": args.td3_charger_pose_lateral_threshold,
        "td3_charger_fallback_distance_threshold": args.td3_charger_fallback_distance_threshold,
        "td3_charger_fallback_angle_threshold": args.td3_charger_fallback_angle_threshold,
        "td3_charger_fallback_pose_lateral_threshold": (args.td3_charger_fallback_pose_lateral_threshold),
        "td3_mouth_yz_margin": args.td3_mouth_yz_margin,
        "td3_mouth_require_grasp": args.td3_mouth_require_grasp,
        "max_td3_steps_after_handoff": args.max_td3_steps_after_handoff,
        "rollout_exploration": args.rollout_exploration,
        "policy_noise_seed": args.policy_noise_seed,
        "seed_torch": args.seed_torch,
        "episode_keyed_torch_seed": args.episode_keyed_torch_seed,
        "sim_freq": int(args.sim_freq),
        "control_freq": int(args.control_freq),
        "charger_clearance": args.charger_clearance,
        "rl_state_norm": adapter.rl_state_norm_summary,
        "representation_source_mode": args.representation_source_mode,
        "rl_state_source": args.rl_state_source,
        "video_counts": video_counts,
        "records": records,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(
        "DONE [%s] %s: success_rate=%.3f (%d/%d) | avg_success_len=%.1f control_steps "
        "(%.1f env_steps, %.2fs). Summary: %s",
        args.policy_mode,
        args.env_id,
        summary["success_rate"],
        successes,
        total,
        avg_success_control_steps,
        avg_success_env_steps,
        avg_success_wall_time_sec,
        summary_path,
    )
    env.close()


def _charger_pose_activation_gate(
    env: _maniskill_env.ManiSkillEnv,
    args: Args,
) -> dict[str, float] | None:
    fallback_enabled = args.td3_charger_fallback_distance_threshold > 0
    return _charger_handoff.charger_pose_staged_gate(
        env,
        max_distance=args.td3_handoff_distance_threshold,
        max_angle_rad=args.td3_charger_angle_threshold,
        max_lateral=(args.td3_charger_pose_lateral_threshold if args.td3_charger_pose_lateral_threshold > 0 else None),
        fallback_max_distance=(args.td3_charger_fallback_distance_threshold if fallback_enabled else None),
        fallback_max_angle_rad=(args.td3_charger_fallback_angle_threshold if fallback_enabled else None),
        fallback_max_lateral=(
            args.td3_charger_fallback_pose_lateral_threshold
            if fallback_enabled and args.td3_charger_fallback_pose_lateral_threshold > 0
            else None
        ),
    )


def _distance_activation_ready(
    env: _maniskill_env.ManiSkillEnv,
    args: Args,
    distance: float | None,
) -> bool:
    if distance is None or distance > args.td3_handoff_distance_threshold:
        return False
    if args.td3_distance_require_grasp and env.object_grasped() is not True:
        return False
    return True


def _lift_height_activation_ready(env: _maniskill_env.ManiSkillEnv, args: Args) -> bool:
    lift_height = env.object_lift_height()
    if lift_height is None or lift_height < args.td3_lift_height_threshold:
        return False
    return not args.td3_lift_require_grasp or env.object_grasped() is True


def _run_eval_episode(
    *,
    env: _maniskill_env.ManiSkillEnv,
    obs_dict: dict,
    adapter: _openpi_adapter.RLTBaseAdapter,
    rlt_policy: _rlt_policy.RLTPolicy | None,
    args: Args,
    chunk_size: int,
    action_dim: int,
    ep: int,
    run_dir: pathlib.Path,
    video_counts: dict[str, int],
) -> dict[str, Any]:
    if args.pooling in (*_token_subset.DYNAMIC_MODES, *_full_subset.MODES):
        adapter.reset_dynamic_readout(args.seed_torch, ep, evaluation=True)
    elif args.pooling in _token_subset.TEMPORAL_MODES:
        adapter.reset_readout_history()
    success = False
    episode_ended = False
    error_msg: str | None = None
    frames: list[np.ndarray] = [_episode_video_frame(obs_dict, args.video_layout)]
    start_time = time.perf_counter()
    current_obs = obs_dict
    chunks = 0
    vla_control_steps = 0
    td3_control_steps = 0

    td3_active = args.policy_mode == "td3" and args.td3_activation_mode == "immediate"
    td3_step_actual: int | None = 0 if td3_active else None
    close_region_step: int | None = 0 if td3_active else None
    close_region_distance: float | None = None
    mouth_gap_actual: float | None = None
    charger_pose_actual: dict[str, float] | None = None
    charger_mouth_actual: dict[str, float] | None = None
    lift_upright_actual: dict[str, Any] | None = None
    lift_upright_candidate: dict[str, Any] | None = None
    initial_object_goal_distance = env.peg_hole_distance()
    minimum_object_goal_distance = initial_object_goal_distance
    final_object_goal_distance = initial_object_goal_distance
    ever_object_grasped = env.object_grasped() is True
    distance_gate_reached = _distance_activation_ready(env, args, initial_object_goal_distance)
    step_metrics: list[dict[str, Any]] = []
    if args.save_step_metrics:
        step_metrics.append(
            {
                "control_step": 0,
                "time_sec": 0.0,
                "object_goal_distance": initial_object_goal_distance,
                "object_lift_height": env.object_lift_height(),
                "object_grasped": env.object_grasped(),
                "gripper_action": None,
            }
        )

    while not env.done and not env.timeout():
        try:
            if args.policy_mode == "td3":
                assert rlt_policy is not None
                decision = rlt_policy.infer_chunk(
                    current_obs,
                    exploration=args.rollout_exploration,
                    representation_override=_privileged_pose_representation(env, args.rl_state_source),
                )
                if not td3_active and args.td3_activation_mode == "distance":
                    distance = env.peg_hole_distance()
                    if _distance_activation_ready(env, args, distance):
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = float(distance)
                        logger.info(
                            "ep %d TD3 handoff at step=%d distance=%.4f",
                            ep,
                            env.control_steps,
                            close_region_distance,
                        )
                elif not td3_active and args.td3_activation_mode == "lift_height":
                    if _lift_height_activation_ready(env, args):
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = env.peg_hole_distance()
                        logger.info(
                            "ep %d TD3 lift-height handoff at step=%d lift=%.4f",
                            ep,
                            env.control_steps,
                            env.object_lift_height(),
                        )
                elif not td3_active and args.td3_activation_mode == "lift_upright":
                    gate = _lift_stable_handoff.ready(env, args, evaluation=True)
                    if gate is not None:
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = env.peg_hole_distance()
                        lift_upright_actual = gate
                elif not td3_active and args.td3_activation_mode == "rlinf":
                    rlinf_gate = _rlinf_actor_gate(env, args)
                    if rlinf_gate is not None:
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = env.peg_hole_distance()
                        logger.info(
                            "ep %d TD3 RLinf handoff at step=%d x=%.4f abs_y=%.4f abs_z=%.4f radius=%.4f",
                            ep,
                            env.control_steps,
                            rlinf_gate[0],
                            rlinf_gate[1],
                            rlinf_gate[2],
                            rlinf_gate[3],
                        )
                elif not td3_active and args.td3_activation_mode == "mouth_gap":
                    charger_mouth_gate = (
                        _charger_handoff.charger_mouth_gap_gate(
                            env,
                            max_gap=args.td3_mouth_gap_threshold,
                            max_lateral=args.td3_charger_mouth_lateral_threshold,
                            require_grasp=args.td3_mouth_require_grasp,
                        )
                        if env.env_id == "PlugCharger-v1"
                        else None
                    )
                    mouth_gate = None if env.env_id == "PlugCharger-v1" else _mouth_gap_actor_gate(env, args)
                    if charger_mouth_gate is not None:
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = env.peg_hole_distance()
                        mouth_gap_actual = float(charger_mouth_gate["mouth_gap"])
                        charger_mouth_actual = charger_mouth_gate
                        logger.info(
                            "ep %d TD3 charger mouth-gap handoff at step=%d metrics=%s",
                            ep,
                            env.control_steps,
                            charger_mouth_gate,
                        )
                    if mouth_gate is not None:
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = env.peg_hole_distance()
                        mouth_gap_actual = float(mouth_gate[0])
                        logger.info(
                            "ep %d TD3 mouth-gap handoff at step=%d gap=%.4f "
                            "tip_x=%.4f half_length=%.4f abs_y=%.4f abs_z=%.4f radius=%.4f",
                            ep,
                            env.control_steps,
                            mouth_gate[0],
                            mouth_gate[1],
                            mouth_gate[2],
                            mouth_gate[3],
                            mouth_gate[4],
                            mouth_gate[5],
                        )
                if not td3_active and args.td3_activation_mode == "charger_pose":
                    pose_gate = _charger_pose_activation_gate(env, args)
                    if pose_gate is not None:
                        td3_active = True
                        td3_step_actual = close_region_step = int(env.control_steps)
                        close_region_distance = pose_gate["distance"]
                        charger_pose_actual = pose_gate
                        logger.info("ep %d charger-pose handoff step=%d metrics=%s", ep, env.control_steps, pose_gate)
                if (
                    td3_active
                    and args.max_td3_steps_after_handoff > 0
                    and td3_step_actual is not None
                    and env.control_steps - td3_step_actual >= args.max_td3_steps_after_handoff
                ):
                    logger.info(
                        "ep %d stopping after TD3 budget=%d steps",
                        ep,
                        args.max_td3_steps_after_handoff,
                    )
                    break
                use_td3_actor = td3_active or args.td3_activation_mode == "immediate"
                chunk_action = decision.action if use_td3_actor else decision.reference_action
            else:
                ref_step = adapter.infer_reference(current_obs)
                chunk_action = ref_step.reference_action[:chunk_size, :action_dim]
                use_td3_actor = False
            chunks += 1

            for step_in_chunk in range(chunk_size):
                env_action = np.clip(chunk_action[step_in_chunk], args.action_low, args.action_high)
                current_obs, _reward, done_flag, step_info = env.step(env_action)
                frames.append(_episode_video_frame(current_obs, args.video_layout))
                final_object_goal_distance = env.peg_hole_distance()
                # Reference-only gate audit must not interrupt/re-infer Base chunks.
                if args.td3_activation_mode == "lift_upright" and args.policy_mode == "reference":
                    if lift_upright_candidate is None:
                        lift_upright_candidate = _lift_stable_handoff.ready(env, args, evaluation=True)
                if args.save_step_metrics:
                    step_metrics.append(
                        {
                            "control_step": int(env.control_steps),
                            "time_sec": float(env.control_steps / args.control_freq),
                            "object_goal_distance": final_object_goal_distance,
                            "object_lift_height": env.object_lift_height(),
                            "object_grasped": env.object_grasped(),
                            "gripper_action": float(env_action[-1]),
                        }
                    )
                if final_object_goal_distance is not None:
                    minimum_object_goal_distance = (
                        final_object_goal_distance
                        if minimum_object_goal_distance is None
                        else min(minimum_object_goal_distance, final_object_goal_distance)
                    )
                    distance_gate_reached = distance_gate_reached or _distance_activation_ready(
                        env, args, final_object_goal_distance
                    )
                ever_object_grasped = ever_object_grasped or env.object_grasped() is True
                if args.policy_mode == "td3" and use_td3_actor:
                    td3_control_steps += 1
                else:
                    vla_control_steps += 1
                # The wrapper's done_flag means success, while a native
                # terminated flag may also mean failure. Respect both episode
                # boundaries without counting native failure as success.
                episode_ended = bool(
                    done_flag
                    or step_info.get("terminated", False)
                    or step_info.get("truncated", False)
                    or env.timeout()
                )
                if episode_ended:
                    success = bool(done_flag)
                    break
                if (
                    args.policy_mode == "td3"
                    and not use_td3_actor
                    and not td3_active
                    and args.td3_activation_mode == "lift_height"
                    and _lift_height_activation_ready(env, args)
                ):
                    td3_active = True
                    td3_step_actual = int(env.control_steps)
                    close_region_step = int(env.control_steps)
                    close_region_distance = env.peg_hole_distance()
                    logger.info(
                        "ep %d Stack TD3 lift-height handoff at step=%d lift=%.4f",
                        ep,
                        env.control_steps,
                        env.object_lift_height(),
                    )
                    break
                if (
                    args.policy_mode == "td3"
                    and not use_td3_actor
                    and not td3_active
                    and args.td3_activation_mode == "lift_upright"
                ):
                    gate = _lift_stable_handoff.ready(env, args, evaluation=True)
                    if gate is not None:
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = env.peg_hole_distance()
                        lift_upright_actual = gate
                        logger.info("ep %d Lift upright handoff: %s", ep, gate)
                        break
                # Match online training exactly: a mouth-gap crossing interrupts
                # the remaining pre-handoff VLA chunk, and the next outer loop
                # infers a fresh TD3 chunk from the crossing state.
                if (
                    args.policy_mode == "td3"
                    and not use_td3_actor
                    and not td3_active
                    and args.td3_activation_mode == "mouth_gap"
                ):
                    charger_mouth_gate = (
                        _charger_handoff.charger_mouth_gap_gate(
                            env,
                            max_gap=args.td3_mouth_gap_threshold,
                            max_lateral=args.td3_charger_mouth_lateral_threshold,
                            require_grasp=args.td3_mouth_require_grasp,
                        )
                        if env.env_id == "PlugCharger-v1"
                        else None
                    )
                    mouth_gate = None if env.env_id == "PlugCharger-v1" else _mouth_gap_actor_gate(env, args)
                    if charger_mouth_gate is not None:
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = env.peg_hole_distance()
                        mouth_gap_actual = float(charger_mouth_gate["mouth_gap"])
                        charger_mouth_actual = charger_mouth_gate
                        logger.info(
                            "ep %d TD3 charger mouth-gap handoff at step=%d metrics=%s",
                            ep,
                            env.control_steps,
                            charger_mouth_gate,
                        )
                        break
                    if mouth_gate is not None:
                        td3_active = True
                        td3_step_actual = int(env.control_steps)
                        close_region_step = int(env.control_steps)
                        close_region_distance = env.peg_hole_distance()
                        mouth_gap_actual = float(mouth_gate[0])
                        logger.info(
                            "ep %d TD3 mouth-gap handoff at step=%d gap=%.4f "
                            "tip_x=%.4f half_length=%.4f abs_y=%.4f abs_z=%.4f radius=%.4f",
                            ep,
                            env.control_steps,
                            mouth_gate[0],
                            mouth_gate[1],
                            mouth_gate[2],
                            mouth_gate[3],
                            mouth_gate[4],
                            mouth_gate[5],
                        )
                        break
                if (
                    args.policy_mode == "td3"
                    and not use_td3_actor
                    and not td3_active
                    and args.td3_activation_mode == "charger_pose"
                ):
                    pose_gate = _charger_pose_activation_gate(env, args)
                    if pose_gate is not None:
                        td3_active = True
                        td3_step_actual = close_region_step = int(env.control_steps)
                        close_region_distance = pose_gate["distance"]
                        charger_pose_actual = pose_gate
                        logger.info("ep %d charger-pose handoff step=%d metrics=%s", ep, env.control_steps, pose_gate)
                        break
            if episode_ended:
                break
        except Exception as exc:
            error_msg = str(exc)
            logger.exception("ep %d caught exception: %s", ep, exc)
            break

    wall_time = time.perf_counter() - start_time

    step_metrics_path: pathlib.Path | None = None
    if args.save_step_metrics:
        step_metrics_path = run_dir / "step_metrics" / f"ep{ep:05d}.jsonl"
        step_metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with step_metrics_path.open("w", encoding="utf-8") as f:
            for row in step_metrics:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    video_path: pathlib.Path | None = None
    outcome = "success" if success else "failure"
    if _should_save_episode_video(args, video_counts, outcome, ep) and frames:
        suffix = "success" if success else "failure"
        stem = f"ep{ep:05d}_{args.env_id}_{args.policy_mode}_{args.td3_activation_mode}_{suffix}"
        try:
            video_path = _maniskill_env.save_episode_video(frames, run_dir / "videos", stem, fps=10)
            video_counts[outcome] += 1
        except Exception as exc:
            logger.warning("Failed to save video for ep %d: %s", ep, exc)
            video_path = None

    return {
        "env_id": args.env_id,
        "task_description": env.task_description,
        "episode_idx": ep,
        "success": bool(success),
        "wall_time_sec": float(wall_time),
        "env_steps": int(env.env_steps),
        "control_steps": int(env.control_steps),
        "chunks": int(chunks),
        "td3_activation_mode": args.td3_activation_mode,
        "td3_handoff_step": td3_step_actual,
        "td3_handoff_distance": close_region_distance,
        "td3_handoff_mouth_gap": mouth_gap_actual,
        "td3_handoff_charger_pose": charger_pose_actual,
        "td3_handoff_charger_mouth": charger_mouth_actual,
        "td3_handoff_lift_upright": lift_upright_actual,
        "lift_upright_reference_candidate": lift_upright_candidate,
        "initial_object_goal_distance": initial_object_goal_distance,
        "minimum_object_goal_distance": minimum_object_goal_distance,
        "final_object_goal_distance": final_object_goal_distance,
        "distance_gate_reached": bool(distance_gate_reached),
        "ever_object_grasped": bool(ever_object_grasped),
        "close_region_step": close_region_step,
        "vla_control_steps": int(vla_control_steps),
        "td3_control_steps": int(td3_control_steps),
        "video_path": str(video_path) if video_path is not None else None,
        "step_metrics_path": str(step_metrics_path) if step_metrics_path is not None else None,
        "error": error_msg,
    }


def _rlinf_actor_gate(env: _maniskill_env.ManiSkillEnv, args: Args) -> tuple[float, float, float, float] | None:
    """Return hole-frame x/|y|/|z|/radius when RLinf's Actor gate is ready."""

    geometry = env.peg_hole_geometry()
    if geometry is None or "hole_radius" not in geometry:
        return None
    if args.td3_rlinf_require_grasp and not env.rlinf_consecutive_grasped(min_steps=5):
        return None
    hole_mat = np.asarray(geometry["hole_mat"], dtype=np.float64)
    peg_head_pos = np.asarray(geometry["peg_head_pos"], dtype=np.float64)
    peg_head_at_hole = hole_mat[:3, :3].T @ (peg_head_pos - hole_mat[:3, 3])
    hole_x = float(peg_head_at_hole[0])
    abs_y = abs(float(peg_head_at_hole[1]))
    abs_z = abs(float(peg_head_at_hole[2]))
    hole_radius = float(np.asarray(geometry["hole_radius"]))
    if (
        hole_x < args.td3_rlinf_actor_x_min
        or abs_y > args.td3_rlinf_actor_yz_margin * hole_radius
        or abs_z > args.td3_rlinf_actor_yz_margin * hole_radius
    ):
        return None
    return hole_x, abs_y, abs_z, hole_radius


def _mouth_gap_actor_gate(
    env: _maniskill_env.ManiSkillEnv,
    args: Args,
) -> tuple[float, float, float, float, float, float] | None:
    """Return physical mouth gap and hole-frame geometry when the gate is ready."""

    geometry = env.peg_hole_geometry()
    if geometry is None or "hole_radius" not in geometry or "peg_half_length" not in geometry:
        return None
    if args.td3_mouth_require_grasp and not env.rlinf_consecutive_grasped(min_steps=5):
        return None
    hole_mat = np.asarray(geometry["hole_mat"], dtype=np.float64)
    peg_head_pos = np.asarray(geometry["peg_head_pos"], dtype=np.float64)
    peg_head_at_hole = hole_mat[:3, :3].T @ (peg_head_pos - hole_mat[:3, 3])
    hole_x = float(peg_head_at_hole[0])
    abs_y = abs(float(peg_head_at_hole[1]))
    abs_z = abs(float(peg_head_at_hole[2]))
    hole_radius = float(np.asarray(geometry["hole_radius"]))
    peg_half_length = float(np.asarray(geometry["peg_half_length"]))
    mouth_gap = -peg_half_length - hole_x
    if (
        mouth_gap > args.td3_mouth_gap_threshold
        or abs_y > args.td3_mouth_yz_margin * hole_radius
        or abs_z > args.td3_mouth_yz_margin * hole_radius
    ):
        return None
    return mouth_gap, hole_x, peg_half_length, abs_y, abs_z, hole_radius


def _should_save_episode_video(args: Args, video_counts: dict[str, int], outcome: str, ep: int) -> bool:
    quota_enabled = args.save_success_videos >= 0 or args.save_failure_videos >= 0
    if quota_enabled:
        limit = args.save_success_videos if outcome == "success" else args.save_failure_videos
        return limit > 0 and video_counts[outcome] < limit
    return args.save_video_every_n_episodes > 0 and (ep + 1) % args.save_video_every_n_episodes == 0


def _episode_video_frame(obs: dict[str, Any], layout: VideoLayout) -> np.ndarray:
    base = np.asarray(obs["observation/image"])
    wrist = np.asarray(obs["observation/wrist_image"])
    if layout == "base":
        return base
    if layout == "wrist":
        return wrist
    if base.shape[:2] != wrist.shape[:2]:
        raise ValueError(f"Expected base/wrist frames with same H/W, got {base.shape} and {wrist.shape}.")
    if layout == "all":
        side = obs.get("observation/side_image")
        if side is None:
            return np.concatenate([base, wrist], axis=1)
        side = np.asarray(side)
        if side.shape[:2] != base.shape[:2]:
            raise ValueError(f"Expected side frame H/W {base.shape[:2]}, got {side.shape}.")
        return np.concatenate([base, wrist, side], axis=1)
    return np.concatenate([base, wrist], axis=1)


def _resolve_device(spec: str) -> str:
    if spec.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("Requested %s but CUDA unavailable; using CPU.", spec)
        return "cpu"
    return spec


def _resolve_run_dir(out_dir: str) -> pathlib.Path:
    base = pathlib.Path(out_dir)
    run_dir = base / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


if __name__ == "__main__":
    tyro.cli(main)
