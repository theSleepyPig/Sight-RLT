"""Online TD3 training on ManiSkill with a frozen OpenPI reference policy.

Chunk-level training pipeline:

  obs_t -> frozen VLA reference + pooled embedding -> TD3 actor -> action chunk
  -> execute chunk -> store chunk transition -> TD3 updates
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import math
import pathlib
import time
from typing import Any, Literal

import h5py
from mani_skill.utils.geometry import rotation_conversions as _rotation_conversions
import numpy as np
from PIL import Image
from PIL import ImageDraw
import torch
import tqdm
import tyro

from openpi.rlt import action_ablation as _action_ablation
from openpi.rlt import attention_residual_ablation as _attention_residual_ablation
from openpi.rlt import charger_handoff as _charger_handoff
from openpi.rlt.checkpoint_schedule import should_save_episode, validate_schedule
from openpi.rlt import full_dynamic_subset as _full_subset
from openpi.rlt import image_token_subset as _token_subset
from openpi.rlt import lift_stable_handoff as _lift_stable_handoff
from openpi.rlt import maniskill_env as _maniskill_env
from openpi.rlt import openpi_adapter as _openpi_adapter
from openpi.rlt import replay_buffer as _replay_buffer
from openpi.rlt import rlt_policy as _rlt_policy
from openpi.rlt import sft_replay as _sft_replay
from openpi.rlt import td3 as _td3

logger = logging.getLogger("openpi.rlt.train_td3_maniskill")

VideoLayout = Literal["base", "wrist", "both", "all"]


@dataclasses.dataclass
class Args:
    # ---- VLA / checkpoint ----
    base_policy_config: str = "pi05_maniskill_lora_c1_100"
    base_policy_dir: str = "checkpoints/pi05_maniskill_lora_c1_100/pi05_maniskill_lora_c1_100_20260601_044026/16000"
    skip_norm_stats: bool = False

    # ---- RLT mode ----
    # A task-specific privileged-pose source replaces only TD3's representation
    # block with exact geometry; the frozen VLA still supplies a_ref.
    rl_state_source: Literal[
        "vla_embedding",
        "peg_privileged_pose",
        "charger_privileged_pose",
        "lift_privileged_state",
        "lift_privileged_pose",
    ] = "vla_embedding"
    embedding_mode: str = "direct_pool"
    pooling: str = "mean"
    # Zero pools the complete VLA prefix. A positive value pools only the
    # token block starting at direct_pool_token_start; image-only uses 768.
    direct_pool_token_limit: int = 0
    direct_pool_token_start: int = 0
    prefix_hidden_source: str = "final_norm"
    # Online alternative to fixed MeanPool. The frozen VLA still emits the
    # leading token grid; a Critic-supervised four-query cross-attention readout
    # replaces only the 2048-D representation part of the RL state.
    online_token_readout: bool = False
    token_readout_token_count: int = 768
    token_readout_num_queries: int = 4
    token_readout_hidden_dim: int = 512
    token_readout_num_heads: int = 8
    token_readout_ff_multiplier: int = 4
    token_readout_lr: float = 1e-4
    rl_token_ckpt: str = ""
    rl_token_device: str = ""
    # Image-only state control. The frozen encoder consumes base+wrist RGB and
    # replaces the VLA-derived readout while the VLA still supplies a_ref.
    image_encoder_name: str = ""
    image_encoder_source: str = ""
    image_encoder_device: str = ""
    image_encoder_dtype: str = "float32"
    image_encoder_local_files_only: bool = False
    # Fixed offline mean/std for [representation, proprio]. Mean-pool and AE
    # use separate feature stats but the same SFT proprio stats.
    rl_state_norm_path: str = ""

    # ---- ManiSkill env ----
    env_id: str = _maniskill_env.DEFAULT_ENV_ID
    obs_mode: str = _maniskill_env.DEFAULT_OBS_MODE
    control_mode: str = _maniskill_env.DEFAULT_CONTROL_MODE
    # Proprio layout: "ee" (default) or "joint" (C5 pd_joint_delta_pos). Must
    # match the VLA's SFT dataset state layout.
    state_mode: str = _maniskill_env.DEFAULT_STATE_MODE
    render_mode: str = _maniskill_env.DEFAULT_RENDER_MODE
    # ManiSkill reward mode.
    reward_mode: str = "sparse"
    task_description: str = ""
    num_episodes: int = 250
    warmup_episodes: int = 20
    # Optional intervention-specific warmup target. When positive, warmup does
    # not end until this many episodes have both used the expert and succeeded,
    # and the replay/actor are structurally ready. This counts useful expert
    # episodes rather than raw environment resets that may never reach the gate.
    warmup_min_intervention_successes: int = 0
    # Refuse to hand control to an untrained absolute-action actor. This checks
    # structural readiness only; the separate BC-copy eval remains the quality
    # gate before a formal run.
    require_warmup_ready: bool = True
    resize_size: int = 224
    seed: int = 7
    # Repeat a fixed block of reset seeds during a longer online run. Zero keeps
    # the historical behavior (episode i uses seed+i). For example, seed=7 and
    # seed_cycle_length=100 cycle exactly through reset seeds 7..106.
    seed_cycle_length: int = 0
    max_steps: int = 500
    # Optional explicit simulator/control rates. Zero keeps the task's native
    # defaults. Recovery datasets should pin both so online rollouts have the
    # same action duration as Base training and evaluation.
    sim_freq: int = 0
    control_freq: int = 0
    # Optional PlugCharger single-side physical clearance in metres. None keeps
    # ManiSkill's native 0.5 mm geometry; versioned 1 mm experiments must set it
    # explicitly so online training cannot silently drift from Base evaluation.
    charger_clearance: float | None = None
    charger_socket_yaw_half_range_deg: float | None = None
    # Fixed-horizon task failures are episode boundaries by default. Set true
    # only for a continuing-task formulation where timeout states may bootstrap.
    bootstrap_on_timeout: bool = False
    critical_state_dir: str = ""

    # ---- Action / chunk ----
    chunk_size: int = 5
    action_dim: int = 7
    action_low: float = -1.0
    action_high: float = 1.0
    discount_gamma: float = 0.99
    # Legacy ManiSkill runs reconstruct a short terminal chunk by repeating its
    # final executed action. Public-benchmark runs can instead retain the full
    # policy/VLA chunk that was selected at the chunk boundary. This affects
    # replay only; execution still stops immediately on termination.
    store_planned_action_chunk: bool = False

    # ---- Critical-phase handoff ----
    # If enabled, the frozen VLA runs the early phase. TD3 only takes over once
    # the configured critical-region gate is reached, and replay/update only
    # happens after that switch. ``rlinf`` matches WidePeg evaluation's
    # box-center-relative hole-frame gate. ``mouth_gap`` instead measures the
    # signed axial distance from the object tip to the physical near mouth
    # plane. For CenteredPeg it compensates for the randomized 8.5--12.5 cm
    # box half-depth; for Charger it uses the midpoint of the two prong tips and
    # the rectangular hole's separate y/z half-extents.
    handoff_enabled: bool = False
    handoff_mode: Literal["step", "distance", "lift_height", "lift_upright", "rlinf", "mouth_gap", "charger_pose"] = (
        "distance"
    )
    handoff_lift_upright_angle_deg: float = 10.0
    handoff_lift_upright_min_clearance: float = 0.04
    handoff_lift_upright_hold_steps: int = 3
    handoff_lift_upright_max_goal_xy_distance: float = 0.0  # Optional near-pedestal gate; zero disables.
    handoff_step: int = 0
    handoff_distance_threshold: float = 0.12
    # Require the manipulated object to be grasped only when a distance gate
    # first activates. The handoff remains latched afterwards so the actor can
    # release the object as part of task completion.
    handoff_distance_require_grasp: bool = False
    handoff_lift_height_threshold: float = 0.09
    handoff_lift_require_grasp: bool = True
    # Opt-in charger_pose: full object-to-goal rotation, not grasp contact angle.
    handoff_charger_angle_threshold: float = 0.05  # radians (~2.9 degrees)
    # Optional per-axis |y|/|z| charger-origin limit in the receptacle goal
    # frame. Zero preserves the historical pose gate with no lateral limit.
    handoff_charger_pose_lateral_threshold: float = 0.0
    # Optional closer fallback for charger_pose. A positive distance enables
    # the second stage; zero preserves the historical single-stage gate.
    handoff_charger_fallback_distance_threshold: float = 0.0
    handoff_charger_fallback_angle_threshold: float = 0.0
    handoff_charger_fallback_pose_lateral_threshold: float = 0.0
    handoff_mouth_gap_threshold: float = 0.03
    handoff_mouth_yz_margin: float = 1.5
    handoff_mouth_require_grasp: bool = True
    # Charger-only absolute per-axis approach-region threshold. This is not the
    # physical socket clearance; 35 mm matches CenteredPeg's mean mouth gate.
    handoff_charger_mouth_lateral_threshold: float = 0.035
    # Replay demos do not store ManiSkill's exact box_hole_pose in rgb mode.
    # For demo-mix episodes we fall back to peg/box actor-center distance.
    demo_handoff_distance_threshold: float = 0.22
    # Optional cap after handoff. 0 means train until success or env timeout.
    max_rl_steps_after_handoff: int = 0

    # ---- Replay / TD3 ----
    replay_capacity: int = 100_000
    batch_size: int = 256
    # Zero keeps historical chunk-boundary replay. A positive value builds
    # overlapping online windows from the raw post-handoff low-level trace at
    # episode end: (s_t, a[t:t+C], s[t+C]) for t=0,stride,2*stride,... .
    # This is separate from demo_stride, which only subsamples offline demos.
    online_replay_stride: int = 0
    # Replay sampling. "uniform" = legacy iid; "stratified" uses warmup/recent/
    # success pools; "source_stratified" uses mplib/td3/success pools;
    # "outcome_balanced" draws half of every batch from all transitions in
    # successful episodes and half from all transitions in failed episodes.
    sample_strategy: Literal["uniform", "stratified", "source_stratified", "outcome_balanced"] = "uniform"
    warmup_demo_ratio: float = 0.3
    recent_online_ratio: float = 0.4
    success_ratio: float = 0.2
    # Dedicated batch share for the policy's OWN successful insertions
    # (source=td3 & reward>0). 0.0 -> disabled (legacy behavior). Use with
    # intervention_handback to give TD3 self-successes a credit-assignment anchor.
    td3_success_ratio: float = 0.0
    # Used only by source_stratified replay. The remaining fraction after
    # mplib/td3/success is sampled uniformly from the whole buffer.
    source_mplib_ratio: float = 0.5
    # Dedicated source_stratified share for actor-executed chunks.
    source_td3_ratio: float = 0.2
    # Recent window used only by the legacy "stratified" strategy.
    recent_episode_window: int = 20
    # Pipeline-1/openpi-RLT counts gradient updates per replay insertion cycle:
    # one stored action chunk -> this many TD3 updates, independent of how many
    # low-level actions were actually executed inside the chunk.
    updates_per_chunk: int = 5
    # Episode-atomic alternative used to separate update timing from the number
    # of retained chunks. A positive value disables per-chunk updates: all
    # retained transitions are inserted first, then exactly this many updates
    # run once at the end of each valid episode (after replay reaches one batch).
    updates_per_episode: int = 0
    # Deprecated compatibility path for historical launchers. A positive value
    # restores the old `value * executed_steps` behavior; zero selects the
    # `updates_per_chunk` definition above.
    updates_per_env_step: int = 0
    # openpi-RLT `warmup_post_collect_updates`: once the warmup episodes have
    # collected demo/mplib data (and before online rollouts), run this many
    # concentrated TD3 updates on the (frozen) replay buffer to pre-train the
    # critic + BC on clean expert insertions. 0 -> disabled (legacy edge-to-edge).
    warmup_post_collect_updates: int = 0
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    # BC coefficients for warmup and online actor updates.
    warmup_bc_beta: float = 100.0
    bc_beta: float = 50.0
    bc_target_mode: Literal["reference", "action"] = "reference"
    reference_dropout: float = 0.5
    # ``absolute`` predicts an action; ``residual`` predicts a bounded
    # correction around the frozen VLA reference.
    actor_output_mode: Literal["absolute", "residual"] = "absolute"
    # Per-component correction bound in normalized action space for residual
    # mode. The residual output head is zero-initialized, so the initial policy
    # exactly reproduces the VLA reference.
    residual_scale: float = 0.1
    # ``all`` preserves historical BC on every replay sample.
    # ``trusted_success`` enables Actor BC only for observed successful
    # expert/autonomous *executed actions*; failures still train the critic.
    # ``success_vla`` is the autonomous V68 route: warmup remains standard
    # all-sample VLA BC, while online successes keep VLA-reference BC and
    # online failures are Actor-Q-only (the critic still trains on both).
    actor_bc_filter_mode: Literal["all", "trusted_success", "success_vla"] = "all"
    # Hold autonomous online transitions until the terminal outcome, then add
    # the whole episode in original order. This is independently switchable so
    # an all-sample-BC control can exactly match success_vla's update timing.
    # Warmup remains the historical per-chunk update path.
    defer_autonomous_replay_until_episode_end: bool = False
    # Weak ||a_actor-a_vla||^2 protection on samples masked out of Actor BC.
    # For a residual Actor this is exactly ||delta||^2.
    residual_anchor_weight: float = 0.0
    # openpi-RLT step-to-step delta penalty. Zero disables it.
    delta_weight: float = 0.0
    # Leading action dims for the delta penalty. -1 -> action_dim - 1 (drop gripper).
    delta_dims: int = -1
    # Apply the same trusted-success sample mask to target-delta imitation as
    # Actor BC. False preserves the historical all-sample delta objective.
    delta_mask_with_actor_bc: bool = False
    # Gaussian actor; False selects a deterministic actor with exploration noise.
    stochastic_actor: bool = True
    # Evaluate the actor Q objective at the mean action instead of a sample.
    actor_q_use_mean_action: bool = False
    log_std_init: float = _td3.FIXED_ACTOR_LOG_STD
    # Clamp range for the stochastic actor log standard deviation.
    log_std_min: float = _td3.FIXED_ACTOR_LOG_STD
    log_std_max: float = _td3.FIXED_ACTOR_LOG_STD
    # Learn the Gaussian standard deviation rather than keeping it fixed.
    learnable_std: bool = False
    # Execute the actor mean without rollout noise; update-time noise is unchanged.
    execution_deterministic: bool = False
    # Normalize the actor Q term by its batch-mean magnitude.
    actor_q_normalize: bool = False
    # Scale of the normalized actor Q term.
    actor_bc_alpha: float = 1.0
    # 1.0 = historical TD3 actor objective; 0.0 = BC+delta actor control while
    # retaining critic training and Q diagnostics.
    actor_q_weight: float = 1.0
    # Every N TD3 updates, measure separate Actor gradients from -Q, BC, and
    # delta. 0 disables the extra autograd passes.
    actor_grad_diagnostics_every: int = 0
    # Clamp critic TD targets to the configured bounds.
    q_target_clip: bool = True
    q_target_min: float = 0.0
    q_target_max: float = 1.0
    target_noise_std: float = 0.2
    target_noise_clip: float = 0.5
    # External exploration noise for the deterministic actor.
    exploration_noise_std: float = _td3.FIXED_ACTOR_STD
    policy_delay: int = 2
    tau: float = 0.005
    hidden_dim: int = 256
    first_hidden_dim: int = 0
    num_hidden_layers: int = 2
    # Linear->LayerNorm->GELU per hidden layer (openpi-RLT style) when True;
    # legacy Linear->ReLU when False. Changes net shape -> old ckpts incompatible.
    use_layernorm: bool = True
    # Opt-in matched multimodal adapter. Default False preserves the historical
    # direct-concat Actor/Critic exactly. When enabled, representation, proprio,
    # using the Yyshadow openpi-RLT adapters before the existing MLP:
    # z -> Linear/LN; proprio and action/reference -> Linear/LN/Tanh.
    # representation_dim is probed at runtime from the adapter.
    use_modality_projectors: bool = False
    representation_proj_dim: int = 256
    representation_num_views: int = 1
    proprio_proj_dim: int = 64
    action_proj_dim: int = 256
    # For concat([source_1, source_2]) representations: independently map each
    # source to representation_proj_dim with Linear/LN/GELU. concat_mlp maps
    # the concatenated features back to representation_proj_dim;
    # projected_concat keeps both projected channels for the downstream MLP.
    use_dual_representation_fusion: bool = False
    representation_fusion_split_dim: int = 0
    representation_fusion_mode: _td3.RepresentationFusionMode = "concat_mlp"
    use_dual_tower_late_fusion: bool = False
    use_dual_tower_second_layer_fusion: bool = False
    representation_source_dropout_probability: float = 0.0
    representation_source_mode: _td3.RepresentationSourceMode = "both"
    actor_representation_source_mode: _td3.RepresentationSourceMode = "both"
    critic_representation_source_mode: _td3.RepresentationSourceMode = "both"

    # ---- Demo / human-intervention preload ----
    # Preload successful motion-planning replay chunks as if they were human
    # intervention transitions. This gives the critic positive terminal examples
    # before online exploration starts.
    demo_h5_path: str = ""
    demo_preload_transitions: int = 0
    demo_tail_steps: int = 100
    demo_stride: int = 5
    demo_success_reward: float = 1.0
    # Preload D1-style base-VLA offline chunks saved as ep_*.npz by
    # collect_offline_transitions_maniskill.py. These arrays already contain
    # state/action/reward/next_state and are intended for direct_pool/meanpool
    # TD3 warm-starts before pure online exploration.
    offline_npz_dir: str = ""
    offline_preload_transitions: int = 0  # 0 = load all matching transitions
    offline_success_only: bool = False
    offline_close_region_only: bool = False
    # Matched V539 ablation: all 400 SFT post-mouth-gate suffixes, encoded
    # separately so preload never consumes the online policy's random stream.
    sft_npz_dir: str = ""
    # If >0, every N training episodes is a full demonstration episode loaded
    # from `demo_h5_path` instead of an online env rollout. Example: 5 means
    # episodes 0,5,10,... are complete human/demo episodes, while the other
    # four episodes in each block are online rollouts.
    demo_mix_every_n_episodes: int = 0

    # ---- Online scripted intervention ----
    # Let the frozen VLA try first. Once it reaches the near-hole region, switch
    # to TD3 for a grace window. If the task is still not solved, execute a
    # simple geometry controller as human-intervention data in the same
    # pd_ee_delta_pose action space used by the VLA/TD3 policy.
    intervention_enabled: bool = False
    intervention_distance_threshold: float = 0.12
    # Critical-region gate for switching the frozen VLA -> TD3:
    #   "distance": legacy Euclidean peg-head/hole distance threshold.
    #   "rlinf":    RLinf's hole-frame x/yz gate, optionally requiring grasp.
    intervention_region_mode: Literal["distance", "rlinf"] = "distance"
    intervention_rlinf_actor_x_min: float = -0.16
    intervention_rlinf_actor_yz_margin: float = 1.5
    intervention_rlinf_require_grasp: bool = True
    # Trigger mode for switching VLA/TD3 -> mplib intervention:
    #   "fixed":      switch exactly when steps_in_region >= grace (grace=0 means
    #                 mplib takes over the instant we enter the close region, so
    #                 the buffer collects pure mplib insertion demos). Used by the
    #                 grace curriculum below.
    #   "corrective": legacy RLT-style rescue (TD3 keeps control until it stalls
    #                 or over-budgets); grace is then a MINIMUM attempt window.
    #   "rlinf_progress": reproduce RLinf's hole-frame stalled-progress test.
    #   "charger_progress": Charger-specific stalled-progress test using
    #                       goal-frame axial, prong-tip lateral, and angle error.
    intervention_trigger: Literal["fixed", "corrective", "rlinf_progress", "charger_progress"] = "fixed"
    # grace_steps is the (fixed-mode) TD3 attempt window before mplib takes over.
    intervention_grace_steps: int = 30
    # Override the grace window during warmup only. -1 keeps the regular grace.
    # Zero collects expert-only critical tails for a clean intervention seed.
    intervention_warmup_grace_steps: int = -1
    # Curriculum: grow the TD3 attempt window over episodes. Schedule is a
    # comma-separated list of "ep_start:grace" pairs; the grace used for an
    # episode is the value of the last pair whose ep_start <= ep_idx. When
    # disabled, intervention_grace_steps is used for every episode.
    intervention_grace_curriculum: bool = True
    intervention_grace_schedule: str = "0:0,60:20,100:40,140:50"
    # (corrective mode only) After the min window, rescue if the peg-hole
    # distance has not improved by >progress_eps for stall_patience control steps
    # (TD3 stuck) ...
    intervention_stall_patience: int = 40
    intervention_progress_eps: float = 0.005
    # ... or a hard cap on the TD3 attempt before mplib rescue (control steps).
    intervention_max_attempt_steps: int = 200
    # (rlinf_progress mode only) Exact defaults from RLinf's
    # maniskill_rlt_stage2_ac_mlp.yaml. Monitoring starts in a tighter insertion
    # region than the VLA->TD3 gate. Any x, yz, or combined-score improvement
    # resets the consecutive stalled-chunk count.
    intervention_rlinf_takeover_x_min: float = -0.10
    intervention_rlinf_takeover_yz_margin: float = 2.0
    intervention_rlinf_stuck_chunks: int = 3
    intervention_rlinf_min_x_progress: float = 0.003
    intervention_rlinf_min_yz_progress: float = 0.0015
    intervention_rlinf_min_score_progress: float = 0.002
    intervention_rlinf_progress_yz_weight: float = 1.0
    # (charger_progress only) Progress is a reduction in a goal-frame error
    # or their length-normalized combined score beyond the noise floors.
    # Four stalled chunk5 decisions correspond to V26's 20-control-step threshold.
    intervention_charger_stuck_chunks: int = 4
    intervention_charger_min_axial_progress: float = 0.001
    intervention_charger_min_tip_lateral_progress: float = 0.0002
    intervention_charger_min_angle_progress_deg: float = 0.25
    intervention_charger_min_score_progress: float = 0.001
    intervention_charger_angle_length: float = 0.016
    intervention_charger_max_distance: float = 0.040
    # Optional minimum TD3 attempt before stalled-progress alone may trigger a
    # rescue. Hard safety failures (lost grasp / distance regression) still
    # trigger immediately, and the global attempt cap remains authoritative.
    # Zero preserves the historical Charger-progress behavior.
    intervention_charger_min_attempt_steps: int = 0
    # B2 hand-back (DAgger-style). When True, an mplib rescue runs ONLY the
    # align/refine stages (stop_before_insert=True) and then hands control BACK
    # to the TD3 actor for the final insertion -- so the terminal reward of a
    # self-completed insertion is credited to the policy's own action (source=td3)
    # instead of mplib. Each episode hands back at most once; afterwards mplib
    # will not trigger again. Default False -> legacy (mplib inserts to the end).
    intervention_handback: bool = False
    # Hand-back starts at this episode; earlier episodes use mplib through insertion.
    # Zero enables hand-back from the first episode.
    intervention_handback_after_episode: int = 0
    # Counterfactual-safe replay: defer every intervention episode until its
    # outcome is known. On expert success, commit only source=mplib chunks; on
    # expert failure, discard the whole episode. Non-intervention episodes keep
    # their critical-region chunks, including genuine autonomous failures.
    intervention_censor_pre_takeover: bool = False
    # Outcome-aware alternative to discarding a rescued TD3 prefix:
    #   discard: legacy counterfactual censoring.
    #   vla_bc:  retain executed TD3 chunks as MC-zero failure data and keep
    #            V26-style Actor BC toward the frozen VLA reference.
    #   q_only:  retain the same MC-zero failure data with Actor BC disabled.
    # In both retained modes, the historical all-sample delta regularizer still
    # applies unless delta_mask_with_actor_bc=True.
    intervention_pre_takeover_failure_mode: Literal["discard", "vla_bc", "q_only"] = "discard"
    # Replace each executed action in a successful mplib suffix with its exact
    # discounted Monte-Carlo return and disable bootstrap for that sample. This
    # propagates the terminal success directly through the 25->17 mm bridge.
    intervention_success_mc_return: bool = False
    # Put every retained chunk from an observed successful episode in the
    # replay success sampling pool. This is sampling metadata only: rewards and
    # one-step TD targets remain unchanged. With counterfactual censoring, a
    # rescued episode still drops the pre-takeover Actor attempt and marks only
    # the retained successful MPLib suffix.
    intervention_success_all_chunks_in_success_pool: bool = False
    # For a failed fully autonomous probe, train every actually executed TD3
    # action against its observed episode return (zero) instead of allowing a
    # one-step optimistic bootstrap loop. This does NOT label untried actions.
    intervention_autonomous_failure_mc_zero: bool = False
    # After warmup, every Nth episode runs with the same TD3 gate and no expert rescue.
    # Zero disables probes; 5 selects every fifth episode.
    intervention_autonomous_every_n_episodes: int = 0
    # Optional piecewise autonomous fraction schedule. Each entry is
    # "ep_start:count/period"; e.g. "200:4/5" makes the first four episodes
    # in every five-episode block autonomous from ep_idx=200 onward. Before the
    # first scheduled entry, autonomous_every_n_episodes remains in effect.
    intervention_autonomous_schedule: str = ""
    # Cap the critical-region tail of an autonomous probe. Zero lets it run to
    # the environment horizon; a positive value creates a non-bootstrapping
    # failure boundary after this many control steps in the region.
    intervention_autonomous_max_steps: int = 0
    # BC anchor for the TD3 attempt segment (close region, before mplib kicks in):
    #   "vla":    regularize the actor toward the frozen VLA reference (default).
    #   "action": regularize the actor toward its own executed action.
    # Intervention (mplib) chunks always anchor to the mplib insertion action;
    # approach/warmup chunks always anchor to the VLA reference.
    td3_attempt_bc: Literal["vla", "action"] = "vla"
    intervention_max_steps: int = 300
    intervention_max_action: float = 0.15
    intervention_gain: float = 0.5
    intervention_rot_gain: float = 0.5
    intervention_max_rot_action: float = 0.12
    intervention_pre_insert_gap: float = 0.02  # free-space offset in front of hole face (MP uses ~0.01)
    intervention_align_pos_tolerance: float = 0.008
    # Hole radial clearance is only _clearance=0.003 m (peg radius vs hole
    # half-width = radius + 0.003). The peg physically enters only if its center
    # offset stays below that clearance, so the latch must require lateral well
    # under 0.003 (here ~half), leaving margin for drift while pushing in. The
    # original ManiSkill MP solver uses NO tolerance at all: it servos peg.pose
    # to goal_pose with a 3-step refinement loop down to sub-mm before inserting.
    # 0.15/0.012 were unchecked guesses (~5x/4x too loose vs the 0.003 geometry).
    intervention_align_angle_tolerance: float = 0.05  # ~2.9 deg; easily met in free space
    intervention_lateral_tolerance: float = 0.0025  # < _clearance (0.003); reachable in free space
    intervention_insert_depth: float = 0.05
    # Target peg-head depth (in the hole frame, +x points into the hole) the
    # latched insert drives to. Success needs depth >= -0.015, so a small
    # positive value guarantees margin once laterally centered.
    intervention_insert_goal_depth: float = 0.02
    intervention_gripper_action: float = -1.0
    # pd_ee_delta_pose (Panda) scaling: pos action in [-1,1] -> [-0.1,0.1] m;
    # rot action -> radians via *rot_lower (=-0.1), i.e. NEGATED. We invert that
    # mapping here so a positive desired rotation produces the right command.
    intervention_pos_action_scale: float = 0.1
    intervention_rot_action_scale: float = -0.1
    intervention_debug: bool = False
    intervention_debug_every: int = 5
    # ---- mplib intervention (true MP replica) ----
    # When enabled, intervention drives the arm in JOINT space with ManiSkill's
    # motion planner (mplib) instead of the ee-delta P-servo, faithfully
    # replicating the official MP solver's align+insert stages. This reaches the
    # sub-mm precision the ee-delta servo cannot (its ~4-5mm floor > 3mm hole
    # clearance), so the peg actually threads the hole.
    intervention_use_mplib: bool = True
    intervention_mp_pre_gap: float = 0.01  # free-space gap in front of hole face (MP uses 0.01)
    # Optional deterministic-per-episode uniform randomization of the MPLib
    # pre-insert gap. Both zero keeps intervention_mp_pre_gap fixed. When
    # enabled, the sampled gap changes only the pose/refine waypoint; MPLib
    # still executes its normal straight insert to the same success terminal.
    intervention_mp_pre_gap_min: float = 0.0
    intervention_mp_pre_gap_max: float = 0.0
    intervention_mp_insert_push: float = 0.05  # straight-in push past the insert pose (MP uses 0.05)
    intervention_mp_refine_iters: int = 3  # closed-loop alignment refinements (MP uses 3)
    intervention_mp_vel_limit: float = 0.75
    intervention_mp_acc_limit: float = 0.75
    # ---- Logging / output ----
    out_dir: str = "data/maniskill/runs/rlt_td3_meanpool"
    exact_run_dir: bool = False  # The launcher supplies the complete timestamped run path.
    save_video_every_n_episodes: int = 5
    video_layout: VideoLayout = "both"
    # "evaluation": save only the selected checkpoint_episodes.
    # "best_final": only keep checkpoints/td3_best.pt and td3_final.pt.
    # "final": only keep td3_final.pt.
    # "all": legacy behavior, save td3_epXXXXX.pt every checkpoint_every_n_episodes
    #        plus td3_best.pt and td3_final.pt.
    checkpoint_mode: Literal["evaluation", "best_final", "final", "all"] = "evaluation"
    checkpoint_episodes: tuple[int, ...] = (440, 460, 480, 500)
    checkpoint_every_n_episodes: int = 20

    # ---- Runtime ----
    td3_device: str = "cuda"
    seed_torch: int = 0


def _num_updates_for_stored_chunk(args: Args, *, executed_steps: int) -> int:
    """Return the update count for one replay insertion.

    Pipeline 1 uses the cycle-based count. The executed-step branch only keeps
    historical launchers reproducible while they migrate to the new argument.
    """
    if args.updates_per_episode > 0:
        return 0
    if args.updates_per_env_step > 0:
        return max(1, int(args.updates_per_env_step * max(1, executed_steps)))
    return max(1, int(args.updates_per_chunk))


def _replay_ready_size(args: Args) -> int:
    """Replay size required before updates start.

    Dense stride replay creates roughly ceil(C / stride) windows for the same
    C low-level steps that historically created one boundary transition. Scale
    the readiness threshold by that factor so dense U=1 starts after about the
    same physical data exposure as boundary U=5.
    """
    stride = int(getattr(args, "online_replay_stride", 0))
    if stride <= 0:
        return int(args.batch_size)
    density = math.ceil(int(args.chunk_size) / stride)
    return int(args.batch_size) * density


def _dense_window_ranges(
    num_steps: int,
    *,
    chunk_size: int,
    stride: int,
) -> list[tuple[int, int]]:
    """Return [start, stop) dense windows, including terminal partial windows."""
    if num_steps < 0:
        raise ValueError("num_steps must be non-negative.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if stride <= 0:
        raise ValueError("stride must be positive.")
    return [(start, min(start + chunk_size, num_steps)) for start in range(0, num_steps, stride)]


def _num_updates_after_episode(
    args: Args,
    *,
    replay_ready: bool,
    episode_error: bool,
) -> int:
    """Return the episode-atomic update block size, or zero in legacy mode."""
    if args.updates_per_episode <= 0 or not replay_ready or episode_error:
        return 0
    return int(args.updates_per_episode)


def main(args: Args) -> None:
    validate_schedule(args.checkpoint_mode, args.checkpoint_episodes, args.checkpoint_every_n_episodes, allow_best=True)
    from openpi.rlt.charger_kitmatched_env import socket_yaw_kwargs

    socket_kwargs = socket_yaw_kwargs(args.env_id, args.base_policy_config, args.charger_socket_yaw_half_range_deg)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    if args.prefix_hidden_source not in ("final_norm", "h17_input_norm"):
        raise ValueError("Unsupported prefix_hidden_source")
    if args.prefix_hidden_source == "h17_input_norm" and (
        args.embedding_mode not in ("direct_pool", "rl_token")
        or args.pooling != "mean"
        or (args.embedding_mode == "direct_pool" and bool(args.rl_token_ckpt))
        or (args.embedding_mode == "rl_token" and not args.rl_token_ckpt)
        or args.image_encoder_name
        or args.rl_state_norm_path
        or args.online_token_readout
        or args.offline_npz_dir
        or args.sft_npz_dir
        or args.rl_state_source != "vla_embedding"
    ):
        raise ValueError("h17_input_norm requires MeanPool or a matching frozen AE with freshly collected states")
    if args.updates_per_chunk <= 0:
        raise ValueError("updates_per_chunk must be positive.")
    if args.updates_per_episode < 0:
        raise ValueError("updates_per_episode must be non-negative.")
    if args.updates_per_env_step < 0:
        raise ValueError("updates_per_env_step must be non-negative.")
    if args.online_replay_stride < 0:
        raise ValueError("online_replay_stride must be non-negative.")
    if args.online_replay_stride > args.chunk_size:
        raise ValueError("online_replay_stride cannot exceed chunk_size.")
    if args.seed_cycle_length < 0:
        raise ValueError("seed_cycle_length must be non-negative.")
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
    if args.direct_pool_token_limit < 0:
        raise ValueError("direct_pool_token_limit must be non-negative.")
    if args.direct_pool_token_start < 0:
        raise ValueError("direct_pool_token_start must be non-negative.")
    if args.direct_pool_token_start and (
        args.embedding_mode != "direct_pool"
        or args.pooling != "mean"
        or args.direct_pool_token_limit <= 0
        or args.online_token_readout
        or args.rl_token_ckpt
        or args.image_encoder_name
        or args.rl_state_source != "vla_embedding"
    ):
        raise ValueError("direct_pool_token_start requires fixed direct_pool mean with a positive token limit.")
    if args.handoff_charger_pose_lateral_threshold < 0:
        raise ValueError("handoff_charger_pose_lateral_threshold must be non-negative.")
    if args.handoff_charger_fallback_distance_threshold < 0:
        raise ValueError("handoff_charger_fallback_distance_threshold must be non-negative.")
    if args.handoff_charger_fallback_angle_threshold < 0:
        raise ValueError("handoff_charger_fallback_angle_threshold must be non-negative.")
    if args.handoff_charger_fallback_pose_lateral_threshold < 0:
        raise ValueError("handoff_charger_fallback_pose_lateral_threshold must be non-negative.")
    if args.handoff_mouth_gap_threshold < 0:
        raise ValueError("handoff_mouth_gap_threshold must be non-negative.")
    if args.handoff_lift_height_threshold < 0:
        raise ValueError("handoff_lift_height_threshold must be non-negative.")
    if args.handoff_mouth_yz_margin <= 0:
        raise ValueError("handoff_mouth_yz_margin must be positive.")
    if args.handoff_distance_require_grasp and (not args.handoff_enabled or args.handoff_mode != "distance"):
        raise ValueError("handoff_distance_require_grasp requires an enabled distance handoff.")
    if args.handoff_mode == "lift_height" and (not args.handoff_enabled or args.env_id != "StackCube-v1"):
        raise ValueError("lift_height handoff requires enabled StackCube-v1 training.")
    if args.handoff_mode == "lift_upright":
        _lift_stable_handoff.validate_args(args)
    if args.handoff_mode == "mouth_gap" and args.env_id == "PlugCharger-v1":
        if args.intervention_enabled:
            raise ValueError("Charger mouth_gap requires scripted intervention to be disabled.")
        _charger_handoff.validate_mouth_gap_gate(
            max_gap=args.handoff_mouth_gap_threshold,
            max_lateral=args.handoff_charger_mouth_lateral_threshold,
        )
    if args.handoff_mode == "charger_pose":
        if args.env_id != "PlugCharger-v1" or args.intervention_enabled:
            raise ValueError("charger_pose requires PlugCharger-v1 without scripted intervention.")
        _charger_handoff.validate_gate(
            max_distance=args.handoff_distance_threshold,
            max_angle_rad=args.handoff_charger_angle_threshold,
            max_lateral=(
                args.handoff_charger_pose_lateral_threshold if args.handoff_charger_pose_lateral_threshold > 0 else None
            ),
        )
        if args.handoff_charger_fallback_distance_threshold > 0:
            _charger_handoff.validate_gate(
                max_distance=args.handoff_charger_fallback_distance_threshold,
                max_angle_rad=args.handoff_charger_fallback_angle_threshold,
                max_lateral=(
                    args.handoff_charger_fallback_pose_lateral_threshold
                    if args.handoff_charger_fallback_pose_lateral_threshold > 0
                    else None
                ),
            )
            if args.handoff_charger_fallback_distance_threshold > args.handoff_distance_threshold:
                raise ValueError("charger_pose fallback distance cannot exceed the primary distance.")
    if args.updates_per_episode > 0 and args.updates_per_env_step > 0:
        raise ValueError("updates_per_episode and updates_per_env_step cannot both be positive.")
    if args.updates_per_episode > 0:
        logger.info(
            "Using episode-atomic updates: insert the complete retained episode, then run %d updates.",
            args.updates_per_episode,
        )
    if args.updates_per_env_step > 0:
        logger.warning(
            "Using deprecated updates_per_env_step=%d: updates are multiplied by executed low-level steps. "
            "Use updates_per_chunk for the openpi-RLT cycle-based update ratio.",
            args.updates_per_env_step,
        )
    np.random.seed(args.seed)
    torch.manual_seed(args.seed_torch)
    if args.sft_npz_dir and (
        args.offline_npz_dir
        or args.demo_h5_path
        or args.demo_mix_every_n_episodes
        or args.intervention_enabled
        or args.online_token_readout
        or args.online_replay_stride
        or args.rl_token_ckpt
        or args.image_encoder_name
    ):
        raise ValueError("SFT replay ablation cannot be combined with another replay or representation intervention")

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
    if embedding_mode in _action_ablation.MODES:
        if args.pooling != "mean" or args.direct_pool_token_limit != 0 or args.online_token_readout:
            raise ValueError("Action ablations fix mean/limit0 and do not use an online readout")
        if bool(args.rl_token_ckpt) != (embedding_mode in _action_ablation.STRUCTURED_MODES):
            raise ValueError("Only structured action ablations require a frozen readout checkpoint")
    if embedding_mode == "action_kv_pool":
        if args.direct_pool_token_limit <= 0:
            raise ValueError("action_kv_pool requires a positive direct_pool_token_limit.")
        if args.pooling != "mean":
            raise ValueError("action_kv_pool requires pooling=mean for q0-q9 reduction.")
        if args.rl_token_ckpt or args.image_encoder_name or args.online_token_readout:
            raise ValueError("action_kv_pool cannot be combined with another representation readout.")
    if embedding_mode in _attention_residual_ablation.MODES:
        if embedding_mode == "action_final_hidden_pool" and args.direct_pool_token_limit != 0:
            raise ValueError("action_final_hidden_pool requires direct_pool_token_limit=0.")
        if embedding_mode != "action_final_hidden_pool" and args.direct_pool_token_limit <= 0:
            raise ValueError(f"{embedding_mode} requires a positive direct_pool_token_limit.")
        if args.pooling != "mean":
            raise ValueError(f"{embedding_mode} requires pooling=mean.")
        if args.rl_token_ckpt or args.image_encoder_name or args.online_token_readout:
            raise ValueError(f"{embedding_mode} cannot be combined with another representation readout.")
    if embedding_mode == "native_kv_4q" and not args.rl_token_ckpt:
        raise ValueError("native_kv_4q requires --args.rl-token-ckpt.")
    if embedding_mode == "action_kv_4q" and not args.rl_token_ckpt:
        raise ValueError("action_kv_4q requires --args.rl-token-ckpt.")
    if embedding_mode in ("image_encoder", "direct_pool_image_encoder") and not args.image_encoder_name:
        raise ValueError(f"embedding_mode={embedding_mode!r} requires --args.image-encoder-name.")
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
        if args.rl_state_norm_path:
            raise ValueError("privileged pose uses fixed task scaling and cannot use VLA RL-state stats.")
        if args.online_token_readout or args.rl_token_ckpt or args.image_encoder_name:
            raise ValueError("privileged pose cannot be combined with learned/frozen representation readouts.")
        if args.online_replay_stride > 0:
            raise ValueError("privileged pose currently supports chunk-boundary replay only.")
        if args.offline_npz_dir or args.demo_preload_transitions > 0 or args.demo_mix_every_n_episodes > 0:
            raise ValueError("privileged pose currently supports online environment replay only.")
    if args.online_token_readout:
        for name in (
            "token_readout_token_count",
            "token_readout_num_queries",
            "token_readout_hidden_dim",
            "token_readout_num_heads",
            "token_readout_ff_multiplier",
        ):
            if getattr(args, name) <= 0:
                raise ValueError(f"{name} must be positive for online token readout.")
        if args.token_readout_lr <= 0:
            raise ValueError("token_readout_lr must be positive.")
        if embedding_mode != "direct_pool":
            raise ValueError("Online token readout currently requires embedding_mode=direct_pool.")
        if args.direct_pool_token_limit != args.token_readout_token_count:
            raise ValueError(
                "For a matched MeanPool control, direct_pool_token_limit must equal token_readout_token_count."
            )
        if not args.use_modality_projectors:
            raise ValueError("Online token readout requires use_modality_projectors=True.")
        if args.use_dual_representation_fusion:
            raise ValueError("Online token readout and dual representation fusion are mutually exclusive.")
        if args.actor_representation_source_mode != "both" or args.critic_representation_source_mode != "both":
            raise ValueError("Online token readout requires the matched single-source Actor/Critic path.")
        if args.rl_state_norm_path:
            raise ValueError("Online token readout currently requires raw (unnormalized) RL state inputs.")
        if args.online_replay_stride > 0:
            raise ValueError("Online token readout currently supports chunk-boundary replay only.")
        if args.intervention_enabled:
            raise ValueError("Online token readout currently supports autonomous runs only.")
        if args.offline_npz_dir or args.demo_preload_transitions > 0 or args.demo_mix_every_n_episodes > 0:
            raise ValueError("Online token readout cannot mix replay sources without stored raw VLA tokens.")
    if args.warmup_min_intervention_successes < 0:
        raise ValueError("warmup_min_intervention_successes must be non-negative.")
    if args.warmup_min_intervention_successes > 0 and not args.intervention_enabled:
        raise ValueError("warmup_min_intervention_successes requires intervention_enabled.")
    if args.intervention_autonomous_every_n_episodes < 0:
        raise ValueError("intervention_autonomous_every_n_episodes must be non-negative.")
    _parse_autonomous_schedule(args.intervention_autonomous_schedule)
    if args.intervention_autonomous_max_steps < 0:
        raise ValueError("intervention_autonomous_max_steps must be non-negative.")
    if args.intervention_rlinf_stuck_chunks < 1:
        raise ValueError("intervention_rlinf_stuck_chunks must be positive.")
    if args.intervention_rlinf_actor_yz_margin <= 0 or args.intervention_rlinf_takeover_yz_margin <= 0:
        raise ValueError("RLinf actor/takeover yz margins must be positive.")
    if (
        min(
            args.intervention_rlinf_min_x_progress,
            args.intervention_rlinf_min_yz_progress,
            args.intervention_rlinf_min_score_progress,
        )
        < 0
    ):
        raise ValueError("RLinf minimum progress thresholds must be non-negative.")
    if args.intervention_charger_stuck_chunks < 1:
        raise ValueError("intervention_charger_stuck_chunks must be positive.")
    if args.intervention_charger_min_attempt_steps < 0:
        raise ValueError("intervention_charger_min_attempt_steps must be non-negative.")
    if (
        min(
            args.intervention_charger_min_axial_progress,
            args.intervention_charger_min_tip_lateral_progress,
            args.intervention_charger_min_angle_progress_deg,
            args.intervention_charger_min_score_progress,
        )
        < 0
    ):
        raise ValueError("Charger minimum progress thresholds must be non-negative.")
    if args.intervention_charger_angle_length <= 0:
        raise ValueError("intervention_charger_angle_length must be positive.")
    if (
        args.intervention_trigger == "charger_progress"
        and args.intervention_charger_max_distance <= args.intervention_distance_threshold
    ):
        raise ValueError("intervention_charger_max_distance must exceed intervention_distance_threshold.")
    if args.intervention_trigger == "charger_progress" and args.env_id != "PlugCharger-v1":
        raise ValueError("charger_progress intervention requires env_id=PlugCharger-v1.")
    random_gap_values = (
        float(args.intervention_mp_pre_gap_min),
        float(args.intervention_mp_pre_gap_max),
    )
    if (random_gap_values[0] == 0.0) != (random_gap_values[1] == 0.0):
        raise ValueError("intervention_mp_pre_gap_min/max must both be zero or both be positive.")
    if random_gap_values[0] < 0.0 or random_gap_values[1] < 0.0:
        raise ValueError("intervention_mp_pre_gap_min/max must be non-negative.")
    if random_gap_values[0] > random_gap_values[1]:
        raise ValueError("intervention_mp_pre_gap_min must be <= intervention_mp_pre_gap_max.")
    if (
        args.intervention_success_mc_return or args.intervention_autonomous_failure_mc_zero
    ) and not args.intervention_censor_pre_takeover:
        raise ValueError("intervention Monte-Carlo relabeling requires intervention_censor_pre_takeover=True.")
    if args.intervention_success_all_chunks_in_success_pool and not args.intervention_censor_pre_takeover:
        raise ValueError(
            "intervention_success_all_chunks_in_success_pool requires "
            "intervention_censor_pre_takeover=True so the outcome is known before replay insertion."
        )
    if args.intervention_pre_takeover_failure_mode != "discard" and not args.intervention_censor_pre_takeover:
        raise ValueError(
            "intervention_pre_takeover_failure_mode requires "
            "intervention_censor_pre_takeover=True so takeover outcomes are known."
        )
    if args.intervention_censor_pre_takeover and args.intervention_handback:
        raise ValueError(
            "intervention_censor_pre_takeover currently requires intervention_handback=False; "
            "otherwise the autonomous post-handback success would be censored with the pre-takeover attempt."
        )
    if args.actor_bc_filter_mode == "trusted_success":
        if not args.intervention_censor_pre_takeover:
            raise ValueError(
                "trusted_success Actor BC requires intervention_censor_pre_takeover=True "
                "so outcomes are known before replay insertion."
            )
    if args.actor_bc_filter_mode == "success_vla" and args.intervention_enabled:
        raise ValueError(
            "success_vla Actor BC is the fully autonomous outcome-gated route and requires intervention_enabled=False."
        )
    if args.defer_autonomous_replay_until_episode_end and args.intervention_enabled:
        raise ValueError(
            "defer_autonomous_replay_until_episode_end is the fully autonomous matched-control "
            "route and requires intervention_enabled=False."
        )
    if args.online_replay_stride > 0:
        if args.intervention_enabled:
            raise ValueError("online_replay_stride currently supports autonomous handoff runs only.")
        if not args.handoff_enabled:
            raise ValueError("online_replay_stride requires handoff_enabled=True.")
        if not args.defer_autonomous_replay_until_episode_end:
            raise ValueError("online_replay_stride requires defer_autonomous_replay_until_episode_end=True.")
        if args.updates_per_episode > 0 or args.updates_per_env_step > 0:
            raise ValueError(
                "online_replay_stride uses updates_per_chunk as updates per dense transition; "
                "updates_per_episode and updates_per_env_step must both be zero."
            )
        if args.offline_npz_dir or args.demo_preload_transitions > 0 or args.demo_mix_every_n_episodes > 0:
            raise ValueError("online_replay_stride matched runs cannot mix offline/demo replay.")
        logger.info(
            "Using dense online replay: stride=%d chunk=%d updates_per_transition=%d replay_ready_size=%d.",
            args.online_replay_stride,
            args.chunk_size,
            args.updates_per_chunk,
            _replay_ready_size(args),
        )
    if args.actor_grad_diagnostics_every < 0:
        raise ValueError("actor_grad_diagnostics_every must be non-negative.")
    for name in ("representation_proj_dim", "proprio_proj_dim", "action_proj_dim"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive.")

    if args.exact_run_dir:
        run_dir = pathlib.Path(args.out_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        run_dir = _maniskill_env.make_run_dir(args.out_dir)
    (run_dir / "videos").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "args.json").write_text(
        json.dumps(dataclasses.asdict(args), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("Run dir: %s", run_dir)

    rl_token_device = args.rl_token_device or args.td3_device
    logger.info(
        "Loading frozen %s adapter from %s (embedding_mode=%s pooling=%s%s%s)",
        args.base_policy_config,
        args.base_policy_dir,
        embedding_mode,
        args.pooling,
        f", ae={args.rl_token_ckpt}" if args.rl_token_ckpt else "",
        f", image_encoder={args.image_encoder_name}:{args.image_encoder_source or 'default'}"
        if args.image_encoder_name
        else "",
    )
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
        skip_norm_stats=args.skip_norm_stats,
        pytorch_device=args.td3_device,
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
        critical_state_dir=args.critical_state_dir or None,
        state_mode=args.state_mode,
        gym_kwargs=gym_kwargs,
        policy_config_name=args.base_policy_config,
    )

    try:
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
            state_dim = int(probe_representation.size) + proprio_dim
        else:
            probe_representation = probe_step.pooled_embedding
            state_dim = adapter.state_dim(emb_dim=emb_dim, proprio_dim=proprio_dim)
        representation_dim = state_dim - proprio_dim
        if args.online_token_readout:
            expected_output_dim = args.token_readout_num_queries * args.token_readout_hidden_dim
            if expected_output_dim != representation_dim:
                raise ValueError(
                    "Online token readout output must match the MeanPool interface: "
                    f"queries*hidden={expected_output_dim}, representation_dim={representation_dim}."
                )
            if probe_step.prefix_embeddings.shape[0] < args.token_readout_token_count:
                raise ValueError(
                    "Probed VLA prefix is shorter than token_readout_token_count: "
                    f"{probe_step.prefix_embeddings.shape[0]} < {args.token_readout_token_count}."
                )
        probe_rl_state = adapter.build_rl_state(
            probe_representation,
            probe_step.raw_proprio_state,
        )
        if probe_rl_state.shape != (state_dim,):
            raise ValueError(f"Probed RL state shape {probe_rl_state.shape} != expected {(state_dim,)}")
        logger.info(
            "Probed dims: emb_dim=%d proprio_dim=%d state_dim=%d action_dim=%d chunk_size=%d; "
            "RL state mean=%.4f std=%.4f absmax=%.4f",
            emb_dim,
            proprio_dim,
            state_dim,
            args.action_dim,
            args.chunk_size,
            float(probe_rl_state.mean()),
            float(probe_rl_state.std()),
            float(np.abs(probe_rl_state).max()),
        )

        td3_cfg = _td3.TD3Config(
            state_dim=state_dim,
            action_dim=args.action_dim,
            chunk_size=args.chunk_size,
            hidden_dim=args.hidden_dim,
            first_hidden_dim=args.first_hidden_dim,
            num_hidden_layers=args.num_hidden_layers,
            use_layernorm=args.use_layernorm,
            use_modality_projectors=args.use_modality_projectors,
            representation_dim=representation_dim if args.use_modality_projectors else 0,
            representation_proj_dim=args.representation_proj_dim,
            representation_num_views=args.representation_num_views,
            proprio_proj_dim=args.proprio_proj_dim,
            action_proj_dim=args.action_proj_dim,
            use_dual_representation_fusion=args.use_dual_representation_fusion,
            representation_fusion_split_dim=args.representation_fusion_split_dim,
            representation_fusion_mode=args.representation_fusion_mode,
            use_dual_tower_late_fusion=args.use_dual_tower_late_fusion,
            use_dual_tower_second_layer_fusion=args.use_dual_tower_second_layer_fusion,
            representation_source_dropout_probability=args.representation_source_dropout_probability,
            representation_source_mode=args.representation_source_mode,
            actor_representation_source_mode=args.actor_representation_source_mode,
            critic_representation_source_mode=args.critic_representation_source_mode,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            use_online_token_readout=args.online_token_readout,
            token_readout_token_count=(args.token_readout_token_count if args.online_token_readout else 0),
            token_readout_input_dim=emb_dim if args.online_token_readout else 0,
            token_readout_num_queries=args.token_readout_num_queries,
            token_readout_hidden_dim=args.token_readout_hidden_dim,
            token_readout_num_heads=args.token_readout_num_heads,
            token_readout_ff_multiplier=args.token_readout_ff_multiplier,
            token_readout_lr=args.token_readout_lr,
            gamma=args.discount_gamma,
            tau=args.tau,
            policy_delay=args.policy_delay,
            target_noise_std=args.target_noise_std,
            target_noise_clip=args.target_noise_clip,
            exploration_noise_std=args.exploration_noise_std,
            bc_beta=args.bc_beta,
            bc_target_mode=args.bc_target_mode,
            reference_dropout=args.reference_dropout,
            actor_output_mode=args.actor_output_mode,
            residual_scale=args.residual_scale,
            residual_anchor_weight=args.residual_anchor_weight,
            delta_weight=args.delta_weight,
            delta_dims=args.delta_dims,
            delta_mask_with_actor_bc=args.delta_mask_with_actor_bc,
            stochastic_actor=args.stochastic_actor,
            actor_q_use_mean_action=args.actor_q_use_mean_action,
            log_std_init=args.log_std_init,
            log_std_min=args.log_std_min,
            log_std_max=args.log_std_max,
            learnable_std=args.learnable_std,
            actor_q_normalize=args.actor_q_normalize,
            actor_bc_alpha=args.actor_bc_alpha,
            actor_q_weight=args.actor_q_weight,
            actor_grad_diagnostics_every=args.actor_grad_diagnostics_every,
            q_target_clip=args.q_target_clip,
            q_target_min=args.q_target_min,
            q_target_max=args.q_target_max,
            action_low=args.action_low,
            action_high=args.action_high,
        )
        device = _resolve_device(args.td3_device)
        logger.info("TD3 on device: %s", device)
        # AE construction consumes the global PyTorch RNG. Re-key here so the
        # TD3 initialization is bit-identical across representation modes.
        torch.manual_seed(args.seed_torch)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed_torch)
        logger.info("Re-seeded PyTorch immediately before TD3 initialization: %d", args.seed_torch)
        agent = _td3.TD3Agent(td3_cfg, device=device)
        buffer = _replay_buffer.ChunkReplayBuffer(
            capacity=args.replay_capacity,
            state_dim=state_dim,
            action_dim=args.action_dim,
            chunk_size=args.chunk_size,
            seed=args.seed,
            sample_strategy=args.sample_strategy,
            warmup_demo_ratio=args.warmup_demo_ratio,
            recent_online_ratio=args.recent_online_ratio,
            success_ratio=args.success_ratio,
            td3_success_ratio=args.td3_success_ratio,
            source_mplib_ratio=args.source_mplib_ratio,
            source_td3_ratio=args.source_td3_ratio,
            recent_episode_window=args.recent_episode_window,
            token_count=(args.token_readout_token_count if args.online_token_readout else 0),
            token_dim=emb_dim if args.online_token_readout else 0,
            error_on_overwrite=args.online_token_readout,
        )
        if args.online_token_readout:
            logger.info(
                "Online 4-query token readout enabled: tokens=%dx%d queries=%d hidden=%d "
                "heads=%d output=%d; full replay token capacity=%.2f GiB (CPU fp16).",
                args.token_readout_token_count,
                emb_dim,
                args.token_readout_num_queries,
                args.token_readout_hidden_dim,
                args.token_readout_num_heads,
                representation_dim,
                buffer.token_replay_capacity_gib,
            )
        rlt_policy = _rlt_policy.RLTPolicy(
            adapter,
            agent,
            chunk_size=args.chunk_size,
            action_dim=args.action_dim,
        )

        offline_preload_summary: dict[str, Any] | None = None
        sft_preload_summary = None
        if args.sft_npz_dir:
            sft_preload_summary = _sft_replay.load_sft_replay(buffer, args)
            logger.info("Preloaded matched SFT suffixes: %s", sft_preload_summary)
        if args.offline_npz_dir:
            if embedding_mode != "direct_pool":
                raise ValueError(
                    "offline_npz_dir currently expects D1 direct_pool/meanpool states. "
                    "Unset rl_token_ckpt / use --args.embedding-mode direct_pool, or collect an AE-state offline dataset."
                )
            offline_preload_summary = _preload_offline_npz_transitions(
                buffer=buffer,
                args=args,
            )
            logger.info("Preloaded offline npz transitions: %s", offline_preload_summary)

        demo_preload_summary: dict[str, Any] | None = None
        if args.demo_h5_path and args.demo_preload_transitions > 0:
            demo_preload_summary = _preload_demo_transitions(
                adapter=adapter,
                buffer=buffer,
                args=args,
            )
            logger.info("Preloaded demo transitions: %s", demo_preload_summary)

        metrics_path = run_dir / "episode_metrics.jsonl"
        metrics_path.write_text("", encoding="utf-8")
        training_log_path = run_dir / "training_log.jsonl"
        training_log_path.write_text("", encoding="utf-8")

        env_steps_total = 0
        chunks_total = 0
        update_steps_total = 0
        episode_records: list[dict[str, Any]] = []
        demo_traj_names = _list_demo_traj_names(args) if args.demo_h5_path else []
        if args.demo_mix_every_n_episodes > 0 and args.demo_h5_path and not demo_traj_names:
            raise ValueError(
                "No demo trajectories are long enough for demo mixing. "
                "Adjust the handoff threshold or provide longer demos."
            )
        demo_episode_cursor = 0

        initial_obs_first = probe_obs
        first_episode_used = False
        best_ckpt_score: tuple[int, int, int, int] | None = None
        post_collect_done = False
        warmup_transition_checked = False
        warmup_intervention_successes = 0

        def maybe_save_episode_checkpoint(episode):
            if should_save_episode(
                episode, args.checkpoint_mode, args.checkpoint_episodes, args.checkpoint_every_n_episodes
            ):
                ckpt_path = run_dir / "checkpoints" / f"td3_ep{episode:05d}.pt"
                torch.save(_td3_checkpoint_payload(agent, adapter, args.rl_state_source), ckpt_path)
                logger.info("Saved TD3 checkpoint to %s", ckpt_path)

        def maybe_save_best_checkpoint(ep_record: dict[str, Any], ep_idx: int) -> None:
            nonlocal best_ckpt_score
            if args.checkpoint_mode not in ("best_final", "all"):
                return
            # Warmup/demo-seeding episodes are not a useful "best TD3" signal.
            if bool(ep_record.get("warmup", ep_idx < args.warmup_episodes)):
                return
            success = bool(ep_record.get("success", False))
            intervention_used = bool(ep_record.get("intervention_used", False))
            control_steps = int(ep_record.get("control_steps", ep_record.get("env_steps", 0)) or 0)
            # Prefer true TD3 independent successes, then any success, then no
            # intervention, then shorter episodes. If there are no successes at
            # all, this still writes a best checkpoint for inspection.
            score = (
                int(success and not intervention_used),
                int(success),
                int(not intervention_used),
                -control_steps,
            )
            if best_ckpt_score is None or score > best_ckpt_score:
                best_ckpt_score = score
                ckpt_path = run_dir / "checkpoints" / "td3_best.pt"
                torch.save(_td3_checkpoint_payload(agent, adapter, args.rl_state_source), ckpt_path)
                logger.info("Saved best TD3 checkpoint to %s score=%s ep=%d", ckpt_path, score, ep_idx)

        for ep_idx in tqdm.tqdm(range(args.num_episodes), desc="episodes"):
            if args.warmup_min_intervention_successes > 0:
                minimum_ready = (
                    ep_idx >= args.warmup_episodes
                    and warmup_intervention_successes >= args.warmup_min_intervention_successes
                )
                structural_ready = not args.require_warmup_ready or (
                    _sft_replay.training_replay_ready(buffer, args)
                    and rlt_policy.agent.update_step >= args.policy_delay
                )
                is_warmup = not (minimum_ready and structural_ready)
            else:
                is_warmup = ep_idx < args.warmup_episodes

            # openpi-RLT-style concentrated pre-train: right after the warmup
            # episodes have seeded the buffer (and before the first online
            # rollout), freeze data collection and run a block of TD3 updates so
            # the critic/BC can converge on the clean expert insertions first.
            if args.warmup_post_collect_updates > 0 and not post_collect_done and not is_warmup:
                post_collect_done = True
                if _sft_replay.training_replay_ready(buffer, args):
                    logger.info(
                        "Post-collect warmup: %d concentrated TD3 updates on frozen buffer (size=%d) before online rollouts.",
                        args.warmup_post_collect_updates,
                        buffer.size,
                    )
                    for _u in range(args.warmup_post_collect_updates):
                        batch = buffer.sample(args.batch_size)
                        m = rlt_policy.agent.update(
                            batch.to_torch(rlt_policy.agent.device),
                            bc_beta=args.warmup_bc_beta,
                        )
                        update_steps_total += 1
                        if (_u + 1) % 1000 == 0:
                            logger.info(
                                "  post-collect update %d/%d critic_loss=%.5f q1=%.4f bc=%.5f",
                                _u + 1,
                                args.warmup_post_collect_updates,
                                float(m.get("critic_loss", 0.0)),
                                float(m.get("q1_mean", 0.0)),
                                float(m.get("bc_term", 0.0)),
                            )
                else:
                    logger.warning(
                        "Post-collect warmup skipped: buffer size %d < batch %d.",
                        buffer.size,
                        args.batch_size,
                    )
            if (
                args.require_warmup_ready
                and (args.warmup_episodes > 0 or args.warmup_min_intervention_successes > 0)
                and not is_warmup
                and not warmup_transition_checked
            ):
                warmup_transition_checked = True
                if not _sft_replay.training_replay_ready(buffer, args):
                    raise RuntimeError(
                        "Warmup ended before replay reached its matched readiness threshold: "
                        f"replay={buffer.size}, required={_replay_ready_size(args)}. "
                        "Increase warmup_episodes; "
                        "refusing to deploy an untrained absolute-action actor."
                    )
                if rlt_policy.agent.update_step < args.policy_delay:
                    raise RuntimeError(
                        "Warmup ended before the first delayed actor update: "
                        f"updates={rlt_policy.agent.update_step}, policy_delay={args.policy_delay}. "
                        "Increase warmup collection/training before online rollout."
                    )
                logger.info(
                    "Warmup structurally ready: replay=%d updates=%d; switching actor BC:Q from %.1f:1 to %.1f:1.",
                    buffer.size,
                    rlt_policy.agent.update_step,
                    args.warmup_bc_beta,
                    args.bc_beta,
                )
            use_demo_episode = (
                args.demo_mix_every_n_episodes > 0
                and bool(demo_traj_names)
                and ep_idx % args.demo_mix_every_n_episodes == 0
            )
            if use_demo_episode:
                if ep_idx == 0:
                    first_episode_used = True
                traj_name = demo_traj_names[demo_episode_cursor % len(demo_traj_names)]
                demo_episode_cursor += 1
                ep_record, ep_chunks, ep_updates = _run_demo_episode(
                    adapter=adapter,
                    rlt_policy=rlt_policy,
                    buffer=buffer,
                    args=args,
                    ep_idx=ep_idx,
                    run_dir=run_dir,
                    training_log_path=training_log_path,
                    traj_name=traj_name,
                )
                env_steps_total += ep_record["env_steps"]
                chunks_total += ep_chunks
                update_steps_total += ep_updates
                ep_record["env_steps_total"] = env_steps_total
                ep_record["chunks_total"] = chunks_total
                ep_record["update_steps_total"] = update_steps_total
                ep_record["replay_size"] = buffer.size
                episode_records.append(ep_record)

                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(ep_record, ensure_ascii=False) + "\n")

                logger.info(
                    "episode %d (demo=%s): success=%s demo_steps=%d chunks=%d updates=%d replay=%d",
                    ep_idx,
                    traj_name,
                    ep_record["success"],
                    ep_record["control_steps"],
                    ep_chunks,
                    ep_updates,
                    buffer.size,
                )
                maybe_save_best_checkpoint(ep_record, ep_idx)
                maybe_save_episode_checkpoint(ep_idx + 1)
                continue

            if ep_idx == 0 and not first_episode_used:
                obs_dict = initial_obs_first
                first_episode_used = True
            else:
                reset_episode_idx = _environment_episode_index(
                    ep_idx,
                    seed_cycle_length=args.seed_cycle_length,
                )
                obs_dict = env.reset(episode_idx=reset_episode_idx)

            ep_record, ep_chunks, ep_updates = _run_episode(
                env=env,
                obs_dict=obs_dict,
                rlt_policy=rlt_policy,
                buffer=buffer,
                args=args,
                ep_idx=ep_idx,
                run_dir=run_dir,
                is_warmup=is_warmup,
                training_log_path=training_log_path,
            )
            env_steps_total += ep_record["env_steps"]
            chunks_total += ep_chunks
            update_steps_total += ep_updates
            ep_record["env_steps_total"] = env_steps_total
            ep_record["chunks_total"] = chunks_total
            ep_record["update_steps_total"] = update_steps_total
            ep_record["replay_size"] = buffer.size
            ep_record["reset_seed"] = int(
                args.seed
                + _environment_episode_index(
                    ep_idx,
                    seed_cycle_length=args.seed_cycle_length,
                )
            )
            episode_records.append(ep_record)
            if is_warmup and ep_record.get("intervention_used", False) and ep_record.get("success", False):
                warmup_intervention_successes += 1
                logger.info(
                    "warmup successful interventions: %d/%d (replay=%d updates=%d)",
                    warmup_intervention_successes,
                    args.warmup_min_intervention_successes,
                    buffer.size,
                    rlt_policy.agent.update_step,
                )

            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ep_record, ensure_ascii=False) + "\n")

            logger.info(
                "episode %d (warmup=%s autonomous=%s intervention=%s step=%s): success=%s env_steps=%d ctrl_steps=%d chunks=%d updates=%d replay=%d discarded=%d | mplib_label sat=%.2f absmax=%.2f",
                ep_idx,
                is_warmup,
                ep_record.get("autonomous_probe", False),
                ep_record.get("intervention_used", False),
                ep_record.get("intervention_step"),
                ep_record["success"],
                ep_record["env_steps"],
                ep_record["control_steps"],
                ep_chunks,
                ep_updates,
                buffer.size,
                ep_record.get("replay_chunks_discarded", 0),
                ep_record.get("interv_label_sat_frac", 0.0),
                ep_record.get("interv_label_absmax", 0.0),
            )

            maybe_save_best_checkpoint(ep_record, ep_idx)

            maybe_save_episode_checkpoint(ep_idx + 1)

        if args.checkpoint_mode != "evaluation":
            ckpt_path = run_dir / "checkpoints" / "td3_final.pt"
            torch.save(_td3_checkpoint_payload(agent, adapter, args.rl_state_source), ckpt_path)
            logger.info("Saved final TD3 checkpoint to %s", ckpt_path)

        summary = {
            "args": dataclasses.asdict(args),
            "num_episodes": args.num_episodes,
            "total_env_steps": env_steps_total,
            "total_chunks": chunks_total,
            "total_updates": update_steps_total,
            "final_replay_size": buffer.size,
            "rl_state_norm": adapter.rl_state_norm_summary,
            "update_schedule": {
                "mode": "per_episode" if args.updates_per_episode > 0 else "per_chunk",
                "updates_per_episode": int(args.updates_per_episode),
                "updates_per_chunk": int(args.updates_per_chunk),
                "updates_per_env_step": int(args.updates_per_env_step),
                "online_replay_stride": int(args.online_replay_stride),
                "replay_ready_size": int(_replay_ready_size(args)),
            },
            "offline_preload": offline_preload_summary,
            "sft_preload": sft_preload_summary,
            "demo_preload": demo_preload_summary,
            "demo_mix": {
                "enabled": bool(args.demo_mix_every_n_episodes > 0 and demo_traj_names),
                "every_n_episodes": int(args.demo_mix_every_n_episodes),
                "h5_path": args.demo_h5_path,
                "num_available_trajectories": len(demo_traj_names),
                "num_demo_episodes_used": int(demo_episode_cursor),
                "stride": int(args.demo_stride),
            },
            "intervention": {
                "enabled": bool(args.intervention_enabled),
                "episodes_used": sum(1 for record in episode_records if record.get("intervention_used")),
                "total_steps": sum(int(record.get("intervention_steps", 0)) for record in episode_records),
                "warmup_successful_interventions": int(warmup_intervention_successes),
                "warmup_success_target": int(args.warmup_min_intervention_successes),
                "autonomous_probe_episodes": sum(
                    1 for record in episode_records if record.get("autonomous_probe", False)
                ),
                "censored_chunks": sum(int(record.get("replay_chunks_discarded", 0)) for record in episode_records),
                "pre_takeover_failure_mode": args.intervention_pre_takeover_failure_mode,
                "pre_takeover_failure_chunks": sum(
                    int(record.get("pre_takeover_failure_chunks", 0)) for record in episode_records
                ),
                "success_mc_return": bool(args.intervention_success_mc_return),
                "success_all_chunks_in_success_pool": bool(args.intervention_success_all_chunks_in_success_pool),
                "autonomous_failure_mc_zero": bool(args.intervention_autonomous_failure_mc_zero),
                "distance_threshold": float(args.intervention_distance_threshold),
                "region_mode": args.intervention_region_mode,
                "trigger": args.intervention_trigger,
                "grace_steps": int(args.intervention_grace_steps),
                "charger_min_attempt_steps": int(args.intervention_charger_min_attempt_steps),
                "grace_curriculum": bool(args.intervention_grace_curriculum),
                "grace_schedule": args.intervention_grace_schedule,
                "rlinf_actor_gate": {
                    "near_hole_x_min": float(args.intervention_rlinf_actor_x_min),
                    "near_hole_yz_margin": float(args.intervention_rlinf_actor_yz_margin),
                    "require_grasp": bool(args.intervention_rlinf_require_grasp),
                },
                "rlinf_progress_gate": {
                    "near_hole_x_min": float(args.intervention_rlinf_takeover_x_min),
                    "near_hole_yz_margin": float(args.intervention_rlinf_takeover_yz_margin),
                    "stuck_chunks_before_takeover": int(args.intervention_rlinf_stuck_chunks),
                    "min_x_progress": float(args.intervention_rlinf_min_x_progress),
                    "min_yz_progress": float(args.intervention_rlinf_min_yz_progress),
                    "min_score_progress": float(args.intervention_rlinf_min_score_progress),
                    "progress_yz_weight": float(args.intervention_rlinf_progress_yz_weight),
                },
                "autonomous_every_n_episodes": int(args.intervention_autonomous_every_n_episodes),
                "autonomous_schedule": args.intervention_autonomous_schedule,
                "td3_attempt_bc": args.td3_attempt_bc,
                "mp_pre_gap_fixed": float(args.intervention_mp_pre_gap),
                "mp_pre_gap_min": float(args.intervention_mp_pre_gap_min),
                "mp_pre_gap_max": float(args.intervention_mp_pre_gap_max),
            },
            "total": _summarize_episode_records(episode_records),
            "records": episode_records,
        }
        if args.online_token_readout:
            summary["online_token_replay"] = {
                "capacity": int(buffer.capacity),
                "final_size": int(buffer.size),
                "total_added": int(buffer.total_added),
                "ring_overwrites": max(int(buffer.total_added - buffer.capacity), 0),
                "capacity_fraction": float(buffer.size / buffer.capacity),
                "full_capacity_gib": float(buffer.token_replay_capacity_gib),
                "storage_dtype": "float16",
            }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Wrote summary to %s", run_dir / "summary.json")

        total_summary = summary["total"]
        interv_summary = summary["intervention"]
        logger.info(
            "===== FINAL ===== episodes=%d success=%d/%d (%.1f%%) | intervention episodes=%d (total steps=%d)",
            total_summary["episodes"],
            total_summary["successes"],
            total_summary["episodes"],
            100.0 * total_summary["success_rate"],
            interv_summary["episodes_used"],
            interv_summary["total_steps"],
        )
    finally:
        env.close()


def _td3_checkpoint_payload(
    agent: _td3.TD3Agent,
    adapter: _openpi_adapter.RLTBaseAdapter,
    rl_state_source: str = "vla_embedding",
) -> dict[str, Any]:
    """Checkpoint TD3 plus the exact state transform required at evaluation."""
    payload = agent.state_dict()
    representation_spec = dict(adapter.representation_spec)
    if representation_spec.get("readout_checkpoint"):
        from openpi.rlt.resource_identity import sha256
        representation_spec["readout_sha256"] = sha256(representation_spec["readout_checkpoint"])
    representation_spec["rl_state_source"] = str(rl_state_source)
    if rl_state_source == "peg_privileged_pose":
        representation_spec["privileged_representation_dim"] = _maniskill_env.PEG_PRIVILEGED_POSE_DIM
    elif rl_state_source == "charger_privileged_pose":
        representation_spec["privileged_representation_dim"] = _maniskill_env.CHARGER_PRIVILEGED_POSE_DIM
    elif rl_state_source == "lift_privileged_state":
        representation_spec["privileged_representation_dim"] = _maniskill_env.LIFT_PRIVILEGED_STATE_DIM
    elif rl_state_source == "lift_privileged_pose":
        representation_spec["privileged_representation_dim"] = _maniskill_env.LIFT_PRIVILEGED_POSE_DIM
    payload["representation_spec"] = representation_spec
    state_norm = adapter.rl_state_norm_payload
    if state_norm is not None:
        payload["rl_state_norm"] = state_norm
    return payload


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


def _parse_grace_schedule(schedule: str) -> list[tuple[int, int]]:
    """Parse "ep_start:grace,ep_start:grace,..." into sorted (ep_start, grace)."""
    pairs: list[tuple[int, int]] = []
    for raw_chunk in schedule.split(","):
        chunk = raw_chunk.strip()
        if not chunk:
            continue
        ep_str, _, grace_str = chunk.partition(":")
        pairs.append((int(ep_str), int(grace_str)))
    pairs.sort(key=lambda p: p[0])
    return pairs


def _grace_for_episode(args: Args, ep_idx: int) -> int:
    """Resolve the TD3 attempt window (grace) for this episode."""
    if not args.intervention_grace_curriculum:
        return int(args.intervention_grace_steps)
    pairs = _parse_grace_schedule(args.intervention_grace_schedule)
    if not pairs:
        return int(args.intervention_grace_steps)
    grace = pairs[0][1]
    for ep_start, value in pairs:
        if ep_idx >= ep_start:
            grace = value
        else:
            break
    return int(grace)


@dataclasses.dataclass(frozen=True)
class _RlinfPegProgress:
    """Peg-head position expressed in RLinf's box-hole coordinate frame."""

    hole_x: float
    abs_y: float
    abs_z: float
    yz_distance: float
    score: float
    hole_radius: float
    peg_half_length: float
    # Positive outside the near mouth, zero on its physical surface, and
    # negative after the front face has entered the hole.
    mouth_axial_gap: float


@dataclasses.dataclass(frozen=True)
class _RlinfProgressState:
    initialized: bool = False
    best_x: float = -math.inf
    best_yz: float = math.inf
    best_score: float = -math.inf
    stalled_chunks: int = 0


@dataclasses.dataclass(frozen=True)
class _ChargerProgress:
    """Task-aligned PlugCharger errors and a common length-unit score."""

    depth: float
    axial_error: float
    tip_lateral: float
    full_angle_deg: float
    score: float


@dataclasses.dataclass(frozen=True)
class _ChargerProgressState:
    initialized: bool = False
    best_axial_error: float = math.inf
    best_tip_lateral: float = math.inf
    best_angle_deg: float = math.inf
    best_score: float = -math.inf
    stalled_chunks: int = 0


def _charger_progress(
    env: _maniskill_env.ManiSkillEnv,
    *,
    angle_length: float,
) -> _ChargerProgress | None:
    """Measure Charger insertion progress with all score terms in metres."""

    metrics = env.charger_alignment_metrics()
    if metrics is None:
        return None
    axial_error = float(metrics["axial_error"])
    tip_lateral = float(metrics["tip_lateral"])
    full_angle_deg = float(metrics["full_ang"])
    angular_tip_error = float(angle_length) * math.radians(full_angle_deg)
    return _ChargerProgress(
        depth=float(metrics["depth"]),
        axial_error=axial_error,
        tip_lateral=tip_lateral,
        full_angle_deg=full_angle_deg,
        score=-(axial_error + tip_lateral + angular_tip_error),
    )


def _update_charger_progress_state(
    state: _ChargerProgressState,
    progress: _ChargerProgress | None,
    *,
    stuck_chunks_before_takeover: int,
    min_axial_progress: float,
    min_tip_lateral_progress: float,
    min_angle_progress_deg: float,
    min_score_progress: float,
) -> tuple[_ChargerProgressState, bool, bool]:
    """Update best-so-far Charger errors and trigger after consecutive stalls."""

    if progress is None:
        return _ChargerProgressState(), False, False
    if not state.initialized:
        return (
            _ChargerProgressState(
                initialized=True,
                best_axial_error=progress.axial_error,
                best_tip_lateral=progress.tip_lateral,
                best_angle_deg=progress.full_angle_deg,
                best_score=progress.score,
                stalled_chunks=0,
            ),
            False,
            False,
        )

    improved = bool(
        progress.axial_error < state.best_axial_error - min_axial_progress
        or progress.tip_lateral < state.best_tip_lateral - min_tip_lateral_progress
        or progress.full_angle_deg < state.best_angle_deg - min_angle_progress_deg
        or progress.score > state.best_score + min_score_progress
    )
    stalled_chunks = 0 if improved else state.stalled_chunks + 1
    new_state = _ChargerProgressState(
        initialized=True,
        best_axial_error=min(state.best_axial_error, progress.axial_error) if improved else state.best_axial_error,
        best_tip_lateral=min(state.best_tip_lateral, progress.tip_lateral) if improved else state.best_tip_lateral,
        best_angle_deg=min(state.best_angle_deg, progress.full_angle_deg) if improved else state.best_angle_deg,
        best_score=max(state.best_score, progress.score) if improved else state.best_score,
        stalled_chunks=stalled_chunks,
    )
    return new_state, stalled_chunks >= stuck_chunks_before_takeover, improved


def _charger_takeover_reason(
    *,
    steps_in_region: int,
    min_attempt_steps: int,
    max_attempt_steps: int,
    stalled: bool,
    lost_grasp: bool,
    regressed: bool,
    missing_geometry: bool,
) -> str | None:
    """Return a safety/progress takeover reason, or None to keep acting."""
    if lost_grasp:
        return "charger_grasp_lost"
    if regressed:
        return "charger_distance_regression"
    if steps_in_region >= max_attempt_steps:
        return "charger_attempt_budget"
    if missing_geometry:
        return "charger_geometry_unavailable"
    if stalled and steps_in_region >= min_attempt_steps:
        return "charger_stalled_progress"
    return None


def _rlinf_peg_progress(
    env: _maniskill_env.ManiSkillEnv,
    *,
    yz_weight: float,
) -> _RlinfPegProgress | None:
    """Read the same hole-frame progress variables used by RLinf Stage-2."""

    geometry = env.peg_hole_geometry()
    if geometry is None or "hole_radius" not in geometry:
        return None
    hole_mat = np.asarray(geometry["hole_mat"], dtype=np.float64)
    peg_head_pos = np.asarray(geometry["peg_head_pos"], dtype=np.float64)
    # Equivalent to ``(box_hole_pose.inv() * peg_head_pose).p`` in RLinf.
    peg_head_at_hole = hole_mat[:3, :3].T @ (peg_head_pos - hole_mat[:3, 3])
    hole_x = float(peg_head_at_hole[0])
    abs_y = abs(float(peg_head_at_hole[1]))
    abs_z = abs(float(peg_head_at_hole[2]))
    yz_distance = math.hypot(abs_y, abs_z)
    peg_half_length = float(np.asarray(geometry["peg_half_length"]))
    # The box is built with the same randomized half-depth as the peg half
    # length. Approach is along negative hole-frame x, so the near mouth plane
    # is x=-L. For a tip outside the hole, (-L - tip_x) is positive.
    mouth_axial_gap = -peg_half_length - hole_x
    return _RlinfPegProgress(
        hole_x=hole_x,
        abs_y=abs_y,
        abs_z=abs_z,
        yz_distance=yz_distance,
        score=hole_x - float(yz_weight) * yz_distance,
        hole_radius=float(np.asarray(geometry["hole_radius"])),
        peg_half_length=peg_half_length,
        mouth_axial_gap=mouth_axial_gap,
    )


def _rlinf_region_ready(
    progress: _RlinfPegProgress | None,
    *,
    x_min: float,
    yz_margin: float,
    require_grasp: bool,
    grasped: bool | None,
) -> bool:
    if progress is None:
        return False
    if require_grasp and grasped is not True:
        return False
    return bool(
        progress.hole_x >= x_min
        and progress.abs_y <= yz_margin * progress.hole_radius
        and progress.abs_z <= yz_margin * progress.hole_radius
    )


def _mouth_gap_region_ready(
    progress: _RlinfPegProgress | None,
    *,
    max_gap: float,
    yz_margin: float,
    require_grasp: bool,
    grasped: bool | None,
) -> bool:
    """Whether the peg front face is within a fixed physical mouth gap."""
    if progress is None:
        return False
    if require_grasp and grasped is not True:
        return False
    return bool(
        progress.mouth_axial_gap <= max_gap
        and progress.abs_y <= yz_margin * progress.hole_radius
        and progress.abs_z <= yz_margin * progress.hole_radius
    )


def _update_rlinf_progress_state(
    state: _RlinfProgressState,
    progress: _RlinfPegProgress | None,
    *,
    eligible: bool,
    stuck_chunks_before_takeover: int,
    min_x_progress: float,
    min_yz_progress: float,
    min_score_progress: float,
) -> tuple[_RlinfProgressState, bool, bool]:
    """Apply RLinf's consecutive no-progress chunk logic.

    Returns ``(new_state, trigger_takeover, improved)``. Leaving the eligible
    insertion region resets the monitor, exactly as RLinf does.
    """

    if not eligible or progress is None:
        return _RlinfProgressState(), False, False
    if not state.initialized:
        return (
            _RlinfProgressState(
                initialized=True,
                best_x=progress.hole_x,
                best_yz=progress.yz_distance,
                best_score=progress.score,
                stalled_chunks=0,
            ),
            False,
            False,
        )

    improved = bool(
        progress.hole_x > state.best_x + min_x_progress
        or progress.yz_distance < state.best_yz - min_yz_progress
        or progress.score > state.best_score + min_score_progress
    )
    stalled_chunks = 0 if improved else state.stalled_chunks + 1
    new_state = _RlinfProgressState(
        initialized=True,
        best_x=max(state.best_x, progress.hole_x) if improved else state.best_x,
        best_yz=min(state.best_yz, progress.yz_distance) if improved else state.best_yz,
        best_score=max(state.best_score, progress.score) if improved else state.best_score,
        stalled_chunks=stalled_chunks,
    )
    return new_state, stalled_chunks >= stuck_chunks_before_takeover, improved


def _parse_autonomous_schedule(schedule: str) -> list[tuple[int, int, int]]:
    """Parse "ep_start:count/period,..." into validated sorted entries."""
    entries: list[tuple[int, int, int]] = []
    for raw_chunk in schedule.split(","):
        chunk = raw_chunk.strip()
        if not chunk:
            continue
        ep_str, colon, fraction = chunk.partition(":")
        count_str, slash, period_str = fraction.partition("/")
        if not colon or not slash:
            raise ValueError(f"intervention_autonomous_schedule entries must use ep_start:count/period, got {chunk!r}.")
        ep_start = int(ep_str)
        count = int(count_str)
        period = int(period_str)
        if ep_start < 0:
            raise ValueError("autonomous schedule ep_start must be non-negative.")
        if period <= 0:
            raise ValueError("autonomous schedule period must be positive.")
        if count < 0 or count > period:
            raise ValueError("autonomous schedule count must be in [0, period].")
        entries.append((ep_start, count, period))
    entries.sort(key=lambda entry: entry[0])
    return entries


def _environment_episode_index(ep_idx: int, *, seed_cycle_length: int) -> int:
    """Map a training episode to the reset-seed offset used by ManiSkill."""
    if ep_idx < 0:
        raise ValueError("ep_idx must be non-negative.")
    if seed_cycle_length < 0:
        raise ValueError("seed_cycle_length must be non-negative.")
    return ep_idx if seed_cycle_length == 0 else ep_idx % seed_cycle_length


def _autonomous_probe_for_episode(args: Args, *, ep_idx: int, is_warmup: bool) -> bool:
    """Resolve whether an episode is fully autonomous under the active schedule."""
    if not args.intervention_enabled or is_warmup:
        return False

    active_entry: tuple[int, int, int] | None = None
    for entry in _parse_autonomous_schedule(args.intervention_autonomous_schedule):
        if ep_idx >= entry[0]:
            active_entry = entry
        else:
            break
    if active_entry is not None:
        ep_start, count, period = active_entry
        return (ep_idx - ep_start) % period < count

    every_n = int(args.intervention_autonomous_every_n_episodes)
    return every_n > 0 and (ep_idx + 1) % every_n == 0


def _intervention_pre_gap_for_episode(args: Args, *, ep_idx: int) -> float:
    """Resolve a reproducible per-episode MPLib pre-insert gap."""
    gap_min = float(args.intervention_mp_pre_gap_min)
    gap_max = float(args.intervention_mp_pre_gap_max)
    if gap_min == 0.0 and gap_max == 0.0:
        return float(args.intervention_mp_pre_gap)
    # Keep the curriculum independent of rollout length and the global replay
    # RNG: the same env seed and episode always receive the same gap.
    seed_sequence = np.random.SeedSequence([int(args.seed), int(ep_idx), 0x50474550])
    rng = np.random.default_rng(seed_sequence)
    return float(rng.uniform(gap_min, gap_max))


def _counts_as_rl_step(
    *,
    intervention_enabled: bool,
    td3_active: bool,
    handoff_active: bool,
) -> bool:
    """Return whether the current control step belongs to the RL-controlled tail.

    Intervention runs enter their RL tail only after the critical-region gate
    activates TD3.  The generic handoff flag is initialized to true when the
    separate handoff feature is disabled, so using it as a fallback during an
    intervention run incorrectly counts all pre-gate VLA steps.
    """
    if intervention_enabled:
        return td3_active
    return handoff_active


def _relabel_replay_items_with_mc_return(
    items: list[dict[str, Any]],
    *,
    label: str,
) -> list[dict[str, Any]]:
    """Return copies whose rewards are exact discounted returns-to-go.

    A chunk reward is already discounted within that chunk and ``discount`` is
    gamma raised to the number of executed low-level steps, so the backward
    recurrence is ``G_t = r_t + discount_t * G_{t+1}``.  Bootstrap is disabled
    because the observed suffix supplies the complete return.
    """
    relabeled_reversed: list[dict[str, Any]] = []
    return_to_go = 0.0
    for item in reversed(items):
        transition = item["transition"]
        return_to_go = float(transition.reward) + float(transition.discount) * return_to_go
        relabeled_reversed.append(
            {
                **item,
                "transition": dataclasses.replace(
                    transition,
                    reward=float(return_to_go),
                    bootstrap=False,
                ),
                "log_fields": {
                    **item["log_fields"],
                    "return_relabel": label,
                    "mc_return": float(return_to_go),
                },
            }
        )
    return list(reversed(relabeled_reversed))


def _mark_replay_items_as_success_anchors(items: list[dict[str, Any]], *, label: str) -> list[dict[str, Any]]:
    """Return copies included in success sampling without changing reward."""
    return [
        {
            **item,
            "transition": dataclasses.replace(item["transition"], success_anchor=True),
            "log_fields": {**item["log_fields"], "success_pool_anchor": label},
        }
        for item in items
    ]


def _set_replay_episode_outcome(items: list[dict[str, Any]], *, success: bool) -> list[dict[str, Any]]:
    """Return copies labeled for transition-level outcome-balanced replay."""
    return [
        {
            **item,
            "transition": dataclasses.replace(
                item["transition"],
                episode_success=bool(success),
            ),
            "log_fields": {
                **item["log_fields"],
                "episode_success": bool(success),
            },
        }
        for item in items
    ]


def _set_replay_actor_bc(
    items: list[dict[str, Any]],
    *,
    weight: float,
    target_executed_action: bool,
    label: str,
) -> list[dict[str, Any]]:
    """Return replay-item copies with outcome-aware Actor supervision."""
    result: list[dict[str, Any]] = []
    for item in items:
        transition = item["transition"]
        bc_target = transition.action if target_executed_action else transition.bc_target
        result.append(
            {
                **item,
                "transition": dataclasses.replace(
                    transition,
                    bc_target=bc_target,
                    actor_bc_weight=float(weight),
                ),
                "log_fields": {**item["log_fields"], "actor_bc_label": label},
            }
        )
    return result


def _set_replay_success_vla_bc(items: list[dict[str, Any]], *, success: bool) -> list[dict[str, Any]]:
    """Route an autonomous online episode without changing its VLA BC target.

    Successful Actor data retains the frozen VLA reference anchor. Failed
    Actor data remains available to both critics and the Actor's -Q objective,
    but receives zero direct action-BC weight. With
    ``delta_mask_with_actor_bc=True`` the failed data is strictly Actor-Q-only.
    """
    return _set_replay_actor_bc(
        items,
        weight=1.0 if success else 0.0,
        target_executed_action=False,
        label=("autonomous_success_vla_bc" if success else "autonomous_failure_actor_q_only"),
    )


def _defer_replay_until_episode_outcome(args: Args, *, is_warmup: bool) -> bool:
    """Whether this episode must be buffered before replay insertion.

    Intervention censoring always needs the terminal outcome. Fully autonomous
    runs defer only online episodes: either because success_vla needs the label,
    or because its matched all-BC control explicitly requests identical timing.
    """
    censor_intervention_replay = bool(args.intervention_enabled and args.intervention_censor_pre_takeover)
    defer_autonomous_online = bool(
        not is_warmup and (args.actor_bc_filter_mode == "success_vla" or args.defer_autonomous_replay_until_episode_end)
    )
    return censor_intervention_replay or defer_autonomous_online


def _retained_pre_takeover_failures(
    items: list[dict[str, Any]],
    *,
    mode: Literal["discard", "vla_bc", "q_only"],
) -> list[dict[str, Any]]:
    """Return TD3 pre-takeover chunks as terminal MC-zero failure data.

    Warmup executes the frozen VLA and therefore has source="online", so the
    source filter also prevents warmup reference actions from being mislabeled
    as TD3 failures. This labels only actions the online Actor actually ran.
    """
    if mode == "discard":
        return []
    failures = [item for item in items if item["transition"].source == "td3"]
    failures = _relabel_replay_items_with_mc_return(
        failures,
        label="intervention_failure_mc_zero",
    )
    return _set_replay_actor_bc(
        failures,
        weight=1.0 if mode == "vla_bc" else 0.0,
        target_executed_action=False,
        label=("intervention_failure_vla_bc" if mode == "vla_bc" else "intervention_failure_q_only"),
    )


@dataclasses.dataclass
class _DenseAnchorFeatures:
    state: np.ndarray
    reference_action: np.ndarray
    actor_action: np.ndarray


@dataclasses.dataclass
class _DenseOnlineTrace:
    observations: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    actions: list[np.ndarray] = dataclasses.field(default_factory=list)
    rewards: list[float] = dataclasses.field(default_factory=list)
    terminated: list[bool] = dataclasses.field(default_factory=list)
    truncated: list[bool] = dataclasses.field(default_factory=list)
    anchors: dict[int, _DenseAnchorFeatures] = dataclasses.field(default_factory=dict)


def _dense_anchor_from_decision(decision: _rlt_policy.ChunkDecision) -> _DenseAnchorFeatures:
    return _DenseAnchorFeatures(
        state=decision.state.astype(np.float32),
        reference_action=decision.reference_action.astype(np.float32),
        actor_action=decision.action.astype(np.float32),
    )


def _backfill_dense_anchor(
    observation: dict[str, Any],
    *,
    rlt_policy: _rlt_policy.RLTPolicy,
    args: Args,
) -> _DenseAnchorFeatures:
    """Infer the frozen VLA representation/reference for an unexecuted anchor."""
    ref_step = rlt_policy.adapter.infer_reference(observation)
    reference_action = ref_step.reference_action[: args.chunk_size, : args.action_dim].astype(np.float32)
    state = rlt_policy.adapter.build_rl_state(
        ref_step.pooled_embedding,
        ref_step.raw_proprio_state,
    ).astype(np.float32)
    actor_action = rlt_policy.agent.select_action(
        state,
        reference_action,
        exploration=False,
    ).astype(np.float32)
    return _DenseAnchorFeatures(
        state=state,
        reference_action=reference_action,
        actor_action=actor_action,
    )


def _build_dense_online_replay_items(
    trace: _DenseOnlineTrace,
    *,
    rlt_policy: _rlt_policy.RLTPolicy,
    args: Args,
    ep_idx: int,
    is_warmup: bool,
) -> list[dict[str, Any]]:
    """Build overlapping post-handoff transitions without perturbing rollout RNG.

    Boundary anchors reuse the VLA call that drove collection. Intermediate
    stride anchors require extra frozen-VLA calls; their NumPy/PyTorch RNG
    consumption is restored afterwards so the next episode's rollout stream is
    not changed merely by replay feature backfill.
    """
    num_steps = len(trace.actions)
    if not num_steps:
        return []
    if len(trace.observations) != num_steps + 1:
        raise RuntimeError(
            f"Dense trace observation/action mismatch: observations={len(trace.observations)} actions={num_steps}."
        )
    if not (len(trace.rewards) == len(trace.terminated) == len(trace.truncated) == num_steps):
        raise RuntimeError("Dense trace step fields have inconsistent lengths.")

    windows = _dense_window_ranges(
        num_steps,
        chunk_size=args.chunk_size,
        stride=args.online_replay_stride,
    )
    needed_anchors: set[int] = {start for start, _ in windows}
    for start, stop in windows:
        window_terminated = any(trace.terminated[start:stop])
        window_truncated = any(trace.truncated[start:stop])
        bootstrap = not window_terminated and (not window_truncated or args.bootstrap_on_timeout)
        if bootstrap:
            needed_anchors.add(stop)

    missing = sorted(needed_anchors.difference(trace.anchors))
    if missing:
        numpy_rng_state = np.random.get_state()
        torch_rng_state = torch.random.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            for anchor_idx in missing:
                trace.anchors[anchor_idx] = _backfill_dense_anchor(
                    trace.observations[anchor_idx],
                    rlt_policy=rlt_policy,
                    args=args,
                )
        finally:
            np.random.set_state(numpy_rng_state)
            torch.random.set_rng_state(torch_rng_state)
            if cuda_rng_states is not None:
                torch.cuda.set_rng_state_all(cuda_rng_states)

    replay_items: list[dict[str, Any]] = []
    source = "online" if is_warmup else "td3"
    for start, stop in windows:
        current = trace.anchors[start]
        executed_actions = trace.actions[start:stop]
        stored_action = _pad_action_chunk(executed_actions, args)
        executed_steps = stop - start
        reward = sum(
            (args.discount_gamma**offset) * float(step_reward)
            for offset, step_reward in enumerate(trace.rewards[start:stop])
        )
        terminated = any(trace.terminated[start:stop])
        # Success/termination can coincide with the final allowed control step.
        # Match boundary replay: a true terminal takes priority over timeout.
        truncated = any(trace.truncated[start:stop]) and not terminated
        bootstrap = bool(not terminated and (not truncated or args.bootstrap_on_timeout))
        if bootstrap:
            next_anchor = trace.anchors[stop]
            next_state = next_anchor.state
            next_reference = next_anchor.reference_action
        else:
            next_state = current.state
            next_reference = np.zeros_like(current.reference_action)

        replay_items.append(
            {
                "transition": _replay_buffer.ChunkTransition(
                    state=current.state,
                    action=stored_action.astype(np.float32),
                    reference_action=current.reference_action,
                    next_reference_action=next_reference.astype(np.float32),
                    reward=float(reward),
                    next_state=next_state.astype(np.float32),
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    bootstrap=bootstrap,
                    discount=float(args.discount_gamma**executed_steps),
                    executed_steps=int(executed_steps),
                    bc_target=current.reference_action,
                    actor_bc_weight=1.0,
                    episode_id=int(ep_idx),
                    is_warmup=bool(is_warmup),
                    source=source,
                ),
                "log_fields": {
                    "online_replay_stride": int(args.online_replay_stride),
                    "dense_anchor_step": int(start),
                    "dense_window_steps": int(executed_steps),
                    "actor_reference_l1": float(np.mean(np.abs(current.actor_action - current.reference_action))),
                    "actor_reference_linf": float(np.max(np.abs(current.actor_action - current.reference_action))),
                    "executed_reference_l1": float(np.mean(np.abs(stored_action - current.reference_action))),
                    "action_abs_mean": float(np.mean(np.abs(stored_action))),
                    "action_abs_max": float(np.max(np.abs(stored_action))),
                    "action_saturation_fraction": float(np.mean(np.abs(stored_action) >= 0.999)),
                    "state_mean": float(np.mean(current.state)),
                    "state_std": float(np.std(current.state)),
                    "state_abs_max": float(np.max(np.abs(current.state))),
                },
            }
        )
    return replay_items


def _run_episode(
    *,
    env: _maniskill_env.ManiSkillEnv,
    obs_dict: dict,
    rlt_policy: _rlt_policy.RLTPolicy,
    buffer: _replay_buffer.ChunkReplayBuffer,
    args: Args,
    ep_idx: int,
    run_dir: pathlib.Path,
    is_warmup: bool,
    training_log_path: pathlib.Path,
) -> tuple[dict[str, Any], int, int]:
    if args.pooling in (*_token_subset.DYNAMIC_MODES, *_full_subset.MODES):
        rlt_policy.adapter.reset_dynamic_readout(args.seed_torch, ep_idx, evaluation=False)
    elif args.pooling in _token_subset.TEMPORAL_MODES:
        rlt_policy.adapter.reset_readout_history()
    chunks = 0
    updates = 0
    success = False
    error_msg: str | None = None
    frames: list[np.ndarray] = [
        _annotate_frame(
            _episode_video_frame(obs_dict, args.video_layout),
            phase="VLA",
            tag="warmup" if is_warmup else "online",
        )
    ]

    episode_start_time = time.perf_counter()
    current_grace = _grace_for_episode(args, ep_idx)
    if is_warmup and args.intervention_warmup_grace_steps >= 0:
        current_grace = int(args.intervention_warmup_grace_steps)
    effective_intervention_trigger = (
        "fixed"
        if (is_warmup and args.intervention_trigger == "charger_progress" and args.intervention_warmup_grace_steps >= 0)
        else args.intervention_trigger
    )
    autonomous_probe = _autonomous_probe_for_episode(
        args,
        ep_idx=ep_idx,
        is_warmup=is_warmup,
    )
    intervention_pre_gap_episode = _intervention_pre_gap_for_episode(args, ep_idx=ep_idx)
    # Outcome-gated V68 and its V67 all-BC control use the same episode-end replay
    # insertion/update schedule. Warmup remains historical per-chunk insertion.
    dense_replay = args.online_replay_stride > 0
    defer_replay_for_outcome = dense_replay or _defer_replay_until_episode_outcome(
        args,
        is_warmup=is_warmup,
    )
    current_obs = obs_dict
    handoff_active = not args.handoff_enabled
    handoff_step_actual: int | None = None
    handoff_mouth_gap_actual: float | None = None
    handoff_tip_x_actual: float | None = None
    handoff_peg_half_length: float | None = None
    handoff_yz_distance_actual: float | None = None
    handoff_charger_pose_actual: dict[str, float] | None = None
    handoff_charger_mouth_actual: dict[str, float] | None = None
    handoff_lift_upright_actual: dict[str, Any] | None = None
    rl_steps = 0
    close_region_step: int | None = None
    td3_active = False
    td3_step_actual: int | None = None
    # Corrective-intervention progress tracking (best distance + last improvement).
    best_distance: float | None = None
    last_improve_step: int | None = None
    rlinf_progress_state = _RlinfProgressState()
    charger_progress_state = _ChargerProgressState()
    intervention_active = False
    intervention_used = False
    intervention_step_actual: int | None = None
    intervention_trigger_reason_actual: str | None = None
    intervention_steps = 0
    # B2 hand-back: set once mplib has aligned and returned control to TD3 for the
    # insert. Blocks further mplib triggers this episode (TD3 finishes on its own).
    handback_done = False
    # Hand-back active for THIS episode (curriculum gate on episode index).
    handback_on = bool(args.intervention_handback) and ep_idx >= int(args.intervention_handback_after_episode)
    interv_state: dict[str, Any] = {"inserting": False}
    # mplib label saturation diagnostics (pos+rot dims, pre-clip).
    interv_label_sat_frac: list[float] = []
    interv_label_absmax: list[float] = []
    pending_replay: list[dict[str, Any]] = []
    dense_trace = _DenseOnlineTrace()
    replay_chunks_discarded = 0
    pre_takeover_failure_chunks = 0

    def run_update_block(n_updates: int) -> dict[str, float]:
        nonlocal updates
        metrics_acc = collections.defaultdict(list)
        for _ in range(n_updates):
            batch = buffer.sample(args.batch_size)
            metrics = rlt_policy.agent.update(
                batch.to_torch(rlt_policy.agent.device),
                bc_beta=args.warmup_bc_beta if is_warmup else args.bc_beta,
            )
            for key, value in metrics.items():
                metrics_acc[key].append(value)
        updates += n_updates
        return {key: float(np.mean(values)) for key, values in metrics_acc.items()}

    def commit_replay_item(item: dict[str, Any]) -> None:
        nonlocal chunks, updates
        transition = item["transition"]
        buffer.add(transition)
        chunks += 1
        if not _sft_replay.training_replay_ready(buffer, args):
            return

        n_updates = _num_updates_for_stored_chunk(args, executed_steps=int(transition.executed_steps))
        if n_updates <= 0:
            return
        mean_metrics = run_update_block(n_updates)

        log_fields = item["log_fields"]
        with training_log_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "episode": ep_idx,
                        "chunk": chunks,
                        "source": transition.source,
                        "training_phase": "warmup" if is_warmup else "online",
                        "update_schedule": "per_chunk",
                        "n_updates": n_updates,
                        "replay_size": buffer.size,
                        **log_fields,
                        **mean_metrics,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    while not env.done and not env.timeout():
        try:
            # openpi-RLT-style: optionally execute the deterministic mean (no noise
            # on the executed chunk). Exploration noise still lives in the TD3
            # update (target + -Q), it just never reaches the gripper/pose dims of
            # the action the robot actually runs -> no jitter, stable grasp.
            explore_this_chunk = (not is_warmup) and (not args.execution_deterministic)
            decision = rlt_policy.infer_chunk(
                current_obs,
                exploration=explore_this_chunk,
                representation_override=_privileged_pose_representation(env, args.rl_state_source),
            )
            handoff_distance = env.peg_hole_distance()
            rlinf_progress = _rlinf_peg_progress(
                env,
                yz_weight=args.intervention_rlinf_progress_yz_weight,
            )
            charger_progress = (
                _charger_progress(
                    env,
                    angle_length=args.intervention_charger_angle_length,
                )
                if args.intervention_trigger == "charger_progress"
                else None
            )
            grasped = env.rlinf_consecutive_grasped(min_steps=5)
            object_grasped = env.object_grasped()
            charger_progress_improved = False
            trigger = False
            trigger_reason: str | None = None
            if args.intervention_enabled:
                if args.intervention_region_mode == "rlinf":
                    enter_td3_region = _rlinf_region_ready(
                        rlinf_progress,
                        x_min=args.intervention_rlinf_actor_x_min,
                        yz_margin=args.intervention_rlinf_actor_yz_margin,
                        require_grasp=args.intervention_rlinf_require_grasp,
                        grasped=grasped,
                    )
                else:
                    enter_td3_region = bool(
                        handoff_distance is not None and handoff_distance <= args.intervention_distance_threshold
                    )
                if enter_td3_region and close_region_step is None:
                    close_region_step = int(env.control_steps)
                    td3_active = True
                    td3_step_actual = int(env.control_steps)
                    best_distance = handoff_distance
                    last_improve_step = int(env.control_steps)
                    logger.info(
                        "episode %d td3 started at step=%d distance=%.4f",
                        ep_idx,
                        env.control_steps,
                        float(handoff_distance),
                    )
                if td3_active and not intervention_active and not handback_done and not autonomous_probe:
                    steps_in_region = env.control_steps - close_region_step
                    if effective_intervention_trigger == "fixed":
                        # Fixed window: switch the instant the attempt window is
                        # used up. grace=0 hands over to mplib immediately, so the
                        # close region is filled with pure mplib insertion demos.
                        trigger = steps_in_region >= current_grace
                        trigger_reason = "fixed"
                    elif effective_intervention_trigger == "corrective":
                        # Corrective: track TD3's insertion progress and only
                        # rescue when it stalls or over-budgets after the min window.
                        if handoff_distance is not None:
                            if (
                                best_distance is None
                                or handoff_distance < best_distance - args.intervention_progress_eps
                            ):
                                best_distance = handoff_distance
                                last_improve_step = int(env.control_steps)
                        past_min_window = steps_in_region >= current_grace
                        stalled = (
                            last_improve_step is not None
                            and env.control_steps - last_improve_step >= args.intervention_stall_patience
                        )
                        over_budget = steps_in_region >= args.intervention_max_attempt_steps
                        trigger = past_min_window and (stalled or over_budget)
                        trigger_reason = "stall" if stalled else "budget"
                    elif effective_intervention_trigger == "rlinf_progress":
                        progress_eligible = _rlinf_region_ready(
                            rlinf_progress,
                            x_min=args.intervention_rlinf_takeover_x_min,
                            yz_margin=args.intervention_rlinf_takeover_yz_margin,
                            require_grasp=args.intervention_rlinf_require_grasp,
                            grasped=grasped,
                        )
                        rlinf_progress_state, trigger, progress_improved = _update_rlinf_progress_state(
                            rlinf_progress_state,
                            rlinf_progress,
                            eligible=progress_eligible,
                            stuck_chunks_before_takeover=args.intervention_rlinf_stuck_chunks,
                            min_x_progress=args.intervention_rlinf_min_x_progress,
                            min_yz_progress=args.intervention_rlinf_min_yz_progress,
                            min_score_progress=args.intervention_rlinf_min_score_progress,
                        )
                        trigger_reason = "rlinf_stalled_progress"
                        if progress_eligible:
                            logger.debug(
                                "episode %d RLinf progress x=%.4f yz=%.4f score=%.4f improved=%s stalled=%d/%d",
                                ep_idx,
                                rlinf_progress.hole_x,
                                rlinf_progress.yz_distance,
                                rlinf_progress.score,
                                progress_improved,
                                rlinf_progress_state.stalled_chunks,
                                args.intervention_rlinf_stuck_chunks,
                            )
                    elif effective_intervention_trigger == "charger_progress":
                        charger_progress_state, stalled_trigger, charger_progress_improved = (
                            _update_charger_progress_state(
                                charger_progress_state,
                                charger_progress,
                                stuck_chunks_before_takeover=args.intervention_charger_stuck_chunks,
                                min_axial_progress=args.intervention_charger_min_axial_progress,
                                min_tip_lateral_progress=(args.intervention_charger_min_tip_lateral_progress),
                                min_angle_progress_deg=(args.intervention_charger_min_angle_progress_deg),
                                min_score_progress=args.intervention_charger_min_score_progress,
                            )
                        )
                        lost_grasp = object_grasped is False
                        regressed = bool(
                            handoff_distance is not None and handoff_distance > args.intervention_charger_max_distance
                        )
                        missing_geometry = charger_progress is None and steps_in_region >= max(
                            current_grace,
                            args.intervention_charger_min_attempt_steps,
                        )
                        trigger_reason = _charger_takeover_reason(
                            steps_in_region=steps_in_region,
                            min_attempt_steps=args.intervention_charger_min_attempt_steps,
                            max_attempt_steps=args.intervention_max_attempt_steps,
                            stalled=stalled_trigger,
                            lost_grasp=lost_grasp,
                            regressed=regressed,
                            missing_geometry=missing_geometry,
                        )
                        trigger = trigger_reason is not None
                        if charger_progress is not None:
                            logger.debug(
                                "episode %d Charger progress depth=%.4f axial=%.4f "
                                "tip_lateral=%.4f angle=%.2f score=%.4f improved=%s stalled=%d/%d",
                                ep_idx,
                                charger_progress.depth,
                                charger_progress.axial_error,
                                charger_progress.tip_lateral,
                                charger_progress.full_angle_deg,
                                charger_progress.score,
                                charger_progress_improved,
                                charger_progress_state.stalled_chunks,
                                args.intervention_charger_stuck_chunks,
                            )
                    else:
                        raise ValueError(f"Unknown intervention trigger {effective_intervention_trigger!r}.")
                    if args.intervention_trigger == "charger_progress" and charger_progress is not None:
                        with (run_dir / "intervention_progress.jsonl").open("a", encoding="utf-8") as f:
                            f.write(
                                json.dumps(
                                    {
                                        "episode": ep_idx,
                                        "warmup": bool(is_warmup),
                                        "control_steps": int(env.control_steps),
                                        "steps_in_region": int(steps_in_region),
                                        "effective_trigger": effective_intervention_trigger,
                                        "depth": charger_progress.depth,
                                        "axial_error": charger_progress.axial_error,
                                        "tip_lateral": charger_progress.tip_lateral,
                                        "full_angle_deg": charger_progress.full_angle_deg,
                                        "score": charger_progress.score,
                                        "improved": bool(charger_progress_improved),
                                        "stalled_chunks": int(charger_progress_state.stalled_chunks),
                                        "past_min_attempt": bool(
                                            steps_in_region >= args.intervention_charger_min_attempt_steps
                                        ),
                                        "distance": handoff_distance,
                                        "grasped": object_grasped,
                                        "takeover": bool(trigger),
                                        "takeover_reason": trigger_reason if trigger else None,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    if trigger:
                        intervention_active = True
                        intervention_used = True
                        intervention_step_actual = int(env.control_steps)
                        intervention_trigger_reason_actual = trigger_reason
                        interv_state = {"inserting": False}
                        logger.info(
                            "episode %d intervention(%s) started at step=%d grace=%d "
                            "distance=%.4f best=%.4f stalled_chunks=%d",
                            ep_idx,
                            trigger_reason,
                            env.control_steps,
                            current_grace,
                            float(handoff_distance) if handoff_distance is not None else float("nan"),
                            float(best_distance) if best_distance is not None else float("nan"),
                            (
                                charger_progress_state.stalled_chunks
                                if effective_intervention_trigger == "charger_progress"
                                else rlinf_progress_state.stalled_chunks
                            ),
                        )
            elif (
                args.handoff_enabled
                and not handoff_active
                and _online_handoff_ready(
                    env=env,
                    args=args,
                    distance=handoff_distance,
                    rlinf_progress=rlinf_progress,
                    grasped=grasped,
                )
            ):
                handoff_active = True
                handoff_step_actual = int(env.control_steps)
                if args.handoff_mode == "lift_upright":
                    handoff_lift_upright_actual = _lift_stable_handoff.ready(env, args)
                if args.handoff_mode == "charger_pose":
                    handoff_charger_pose_actual = _charger_pose_handoff_gate(env, args)
                elif args.handoff_mode == "mouth_gap" and env.env_id == "PlugCharger-v1":
                    handoff_charger_mouth_actual = _charger_handoff.charger_mouth_gap_gate(
                        env,
                        max_gap=args.handoff_mouth_gap_threshold,
                        max_lateral=args.handoff_charger_mouth_lateral_threshold,
                        require_grasp=args.handoff_mouth_require_grasp,
                    )
                    if handoff_charger_mouth_actual is not None:
                        handoff_mouth_gap_actual = float(handoff_charger_mouth_actual["mouth_gap"])
                        handoff_tip_x_actual = float(handoff_charger_mouth_actual["tip_x"])
                        handoff_yz_distance_actual = float(
                            math.hypot(
                                handoff_charger_mouth_actual["abs_y"],
                                handoff_charger_mouth_actual["abs_z"],
                            )
                        )
                if rlinf_progress is not None:
                    handoff_mouth_gap_actual = float(rlinf_progress.mouth_axial_gap)
                    handoff_tip_x_actual = float(rlinf_progress.hole_x)
                    handoff_peg_half_length = float(rlinf_progress.peg_half_length)
                    handoff_yz_distance_actual = float(rlinf_progress.yz_distance)

            # A mouth-gap crossing may interrupt a pre-handoff VLA chunk below.
            # Only a chunk that starts after activation belongs in replay.
            handoff_active_at_chunk_start = handoff_active

            # Before handoff, always execute the frozen VLA reference and skip
            # replay/update. After handoff, warmup episodes still execute the
            # reference but are stored as successful-prior data for the critic.
            if args.intervention_enabled:
                use_td3_actor = td3_active and not is_warmup
                chunk_action = decision.action if use_td3_actor else decision.reference_action.copy()
                if intervention_active:
                    # Executed action is the scripted geometry controller, not VLA/TD3.
                    phase_label = "SCRIPT"
                else:
                    phase_label = "TD3" if use_td3_actor else "VLA"
                if intervention_active:
                    tag_label = "intervention"
                elif td3_active and is_warmup:
                    tag_label = "warmup-td3-window"
                else:
                    tag_label = "online" if td3_active else ("warmup" if is_warmup else "online")
            else:
                use_reference = (not handoff_active) or is_warmup
                chunk_action = decision.reference_action.copy() if use_reference else decision.action
                phase_label = "VLA" if use_reference else "TD3"
                tag_label = "warmup" if is_warmup else "online"

            dense_record_this_chunk = bool(dense_replay and handoff_active_at_chunk_start)
            if dense_record_this_chunk:
                if not dense_trace.observations:
                    dense_trace.observations.append(current_obs)
                dense_trace.anchors[len(dense_trace.actions)] = _dense_anchor_from_decision(decision)

            chunk_reward = 0.0
            discount_inside = 1.0
            done_in_chunk = False
            terminated_in_chunk = False
            truncated_in_chunk = False
            next_obs = current_obs
            steps_executed = 0
            executed_actions: list[np.ndarray] = []
            for step_in_chunk in range(args.chunk_size):
                if intervention_active:
                    debug_tag = None
                    if args.intervention_debug and intervention_steps % max(1, args.intervention_debug_every) == 0:
                        debug_tag = f"ep{ep_idx} t{int(env.control_steps)}"
                    if args.intervention_use_mplib:
                        if not interv_state.get("mp_started"):
                            ok = env.mp_begin_intervention(
                                pre_insert_gap=intervention_pre_gap_episode,
                                insert_push=args.intervention_mp_insert_push,
                                refine_iters=args.intervention_mp_refine_iters,
                                vel_limit=args.intervention_mp_vel_limit,
                                acc_limit=args.intervention_mp_acc_limit,
                                stop_before_insert=handback_on,
                            )
                            interv_state["mp_started"] = bool(ok)
                        mp_out = env.mp_step(gripper_close=True, debug_tag=debug_tag)
                        next_obs = mp_out["obs"]
                        reward = mp_out["reward"]
                        done_flag = mp_out["done"]
                        step_info = mp_out["info"]
                        # B2: mplib has run out its align/refine plan -> ready to
                        # hand control back to TD3 for the final insert.
                        if handback_on and mp_out.get("mp_done"):
                            interv_state["handback_ready"] = True
                        # Label the executed mplib motion in the SAME action space
                        # the policy/buffer use: joint-delta (pd_joint_delta_pos)
                        # from the achieved arm qpos delta, else ee-delta from the
                        # achieved TCP delta.
                        if args.control_mode == "pd_joint_delta_pos":
                            env_action = _joint_delta_label_from_qpos(mp_out, args)
                            _lbl = np.abs(env_action[:7])
                        else:
                            env_action = _ee_delta_label_from_tcp(mp_out, args)
                            # pos+rot dims 0:6; gripper dim 6 is a constant, skip it
                            _lbl = np.abs(env_action[:6])
                        interv_label_sat_frac.append(float(np.mean(_lbl >= 0.999)))
                        interv_label_absmax.append(float(_lbl.max()))
                        env_action = np.clip(env_action, args.action_low, args.action_high).astype(np.float32)
                        executed_actions.append(env_action.copy())
                    else:
                        env_action = _scripted_intervention_action(env, args, state=interv_state, debug_tag=debug_tag)
                        env_action = np.clip(env_action, args.action_low, args.action_high).astype(np.float32)
                        executed_actions.append(env_action.copy())
                        next_obs, reward, done_flag, step_info = env.step(env_action)
                else:
                    env_action = chunk_action[step_in_chunk]
                    env_action = np.clip(env_action, args.action_low, args.action_high).astype(np.float32)
                    executed_actions.append(env_action.copy())
                    next_obs, reward, done_flag, step_info = env.step(env_action)
                steps_executed += 1
                if _counts_as_rl_step(
                    intervention_enabled=args.intervention_enabled,
                    td3_active=td3_active,
                    handoff_active=handoff_active,
                ):
                    if args.intervention_enabled and intervention_active:
                        intervention_steps += 1
                    rl_steps += 1
                chunk_reward += discount_inside * float(reward)
                discount_inside *= args.discount_gamma
                frames.append(
                    _annotate_frame(
                        _episode_video_frame(next_obs, args.video_layout),
                        phase=phase_label,
                        tag=tag_label,
                    )
                )
                step_terminated = bool(step_info.get("terminated", done_flag)) or bool(done_flag)
                step_truncated = bool(step_info.get("truncated", False)) or env.timeout()
                if dense_record_this_chunk:
                    dense_trace.actions.append(env_action.copy())
                    dense_trace.rewards.append(float(reward))
                    dense_trace.terminated.append(bool(step_terminated))
                    dense_trace.truncated.append(bool(step_truncated))
                    dense_trace.observations.append(next_obs)
                if step_terminated:
                    done_in_chunk = True
                    terminated_in_chunk = True
                    success = success or bool(done_flag)
                    break
                if step_truncated:
                    truncated_in_chunk = True
                    break

                if (
                    not args.intervention_enabled
                    and args.handoff_enabled
                    and args.handoff_mode == "lift_height"
                    and not handoff_active
                    and _online_handoff_ready(env=env, args=args, distance=None)
                ):
                    handoff_active = True
                    handoff_step_actual = int(env.control_steps)
                    logger.info(
                        "episode %d Stack lift-height handoff at step=%d lift=%.4f",
                        ep_idx,
                        env.control_steps,
                        env.object_lift_height(),
                    )
                    break

                if (
                    not args.intervention_enabled
                    and args.handoff_enabled
                    and args.handoff_mode == "lift_upright"
                    and not handoff_active
                ):
                    gate = _lift_stable_handoff.ready(env, args)
                    if gate is not None:
                        handoff_active = True
                        handoff_step_actual = int(env.control_steps)
                        handoff_lift_upright_actual = gate
                        logger.info("episode %d Lift upright handoff: %s", ep_idx, gate)
                        break  # Fresh Base/TD3 inference, not the stale remainder of this chunk.

                # The 3/4 cm physical mouth gates must not be quantized to the
                # next 10-step chunk boundary. Check after every executed VLA
                # control action, stop the rest of that VLA chunk on crossing,
                # and let the next outer iteration infer a fresh TD3 chunk.
                if (
                    not args.intervention_enabled
                    and args.handoff_enabled
                    and args.handoff_mode == "mouth_gap"
                    and not handoff_active
                ):
                    charger_mouth_gate = None
                    step_progress = None
                    if env.env_id == "PlugCharger-v1":
                        charger_mouth_gate = _charger_handoff.charger_mouth_gap_gate(
                            env,
                            max_gap=args.handoff_mouth_gap_threshold,
                            max_lateral=args.handoff_charger_mouth_lateral_threshold,
                            require_grasp=args.handoff_mouth_require_grasp,
                        )
                        mouth_ready = charger_mouth_gate is not None
                    else:
                        step_progress = _rlinf_peg_progress(
                            env,
                            yz_weight=args.intervention_rlinf_progress_yz_weight,
                        )
                        step_grasped = env.rlinf_consecutive_grasped(min_steps=5)
                        mouth_ready = _mouth_gap_region_ready(
                            step_progress,
                            max_gap=args.handoff_mouth_gap_threshold,
                            yz_margin=args.handoff_mouth_yz_margin,
                            require_grasp=args.handoff_mouth_require_grasp,
                            grasped=step_grasped,
                        )
                    if mouth_ready:
                        handoff_active = True
                        handoff_step_actual = int(env.control_steps)
                        if charger_mouth_gate is not None:
                            handoff_charger_mouth_actual = charger_mouth_gate
                            handoff_mouth_gap_actual = float(charger_mouth_gate["mouth_gap"])
                            handoff_tip_x_actual = float(charger_mouth_gate["tip_x"])
                            handoff_yz_distance_actual = float(
                                math.hypot(charger_mouth_gate["abs_y"], charger_mouth_gate["abs_z"])
                            )
                        elif step_progress is not None:
                            handoff_mouth_gap_actual = float(step_progress.mouth_axial_gap)
                            handoff_tip_x_actual = float(step_progress.hole_x)
                            handoff_peg_half_length = float(step_progress.peg_half_length)
                            handoff_yz_distance_actual = float(step_progress.yz_distance)
                        if charger_mouth_gate is not None:
                            logger.info(
                                "episode %d charger mouth-gap TD3 handoff at step=%d metrics=%s",
                                ep_idx,
                                env.control_steps,
                                charger_mouth_gate,
                            )
                        else:
                            logger.info(
                                "episode %d mouth-gap TD3 handoff at step=%d "
                                "gap=%.4f tip_x=%.4f half_length=%.4f yz=%.4f",
                                ep_idx,
                                env.control_steps,
                                handoff_mouth_gap_actual,
                                handoff_tip_x_actual,
                                handoff_peg_half_length,
                                handoff_yz_distance_actual,
                            )
                        break

                if (
                    not args.intervention_enabled
                    and args.handoff_enabled
                    and args.handoff_mode == "charger_pose"
                    and not handoff_active
                ):
                    pose_gate = _charger_pose_handoff_gate(env, args)
                    if pose_gate is not None:
                        handoff_active = True
                        handoff_step_actual = int(env.control_steps)
                        handoff_charger_pose_actual = pose_gate
                        logger.info(
                            "episode %d charger-pose handoff step=%d metrics=%s", ep_idx, env.control_steps, pose_gate
                        )
                        # Discard the remaining Base actions and infer again at
                        # the actual handoff state. Pre-handoff data is not replay.
                        break

            should_store = td3_active if args.intervention_enabled else handoff_active_at_chunk_start

            if not should_store:
                current_obs = next_obs
                if terminated_in_chunk or truncated_in_chunk:
                    break
                continue

            autonomous_limit_reached = bool(
                args.intervention_enabled
                and autonomous_probe
                and args.intervention_autonomous_max_steps > 0
                and rl_steps >= args.intervention_autonomous_max_steps
            )
            artificial_truncation = (
                (
                    args.intervention_enabled
                    and args.intervention_max_steps > 0
                    and intervention_steps >= args.intervention_max_steps
                )
                or (
                    not args.intervention_enabled
                    and args.max_rl_steps_after_handoff > 0
                    and rl_steps >= args.max_rl_steps_after_handoff
                )
                or autonomous_limit_reached
            )
            truncated_in_chunk = bool(truncated_in_chunk or (artificial_truncation and not terminated_in_chunk))
            if dense_record_this_chunk and artificial_truncation and not terminated_in_chunk:
                dense_trace.truncated[-1] = True
            bootstrap = bool(not terminated_in_chunk and (not truncated_in_chunk or args.bootstrap_on_timeout))
            if bootstrap:
                next_decision = rlt_policy.infer_chunk(
                    next_obs,
                    exploration=False,
                    representation_override=_privileged_pose_representation(env, args.rl_state_source),
                    **({"advance_readout_history": False} if args.pooling in (*_token_subset.STATEFUL_MODES, *_full_subset.MODES) else {}),
                )
                next_state = next_decision.state
                next_reference = next_decision.reference_action
                next_token_embeddings = next_decision.token_embeddings
                next_token_mask = next_decision.token_mask
            else:
                next_state = decision.state
                next_reference = np.zeros_like(decision.reference_action)
                # Terminal samples do not bootstrap, but fixed-shape replay
                # still needs a valid next-token slot. Reusing current tokens
                # cannot affect the TD target because bootstrap=False.
                next_token_embeddings = decision.token_embeddings
                next_token_mask = decision.token_mask

            discount_total = args.discount_gamma**steps_executed
            stored_action = _replay_action_chunk(
                executed_actions,
                planned_action=(None if intervention_active else chunk_action),
                args=args,
            )
            # Condition on the VLA reference. Use the mplib action as the BC target
            # during intervention, otherwise use the VLA reference.
            stored_reference = decision.reference_action
            actor_reference_delta = decision.action - stored_reference
            executed_reference_delta = stored_action - stored_reference
            rollout_diagnostics = {
                "actor_reference_l1": float(np.mean(np.abs(actor_reference_delta))),
                "actor_reference_linf": float(np.max(np.abs(actor_reference_delta))),
                "executed_reference_l1": float(np.mean(np.abs(executed_reference_delta))),
                "action_abs_mean": float(np.mean(np.abs(stored_action))),
                "action_abs_max": float(np.max(np.abs(stored_action))),
                "action_saturation_fraction": float(np.mean(np.abs(stored_action) >= 0.999)),
                "state_mean": float(np.mean(decision.state)),
                "state_std": float(np.std(decision.state)),
                "state_abs_max": float(np.max(np.abs(decision.state))),
                "charger_depth": charger_progress.depth if charger_progress is not None else None,
                "charger_axial_error": (charger_progress.axial_error if charger_progress is not None else None),
                "charger_tip_lateral": (charger_progress.tip_lateral if charger_progress is not None else None),
                "charger_full_angle_deg": (charger_progress.full_angle_deg if charger_progress is not None else None),
                "charger_progress_score": (charger_progress.score if charger_progress is not None else None),
                "charger_progress_improved": bool(charger_progress_improved),
                "charger_stalled_chunks": int(charger_progress_state.stalled_chunks),
            }
            if args.intervention_enabled and intervention_active:
                # mplib chunk: anchor toward the successful insertion action.
                stored_bc_target = stored_action
            elif args.intervention_enabled and use_td3_actor and args.td3_attempt_bc == "action":
                # TD3 attempt segment, "action" variant: anchor toward the
                # actor's own executed action (let Q drive the policy).
                stored_bc_target = stored_action
            else:
                # Approach / warmup / TD3-attempt "vla" variant: anchor to VLA.
                stored_bc_target = decision.reference_action
            # Source tag for stratified sampling: "mplib" = scripted intervention
            # chunk, "td3" = actor-executed chunk (incl. the post-handback insert),
            # "online" = everything else (e.g. VLA approach in handoff mode).
            if args.intervention_enabled and intervention_active:
                stored_source = "mplib"
            elif phase_label == "TD3":
                stored_source = "td3"
            else:
                stored_source = "online"
            replay_item = {
                "transition": _replay_buffer.ChunkTransition(
                    state=decision.state.astype(np.float32),
                    action=stored_action.astype(np.float32),
                    reference_action=stored_reference.astype(np.float32),
                    next_reference_action=next_reference.astype(np.float32),
                    reward=chunk_reward,
                    next_state=next_state.astype(np.float32),
                    terminated=terminated_in_chunk,
                    truncated=truncated_in_chunk,
                    bootstrap=bootstrap,
                    discount=float(discount_total),
                    executed_steps=int(steps_executed),
                    bc_target=stored_bc_target.astype(np.float32),
                    # Outcome-filtered online transitions remain critic-only
                    # until the terminal episode outcome is known below.
                    # success_vla warmup deliberately preserves the historical
                    # all-sample VLA anchor.
                    actor_bc_weight=(
                        1.0
                        if (
                            args.actor_bc_filter_mode == "all"
                            or (args.actor_bc_filter_mode == "success_vla" and is_warmup)
                        )
                        else 0.0
                    ),
                    episode_id=int(ep_idx),
                    is_warmup=bool(is_warmup),
                    source=stored_source,
                    token_embeddings=(
                        decision.token_embeddings.astype(np.float16) if decision.token_embeddings is not None else None
                    ),
                    token_mask=decision.token_mask,
                    next_token_embeddings=(
                        next_token_embeddings.astype(np.float16) if next_token_embeddings is not None else None
                    ),
                    next_token_mask=next_token_mask,
                ),
                "log_fields": {
                    "handoff_mode": args.handoff_mode,
                    "handoff_distance": handoff_distance,
                    "intervention_used": intervention_used,
                    "intervention_active": intervention_active,
                    "intervention_step": intervention_step_actual,
                    "rlinf_hole_x": rlinf_progress.hole_x if rlinf_progress is not None else None,
                    "rlinf_yz_distance": rlinf_progress.yz_distance if rlinf_progress is not None else None,
                    "rlinf_progress_score": rlinf_progress.score if rlinf_progress is not None else None,
                    "peg_half_length": (rlinf_progress.peg_half_length if rlinf_progress is not None else None),
                    "mouth_axial_gap": (rlinf_progress.mouth_axial_gap if rlinf_progress is not None else None),
                    "rlinf_stalled_chunks": rlinf_progress_state.stalled_chunks,
                    "td3_active": td3_active,
                    "td3_step": td3_step_actual,
                    "autonomous_probe": autonomous_probe,
                    "intervention_pre_gap_episode": intervention_pre_gap_episode,
                    **rollout_diagnostics,
                },
            }
            if dense_replay:
                pass
            elif defer_replay_for_outcome:
                pending_replay.append(replay_item)
            else:
                commit_replay_item(replay_item)

            # B2 hand-back: mplib finished aligning -> return control to TD3 for the
            # final insert (so a self-completed insertion is credited to the policy,
            # source=td3). At most once per episode; mplib won't retrigger after.
            if handback_on and intervention_active and interv_state.get("handback_ready"):
                intervention_active = False
                handback_done = True
                interv_state["mp_started"] = False
                interv_state["handback_ready"] = False
                last_improve_step = int(env.control_steps)
                best_distance = env.peg_hole_distance()
                logger.info(
                    "episode %d hand-back to TD3 at step=%d (mplib aligned, TD3 finishes insert)",
                    ep_idx,
                    env.control_steps,
                )

            current_obs = next_obs
            if autonomous_limit_reached:
                break
            if (
                args.intervention_enabled
                and args.intervention_max_steps > 0
                and intervention_steps >= args.intervention_max_steps
            ):
                break
            if (
                not args.intervention_enabled
                and args.max_rl_steps_after_handoff > 0
                and rl_steps >= args.max_rl_steps_after_handoff
            ):
                break
            if done_in_chunk:
                break
        except Exception as exc:  # noqa: BLE001
            error_msg = str(exc)
            logger.exception("Episode %d caught exception: %s", ep_idx, exc)
            break

    if dense_replay and error_msg is None:
        pending_replay = _build_dense_online_replay_items(
            dense_trace,
            rlt_policy=rlt_policy,
            args=args,
            ep_idx=ep_idx,
            is_warmup=is_warmup,
        )

    if defer_replay_for_outcome:
        if error_msg is not None:
            selected_replay = []
        elif args.actor_bc_filter_mode == "success_vla":
            # Fully autonomous V68: Critic data and TD targets are unchanged;
            # only direct Actor supervision is routed by the terminal outcome.
            selected_replay = _set_replay_success_vla_bc(
                pending_replay,
                success=bool(success),
            )
        elif intervention_used:
            # Legacy mode censors the counterfactual TD3 attempt. Retained
            # failure modes instead define takeover as the policy's terminal
            # failure boundary, keeping only actually executed Actor chunks as
            # MC-zero data. Warmup VLA chunks are source="online" and excluded.
            failure_prefix = _retained_pre_takeover_failures(
                pending_replay,
                mode=args.intervention_pre_takeover_failure_mode,
            )
            pre_takeover_failure_chunks = len(failure_prefix)
            # Keep a successful expert suffix separately so its terminal credit
            # never leaks into the failure prefix through bootstrapping.
            if success:
                expert_suffix = [item for item in pending_replay if item["transition"].source == "mplib"]
                if args.actor_bc_filter_mode == "trusted_success":
                    expert_suffix = _set_replay_actor_bc(
                        expert_suffix,
                        weight=1.0,
                        target_executed_action=True,
                        label="trusted_expert_success",
                    )
                if args.intervention_success_all_chunks_in_success_pool:
                    expert_suffix = _mark_replay_items_as_success_anchors(
                        expert_suffix,
                        label="expert_success_suffix",
                    )
                if args.intervention_success_mc_return:
                    expert_suffix = _relabel_replay_items_with_mc_return(
                        expert_suffix,
                        label="expert_success_mc",
                    )
                selected_replay = failure_prefix + expert_suffix
            else:
                selected_replay = failure_prefix
        else:
            # Fully autonomous probes retain real successes and failures.
            selected_replay = pending_replay
            if args.actor_bc_filter_mode == "trusted_success":
                selected_replay = _set_replay_actor_bc(
                    selected_replay,
                    weight=1.0 if success else 0.0,
                    target_executed_action=bool(success),
                    label=("trusted_autonomous_success" if success else "autonomous_failure_q_only"),
                )
            if success and args.intervention_success_all_chunks_in_success_pool:
                selected_replay = _mark_replay_items_as_success_anchors(
                    selected_replay,
                    label="autonomous_success_episode",
                )
            if autonomous_probe and not success and args.intervention_autonomous_failure_mc_zero:
                selected_replay = _relabel_replay_items_with_mc_return(
                    selected_replay,
                    label="autonomous_failure_mc_zero",
                )
        # Label every deferred episode even under uniform replay. Sampling is
        # unchanged, but minibatch composition is now visible in diagnostics.
        selected_replay = _set_replay_episode_outcome(
            selected_replay,
            success=bool(success),
        )
        replay_chunks_discarded = len(pending_replay) - len(selected_replay)
        for replay_item in selected_replay:
            commit_replay_item(replay_item)

    # Streaming warmup transitions are inserted before the outcome is known.
    # Label them in-place at the boundary; deferred online episodes are already
    # labeled above, and this idempotently confirms the same outcome.
    if error_msg is None:
        buffer.label_episode_outcome(ep_idx, success=bool(success))

    episode_updates = _num_updates_after_episode(
        args,
        replay_ready=_sft_replay.training_replay_ready(buffer, args),
        episode_error=error_msg is not None,
    )
    if episode_updates > 0:
        mean_metrics = run_update_block(episode_updates)
        with training_log_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "episode": ep_idx,
                        "chunk": chunks,
                        "source": "episode_replay",
                        "training_phase": "warmup" if is_warmup else "online",
                        "update_schedule": "per_episode",
                        "episode_chunks_added": chunks,
                        "n_updates": episode_updates,
                        "replay_size": buffer.size,
                        **mean_metrics,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    episode_wall_time = time.perf_counter() - episode_start_time
    video_path: pathlib.Path | None = None
    save_video = args.save_video_every_n_episodes > 0 and ep_idx % args.save_video_every_n_episodes == 0
    if save_video and frames:
        suffix = "success" if success else "failure"
        stem = f"ep{ep_idx:05d}_{env.env_id}_{suffix}"
        try:
            video_path = _maniskill_env.save_episode_video(frames, run_dir / "videos", stem, fps=10)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to save video for episode %d: %s", ep_idx, exc)
            video_path = None

    record = {
        "ep_idx": ep_idx,
        "env_id": env.env_id,
        "task_suite_name": env.task_suite_name,
        "task_id": env.task_id,
        "task_description": env.task_description,
        "warmup": is_warmup,
        "success": bool(success),
        "wall_time_sec": float(episode_wall_time),
        "env_steps": int(env.env_steps),
        "control_steps": int(env.control_steps),
        "chunks": int(chunks),
        "updates": int(updates),
        "update_schedule": "per_episode" if args.updates_per_episode > 0 else "per_chunk",
        "online_replay_stride": int(args.online_replay_stride),
        "dense_raw_steps": len(dense_trace.actions),
        "replay_ready_size": int(_replay_ready_size(args)),
        "handoff_enabled": bool(args.handoff_enabled),
        "handoff_step": handoff_step_actual,
        "handoff_mode": args.handoff_mode,
        "handoff_distance_threshold": float(args.handoff_distance_threshold),
        "handoff_distance_require_grasp": bool(args.handoff_distance_require_grasp),
        "handoff_lift_height_threshold": float(args.handoff_lift_height_threshold),
        "handoff_lift_require_grasp": bool(args.handoff_lift_require_grasp),
        "handoff_charger_angle_threshold": float(args.handoff_charger_angle_threshold),
        "handoff_charger_pose_actual": handoff_charger_pose_actual,
        "handoff_charger_pose_lateral_threshold": float(args.handoff_charger_pose_lateral_threshold),
        "handoff_charger_fallback_distance_threshold": float(args.handoff_charger_fallback_distance_threshold),
        "handoff_charger_fallback_angle_threshold": float(args.handoff_charger_fallback_angle_threshold),
        "handoff_charger_fallback_pose_lateral_threshold": float(args.handoff_charger_fallback_pose_lateral_threshold),
        "handoff_charger_mouth_actual": handoff_charger_mouth_actual,
        "handoff_lift_upright_actual": handoff_lift_upright_actual,
        "handoff_mouth_gap_threshold": float(args.handoff_mouth_gap_threshold),
        "handoff_charger_mouth_lateral_threshold": float(args.handoff_charger_mouth_lateral_threshold),
        "handoff_mouth_gap_actual": handoff_mouth_gap_actual,
        "handoff_tip_x_actual": handoff_tip_x_actual,
        "handoff_peg_half_length": handoff_peg_half_length,
        "handoff_yz_distance_actual": handoff_yz_distance_actual,
        "intervention_enabled": bool(args.intervention_enabled),
        "intervention_region_mode": args.intervention_region_mode,
        "intervention_trigger": args.intervention_trigger,
        "effective_intervention_trigger": effective_intervention_trigger,
        "rlinf_stalled_chunks_final": int(rlinf_progress_state.stalled_chunks),
        "charger_stalled_chunks_final": int(charger_progress_state.stalled_chunks),
        "charger_best_axial_error": (
            float(charger_progress_state.best_axial_error) if charger_progress_state.initialized else None
        ),
        "charger_best_tip_lateral": (
            float(charger_progress_state.best_tip_lateral) if charger_progress_state.initialized else None
        ),
        "charger_best_angle_deg": (
            float(charger_progress_state.best_angle_deg) if charger_progress_state.initialized else None
        ),
        "charger_best_score": (
            float(charger_progress_state.best_score) if charger_progress_state.initialized else None
        ),
        "grace_steps_episode": int(current_grace),
        "autonomous_probe": bool(autonomous_probe),
        "autonomous_max_steps": int(args.intervention_autonomous_max_steps),
        "autonomous_step_scope": "critical_region",
        "replay_chunks_pending": len(pending_replay),
        "replay_chunks_discarded": int(replay_chunks_discarded),
        "pre_takeover_failure_chunks": int(pre_takeover_failure_chunks),
        "pre_takeover_failure_mode": args.intervention_pre_takeover_failure_mode,
        "td3_attempt_bc": args.td3_attempt_bc,
        "actor_bc_filter_mode": args.actor_bc_filter_mode,
        "defer_autonomous_replay_until_episode_end": bool(args.defer_autonomous_replay_until_episode_end),
        "intervention_used": bool(intervention_used),
        "intervention_step": intervention_step_actual,
        "intervention_trigger_reason": intervention_trigger_reason_actual,
        "intervention_steps": int(intervention_steps),
        "intervention_pre_gap_episode": float(intervention_pre_gap_episode),
        "interv_label_sat_frac": float(np.mean(interv_label_sat_frac)) if interv_label_sat_frac else 0.0,
        "interv_label_absmax": float(np.max(interv_label_absmax)) if interv_label_absmax else 0.0,
        "close_region_step": close_region_step,
        "td3_step": td3_step_actual,
        "rl_steps": int(rl_steps),
        "video_path": str(video_path) if video_path is not None else None,
        "error": error_msg,
    }
    return record, chunks, updates


def _preload_offline_npz_transitions(
    *,
    buffer: _replay_buffer.ChunkReplayBuffer,
    args: Args,
) -> dict[str, Any]:
    """Preload D1 base-VLA chunk transitions saved as per-episode npz files."""
    root = pathlib.Path(args.offline_npz_dir)
    if not root.exists():
        raise FileNotFoundError(f"offline_npz_dir not found: {root}")
    files = sorted(root.glob("ep_*.npz"))
    if not files:
        raise FileNotFoundError(f"No ep_*.npz files found in offline_npz_dir: {root}")

    required_fields = {
        "next_reference_action",
        "terminated",
        "truncated",
        "bootstrap",
        "executed_steps",
    }
    with np.load(files[0]) as first_data:
        missing = sorted(required_fields.difference(first_data.files))
    if missing:
        raise ValueError(
            "Offline shards use the legacy transition schema and cannot supply correct "
            f"ref_(t+c)/boundary semantics (missing {missing}). Regenerate them with the "
            "updated collect_offline_transitions_maniskill.py."
        )

    candidates: list[tuple[pathlib.Path, int]] = []
    file_success: dict[pathlib.Path, bool] = {}
    for path in files:
        with np.load(path) as data:
            n = int(data["state"].shape[0])
            ep_success = bool(data["success"][0]) if "success" in data and n > 0 else False
            file_success[path] = ep_success
            close_mask = np.asarray(data["in_close_region"], dtype=bool) if "in_close_region" in data else None
            if args.offline_success_only and not ep_success:
                continue
            for i in range(n):
                if args.offline_close_region_only and close_mask is not None and not bool(close_mask[i]):
                    continue
                candidates.append((path, i))

    if args.offline_preload_transitions > 0 and len(candidates) > args.offline_preload_transitions:
        rng = np.random.default_rng(args.seed)
        keep = rng.choice(len(candidates), size=args.offline_preload_transitions, replace=False)
        candidates = [candidates[int(i)] for i in np.sort(keep)]

    added = 0
    terminal_rewards = 0
    used_files: set[pathlib.Path] = set()
    success_files: set[pathlib.Path] = set()
    fail_files: set[pathlib.Path] = set()
    current_path: pathlib.Path | None = None
    data: Any | None = None
    try:
        for path, i in tqdm.tqdm(candidates, desc="preload offline npz"):
            if current_path != path:
                if data is not None:
                    data.close()
                data = np.load(path)
                current_path = path
            reward = float(data["reward"][i])
            if reward > 0.0:
                terminal_rewards += 1
            ep_id = int(data["episode_id"][i]) if "episode_id" in data else added
            buffer.add(
                _replay_buffer.ChunkTransition(
                    state=np.asarray(data["state"][i], dtype=np.float32),
                    action=np.asarray(data["action"][i], dtype=np.float32),
                    reference_action=np.asarray(data["reference_action"][i], dtype=np.float32),
                    next_reference_action=np.asarray(data["next_reference_action"][i], dtype=np.float32),
                    reward=reward,
                    next_state=np.asarray(data["next_state"][i], dtype=np.float32),
                    terminated=bool(data["terminated"][i]),
                    truncated=bool(data["truncated"][i]),
                    bootstrap=bool(data["bootstrap"][i]),
                    discount=float(data["discount"][i]),
                    executed_steps=int(data["executed_steps"][i]),
                    # D1 executes the base VLA itself, so action==reference; anchor
                    # BC to the same VLA action while Q learns from true successes.
                    bc_target=np.asarray(data["reference_action"][i], dtype=np.float32),
                    episode_id=ep_id,
                    is_warmup=True,
                    source="offline_basevla",
                )
            )
            added += 1
            used_files.add(path)
            if file_success.get(path, False):
                success_files.add(path)
            else:
                fail_files.add(path)
    finally:
        if data is not None:
            data.close()

    return {
        "npz_dir": str(root),
        "files_found": len(files),
        "candidate_transitions": len(candidates),
        "added_transitions": added,
        "used_episode_files": len(used_files),
        "used_success_episode_files": len(success_files),
        "used_fail_episode_files": len(fail_files),
        "terminal_reward_transitions": terminal_rewards,
        "success_only": bool(args.offline_success_only),
        "close_region_only": bool(args.offline_close_region_only),
    }


def _preload_demo_transitions(
    *,
    adapter: _openpi_adapter.RLTBaseAdapter,
    buffer: _replay_buffer.ChunkReplayBuffer,
    args: Args,
) -> dict[str, Any]:
    h5_path = pathlib.Path(args.demo_h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"demo_h5_path not found: {h5_path}")

    candidates: list[tuple[str, int]] = []
    with h5py.File(h5_path, "r") as f:
        traj_names = sorted(f.keys(), key=lambda name: int(name.split("_")[-1]))
        for traj_name in traj_names:
            actions = f[traj_name]["actions"]
            num_actions = int(actions.shape[0])
            if num_actions < args.chunk_size:
                continue
            start = max(0, num_actions - int(args.demo_tail_steps))
            last_start = num_actions - args.chunk_size
            for t in range(start, last_start + 1, max(1, int(args.demo_stride))):
                candidates.append((traj_name, t))

    if args.demo_preload_transitions > 0 and len(candidates) > args.demo_preload_transitions:
        keep_indices = np.linspace(0, len(candidates) - 1, args.demo_preload_transitions, dtype=np.int64)
        candidates = [candidates[int(i)] for i in keep_indices]

    state_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    added = 0
    terminal_rewards = 0
    used_trajs: set[str] = set()

    with h5py.File(h5_path, "r") as f:
        for traj_name, t in tqdm.tqdm(candidates, desc="preload demos"):
            traj = f[traj_name]
            actions = np.asarray(traj["actions"][t : t + args.chunk_size], dtype=np.float32)
            if actions.shape != (args.chunk_size, args.action_dim):
                continue

            num_actions = int(traj["actions"].shape[0])
            next_t = min(t + args.chunk_size, num_actions)
            done = next_t >= num_actions
            reward = float(args.demo_success_reward if done else 0.0)
            if done:
                terminal_rewards += 1

            state, reference = _demo_decision_for_index(adapter, traj, traj_name, t, args, state_cache)
            next_state, next_reference = _demo_decision_for_index(adapter, traj, traj_name, next_t, args, state_cache)

            # Condition on the frozen VLA reference at each boundary while BC
            # remains anchored to the successful demonstration action.
            buffer.add(
                _replay_buffer.ChunkTransition(
                    state=state.astype(np.float32),
                    action=actions.astype(np.float32),
                    reference_action=reference.astype(np.float32),
                    next_reference_action=next_reference.astype(np.float32),
                    reward=reward,
                    next_state=next_state.astype(np.float32),
                    terminated=done,
                    truncated=False,
                    bootstrap=not done,
                    discount=float(args.discount_gamma**args.chunk_size),
                    executed_steps=int(args.chunk_size),
                    bc_target=actions.astype(np.float32),
                    episode_id=0,
                    is_warmup=True,
                )
            )
            added += 1
            used_trajs.add(traj_name)

    return {
        "h5_path": str(h5_path),
        "candidate_transitions": len(candidates),
        "added_transitions": added,
        "used_trajectories": len(used_trajs),
        "tail_steps": int(args.demo_tail_steps),
        "stride": int(args.demo_stride),
        "terminal_reward_transitions": terminal_rewards,
        "success_reward": float(args.demo_success_reward),
    }


def _run_demo_episode(
    *,
    adapter: _openpi_adapter.RLTBaseAdapter,
    rlt_policy: _rlt_policy.RLTPolicy,
    buffer: _replay_buffer.ChunkReplayBuffer,
    args: Args,
    ep_idx: int,
    run_dir: pathlib.Path,
    training_log_path: pathlib.Path,
    traj_name: str,
) -> tuple[dict[str, Any], int, int]:
    if not args.demo_h5_path:
        raise ValueError("demo_h5_path is required for demo-mix episodes.")

    h5_path = pathlib.Path(args.demo_h5_path)
    chunks = 0
    updates = 0
    success = False
    rl_steps = 0
    handoff_step_actual: int | None = None
    state_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    episode_start_time = time.perf_counter()
    frames: list[np.ndarray] = []

    with h5py.File(h5_path, "r") as f:
        traj = f[traj_name]
        num_actions = int(traj["actions"].shape[0])
        obs_len = int(traj["obs/sensor_data/base_camera/rgb"].shape[0])
        if num_actions < args.chunk_size:
            raise ValueError(f"Demo trajectory {traj_name} is too short: {num_actions} actions.")
        demo_handoff_index = _demo_handoff_start_index(traj, args)
        if demo_handoff_index is None:
            raise ValueError(f"Demo trajectory {traj_name} never reaches the handoff condition.")

        save_video = args.save_video_every_n_episodes > 0 and ep_idx % args.save_video_every_n_episodes == 0
        if save_video:
            for frame_i in range(obs_len):
                phase = _demo_phase_label(frame_i, args, demo_handoff_index)
                frames.append(
                    _annotate_frame(
                        _demo_video_frame(traj, frame_i, args.video_layout),
                        phase=phase,
                        tag="demo",
                    )
                )

        last_start = num_actions - args.chunk_size
        start_indices = list(range(0, last_start + 1, max(1, int(args.demo_stride))))
        if start_indices[-1] != last_start:
            start_indices.append(last_start)
        for t in start_indices:
            if args.handoff_enabled and t < demo_handoff_index:
                continue
            if args.handoff_enabled and handoff_step_actual is None:
                handoff_step_actual = int(t)

            actions = np.asarray(traj["actions"][t : t + args.chunk_size], dtype=np.float32)
            next_t = min(t + args.chunk_size, num_actions)
            done = next_t >= num_actions
            reward = float(args.demo_success_reward if done else 0.0)
            success = success or done
            rl_steps += min(args.chunk_size, num_actions - t)

            state, reference = _demo_decision_for_index(adapter, traj, traj_name, t, args, state_cache)
            next_state, next_reference = _demo_decision_for_index(adapter, traj, traj_name, next_t, args, state_cache)
            buffer.add(
                _replay_buffer.ChunkTransition(
                    state=state.astype(np.float32),
                    action=actions.astype(np.float32),
                    reference_action=reference.astype(np.float32),
                    next_reference_action=next_reference.astype(np.float32),
                    reward=reward,
                    next_state=next_state.astype(np.float32),
                    terminated=done,
                    truncated=False,
                    bootstrap=not done,
                    discount=float(args.discount_gamma**args.chunk_size),
                    executed_steps=int(args.chunk_size),
                    bc_target=actions.astype(np.float32),
                    episode_id=int(ep_idx),
                    is_warmup=True,
                )
            )
            chunks += 1

            if buffer.size >= args.batch_size and args.updates_per_episode <= 0:
                n_updates = _num_updates_for_stored_chunk(args, executed_steps=args.chunk_size)
                metrics_acc = collections.defaultdict(list)
                for _ in range(n_updates):
                    batch = buffer.sample(args.batch_size)
                    metrics = rlt_policy.agent.update(
                        batch.to_torch(rlt_policy.agent.device),
                        bc_beta=args.warmup_bc_beta,
                    )
                    for key, value in metrics.items():
                        metrics_acc[key].append(value)
                updates += n_updates

                with training_log_path.open("a", encoding="utf-8") as log_file:
                    log_file.write(
                        json.dumps(
                            {
                                "episode": ep_idx,
                                "source": "demo",
                                "traj": traj_name,
                                "chunk": chunks,
                                "handoff_mode": args.handoff_mode,
                                "handoff_index": demo_handoff_index,
                                "n_updates": n_updates,
                                "replay_size": buffer.size,
                                **{k: float(np.mean(v)) for k, v in metrics_acc.items()},
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

    episode_updates = _num_updates_after_episode(
        args,
        replay_ready=buffer.size >= args.batch_size,
        episode_error=False,
    )
    if episode_updates > 0:
        metrics_acc = collections.defaultdict(list)
        for _ in range(episode_updates):
            batch = buffer.sample(args.batch_size)
            metrics = rlt_policy.agent.update(
                batch.to_torch(rlt_policy.agent.device),
                bc_beta=args.warmup_bc_beta,
            )
            for key, value in metrics.items():
                metrics_acc[key].append(value)
        updates += episode_updates
        with training_log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(
                json.dumps(
                    {
                        "episode": ep_idx,
                        "source": "demo_episode_replay",
                        "traj": traj_name,
                        "chunk": chunks,
                        "handoff_mode": args.handoff_mode,
                        "handoff_index": demo_handoff_index,
                        "update_schedule": "per_episode",
                        "episode_chunks_added": chunks,
                        "n_updates": episode_updates,
                        "replay_size": buffer.size,
                        **{k: float(np.mean(v)) for k, v in metrics_acc.items()},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    episode_wall_time = time.perf_counter() - episode_start_time
    video_path: pathlib.Path | None = None
    save_video = args.save_video_every_n_episodes > 0 and ep_idx % args.save_video_every_n_episodes == 0
    if save_video and frames:
        try:
            video_path = _maniskill_env.save_episode_video(
                frames,
                run_dir / "videos",
                f"ep{ep_idx:05d}_{args.env_id}_demo_success",
                fps=10,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to save demo video for episode %d: %s", ep_idx, exc)
            video_path = None

    record = {
        "ep_idx": ep_idx,
        "env_id": args.env_id,
        "task_suite_name": "maniskill",
        "task_id": args.env_id,
        "task_description": args.task_description or _maniskill_env.TASK_PROMPTS.get(args.env_id, args.env_id),
        "source": "demo",
        "demo_traj": traj_name,
        "warmup": False,
        "success": bool(success),
        "wall_time_sec": float(episode_wall_time),
        # Demonstrations are offline data; keep env_steps at 0 so online
        # interaction budgets are not inflated.
        "env_steps": 0,
        "control_steps": int(num_actions),
        "chunks": int(chunks),
        "updates": int(updates),
        "update_schedule": "per_episode" if args.updates_per_episode > 0 else "per_chunk",
        "handoff_enabled": bool(args.handoff_enabled),
        "handoff_step": handoff_step_actual,
        "handoff_mode": args.handoff_mode,
        "handoff_distance_threshold": float(args.handoff_distance_threshold),
        "handoff_distance_require_grasp": bool(args.handoff_distance_require_grasp),
        "handoff_lift_height_threshold": float(args.handoff_lift_height_threshold),
        "handoff_lift_require_grasp": bool(args.handoff_lift_require_grasp),
        "demo_handoff_distance_threshold": float(args.demo_handoff_distance_threshold),
        "demo_handoff_index": int(demo_handoff_index),
        "rl_steps": int(rl_steps),
        "video_path": str(video_path) if video_path is not None else None,
        "error": None,
    }
    return record, chunks, updates


def _list_demo_traj_names(args: Args) -> list[str]:
    h5_path = pathlib.Path(args.demo_h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"demo_h5_path not found: {h5_path}")
    with h5py.File(h5_path, "r") as f:
        names = sorted(f.keys(), key=lambda name: int(name.split("_")[-1]))
        eligible = []
        for name in names:
            traj = f[name]
            num_actions = int(traj["actions"].shape[0])
            if num_actions < args.chunk_size:
                continue
            handoff_index = _demo_handoff_start_index(traj, args)
            if handoff_index is None:
                continue
            eligible.append(name)
    skipped = len(names) - len(eligible)
    if skipped:
        logger.info(
            "Skipped %d demo trajectories that do not reach the handoff condition.",
            skipped,
        )
    logger.info("Using %d eligible demo trajectories for demo mixing from %s", len(eligible), h5_path)
    return eligible


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix mapping unit vector a onto unit vector b."""
    a = np.asarray(a, dtype=np.float64).reshape(3)
    b = np.asarray(b, dtype=np.float64).reshape(3)
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    c = float(np.dot(a, b))
    if s < 1e-8:
        # Parallel (c~1) -> identity; anti-parallel (c~-1) -> 180deg about any
        # axis orthogonal to a (rare here, peg is roughly aligned with hole).
        if c > 0:
            return np.eye(3, dtype=np.float32)
        axis = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = axis - a * np.dot(axis, a)
        axis /= np.linalg.norm(axis)
        vx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return (np.eye(3) + 2.0 * (vx @ vx)).astype(np.float32)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    rot = np.eye(3) + vx + vx @ vx * ((1.0 - c) / (s * s))
    return rot.astype(np.float32)


def _matrix_to_euler_xyz(rot: np.ndarray) -> np.ndarray:
    """XYZ-euler decomposition matching ManiSkill's rotation_conversions.

    The pd_ee_delta_pose controller reconstructs the delta rotation via
    ``euler_angles_to_matrix(delta, "XYZ")``, so we must invert with the exact
    same convention for the closed loop to be consistent.
    """
    rot_t = torch.as_tensor(np.asarray(rot, dtype=np.float32)).reshape(1, 3, 3)
    euler = _rotation_conversions.matrix_to_euler_angles(rot_t, "XYZ")
    return euler.reshape(3).cpu().numpy().astype(np.float32)


def _ee_delta_label_from_tcp(mp_out: dict[str, Any], args: Args) -> np.ndarray:
    """Label the executed mplib (joint-space) motion as a pd_ee_delta_pose action.

    The replay buffer / TD3+BC operate in the policy's ee-delta action space, so
    we invert the controller normalization on the ACHIEVED TCP delta (measured in
    the robot base frame, the frame pd_ee_delta_pose operates in):
        pos_action = delta_pos_base / pos_action_scale
        rot_action = euler_xyz(delta_rot_base) / rot_action_scale
    This is an honest "action that would have produced this transition" label.
    """
    action = np.zeros((args.action_dim,), dtype=np.float32)
    action[6] = args.intervention_gripper_action
    tcp_before = mp_out.get("tcp_before")
    tcp_after = mp_out.get("tcp_after")
    base = mp_out.get("base")
    if tcp_before is None or tcp_after is None or base is None:
        return action
    base_inv = np.linalg.inv(np.asarray(base, dtype=np.float64))
    tcp_b = base_inv @ np.asarray(tcp_before, dtype=np.float64)
    tcp_a = base_inv @ np.asarray(tcp_after, dtype=np.float64)
    delta_pos = tcp_a[:3, 3] - tcp_b[:3, 3]
    rot_delta = tcp_a[:3, :3] @ tcp_b[:3, :3].T
    euler_delta = _matrix_to_euler_xyz(rot_delta.astype(np.float32))
    action[:3] = (delta_pos / args.intervention_pos_action_scale).astype(np.float32)
    action[3:6] = (euler_delta / args.intervention_rot_action_scale).astype(np.float32)
    return action.astype(np.float32)


# Panda pd_joint_delta_pos controller bound (arm joint delta limit, rad). The
# normalized action a in [-1,1] maps to a joint delta of a * JOINT_DELTA_LIMIT,
# so we invert that on the achieved qpos delta to get an honest joint-delta label.
_JOINT_DELTA_LIMIT = 0.1


def _joint_delta_label_from_qpos(mp_out: dict[str, Any], args: Args) -> np.ndarray:
    """Label the executed mplib (joint-space) motion as a pd_joint_delta_pos action.

    The replay buffer / TD3+BC operate in the policy's joint-delta action space,
    so we invert the controller normalization on the ACHIEVED arm qpos delta:
        joint_action = (qpos_after_arm - qpos_before_arm) / JOINT_DELTA_LIMIT
    This is an honest "action that would have produced this transition" label.
    The trailing gripper dim is held at the (closing) intervention value.
    """
    action = np.zeros((args.action_dim,), dtype=np.float32)
    action[-1] = args.intervention_gripper_action
    qpos_before = mp_out.get("qpos_before")
    qpos_after = mp_out.get("qpos_after")
    if qpos_before is None or qpos_after is None:
        return action
    n_arm = args.action_dim - 1
    qb = np.asarray(qpos_before, dtype=np.float64).reshape(-1)[:n_arm]
    qa = np.asarray(qpos_after, dtype=np.float64).reshape(-1)[:n_arm]
    action[:n_arm] = (qa - qb) / _JOINT_DELTA_LIMIT
    return action.astype(np.float32)


def _scripted_intervention_action(
    env: _maniskill_env.ManiSkillEnv,
    args: Args,
    *,
    state: dict[str, Any] | None = None,
    debug_tag: str | None = None,
) -> np.ndarray:
    geometry = env.peg_hole_geometry()
    action = np.zeros((args.action_dim,), dtype=np.float32)
    if geometry is None:
        action[-1] = args.intervention_gripper_action
        return action

    tcp_mat = np.asarray(geometry["tcp_mat"], dtype=np.float32)
    base_mat = np.asarray(geometry["base_mat"], dtype=np.float32)
    peg_head_mat = np.asarray(geometry["peg_head_mat"], dtype=np.float32)
    hole_mat = np.asarray(geometry["hole_mat"], dtype=np.float32)
    peg_half_length = float(np.asarray(geometry["peg_half_length"], dtype=np.float32))

    # Insertion-relevant alignment, measured in the HOLE frame (same coords as
    # has_peg_inserted): depth = peg-head x, lateral = yz offset, axis_ang =
    # angle between peg long axis and hole axis. Roll about the insertion axis
    # is irrelevant and must NOT be commanded (it only torques a jammed peg).
    hole_origin = hole_mat[:3, 3]
    hole_axis = hole_mat[:3, 0]
    peg_axis = peg_head_mat[:3, 0]
    peg_in_hole = np.linalg.inv(hole_mat) @ peg_head_mat
    depth = float(peg_in_hole[0, 3])
    lateral_yz = float(np.linalg.norm(peg_in_hole[1:3, 3]))
    axis_ang = float(math.acos(max(-1.0, min(1.0, float(np.dot(peg_axis, hole_axis))))))

    # Align at a free-space pre-insert pose, then insert along the hole axis.
    # The near face is at hole-frame x = -peg_half_length; offset it by the gap.
    pre_insert_depth = -(peg_half_length + args.intervention_pre_insert_gap)

    # Latch INSERT only once the peg has actually REACHED the free-space
    # pre-insert point AND is centered/aligned there; never fall back (advancing
    # raises the error and would otherwise snap it back, net-zero).
    at_pre_insert = abs(depth - pre_insert_depth) <= args.intervention_pre_insert_gap
    well_aligned = (
        at_pre_insert
        and lateral_yz <= args.intervention_lateral_tolerance
        and axis_ang <= args.intervention_align_angle_tolerance
    )
    if state is not None:
        if not state.get("inserting", False) and well_aligned:
            state["inserting"] = True
        inserting = bool(state.get("inserting", False))
    else:
        inserting = well_aligned

    # Build the target PEG-HEAD pose directly, so geometry is exact:
    #   - position: ON the hole axis line (lateral forced to 0). PRE_ALIGN drives
    #     to the free-space pre-insert point in FRONT of the hole; INSERT marches
    #     straight down the axis to insert_goal_depth (past the hole center).
    #   - orientation: rotate the peg's long axis onto the hole axis with the
    #     MINIMAL rotation (no roll). Driving the peg head along the hole axis
    #     with lateral pinned to 0 is what actually threads the hole.
    target_depth = args.intervention_insert_goal_depth if inserting else pre_insert_depth
    target_head_pos = hole_origin + hole_axis * float(target_depth)
    r_align = _rotation_between(peg_axis, hole_axis)
    target_head_rot = r_align @ peg_head_mat[:3, :3]
    target_head = np.eye(4, dtype=np.float32)
    target_head[:3, :3] = target_head_rot
    target_head[:3, 3] = target_head_pos
    # Map peg-head target back to a TCP target through the rigid grasp offset.
    head_to_tcp = np.linalg.inv(peg_head_mat) @ tcp_mat
    target_tcp = target_head @ head_to_tcp

    # Diagnostics kept compatible with the previous log fields.
    pre_pos_err = float(np.linalg.norm(target_head_pos - peg_head_mat[:3, 3]))
    pre_angle_err = axis_ang

    # CRITICAL: pd_ee_delta_pose works in the robot base (root) frame:
    #   p_target_base = p_cur_base + delta_pos        (delta in base frame)
    #   q_target_base = delta_quat * q_cur_base       (root-aligned body rotation)
    # so we must express both the current TCP and the target in the base frame.
    base_inv = np.linalg.inv(base_mat)
    tcp_base = base_inv @ tcp_mat
    target_base = base_inv @ target_tcp

    delta_pos_base = target_base[:3, 3] - tcp_base[:3, 3]
    rot_delta_base = target_base[:3, :3] @ tcp_base[:3, :3].T
    euler_delta = _matrix_to_euler_xyz(rot_delta_base)

    # Invert the controller normalization: pos action = delta / pos_scale,
    # rot action = euler / rot_scale (rot_scale is negative on Panda).
    pos_cmd = args.intervention_gain * delta_pos_base / args.intervention_pos_action_scale
    rot_cmd = args.intervention_rot_gain * euler_delta / args.intervention_rot_action_scale

    action[:3] = np.clip(pos_cmd, -args.intervention_max_action, args.intervention_max_action)
    action[3:6] = np.clip(rot_cmd, -args.intervention_max_rot_action, args.intervention_max_rot_action)
    action[6] = args.intervention_gripper_action

    if args.intervention_debug and debug_tag is not None:
        # Rigorous alignment readout: peg front-face vs target hole, in world and
        # in the hole frame (the same coords has_peg_inserted() checks).
        peg_face_c = peg_head_mat[:3, 3]
        hole_c = hole_mat[:3, 3]
        depth_x = float(peg_in_hole[0, 3])
        logger.info(
            "[interv %s] stage=%s | peg_face c=[%.3f %.3f %.3f] axis=[%.2f %.2f %.2f] "
            "| hole c=[%.3f %.3f %.3f] axis=[%.2f %.2f %.2f] "
            "| in_hole depth=%.4f lateral=%.4f axis_ang=%.1fdeg "
            "| pre_pos_err=%.4f pre_ang_err=%.3frad "
            "| cmd_pos=[%.2f %.2f %.2f] cmd_rot=[%.2f %.2f %.2f]",
            debug_tag,
            "INSERT(latched)" if inserting else "PRE_ALIGN",
            peg_face_c[0],
            peg_face_c[1],
            peg_face_c[2],
            peg_axis[0],
            peg_axis[1],
            peg_axis[2],
            hole_c[0],
            hole_c[1],
            hole_c[2],
            hole_axis[0],
            hole_axis[1],
            hole_axis[2],
            depth_x,
            lateral_yz,
            math.degrees(axis_ang),
            pre_pos_err,
            pre_angle_err,
            action[0],
            action[1],
            action[2],
            action[3],
            action[4],
            action[5],
        )

    return action.astype(np.float32)


def _pad_action_chunk(actions: list[np.ndarray], args: Args) -> np.ndarray:
    if not actions:
        return np.zeros((args.chunk_size, args.action_dim), dtype=np.float32)
    rows = [np.asarray(action, dtype=np.float32).reshape(args.action_dim) for action in actions]
    while len(rows) < args.chunk_size:
        rows.append(rows[-1].copy())
    return np.stack(rows[: args.chunk_size], axis=0).astype(np.float32)


def _replay_action_chunk(
    executed_actions: list[np.ndarray],
    *,
    planned_action: np.ndarray | None,
    args: Args,
) -> np.ndarray:
    """Choose the fixed-shape action stored for one chunk transition.

    Policy and VLA chunks already have a complete planned action. Retaining
    that plan identifies the macro-action selected at the decision boundary,
    even when success terminates its physical execution early. Scripted
    intervention chunks have no unexecuted plan, so they keep the historical
    repeat-last representation.
    """
    if args.store_planned_action_chunk and planned_action is not None:
        planned = np.asarray(planned_action, dtype=np.float32)
        expected_shape = (args.chunk_size, args.action_dim)
        if planned.shape != expected_shape:
            raise ValueError(f"planned action shape must be {expected_shape}, got {planned.shape}")
        return planned.copy()
    return _pad_action_chunk(executed_actions, args)


def _translation_matrix(offset: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float32)
    mat[:3, 3] = np.asarray(offset, dtype=np.float32).reshape(3)
    return mat


def _rotation_angle(rot: np.ndarray) -> float:
    trace = float(np.trace(rot))
    cos_theta = max(min((trace - 1.0) * 0.5, 1.0), -1.0)
    return float(math.acos(cos_theta))


def _rotation_vector(rot: np.ndarray) -> np.ndarray:
    angle = _rotation_angle(rot)
    if angle < 1e-6:
        return np.zeros(3, dtype=np.float32)
    axis = np.array(
        [
            rot[2, 1] - rot[1, 2],
            rot[0, 2] - rot[2, 0],
            rot[1, 0] - rot[0, 1],
        ],
        dtype=np.float32,
    ) / (2.0 * math.sin(angle))
    return (axis * angle).astype(np.float32)


def _charger_pose_handoff_gate(
    env: _maniskill_env.ManiSkillEnv,
    args: Args,
) -> dict[str, float] | None:
    fallback_enabled = args.handoff_charger_fallback_distance_threshold > 0
    return _charger_handoff.charger_pose_staged_gate(
        env,
        max_distance=args.handoff_distance_threshold,
        max_angle_rad=args.handoff_charger_angle_threshold,
        max_lateral=(
            args.handoff_charger_pose_lateral_threshold if args.handoff_charger_pose_lateral_threshold > 0 else None
        ),
        fallback_max_distance=(args.handoff_charger_fallback_distance_threshold if fallback_enabled else None),
        fallback_max_angle_rad=(args.handoff_charger_fallback_angle_threshold if fallback_enabled else None),
        fallback_max_lateral=(
            args.handoff_charger_fallback_pose_lateral_threshold
            if fallback_enabled and args.handoff_charger_fallback_pose_lateral_threshold > 0
            else None
        ),
    )


def _online_handoff_ready(
    *,
    env: _maniskill_env.ManiSkillEnv,
    args: Args,
    distance: float | None,
    rlinf_progress: _RlinfPegProgress | None = None,
    grasped: bool = False,
) -> bool:
    if args.handoff_mode == "lift_upright":
        return _lift_stable_handoff.ready(env, args) is not None
    if args.handoff_mode == "charger_pose":
        return _charger_pose_handoff_gate(env, args) is not None
    if args.handoff_mode == "distance":
        if distance is None:
            return False
        if args.handoff_distance_require_grasp and env.object_grasped() is not True:
            return False
        return distance <= args.handoff_distance_threshold
    if args.handoff_mode == "lift_height":
        lift_height = env.object_lift_height()
        if lift_height is None or lift_height < args.handoff_lift_height_threshold:
            return False
        return not args.handoff_lift_require_grasp or env.object_grasped() is True
    if args.handoff_mode == "rlinf":
        return _rlinf_region_ready(
            rlinf_progress,
            x_min=args.intervention_rlinf_actor_x_min,
            yz_margin=args.intervention_rlinf_actor_yz_margin,
            require_grasp=args.intervention_rlinf_require_grasp,
            grasped=grasped,
        )
    if args.handoff_mode == "mouth_gap":
        if getattr(env, "env_id", None) == "PlugCharger-v1":
            return (
                _charger_handoff.charger_mouth_gap_gate(
                    env,
                    max_gap=args.handoff_mouth_gap_threshold,
                    max_lateral=args.handoff_charger_mouth_lateral_threshold,
                    require_grasp=args.handoff_mouth_require_grasp,
                )
                is not None
            )
        return _mouth_gap_region_ready(
            rlinf_progress,
            max_gap=args.handoff_mouth_gap_threshold,
            yz_margin=args.handoff_mouth_yz_margin,
            require_grasp=args.handoff_mouth_require_grasp,
            grasped=grasped,
        )
    return env.control_steps >= args.handoff_step


def _demo_handoff_start_index(traj: h5py.Group, args: Args) -> int | None:
    num_actions = int(traj["actions"].shape[0])
    last_start = num_actions - args.chunk_size
    if last_start < 0:
        return None
    if not args.handoff_enabled:
        return 0
    if args.handoff_mode in ("charger_pose", "lift_upright"):
        # Legacy demos cannot reconstruct contact-force history/goal rotation.
        return None
    if args.handoff_mode in ("distance", "lift_height", "rlinf", "mouth_gap"):
        if args.handoff_mode == "lift_height":
            return None
        if args.handoff_mode == "mouth_gap":
            # Recorded demos do not contain the per-episode peg half-length
            # needed to locate the physical mouth plane without reconstructing
            # the complete environment. Online CenteredPeg runs do not use
            # demo-mix handoff, so reject rather than silently use box center.
            return None
        distances = _demo_peg_box_center_distances(traj)
        if distances is not None:
            hits = np.flatnonzero(distances[: num_actions + 1] <= args.demo_handoff_distance_threshold)
            if hits.size:
                return int(min(int(hits[0]), last_start))
        return None
    if args.handoff_step > num_actions:
        return None
    return int(min(args.handoff_step, last_start))


def _demo_peg_box_center_distances(traj: h5py.Group) -> np.ndarray | None:
    peg_key = "env_states/actors/peg"
    box_key = "env_states/actors/box_with_hole"
    if peg_key not in traj or box_key not in traj:
        return None
    peg_pos = np.asarray(traj[peg_key][:, :3], dtype=np.float32)
    box_pos = np.asarray(traj[box_key][:, :3], dtype=np.float32)
    return np.linalg.norm(peg_pos - box_pos, axis=1)


def _demo_decision_for_index(
    adapter: _openpi_adapter.RLTBaseAdapter,
    traj: h5py.Group,
    traj_name: str,
    index: int,
    args: Args,
    cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    key = (traj_name, int(index))
    cached = cache.get(key)
    if cached is not None:
        return cached
    obs = _demo_obs_dict(traj, int(index), args)
    ref_step = adapter.infer_reference(obs)
    state = adapter.build_rl_state(ref_step.pooled_embedding, ref_step.raw_proprio_state)
    cache[key] = (
        state.astype(np.float32),
        np.asarray(ref_step.reference_action[: args.chunk_size, : args.action_dim], dtype=np.float32),
    )
    return cache[key]


def _demo_video_frame(traj: h5py.Group, index: int, layout: VideoLayout) -> np.ndarray:
    base = np.asarray(traj["obs/sensor_data/base_camera/rgb"][index])
    wrist = np.asarray(traj["obs/sensor_data/hand_camera/rgb"][index])
    if layout == "base":
        return base
    if layout == "wrist":
        return wrist
    if base.shape[:2] != wrist.shape[:2]:
        raise ValueError(f"Expected base/wrist demo frames with same H/W, got {base.shape} and {wrist.shape}.")
    if layout == "all":
        # C3: base + wrist + dedicated side camera (falls back to both if absent).
        if "obs/sensor_data/side_camera/rgb" not in traj:
            return np.concatenate([base, wrist], axis=1)
        side = np.asarray(traj["obs/sensor_data/side_camera/rgb"][index])
        if side.shape[:2] != base.shape[:2]:
            raise ValueError(f"Expected side demo frame H/W {base.shape[:2]}, got {side.shape}.")
        return np.concatenate([base, wrist, side], axis=1)
    return np.concatenate([base, wrist], axis=1)


def _demo_obs_dict(traj: h5py.Group, index: int, args: Args) -> dict[str, Any]:
    base_rgb = np.asarray(traj["obs/sensor_data/base_camera/rgb"][index])
    hand_rgb = np.asarray(traj["obs/sensor_data/hand_camera/rgb"][index])
    tcp_pose = np.asarray(traj["obs/extra/tcp_pose"][index], dtype=np.float32)
    qpos = np.asarray(traj["obs/agent/qpos"][index], dtype=np.float32)
    return {
        "observation/image": _maniskill_env.preprocess_maniskill_image(base_rgb, args.resize_size),
        "observation/wrist_image": _maniskill_env.preprocess_maniskill_image(hand_rgb, args.resize_size),
        "observation/state": _demo_state_from_tcp_qpos(tcp_pose, qpos),
        "prompt": args.task_description or _maniskill_env.TASK_PROMPTS.get(args.env_id, args.env_id),
    }


def _demo_state_from_tcp_qpos(tcp_pose: np.ndarray, qpos: np.ndarray) -> np.ndarray:
    tcp_pose = np.asarray(tcp_pose, dtype=np.float32).reshape(-1)
    qpos = np.asarray(qpos, dtype=np.float32).reshape(-1)
    return np.concatenate(
        [tcp_pose[:3], _quat_wxyz_to_axisangle(tcp_pose[3:7]), qpos[-2:]],
        axis=0,
    ).astype(np.float32)


def _quat_wxyz_to_axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    w = float(quat[0])
    xyz = quat[1:]
    norm = math.sqrt(w * w + float(np.dot(xyz, xyz)))
    if norm > 0:
        w /= norm
        xyz /= norm
    w = max(min(w, 1.0), -1.0)
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (xyz * (2.0 * math.acos(w) / den)).astype(np.float32)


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
        # C3: base + wrist + dedicated side camera (falls back to both if absent).
        side = obs.get("observation/side_image")
        if side is None:
            return np.concatenate([base, wrist], axis=1)
        side = np.asarray(side)
        if side.shape[:2] != base.shape[:2]:
            raise ValueError(f"Expected side frame H/W {base.shape[:2]}, got {side.shape}.")
        return np.concatenate([base, wrist, side], axis=1)
    return np.concatenate([base, wrist], axis=1)


def _demo_phase_label(frame_i: int, args: Args, handoff_index: int) -> str:
    if args.handoff_enabled and frame_i >= handoff_index:
        return "TD3"
    return "VLA"


def _annotate_frame(frame: np.ndarray, *, phase: str, tag: str = "") -> np.ndarray:
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(image)
    text = f"phase: {phase}" + (f" | tag: {tag}" if tag else "")
    bbox = draw.textbbox((0, 0), text)
    pad = 4
    rect = (4, 4, 4 + bbox[2] - bbox[0] + 2 * pad, 4 + bbox[3] - bbox[1] + 2 * pad)
    draw.rectangle(rect, fill=(0, 0, 0))
    draw.text((4 + pad, 4 + pad), text, fill=(255, 255, 255))
    return np.asarray(image)


def _summarize_episode_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    episodes = len(records)
    successes = sum(1 for record in records if record["success"])
    return {
        "episodes": episodes,
        "successes": successes,
        "success_rate": float(successes / episodes) if episodes else 0.0,
        "env_steps": sum(int(record["env_steps"]) for record in records),
        "control_steps": sum(int(record["control_steps"]) for record in records),
        "updates": sum(int(record["updates"]) for record in records),
    }


def _resolve_device(spec: str) -> str:
    if spec.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("Requested %s but CUDA is not available; falling back to CPU.", spec)
        return "cpu"
    return spec


if __name__ == "__main__":
    tyro.cli(main)
