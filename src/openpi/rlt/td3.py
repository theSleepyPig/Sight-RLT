"""TD3 actor-critic used by RLT-B1 / B3.

We follow the paper-style recipe described in `new_rlt_reproduction.md`:

  Actor:
    input = (x, a_ref)               # x = concat(z_pool, proprio_state)
    output = action chunk in [-1, 1] # shape (chunk_size, action_dim)
    loss   = -Q1(x, actor(x, a_ref)) + beta * mse(actor_action, bc_target)
    reference dropout: zero `a_ref` for a fraction of the batch / collection

  Critics: twin Q networks
    Q1(x, a), Q2(x, a)
    target Q = r + discount * bootstrap * min(Q1_target, Q2_target)
    target actor adds clipped smoothing noise

  Delayed actor update + Polyak target updates.

The actor supports two checkpointed parameterizations. ``absolute`` preserves
the historical RLT implementation. ``residual`` predicts a bounded correction
and composes ``a = clip(a_ref + residual_scale * tanh(raw))``. The critic always
evaluates the final composed action, so replay and TD3 targets are shared.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("openpi.rlt.td3")

FIXED_ACTOR_STD = 0.002
FIXED_ACTOR_LOG_STD = float(np.log(FIXED_ACTOR_STD))
RepresentationSourceMode = Literal["both", "first_only", "second_only"]
RepresentationFusionMode = Literal[
    "concat_mlp",
    "projected_concat",
    "meanpool_residual",
    "image_prompt_zero_init",
]


def compute_td_target(
    reward: torch.Tensor,
    discount: torch.Tensor,
    bootstrap: torch.Tensor,
    target_q: torch.Tensor,
) -> torch.Tensor:
    """Compute a semi-MDP chunk target with an explicit bootstrap mask."""
    return reward + discount * bootstrap.to(dtype=target_q.dtype) * target_q


# ---------------------------------------------------------------------------
# Config dataclass.
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class TD3Config:
    """All TD3-related hyperparameters."""

    state_dim: int
    action_dim: int
    chunk_size: int

    hidden_dim: int = 256
    # Zero preserves the historical uniform-width MLP and checkpoint layout.
    first_hidden_dim: int = 0
    num_hidden_layers: int = 2
    # True: Linear -> LayerNorm -> GELU (openpi-RLT); False: Linear -> ReLU.
    # Changing the architecture requires matching checkpoint parameters.
    use_layernorm: bool = True

    # Optional matched multimodal input adapter. Disabled by default so every
    # historical TD3 launcher/checkpoint keeps the exact original network and
    # state-dict keys. When enabled, Actor/Critic split the RL state into
    # [representation, proprio], independently project representation,
    # proprio, and action/reference using the Yyshadow openpi-RLT modality
    # adapters, then concatenate them before the otherwise unchanged MLP.
    use_modality_projectors: bool = False
    representation_dim: int = 0
    representation_proj_dim: int = 256
    proprio_proj_dim: int = 64
    action_proj_dim: int = 256
    # Opt-in two-source representation fusion. The raw representation block is
    # split at `representation_fusion_split_dim`; each half gets an independent
    # Linear -> LayerNorm -> GELU branch, then their concatenation gets another
    # Linear -> LayerNorm -> GELU fusion branch. Its output width remains
    # `representation_proj_dim`, so the downstream Actor/Critic MLP is unchanged.
    # Default-off preserves every historical checkpoint and initialization.
    use_dual_representation_fusion: bool = False
    representation_fusion_split_dim: int = 0
    # ``concat_mlp`` preserves V526/V527 exactly. ``projected_concat`` keeps
    # both source projectors as separate output channels and therefore emits
    # 2 * representation_proj_dim values to the downstream MLP.
    # ``meanpool_residual`` keeps
    # source 1 on the same Linear->LayerNorm path as the dedicated MeanPool
    # adapter and adds a zero-initialized, state-dependent source-2 residual.
    # ``image_prompt_zero_init`` also preserves source 1 exactly, but adds the
    # raw source-2 projection before the shared LayerNorm. Its source-2 Linear
    # starts at zero and receives gradients immediately; there is no gate.
    representation_fusion_mode: RepresentationFusionMode = "concat_mlp"
    # Keep the two projected sources separate through independent MLP towers.
    # Each tower receives one representation source plus the same projected
    # proprio/action context. Source 2 (Action-4Q for V595) is the primary
    # tower; source 1 (MeanPool) enters through a zero-initialized output head.
    use_dual_tower_late_fusion: bool = False
    # V596: one independent hidden layer per source, followed by a shared
    # nonlinear second hidden layer and one output head. Ordinary initialization.
    use_dual_tower_second_layer_fusion: bool = False
    # Per-source *modality* dropout, applied only on explicit training forwards
    # after the two source-specific projectors. With p=0.2: drop source 1 for
    # 20% of samples, source 2 for 20%, keep both for 60%; never drop both.
    # Normal rollout, evaluation, and TD target forwards always keep both.
    representation_source_dropout_probability: float = 0.0
    # Fixed source condition used by online collection, TD targets, Critic
    # updates, and Actor updates. V533 uses ``first_only`` as a capacity-matched
    # MeanPool-through-fusion-shell control. Evaluation may explicitly override
    # this through ``set_inference_representation_source_mode``.
    representation_source_mode: RepresentationSourceMode = "both"
    # Select a raw representation source separately for Actor and Critic,
    # then apply the single-source projector used by V523/V536.
    actor_representation_source_mode: RepresentationSourceMode = "both"
    critic_representation_source_mode: RepresentationSourceMode = "both"

    actor_lr: float = 1e-4
    critic_lr: float = 1e-4

    # Optional online state readout over the frozen VLA image-token hidden
    # states.  The readout emits exactly `representation_dim` values, replacing
    # the MeanPool prefix of the otherwise unchanged RL state.  It is optimized
    # only through the twin-Critic loss; Actor updates consume a detached z.
    use_online_token_readout: bool = False
    token_readout_token_count: int = 0
    token_readout_input_dim: int = 0
    token_readout_num_queries: int = 4
    token_readout_hidden_dim: int = 512
    token_readout_num_heads: int = 8
    token_readout_ff_multiplier: int = 4
    token_readout_lr: float = 1e-4

    gamma: float = 0.99
    tau: float = 0.005
    policy_delay: int = 2
    target_noise_std: float = 0.2
    target_noise_clip: float = 0.5
    # External exploration noise for the deterministic actor.
    exploration_noise_std: float = FIXED_ACTOR_STD

    # Gaussian action-chunk actor; False selects a deterministic actor.
    stochastic_actor: bool = True
    # Evaluate Actor-Q at the mean when True, or a reparameterized sample otherwise.
    # Rollout sampling and target smoothing are unchanged.
    actor_q_use_mean_action: bool = False
    log_std_init: float = FIXED_ACTOR_LOG_STD
    log_std_min: float = FIXED_ACTOR_LOG_STD
    log_std_max: float = FIXED_ACTOR_LOG_STD
    # False stores log_std as a fixed buffer; True makes it a learned parameter.
    learnable_std: bool = False

    # BC regularizer weight in the actor loss.
    bc_beta: float = 50.0
    # TD3+BC normalization of the actor Q term by its batch-mean magnitude.
    actor_q_normalize: bool = False
    actor_bc_alpha: float = 2.5
    # Explicit coefficient on the actor's -Q objective. 1.0 preserves the
    # historical Pipeline-1 recipe; 0.0 is a BC+delta actor control while the
    # critics continue to train normally for diagnostics.
    actor_q_weight: float = 1.0
    # Clamp critic TD targets to [q_target_min, q_target_max].
    q_target_clip: bool = False
    q_target_min: float = 0.0
    q_target_max: float = 1.0
    # Step-to-step smoothness penalty (openpi-RLT `delta_penalty`). Penalizes the
    # actor chunk's consecutive-step deltas deviating from the BC target's deltas,
    # computed on the leading `delta_dims` action dims (i.e. exclude the trailing
    # gripper dim) in the normalized [-1, 1] action space. Zero disables it.
    delta_weight: float = 0.0
    # Number of leading action dims the delta penalty applies to. -1 -> auto =
    # action_dim - 1 (drops the trailing gripper dim). For ee (7D) this is the 6
    # pose dims; for joint (8D Panda) this is the 7 arm joints.
    delta_dims: int = -1
    # When enabled, the target-delta imitation term uses the same per-sample
    # trust mask as Actor BC. This gives the intended outcome-aware loss:
    # trusted successes receive BC + delta, while failures remain Q-only (or
    # Q + an explicitly configured weak VLA anchor). Default False preserves
    # all historical checkpoints/experiments where delta used the whole batch.
    delta_mask_with_actor_bc: bool = False
    # "reference" matches the original RLT recipe. "action" is useful for
    # human/scripted intervention data where the executed action is the BC target.
    bc_target_mode: str = "reference"
    # Probability of zeroing `a_ref` in the actor forward pass during training.
    reference_dropout: float = 0.1

    # Actor action parameterization. ``absolute`` is the historical conditional
    # refiner. ``residual`` predicts a local correction around the frozen VLA
    # reference while the critic still evaluates the final composed action.
    # These fields are saved in checkpoints; missing fields in old checkpoints
    # fall back to ``absolute`` for backward compatibility.
    actor_output_mode: str = "absolute"
    # Maximum correction per normalized action component in residual mode:
    #   a_final = clip(a_ref + residual_scale * tanh(raw)).
    residual_scale: float = 0.1
    # Initialize the residual actor to reproduce the frozen VLA action.
    residual_zero_init: bool = True
    # VLA-deviation penalty on samples with zero Actor BC weight:
    # zero-residual penalty in residual mode, ||a_actor-a_ref||^2 in absolute mode.
    residual_anchor_weight: float = 0.0

    # Expensive actor-gradient diagnostics are disabled by default. A positive
    # value records them every N TD3 updates (and therefore only on coincident
    # delayed actor updates). The diagnostics use autograd.grad without changing
    # optimizer gradients, and expose the actual Q/BC/delta competition.
    actor_grad_diagnostics_every: int = 0

    action_low: float = -1.0
    action_high: float = 1.0

    # 1 retains the historical single projector. 2/3 independently project
    # fixed camera summaries and concatenate them before the shared MLP.
    representation_num_views: int = 1

    def __post_init__(self) -> None:
        if self.representation_num_views not in (1, 2, 3):
            raise ValueError("representation_num_views must be 1, 2 or 3")
        if self.representation_num_views > 1:
            if not self.use_modality_projectors or self.representation_dim % self.representation_num_views:
                raise ValueError("Per-view projection requires modality projectors and equal view widths")
            if (
                self.use_dual_representation_fusion
                or self.use_online_token_readout
                or self.representation_fusion_split_dim
                or self.representation_source_dropout_probability
                or self.representation_source_mode != "both"
                or self.actor_representation_source_mode != "both"
                or self.critic_representation_source_mode != "both"
            ):
                raise ValueError("Per-view projection cannot mix with dual fusion, source selection or token readout")
        if self.actor_output_mode not in ("absolute", "residual"):
            raise ValueError(
                "actor_output_mode must be 'absolute' or 'residual', got "
                f"{self.actor_output_mode!r}"
            )
        if self.residual_scale <= 0.0:
            raise ValueError(f"residual_scale must be positive, got {self.residual_scale}")
        if self.residual_anchor_weight < 0.0:
            raise ValueError(
                f"residual_anchor_weight must be non-negative, got {self.residual_anchor_weight}"
            )
        if self.actor_grad_diagnostics_every < 0:
            raise ValueError(
                "actor_grad_diagnostics_every must be non-negative, got "
                f"{self.actor_grad_diagnostics_every}"
            )
        if self.action_low >= self.action_high:
            raise ValueError(
                f"action_low must be smaller than action_high, got {self.action_low} >= {self.action_high}"
            )
        if self.use_modality_projectors:
            if not 0 < self.representation_dim < self.state_dim:
                raise ValueError(
                    "representation_dim must split state into non-empty representation/proprio "
                    f"blocks when modality projectors are enabled, got representation_dim="
                    f"{self.representation_dim}, state_dim={self.state_dim}"
                )
            for name, value in (
                ("representation_proj_dim", self.representation_proj_dim),
                ("proprio_proj_dim", self.proprio_proj_dim),
                ("action_proj_dim", self.action_proj_dim),
            ):
                if value <= 0:
                    raise ValueError(f"{name} must be positive, got {value}")
        if self.use_online_token_readout:
            if not self.use_modality_projectors:
                raise ValueError("online token readout requires modality projectors")
            for name, value in (
                ("token_readout_token_count", self.token_readout_token_count),
                ("token_readout_input_dim", self.token_readout_input_dim),
                ("token_readout_num_queries", self.token_readout_num_queries),
                ("token_readout_hidden_dim", self.token_readout_hidden_dim),
                ("token_readout_num_heads", self.token_readout_num_heads),
                ("token_readout_ff_multiplier", self.token_readout_ff_multiplier),
            ):
                if value <= 0:
                    raise ValueError(f"{name} must be positive for online token readout")
            if self.token_readout_lr <= 0:
                raise ValueError("token_readout_lr must be positive")
            if self.token_readout_hidden_dim % self.token_readout_num_heads != 0:
                raise ValueError("token_readout_hidden_dim must be divisible by num_heads")
            if self.token_readout_num_queries * self.token_readout_hidden_dim != self.representation_dim:
                raise ValueError(
                    "token readout queries*hidden must equal representation_dim"
                )
            if self.use_dual_representation_fusion:
                raise ValueError("online token readout and dual fusion are mutually exclusive")
            if (
                self.actor_representation_source_mode != "both"
                or self.critic_representation_source_mode != "both"
            ):
                raise ValueError("online token readout requires matched single-source Actor/Critic")
        if self.use_dual_representation_fusion:
            if not self.use_modality_projectors:
                raise ValueError(
                    "use_dual_representation_fusion requires use_modality_projectors=True"
                )
            if not 0 < self.representation_fusion_split_dim < self.representation_dim:
                raise ValueError(
                    "representation_fusion_split_dim must split the representation into two "
                    f"non-empty blocks, got split={self.representation_fusion_split_dim}, "
                    f"representation_dim={self.representation_dim}"
                )
        if self.first_hidden_dim < 0:
            raise ValueError("first_hidden_dim must be nonnegative")
        if self.first_hidden_dim and (
            self.num_hidden_layers < 1
            or self.use_dual_tower_second_layer_fusion
            or self.use_dual_tower_late_fusion
        ):
            raise ValueError("first_hidden_dim requires a plain MLP with at least one hidden layer")
        if self.use_dual_tower_second_layer_fusion:
            if self.use_dual_tower_late_fusion:
                raise ValueError("second-layer and output-layer tower fusion are mutually exclusive")
            if not self.use_dual_representation_fusion or self.representation_fusion_mode != "projected_concat":
                raise ValueError("second-layer tower fusion requires dual projected_concat")
            if self.num_hidden_layers != 2:
                raise ValueError("second-layer tower fusion requires exactly 2 hidden layers")
        if self.use_dual_tower_late_fusion:
            if not self.use_dual_representation_fusion:
                raise ValueError(
                    "use_dual_tower_late_fusion requires use_dual_representation_fusion=True"
                )
            if self.representation_fusion_mode != "projected_concat":
                raise ValueError(
                    "use_dual_tower_late_fusion requires representation_fusion_mode='projected_concat'"
                )
        if self.representation_fusion_mode not in (
            "concat_mlp",
            "projected_concat",
            "meanpool_residual",
            "image_prompt_zero_init",
        ):
            raise ValueError(
                "representation_fusion_mode must be concat_mlp, projected_concat, "
                "meanpool_residual, or image_prompt_zero_init, got "
                f"{self.representation_fusion_mode!r}"
            )
        if self.representation_fusion_mode != "concat_mlp" and not self.use_dual_representation_fusion:
            raise ValueError(
                "non-default representation_fusion_mode requires "
                "use_dual_representation_fusion=True"
            )
        if self.representation_source_mode not in ("both", "first_only", "second_only"):
            raise ValueError(
                "representation_source_mode must be both, first_only, or second_only, got "
                f"{self.representation_source_mode!r}"
            )
        if self.representation_source_mode != "both" and not self.use_dual_representation_fusion:
            raise ValueError(
                "non-default representation_source_mode requires "
                "use_dual_representation_fusion=True"
            )
        for name, mode in (
            ("actor_representation_source_mode", self.actor_representation_source_mode),
            ("critic_representation_source_mode", self.critic_representation_source_mode),
        ):
            if mode not in ("both", "first_only", "second_only"):
                raise ValueError(f"{name} must be both, first_only, or second_only, got {mode!r}")
        asymmetric_sources = (
            self.actor_representation_source_mode != "both"
            or self.critic_representation_source_mode != "both"
        )
        if asymmetric_sources:
            if not self.use_modality_projectors:
                raise ValueError("asymmetric representation sources require modality projectors")
            if self.use_dual_representation_fusion:
                raise ValueError(
                    "fixed asymmetric representation sources and dual fusion are mutually exclusive"
                )
            if not 0 < self.representation_fusion_split_dim < self.representation_dim:
                raise ValueError(
                    "asymmetric representation sources require representation_fusion_split_dim "
                    f"to split two non-empty sources, got split={self.representation_fusion_split_dim}, "
                    f"representation_dim={self.representation_dim}"
                )
        if not 0.0 <= self.representation_source_dropout_probability <= 0.5:
            raise ValueError(
                "representation_source_dropout_probability must be in [0, 0.5], got "
                f"{self.representation_source_dropout_probability}"
            )
        if self.representation_source_dropout_probability > 0.0 and not self.use_dual_representation_fusion:
            raise ValueError(
                "representation_source_dropout_probability > 0 requires "
                "use_dual_representation_fusion=True"
            )
        if (
            self.representation_source_dropout_probability > 0.0
            and self.representation_source_mode != "both"
        ):
            raise ValueError(
                "representation source dropout requires representation_source_mode='both'"
            )


# ---------------------------------------------------------------------------
# Networks.
# ---------------------------------------------------------------------------


def _make_mlp(
    in_dim: int,
    out_dim: int,
    hidden_dim: int,
    num_hidden_layers: int,
    *,
    use_layernorm: bool = False,
    first_hidden_dim: int = 0,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for index in range(num_hidden_layers):
        width = first_hidden_dim if index == 0 and first_hidden_dim else hidden_dim
        layers.append(nn.Linear(last, width))
        if use_layernorm:
            # openpi-RLT style: LayerNorm + GELU per hidden layer.
            layers.append(nn.LayerNorm(width))
            layers.append(nn.GELU())
        else:
            layers.append(nn.ReLU(inplace=True))
        last = width
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class _DualRepresentationFusion(nn.Module):
    """Independently calibrate two representation sources, then fuse them."""

    def __init__(
        self,
        *,
        first_dim: int,
        second_dim: int,
        output_dim: int,
        source_dropout_probability: float,
        fusion_mode: RepresentationFusionMode = "concat_mlp",
    ):
        super().__init__()
        self._first_dim = first_dim
        self._total_dim = first_dim + second_dim
        self._source_dropout_probability = source_dropout_probability
        self._fusion_mode = fusion_mode
        first_activation = nn.GELU() if fusion_mode in ("concat_mlp", "projected_concat") else None
        self.first = _ModalityProjector._branch(
            first_dim,
            output_dim,
            activation=first_activation,
        )
        if fusion_mode in ("concat_mlp", "projected_concat"):
            # Keep the historical initialization order and state-dict layout
            # byte-for-byte compatible with V526/V527.
            self.second = _ModalityProjector._branch(
                second_dim,
                output_dim,
                activation=nn.GELU(),
            )
            self.fusion = (
                _ModalityProjector._branch(
                    2 * output_dim,
                    output_dim,
                    activation=nn.GELU(),
                )
                if fusion_mode == "concat_mlp"
                else None
            )
            self.gate = None
        elif fusion_mode == "meanpool_residual":
            # V534: initialize Action-AE parameters in a forked RNG stream,
            # preserving the initialization of the other branches.
            with torch.random.fork_rng(devices=[]):
                self.second = _ModalityProjector._branch(
                    second_dim,
                    output_dim,
                    activation=nn.GELU(),
                )
                self.gate = nn.Linear(2 * output_dim, output_dim, bias=True)
                nn.init.zeros_(self.gate.weight)
                nn.init.zeros_(self.gate.bias)
            self.fusion = None
        elif fusion_mode == "image_prompt_zero_init":
            # Source 1 is initialized byte-for-byte like the historical
            # single-source projector. Construct source 2 in a forked RNG
            # stream so the proprio/action and downstream MLP initialization
            # also remain identical for a matched torch seed.
            with torch.random.fork_rng(devices=[]):
                self.second = nn.Linear(second_dim, output_dim, bias=False)
                nn.init.zeros_(self.second.weight)
            self.fusion = None
            self.gate = None
        else:
            raise ValueError(f"Unknown representation fusion mode: {fusion_mode!r}")

    def forward(
        self,
        representation: torch.Tensor,
        *,
        apply_source_dropout: bool = False,
        source_mode: RepresentationSourceMode = "both",
    ) -> torch.Tensor:
        if representation.shape[-1] != self._total_dim:
            raise ValueError(
                f"Expected fused representation width {self._total_dim}, "
                f"got shape={tuple(representation.shape)}"
            )
        first_input = representation[..., : self._first_dim]
        second_input = representation[..., self._first_dim :]
        if self._fusion_mode == "image_prompt_zero_init":
            # Add source 2 before the exact source-1 LayerNorm. At
            # initialization second==0, so this path is numerically identical
            # to the single-source image projector while dL/dW_second is live.
            first = self.first[0](first_input)
            second = self.second(second_input)
        else:
            first = self.first(first_input)
            second = self.second(second_input)
        if source_mode == "first_only":
            second = torch.zeros_like(second)
        elif source_mode == "second_only":
            first = torch.zeros_like(first)
        elif source_mode != "both":
            raise ValueError(f"Unknown representation source mode: {source_mode!r}")
        elif apply_source_dropout and self._source_dropout_probability > 0.0:
            # One categorical draw per sample gives exactly three mutually
            # exclusive cases: drop first, drop second, or keep both. Do not
            # use inverted-dropout rescaling: a missing modality is a semantic
            # training condition, not an unbiased elementwise-noise estimator.
            draw = torch.rand(
                (*representation.shape[:-1], 1),
                dtype=representation.dtype,
                device=representation.device,
            )
            p = self._source_dropout_probability
            first = first * (draw >= p).to(dtype=first.dtype)
            second = second * ((draw < p) | (draw >= 2.0 * p)).to(dtype=second.dtype)
        fused_input = torch.cat([first, second], dim=-1)
        if self._fusion_mode == "concat_mlp":
            assert self.fusion is not None
            return self.fusion(fused_input)
        if self._fusion_mode == "projected_concat":
            return fused_input
        if self._fusion_mode == "image_prompt_zero_init":
            return self.first[1](first + second)
        assert self.gate is not None
        # tanh(0)=0 makes the initial output exactly the MeanPool path. Source 2
        # can only change the representation through a learned gated residual.
        return first + torch.tanh(self.gate(fused_input)) * second


class _PerViewProjector(nn.Module):
    """One Linear/LN per camera, concatenated without another compression."""

    def __init__(self, input_dim: int, output_dim: int, views: int):
        super().__init__()
        self.view_dim = input_dim // views
        self.branches = nn.ModuleList(
            [_ModalityProjector._branch(self.view_dim, output_dim, activation=None) for _ in range(views)]  # noqa: SLF001
        )

    def forward(self, representation: torch.Tensor) -> torch.Tensor:
        parts = representation.split(self.view_dim, dim=-1)
        if len(parts) != len(self.branches):
            raise ValueError("Wrong number of camera summaries")
        return torch.cat([branch(part) for branch, part in zip(self.branches, parts, strict=True)], dim=-1)


class _ModalityProjector(nn.Module):
    """Yyshadow openpi-RLT-style adapters, with task-native input widths."""

    def __init__(
        self,
        cfg: TD3Config,
        *,
        action_input_dim: int,
        fixed_representation_source_mode: RepresentationSourceMode = "both",
    ):
        super().__init__()
        self._representation_dim = cfg.representation_dim
        self._state_dim = cfg.state_dim
        self._fixed_representation_source_mode = fixed_representation_source_mode
        self._representation_split_dim = cfg.representation_fusion_split_dim
        proprio_dim = cfg.state_dim - cfg.representation_dim
        # Match the reference implementation's semantics rather than applying
        # one generic activation to all modalities: z stays signed/unbounded
        # after normalization, while bounded proprio/action-like inputs use a
        # sign-preserving tanh. Its hand-written LayerNorm has no affine terms.
        if cfg.use_dual_representation_fusion:
            self.representation = _DualRepresentationFusion(
                first_dim=cfg.representation_fusion_split_dim,
                second_dim=cfg.representation_dim - cfg.representation_fusion_split_dim,
                output_dim=cfg.representation_proj_dim,
                source_dropout_probability=cfg.representation_source_dropout_probability,
                fusion_mode=cfg.representation_fusion_mode,
            )
        elif cfg.representation_num_views > 1:
            self.representation = _PerViewProjector(
                cfg.representation_dim, cfg.representation_proj_dim, cfg.representation_num_views
            )
        else:
            selected_representation_dim = cfg.representation_dim
            if fixed_representation_source_mode == "first_only":
                selected_representation_dim = cfg.representation_fusion_split_dim
            elif fixed_representation_source_mode == "second_only":
                selected_representation_dim = (
                    cfg.representation_dim - cfg.representation_fusion_split_dim
                )
            self.representation = self._branch(
                selected_representation_dim,
                cfg.representation_proj_dim,
                activation=None,
            )
        self.proprio = self._branch(
            proprio_dim,
            cfg.proprio_proj_dim,
            activation=nn.Tanh(),
        )
        self.action = self._branch(
            action_input_dim,
            cfg.action_proj_dim,
            activation=nn.Tanh(),
        )
        projected_representation_dim = cfg.representation_proj_dim * cfg.representation_num_views
        if cfg.use_dual_representation_fusion and cfg.representation_fusion_mode == "projected_concat":
            projected_representation_dim *= 2
        self.output_dim = projected_representation_dim + cfg.proprio_proj_dim + cfg.action_proj_dim

    @staticmethod
    def _branch(
        in_dim: int,
        out_dim: int,
        *,
        activation: nn.Module | None,
    ) -> nn.Sequential:
        linear = nn.Linear(in_dim, out_dim, bias=True)
        # The JAX reference uses Glorot uniform weights and a zero bias.
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers: list[nn.Module] = [
            linear,
            nn.LayerNorm(out_dim, eps=1e-6, elementwise_affine=False),
        ]
        if activation is not None:
            layers.append(activation)
        return nn.Sequential(*layers)

    def forward(
        self,
        state: torch.Tensor,
        action_like: torch.Tensor,
        *,
        apply_representation_dropout: bool = False,
        representation_source_mode: RepresentationSourceMode = "both",
    ) -> torch.Tensor:
        if state.shape[-1] != self._state_dim:
            raise ValueError(
                f"Expected state width {self._state_dim}, got shape={tuple(state.shape)}"
            )
        representation = state[..., : self._representation_dim]
        proprio = state[..., self._representation_dim :]
        if not isinstance(self.representation, _DualRepresentationFusion):
            if self._fixed_representation_source_mode == "first_only":
                representation = representation[..., : self._representation_split_dim]
            elif self._fixed_representation_source_mode == "second_only":
                representation = representation[..., self._representation_split_dim :]
        projected_representation = (
            self.representation(
                representation,
                apply_source_dropout=apply_representation_dropout,
                source_mode=representation_source_mode,
            )
            if isinstance(self.representation, _DualRepresentationFusion)
            else self.representation(representation)
        )
        return torch.cat(
            [
                projected_representation,
                self.proprio(proprio),
                self.action(action_like),
            ],
            dim=-1,
        )


def _make_hidden_stack(
    in_dim: int,
    hidden_dim: int,
    num_hidden_layers: int,
    *,
    use_layernorm: bool,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for _ in range(num_hidden_layers):
        layers.append(nn.Linear(last, hidden_dim))
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.GELU())
        else:
            layers.append(nn.ReLU(inplace=True))
        last = hidden_dim
    return nn.Sequential(*layers)


class _DualTowerLateFusionMLP(nn.Module):
    """Process two projected sources independently and add them at the output."""

    def __init__(
        self,
        *,
        representation_proj_dim: int,
        context_dim: int,
        hidden_dim: int,
        num_hidden_layers: int,
        out_dim: int,
        use_layernorm: bool,
    ):
        super().__init__()
        self._representation_proj_dim = representation_proj_dim
        self._expected_input_dim = 2 * representation_proj_dim + context_dim
        tower_input_dim = representation_proj_dim + context_dim
        self.meanpool_tower = _make_hidden_stack(
            tower_input_dim,
            hidden_dim,
            num_hidden_layers,
            use_layernorm=use_layernorm,
        )
        self.action_tower = _make_hidden_stack(
            tower_input_dim,
            hidden_dim,
            num_hidden_layers,
            use_layernorm=use_layernorm,
        )
        self.action_head = nn.Linear(hidden_dim, out_dim)
        self.meanpool_head = nn.Linear(hidden_dim, out_dim, bias=False)
        # Start from an Action-4Q-only function. The MeanPool head receives a
        # live gradient immediately; its tower begins receiving gradients after
        # the head takes its first non-zero optimizer step.
        nn.init.zeros_(self.meanpool_head.weight)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        if inp.shape[-1] != self._expected_input_dim:
            raise ValueError(
                f"Expected late-fusion input width {self._expected_input_dim}, "
                f"got shape={tuple(inp.shape)}"
            )
        width = self._representation_proj_dim
        meanpool = inp[..., :width]
        action = inp[..., width : 2 * width]
        context = inp[..., 2 * width :]
        meanpool_hidden = self.meanpool_tower(torch.cat([meanpool, context], dim=-1))
        action_hidden = self.action_tower(torch.cat([action, context], dim=-1))
        return self.action_head(action_hidden) + self.meanpool_head(meanpool_hidden)

    def zero_output(self) -> None:
        nn.init.zeros_(self.action_head.weight)
        nn.init.zeros_(self.action_head.bias)
        nn.init.zeros_(self.meanpool_head.weight)


class _DualTowerSecondLayerFusionMLP(nn.Module):
    """Independent first hidden layers, then a shared nonlinear layer and head."""

    def __init__(
        self,
        *,
        representation_proj_dim: int,
        context_dim: int,
        hidden_dim: int,
        out_dim: int,
        use_layernorm: bool,
    ):
        super().__init__()
        self._representation_proj_dim = representation_proj_dim
        self._expected_input_dim = 2 * representation_proj_dim + context_dim
        self.meanpool_tower = _make_hidden_stack(
            representation_proj_dim + context_dim, hidden_dim, 1, use_layernorm=use_layernorm
        )
        self.action_tower = _make_hidden_stack(
            representation_proj_dim + context_dim, hidden_dim, 1, use_layernorm=use_layernorm
        )
        self.shared = _make_mlp(
            2 * hidden_dim, out_dim, hidden_dim, 1, use_layernorm=use_layernorm
        )

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        if inp.shape[-1] != self._expected_input_dim:
            raise ValueError(f"Expected second-layer fusion input width {self._expected_input_dim}")
        width = self._representation_proj_dim
        context = inp[..., 2 * width :]
        meanpool_hidden = self.meanpool_tower(torch.cat([inp[..., :width], context], dim=-1))
        action_hidden = self.action_tower(torch.cat([inp[..., width : 2 * width], context], dim=-1))
        return self.shared(torch.cat([meanpool_hidden, action_hidden], dim=-1))

    def zero_output(self) -> None:
        nn.init.zeros_(self.shared[-1].weight)
        nn.init.zeros_(self.shared[-1].bias)


class Actor(nn.Module):
    """Inputs ``(x, a_ref)`` and outputs an absolute or residual-composed chunk."""

    def __init__(self, cfg: TD3Config):
        super().__init__()
        self._cfg = cfg
        self._chunk_action_dim = cfg.chunk_size * cfg.action_dim
        self._modality_projector = (
            _ModalityProjector(
                cfg,
                action_input_dim=self._chunk_action_dim,
                fixed_representation_source_mode=cfg.actor_representation_source_mode,
            )
            if cfg.use_modality_projectors
            else None
        )
        in_dim = (
            self._modality_projector.output_dim
            if self._modality_projector is not None
            else cfg.state_dim + self._chunk_action_dim
        )
        out_dim = self._chunk_action_dim
        if cfg.use_dual_tower_second_layer_fusion:
            self._net = _DualTowerSecondLayerFusionMLP(
                representation_proj_dim=cfg.representation_proj_dim,
                context_dim=cfg.proprio_proj_dim + cfg.action_proj_dim,
                hidden_dim=cfg.hidden_dim,
                out_dim=out_dim,
                use_layernorm=cfg.use_layernorm,
            )
        elif cfg.use_dual_tower_late_fusion:
            self._net = _DualTowerLateFusionMLP(
                representation_proj_dim=cfg.representation_proj_dim,
                context_dim=cfg.proprio_proj_dim + cfg.action_proj_dim,
                hidden_dim=cfg.hidden_dim,
                num_hidden_layers=cfg.num_hidden_layers,
                out_dim=out_dim,
                use_layernorm=cfg.use_layernorm,
            )
        else:
            self._net = _make_mlp(
                in_dim, out_dim, cfg.hidden_dim, cfg.num_hidden_layers,
                use_layernorm=cfg.use_layernorm, first_hidden_dim=cfg.first_hidden_dim,
            )
        if cfg.actor_output_mode == "residual" and cfg.residual_zero_init:
            # Start from a_final == a_ref exactly. Zeroing only the final layer
            # keeps the hidden representation normally initialized; after the
            # first optimizer step gradients also begin reaching earlier layers.
            if isinstance(self._net, (_DualTowerLateFusionMLP, _DualTowerSecondLayerFusionMLP)):
                self._net.zero_output()
            else:
                output_layer = self._net[-1]
                if not isinstance(output_layer, nn.Linear):
                    raise TypeError(f"Expected final Actor layer to be Linear, got {type(output_layer)!r}")
                nn.init.zeros_(output_layer.weight)
                nn.init.zeros_(output_layer.bias)
        # State-independent log_std for the Gaussian actor; unused for deterministic actors.
        # The mean network has the same initialization in both modes.
        # learnable_std=False stores log_std as a fixed buffer.
        log_std_tensor = torch.full((self._chunk_action_dim,), float(cfg.log_std_init))
        if cfg.learnable_std:
            self._log_std = nn.Parameter(log_std_tensor)
        else:
            self.register_buffer("_log_std", log_std_tensor)

    def forward(
        self,
        state: torch.Tensor,
        reference_action: torch.Tensor,
        *,
        base_action: torch.Tensor | None = None,
        apply_representation_dropout: bool = False,
        representation_source_mode: RepresentationSourceMode = "both",
    ) -> torch.Tensor:
        # state: [B, state_dim]
        # reference_action is the conditioning input and may be dropped during
        # training. base_action is the undropped VLA skip connection in residual
        # mode; when omitted it defaults to reference_action (rollout/eval).
        ref_flat = reference_action.reshape(reference_action.shape[0], -1)
        inp = (
            self._modality_projector(
                state,
                ref_flat,
                apply_representation_dropout=apply_representation_dropout,
                representation_source_mode=representation_source_mode,
            )
            if self._modality_projector is not None
            else torch.cat([state, ref_flat], dim=-1)
        )
        raw = self._net(inp)
        unit_output = torch.tanh(raw)
        if self._cfg.actor_output_mode == "residual":
            base = reference_action if base_action is None else base_action
            base_flat = base.reshape(base.shape[0], -1)
            action_flat = (
                base_flat + self._cfg.residual_scale * unit_output
            ).clamp(self._cfg.action_low, self._cfg.action_high)
        else:
            # Historical absolute actor: tanh to [-1, 1], then optionally
            # rescale to the configured action interval.
            action_flat = unit_output
            if self._cfg.action_low != -1.0 or self._cfg.action_high != 1.0:
                scale = (self._cfg.action_high - self._cfg.action_low) / 2.0
                bias = (self._cfg.action_high + self._cfg.action_low) / 2.0
                action_flat = action_flat * scale + bias
        action = action_flat.reshape(action_flat.shape[0], self._cfg.chunk_size, self._cfg.action_dim)
        return action

    def std(self) -> torch.Tensor:
        """Per-action-dim std of the Gaussian actor, shaped [chunk, action_dim]."""
        log_std = self._log_std.clamp(self._cfg.log_std_min, self._cfg.log_std_max)
        return log_std.exp().reshape(self._cfg.chunk_size, self._cfg.action_dim)


class Critic(nn.Module):
    """Single Q(x, a_chunk) -> scalar."""

    def __init__(self, cfg: TD3Config):
        super().__init__()
        chunk_action_dim = cfg.chunk_size * cfg.action_dim
        self._modality_projector = (
            _ModalityProjector(
                cfg,
                action_input_dim=chunk_action_dim,
                fixed_representation_source_mode=cfg.critic_representation_source_mode,
            )
            if cfg.use_modality_projectors
            else None
        )
        in_dim = (
            self._modality_projector.output_dim
            if self._modality_projector is not None
            else cfg.state_dim + chunk_action_dim
        )
        if cfg.use_dual_tower_second_layer_fusion:
            self._net = _DualTowerSecondLayerFusionMLP(
                representation_proj_dim=cfg.representation_proj_dim,
                context_dim=cfg.proprio_proj_dim + cfg.action_proj_dim,
                hidden_dim=cfg.hidden_dim,
                out_dim=1,
                use_layernorm=cfg.use_layernorm,
            )
        elif cfg.use_dual_tower_late_fusion:
            self._net = _DualTowerLateFusionMLP(
                representation_proj_dim=cfg.representation_proj_dim,
                context_dim=cfg.proprio_proj_dim + cfg.action_proj_dim,
                hidden_dim=cfg.hidden_dim,
                num_hidden_layers=cfg.num_hidden_layers,
                out_dim=1,
                use_layernorm=cfg.use_layernorm,
            )
        else:
            self._net = _make_mlp(
                in_dim, 1, cfg.hidden_dim, cfg.num_hidden_layers,
                use_layernorm=cfg.use_layernorm, first_hidden_dim=cfg.first_hidden_dim,
            )

    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        *,
        apply_representation_dropout: bool = False,
        representation_source_mode: RepresentationSourceMode = "both",
    ) -> torch.Tensor:
        a_flat = action.reshape(action.shape[0], -1)
        inp = (
            self._modality_projector(
                state,
                a_flat,
                apply_representation_dropout=apply_representation_dropout,
                representation_source_mode=representation_source_mode,
            )
            if self._modality_projector is not None
            else torch.cat([state, a_flat], dim=-1)
        )
        return self._net(inp).squeeze(-1)


# ---------------------------------------------------------------------------
# Online token readout.
# ---------------------------------------------------------------------------


class FourQueryTokenReadout(nn.Module):
    """Compress a full frozen-token grid into four task-learned query slots.

    The VLA hidden width is first projected to a smaller attention width. Four
    learned queries cross-attend to every valid token, pass through one or more
    Transformer-style cross-attention/FFN blocks, then concatenate to the same
    2048-D interface used by image-token MeanPool.  With multiple blocks, every
    block after the first forms its query from an input-conditioned slot state.
    This preserves the downstream TD3 topology while allowing different
    queries to retain different spatial/content cues.
    """

    def __init__(
        self,
        *,
        input_dim: int,
        token_count: int,
        num_queries: int,
        hidden_dim: int,
        num_heads: int,
        ff_multiplier: int,
        output_dim: int,
        num_layers: int = 1,
        num_self_attention_layers: int = 0,
        global_cosine_mixing: bool = False,
        global_cosine_temperature: float = 0.1,
        query_group_mode: str = "all",
        image_token_count: int = 0,
        tokens_per_image: int = 0,
    ):
        super().__init__()
        if min(input_dim, token_count, num_queries, hidden_dim, num_heads, ff_multiplier, num_layers) <= 0:
            raise ValueError("All token-readout dimensions must be positive.")
        if num_self_attention_layers < 0:
            raise ValueError("num_self_attention_layers must be non-negative.")
        if global_cosine_temperature <= 0:
            raise ValueError("global_cosine_temperature must be positive.")
        if global_cosine_mixing and (
            num_queries != 4 or num_layers != 1 or num_self_attention_layers != 0
        ):
            raise ValueError(
                "global_cosine_mixing requires four queries, one cross layer, and no self-attention blocks."
            )
        if hidden_dim % num_heads != 0:
            raise ValueError("token_readout_hidden_dim must be divisible by num_heads.")
        if num_queries * hidden_dim != output_dim:
            raise ValueError(
                "num_queries * hidden_dim must equal the downstream representation_dim: "
                f"{num_queries} * {hidden_dim} != {output_dim}"
            )

        self.input_dim = int(input_dim)
        self.token_count = int(token_count)
        self.output_dim = int(output_dim)
        self.num_layers = int(num_layers)
        self.num_self_attention_layers = int(num_self_attention_layers)
        self.num_heads = int(num_heads)
        self.num_queries = int(num_queries)
        self.image_token_count = int(image_token_count)
        self.tokens_per_image = int(tokens_per_image)
        self.global_cosine_mixing = bool(global_cosine_mixing)
        self.global_cosine_temperature = float(global_cosine_temperature)
        self.query_group_mode = str(query_group_mode)

        # Query routing is deliberately a fixed, parameter-free attention
        # mask. Routing alone adds no learned parameters; query count and
        # output width remain explicit architecture choices.
        allowed = torch.ones(num_queries, token_count, dtype=torch.bool)
        if self.query_group_mode != "all":
            expected_queries = 5 if self.query_group_mode == "base_wrist_side_prompt_all" else 4
            if num_queries != expected_queries:
                raise ValueError(
                    f"Grouped token routing {self.query_group_mode} requires exactly {expected_queries} queries."
                )
            if not (0 < image_token_count <= token_count):
                raise ValueError(
                    "Grouped token routing requires 0 < image_token_count <= token_count, got "
                    f"{image_token_count} and {token_count}."
                )
            allowed.zero_()
            if self.query_group_mode == "image_prompt_2x2":
                if image_token_count == token_count:
                    raise ValueError("image_prompt_2x2 requires non-image prompt/state tokens.")
                allowed[0:2, :image_token_count] = True
                allowed[2:4, image_token_count:] = True
            elif self.query_group_mode == "image_image_prompt_all":
                if image_token_count == token_count:
                    raise ValueError("image_image_prompt_all requires non-image prompt/state tokens.")
                # Q1/Q2 are independent summaries of every valid image slot;
                # Q3 sees prompt/state, and Q4 is the full-prefix global slot.
                allowed[0:2, :image_token_count] = True
                allowed[2, image_token_count:] = True
                allowed[3, :] = True
            elif self.query_group_mode == "image_all_wrist_prompt_all":
                if image_token_count == token_count:
                    raise ValueError("image_all_wrist_prompt_all requires non-image prompt/state tokens.")
                if tokens_per_image <= 0 or 2 * tokens_per_image > image_token_count:
                    raise ValueError(
                        "image_all_wrist_prompt_all requires a wrist slot within image_token_count; "
                        f"got tokens_per_image={tokens_per_image}, image_token_count={image_token_count}."
                    )
                allowed[0, :image_token_count] = True
                allowed[1, tokens_per_image : 2 * tokens_per_image] = True
                allowed[2, image_token_count:] = True
                allowed[3, :] = True
            elif self.query_group_mode == "base_wrist_side_prompt_all":
                if image_token_count == token_count:
                    raise ValueError("base_wrist_side_prompt_all requires non-image prompt/state tokens.")
                if tokens_per_image <= 0 or 3 * tokens_per_image != image_token_count:
                    raise ValueError("base_wrist_side_prompt_all requires exactly three image slots.")
                allowed[0, :tokens_per_image] = True
                allowed[1, tokens_per_image : 2 * tokens_per_image] = True
                allowed[2, 2 * tokens_per_image : 3 * tokens_per_image] = True
                allowed[3, image_token_count:] = True
                allowed[4, :] = True
            elif self.query_group_mode == "base_wrist_side_all":
                if image_token_count == token_count:
                    raise ValueError("base_wrist_side_all requires non-image prompt/state tokens.")
                if tokens_per_image <= 0 or 3 * tokens_per_image != image_token_count:
                    raise ValueError("base_wrist_side_all requires exactly three image slots.")
                allowed[0, :tokens_per_image] = True
                allowed[1, tokens_per_image : 2 * tokens_per_image] = True
                allowed[2, 2 * tokens_per_image : 3 * tokens_per_image] = True
                # Prompt/state stays in the memory and is read by global Q4.
                allowed[3, :] = True
            elif self.query_group_mode == "base_wrist_side_image_all":
                if image_token_count != token_count:
                    raise ValueError("base_wrist_side_image_all requires image-only memory.")
                if tokens_per_image <= 0 or 3 * tokens_per_image != image_token_count:
                    raise ValueError("base_wrist_side_image_all requires exactly three image slots.")
                allowed[0, :tokens_per_image] = True
                allowed[1, tokens_per_image : 2 * tokens_per_image] = True
                allowed[2, 2 * tokens_per_image : 3 * tokens_per_image] = True
                allowed[3, :image_token_count] = True
            elif self.query_group_mode == "wrist_side_prompt_all":
                if image_token_count == token_count:
                    raise ValueError("wrist_side_prompt_all requires non-image prompt/state tokens.")
                if tokens_per_image <= 0 or 3 * tokens_per_image != image_token_count:
                    raise ValueError("wrist_side_prompt_all requires exactly three image slots.")
                # Keep the full memory: only the dedicated camera queries move.
                # Q4 still reads base, wrist, side and valid prompt/state tokens.
                allowed[0, tokens_per_image : 2 * tokens_per_image] = True
                allowed[1, 2 * tokens_per_image : 3 * tokens_per_image] = True
                allowed[2, image_token_count:] = True
                allowed[3, :] = True
            elif self.query_group_mode == "base_side_prompt_all":
                if image_token_count == token_count:
                    raise ValueError("base_side_prompt_all requires non-image prompt/state tokens.")
                if tokens_per_image <= 0 or 3 * tokens_per_image != image_token_count:
                    raise ValueError("base_side_prompt_all requires exactly three image slots.")
                allowed[0, :tokens_per_image] = True
                allowed[1, 2 * tokens_per_image : 3 * tokens_per_image] = True
                allowed[2, image_token_count:] = True
                # Wrist remains in the full memory and is read by global Q4.
                allowed[3, :] = True
            elif self.query_group_mode == "base_wrist_prompt_all":
                if image_token_count == token_count:
                    raise ValueError("base_wrist_prompt_all requires non-image prompt/state tokens.")
                if tokens_per_image <= 0 or 2 * tokens_per_image > image_token_count:
                    raise ValueError(
                        "base_wrist_prompt_all requires two image slots within image_token_count; "
                        f"got tokens_per_image={tokens_per_image}, image_token_count={image_token_count}."
                    )
                allowed[0, :tokens_per_image] = True
                allowed[1, tokens_per_image : 2 * tokens_per_image] = True
                allowed[2, image_token_count:] = True
                allowed[3, :] = True
            elif self.query_group_mode == "base_wrist_image_all":
                if image_token_count != token_count:
                    raise ValueError(
                        "base_wrist_image_all is an image-only control and requires "
                        "image_token_count == token_count."
                    )
                if tokens_per_image <= 0 or 2 * tokens_per_image > image_token_count:
                    raise ValueError(
                        "base_wrist_image_all requires two image slots within image_token_count; "
                        f"got tokens_per_image={tokens_per_image}, image_token_count={image_token_count}."
                    )
                allowed[0, :tokens_per_image] = True
                allowed[1, tokens_per_image : 2 * tokens_per_image] = True
                # Retain four 512-D slots and the 2048-D output interface.
                # Two independently learned queries summarize all valid image tokens,
                # with no prompt input.
                allowed[2:4, :image_token_count] = True
            elif self.query_group_mode == "base_wrist_image_all_global":
                if image_token_count == token_count:
                    raise ValueError("base_wrist_image_all_global requires non-image prompt/state tokens.")
                if tokens_per_image <= 0 or 2 * tokens_per_image > image_token_count:
                    raise ValueError(
                        "base_wrist_image_all_global requires two image slots within image_token_count; "
                        f"got tokens_per_image={tokens_per_image}, image_token_count={image_token_count}."
                    )
                allowed[0, :tokens_per_image] = True
                allowed[1, tokens_per_image : 2 * tokens_per_image] = True
                allowed[2, :image_token_count] = True
                allowed[3, :] = True
            else:
                raise ValueError(f"Unknown query_group_mode: {self.query_group_mode}")
        self.register_buffer("_query_allowed_tokens", allowed, persistent=False)
        self._input_norm = nn.LayerNorm(input_dim)
        self._input_proj = nn.Linear(input_dim, hidden_dim)
        self._position = nn.Parameter(torch.zeros(1, token_count, hidden_dim))
        self._queries = nn.Parameter(torch.zeros(1, num_queries, hidden_dim))
        self._query_norm = nn.LayerNorm(hidden_dim)
        self._memory_norm = nn.LayerNorm(hidden_dim)
        self._cross_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            batch_first=True,
        )
        self._ff_norm = nn.LayerNorm(hidden_dim)
        self._ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_multiplier * hidden_dim),
            nn.GELU(),
            nn.Linear(ff_multiplier * hidden_dim, hidden_dim),
        )
        # Keep the historical first-block names above so one-layer checkpoints
        # remain load-compatible. Additional blocks own independent parameters;
        # only the four slots are carried forward between blocks.
        self._extra_layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "query_norm": nn.LayerNorm(hidden_dim),
                        "cross_attention": nn.MultiheadAttention(
                            hidden_dim,
                            num_heads,
                            batch_first=True,
                        ),
                        "ff_norm": nn.LayerNorm(hidden_dim),
                        "ff": nn.Sequential(
                            nn.Linear(hidden_dim, ff_multiplier * hidden_dim),
                            nn.GELU(),
                            nn.Linear(ff_multiplier * hidden_dim, hidden_dim),
                        ),
                    }
                )
                for _ in range(self.num_layers - 1)
            ]
        )
        self._self_attention_layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "input_norm": nn.LayerNorm(hidden_dim),
                        "self_attention": nn.MultiheadAttention(
                            hidden_dim,
                            num_heads,
                            batch_first=True,
                        ),
                        "ff_norm": nn.LayerNorm(hidden_dim),
                        "ff": nn.Sequential(
                            nn.Linear(hidden_dim, ff_multiplier * hidden_dim),
                            nn.GELU(),
                            nn.Linear(ff_multiplier * hidden_dim, hidden_dim),
                        ),
                    }
                )
                for _ in range(self.num_self_attention_layers)
            ]
        )
        self._global_query_mix_gate = (
            nn.Parameter(torch.zeros(())) if self.global_cosine_mixing else None
        )
        self._output_norm = nn.LayerNorm(hidden_dim)

        nn.init.normal_(self._position, std=0.02)
        nn.init.normal_(self._queries, std=0.02)

    @property
    def global_query_mix_gate(self) -> torch.Tensor | None:
        return self._global_query_mix_gate

    def _forward_impl(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        *,
        return_attention_weights: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3 or tokens.shape[1:] != (self.token_count, self.input_dim):
            raise ValueError(
                "tokens must have shape [batch, token_count, input_dim], got "
                f"{tuple(tokens.shape)}"
            )
        if token_mask.shape != tokens.shape[:2]:
            raise ValueError(
                f"token_mask must have shape {tuple(tokens.shape[:2])}, got {tuple(token_mask.shape)}"
            )
        token_mask = token_mask.to(dtype=torch.bool)
        if not torch.all(token_mask.any(dim=1)):
            raise ValueError("Every token-readout sample must contain at least one valid token.")
        if self.query_group_mode == "image_all_wrist_prompt_all":
            # Keep Q2 usable for a single-view sample without a wrist camera.
            # The per-sample mask preserves the dedicated wrist route whenever
            # that slot contains at least one valid token.
            wrist = slice(self.tokens_per_image, 2 * self.tokens_per_image)
            wrist_missing = ~token_mask[:, wrist].any(dim=-1)
            fallback_allowed = self._query_allowed_tokens.clone()
            fallback_allowed[1].zero_()
            fallback_allowed[1, : self.image_token_count] = True
            routed_allowed = torch.where(
                wrist_missing[:, None, None],
                fallback_allowed[None, :, :],
                self._query_allowed_tokens[None, :, :],
            )
            attention_mask = ~routed_allowed[:, None, :, :].expand(
                -1, self.num_heads, -1, -1
            ).reshape(-1, self.num_queries, self.token_count)
        else:
            routed_allowed = self._query_allowed_tokens[None, :, :]
            attention_mask = ~self._query_allowed_tokens if self.query_group_mode != "all" else None
        effective_mask = token_mask[:, None, :] & routed_allowed
        if not torch.all(effective_mask.any(dim=-1)):
            raise ValueError(
                "Every query group must contain at least one valid token in every sample; "
                f"query_group_mode={self.query_group_mode!r}."
            )

        memory = self._input_proj(self._input_norm(tokens)) + self._position
        queries = self._queries.expand(tokens.shape[0], -1, -1)
        normalized_memory = self._memory_norm(memory)
        attention_per_layer: list[torch.Tensor] = []
        self_attention_per_layer: list[torch.Tensor] = []
        attended, attention = self._cross_attention(
            self._query_norm(queries),
            normalized_memory,
            normalized_memory,
            key_padding_mask=~token_mask,
            attn_mask=attention_mask,
            need_weights=return_attention_weights,
            average_attn_weights=False,
        )
        if attention is not None:
            attention_per_layer.append(attention)
        queries = queries + attended
        queries = queries + self._ff(self._ff_norm(queries))
        for layer in self._extra_layers:
            attended, attention = layer["cross_attention"](
                layer["query_norm"](queries),
                normalized_memory,
                normalized_memory,
                key_padding_mask=~token_mask,
                attn_mask=attention_mask,
                need_weights=return_attention_weights,
                average_attn_weights=False,
            )
            if attention is not None:
                attention_per_layer.append(attention)
            queries = queries + attended
            queries = queries + layer["ff"](layer["ff_norm"](queries))

        for layer in self._self_attention_layers:
            normalized_queries = layer["input_norm"](queries)
            attended, attention = layer["self_attention"](
                normalized_queries,
                normalized_queries,
                normalized_queries,
                need_weights=return_attention_weights,
                average_attn_weights=False,
            )
            if attention is not None:
                self_attention_per_layer.append(attention)
            queries = queries + attended
            queries = queries + layer["ff"](layer["ff_norm"](queries))

        if self.global_cosine_mixing:
            # Preserve the three routed local slots. Only the final/global slot
            # receives their sample-dependent cosine-weighted summary.
            # tanh(0) == 0 makes initialization exactly the one-cross baseline
            # while adding only one learned scalar parameter.
            normalized_queries = F.normalize(queries, dim=-1)
            similarity = torch.matmul(
                normalized_queries[:, -1:, :],
                normalized_queries[:, :-1, :].transpose(-2, -1),
            )
            mixing_weights = torch.softmax(
                similarity / self.global_cosine_temperature,
                dim=-1,
            )
            local_summary = torch.matmul(mixing_weights, queries[:, :-1, :])
            assert self._global_query_mix_gate is not None
            gate = torch.tanh(self._global_query_mix_gate)
            global_query = queries[:, -1:, :] + gate * (
                local_summary - queries[:, -1:, :]
            )
            queries = torch.cat((queries[:, :-1, :], global_query), dim=1)

        representation = self._output_norm(queries).reshape(tokens.shape[0], self.output_dim)
        if not return_attention_weights:
            return representation
        # Cross: [batch, layer, head, query, memory_token].
        cross_attention = torch.stack(attention_per_layer, dim=1)
        # Self: [batch, self_layer, head, query, query]. Keep an explicit empty
        # layer dimension when query self-attention is disabled.
        self_attention = (
            torch.stack(self_attention_per_layer, dim=1)
            if self_attention_per_layer
            else cross_attention.new_empty(
                tokens.shape[0],
                0,
                self.num_heads,
                self.num_queries,
                self.num_queries,
            )
        )
        return representation, cross_attention, self_attention

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        output = self._forward_impl(tokens, token_mask, return_attention_weights=False)
        assert isinstance(output, torch.Tensor)
        return output

    def forward_with_attention(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the representation and per-head maps for offline diagnostics."""
        output = self._forward_impl(tokens, token_mask, return_attention_weights=True)
        assert isinstance(output, tuple)
        return output[0], output[1]

    def forward_with_all_attention(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Also expose query-query self-attention maps when configured."""
        output = self._forward_impl(tokens, token_mask, return_attention_weights=True)
        assert isinstance(output, tuple)
        return output


# ---------------------------------------------------------------------------
# Agent.
# ---------------------------------------------------------------------------


class TD3Agent:
    """End-to-end TD3 agent. Network parameter ownership stays inside this class."""

    def __init__(self, cfg: TD3Config, *, device: str | torch.device = "cpu"):
        self._cfg = cfg
        self._device = torch.device(device)

        self._actor = Actor(cfg).to(self._device)
        self._actor_target = copy.deepcopy(self._actor).to(self._device)
        for p in self._actor_target.parameters():
            p.requires_grad = False

        self._critic1 = Critic(cfg).to(self._device)
        self._critic2 = Critic(cfg).to(self._device)
        self._critic1_target = copy.deepcopy(self._critic1).to(self._device)
        self._critic2_target = copy.deepcopy(self._critic2).to(self._device)
        for p in self._critic1_target.parameters():
            p.requires_grad = False
        for p in self._critic2_target.parameters():
            p.requires_grad = False

        # Construct after Actor/Critics so enabling the readout does not change
        # any matched TD3 initialization through extra RNG consumption.
        self._token_readout: FourQueryTokenReadout | None = None
        self._token_readout_target: FourQueryTokenReadout | None = None
        if cfg.use_online_token_readout:
            if not cfg.use_modality_projectors or cfg.representation_dim <= 0:
                raise ValueError(
                    "Online token readout requires modality projectors and a positive representation_dim."
                )
            self._token_readout = FourQueryTokenReadout(
                input_dim=cfg.token_readout_input_dim,
                token_count=cfg.token_readout_token_count,
                num_queries=cfg.token_readout_num_queries,
                hidden_dim=cfg.token_readout_hidden_dim,
                num_heads=cfg.token_readout_num_heads,
                ff_multiplier=cfg.token_readout_ff_multiplier,
                output_dim=cfg.representation_dim,
            ).to(self._device)
            self._token_readout_target = copy.deepcopy(self._token_readout).to(self._device)
            for p in self._token_readout_target.parameters():
                p.requires_grad = False

        self._actor_opt = torch.optim.Adam(self._actor.parameters(), lr=cfg.actor_lr)
        critic_parameter_groups: list[dict[str, Any]] = [
            {
                "params": list(self._critic1.parameters()) + list(self._critic2.parameters()),
                "lr": cfg.critic_lr,
            }
        ]
        if self._token_readout is not None:
            critic_parameter_groups.append(
                {"params": list(self._token_readout.parameters()), "lr": cfg.token_readout_lr}
            )
        self._critic_opt = torch.optim.Adam(
            critic_parameter_groups,
        )

        self._update_step = 0
        self._inference_representation_source_mode = cfg.representation_source_mode

    # ------------------------------------------------------------------
    # Properties.
    # ------------------------------------------------------------------

    @property
    def cfg(self) -> TD3Config:
        return self._cfg

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def update_step(self) -> int:
        return self._update_step

    @property
    def uses_online_token_readout(self) -> bool:
        return self._token_readout is not None

    @property
    def token_readout_token_count(self) -> int:
        return self._cfg.token_readout_token_count if self.uses_online_token_readout else 0

    @property
    def inference_representation_source_mode(self) -> RepresentationSourceMode:
        return self._inference_representation_source_mode

    def set_inference_representation_source_mode(
        self,
        mode: RepresentationSourceMode,
    ) -> None:
        """Choose deterministic dual-representation branches for rollout/eval."""
        if mode not in ("both", "first_only", "second_only"):
            raise ValueError(f"Unknown representation source mode: {mode!r}")
        if mode != "both" and not self._cfg.use_dual_representation_fusion:
            raise ValueError(
                f"representation source mode {mode!r} requires dual representation fusion"
            )
        self._inference_representation_source_mode = mode

    # ------------------------------------------------------------------
    # Action selection.
    # ------------------------------------------------------------------

    @torch.no_grad()
    def select_action(
        self,
        state: np.ndarray,
        reference_action: np.ndarray,
        *,
        exploration: bool = False,
        token_embeddings: np.ndarray | None = None,
        token_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the refined action chunk for one observation.

        Args:
            state: [state_dim].
            reference_action: [chunk_size, action_dim], from the VLA.
            exploration: if True, add zero-mean Gaussian noise and clip.

        Returns:
            action_chunk: [chunk_size, action_dim] numpy array, already clipped
            to [action_low, action_high].
        """
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self._device).unsqueeze(0)
        if self.uses_online_token_readout:
            if token_embeddings is None or token_mask is None:
                raise ValueError("Online token readout requires token_embeddings and token_mask.")
            tokens_t = torch.as_tensor(
                token_embeddings, dtype=torch.float32, device=self._device
            ).unsqueeze(0)
            mask_t = torch.as_tensor(token_mask, dtype=torch.bool, device=self._device).unsqueeze(0)
            state_t = self._state_with_token_readout(state_t, tokens_t, mask_t, target=False)
        ref_t = torch.as_tensor(reference_action, dtype=torch.float32, device=self._device).unsqueeze(0)
        mean = self._actor(
            state_t,
            ref_t,
            representation_source_mode=self._inference_representation_source_mode,
        ).squeeze(0).cpu().numpy()
        if self._cfg.stochastic_actor:
            # Paper-faithful: sample the actor's OWN (reference-anchored) Gaussian.
            if exploration:
                std = self._actor.std().cpu().numpy()
                action = mean + std * np.random.normal(0.0, 1.0, size=mean.shape).astype(mean.dtype)
                action = np.clip(action, self._cfg.action_low, self._cfg.action_high)
                return action
            return mean
        # Classic TD3 (ablation): deterministic actor + fixed external noise.
        action = mean
        if exploration and self._cfg.exploration_noise_std > 0:
            action = action + np.random.normal(
                0.0, self._cfg.exploration_noise_std, size=action.shape
            ).astype(action.dtype)
            action = np.clip(action, self._cfg.action_low, self._cfg.action_high)
        return action

    @torch.no_grad()
    def evaluate_q(
        self,
        state: np.ndarray | torch.Tensor,
        action: np.ndarray | torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate both online critics without changing agent state.

        ``state`` and ``action`` may be either single examples or batches.  The
        returned arrays always have a batch dimension.  Keeping this operation
        public avoids diagnostics reaching into the agent's private networks.
        """
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self._device)
        action_t = torch.as_tensor(action, dtype=torch.float32, device=self._device)
        if state_t.ndim == 1:
            state_t = state_t.unsqueeze(0)
        if action_t.ndim == 2:
            action_t = action_t.unsqueeze(0)
        if state_t.shape[0] != action_t.shape[0]:
            if state_t.shape[0] == 1:
                state_t = state_t.expand(action_t.shape[0], -1)
            else:
                raise ValueError(
                    f"state/action batch mismatch: {state_t.shape[0]} != {action_t.shape[0]}"
                )
        q1 = self._critic1(
            state_t,
            action_t,
            representation_source_mode=self._inference_representation_source_mode,
        )
        q2 = self._critic2(
            state_t,
            action_t,
            representation_source_mode=self._inference_representation_source_mode,
        )
        return q1.cpu().numpy(), q2.cpu().numpy()

    # ------------------------------------------------------------------
    # Update.
    # ------------------------------------------------------------------

    def update(
        self,
        batch: dict[str, torch.Tensor],
        *,
        bc_beta: float | None = None,
    ) -> dict[str, float]:
        """One TD3 update step.

        ``bc_beta`` optionally overrides the configured online BC weight for
        phase-specific training (for example 100 during warmup and 50 online).
        The Q coefficient is ``actor_q_weight``.
        ``bc_beta`` is the BC:Q ratio whenever ``actor_q_normalize`` is
        disabled and ``actor_q_weight == 1``.
        """
        self._update_step += 1
        metrics: dict[str, float] = {}
        effective_bc_beta = self._cfg.bc_beta if bc_beta is None else float(bc_beta)
        diagnostic_step = bool(
            self._cfg.actor_grad_diagnostics_every > 0
            and self._update_step % self._cfg.actor_grad_diagnostics_every == 0
        )

        replay_state = batch["state"]
        action = batch["action"]
        reference_action = batch["reference_action"]
        next_reference_action = batch["next_reference_action"]
        reward = batch["reward"]
        replay_next_state = batch["next_state"]
        bootstrap = batch["bootstrap"]
        discount = batch["discount"]

        if self.uses_online_token_readout:
            required = (
                "token_embeddings",
                "token_mask",
                "next_token_embeddings",
                "next_token_mask",
            )
            missing = [name for name in required if name not in batch]
            if missing:
                raise ValueError(f"Online token readout batch is missing: {missing}")
            state = self._state_with_token_readout(
                replay_state,
                batch["token_embeddings"],
                batch["token_mask"],
                target=False,
            )
            with torch.no_grad():
                next_state = self._state_with_token_readout(
                    replay_next_state,
                    batch["next_token_embeddings"],
                    batch["next_token_mask"],
                    target=True,
                )
        else:
            state = replay_state
            next_state = replay_next_state

        # ---------------- Critic update ----------------
        with torch.no_grad():
            next_ref = self._maybe_drop_reference(next_reference_action, training=False)
            next_action_clean = self._actor_target(
                next_state,
                next_ref,
                representation_source_mode=self._cfg.representation_source_mode,
            )
            if self._cfg.stochastic_actor:
                # a' ~ pi_target: sample with the learned std (clamped like TD3 smoothing).
                std = self._actor_target.std()
                noise = (torch.randn_like(next_action_clean) * std).clamp(
                    -self._cfg.target_noise_clip, self._cfg.target_noise_clip
                )
            else:
                noise = (
                    torch.randn_like(next_action_clean) * self._cfg.target_noise_std
                ).clamp(-self._cfg.target_noise_clip, self._cfg.target_noise_clip)
            next_action = (next_action_clean + noise).clamp(self._cfg.action_low, self._cfg.action_high)

            target_q1 = self._critic1_target(
                next_state,
                next_action,
                representation_source_mode=self._cfg.representation_source_mode,
            )
            target_q2 = self._critic2_target(
                next_state,
                next_action,
                representation_source_mode=self._cfg.representation_source_mode,
            )
            target_q = torch.minimum(target_q1, target_q2)
            target_value = compute_td_target(reward, discount, bootstrap, target_q)
            if self._cfg.q_target_clip:
                target_value = target_value.clamp(self._cfg.q_target_min, self._cfg.q_target_max)

        q1 = self._critic1(
            state,
            action,
            apply_representation_dropout=True,
            representation_source_mode=self._cfg.representation_source_mode,
        )
        q2 = self._critic2(
            state,
            action,
            apply_representation_dropout=True,
            representation_source_mode=self._cfg.representation_source_mode,
        )
        critic_loss = F.mse_loss(q1, target_value) + F.mse_loss(q2, target_value)

        self._critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        if diagnostic_step:
            metrics["critic_grad_norm"] = self._parameter_grad_norm(
                tuple(self._critic1.parameters()) + tuple(self._critic2.parameters())
            )
        self._critic_opt.step()

        metrics["critic_loss"] = float(critic_loss.detach().item())
        metrics["q1_mean"] = float(q1.detach().mean().item())
        metrics["q2_mean"] = float(q2.detach().mean().item())
        metrics["target_q_mean"] = float(target_value.detach().mean().item())
        metrics["q1_std"] = float(q1.detach().std(unbiased=False).item())
        metrics["q2_std"] = float(q2.detach().std(unbiased=False).item())
        metrics["target_q_std"] = float(target_value.detach().std(unbiased=False).item())
        metrics["critic_td_abs_error"] = float(
            (0.5 * ((q1.detach() - target_value).abs() + (q2.detach() - target_value).abs()))
            .mean()
            .item()
        )

        if "outcome_known" in batch and "episode_success" in batch:
            outcome_known = batch["outcome_known"].to(dtype=state.dtype)
            episode_success = batch["episode_success"].to(dtype=state.dtype)
            metrics["batch_outcome_known_fraction"] = float(outcome_known.mean().item())
            known_count = outcome_known.sum()
            metrics["batch_success_fraction_known"] = float(
                (episode_success * outcome_known).sum().div(known_count.clamp_min(1.0)).item()
            )

        # ---------------- (Delayed) actor update ----------------
        if self._update_step % self._cfg.policy_delay == 0:
            # The readout is Critic-supervised only. Recompute its current z
            # after the Critic step and detach it from the Actor graph.
            actor_state = state
            if self.uses_online_token_readout:
                with torch.no_grad():
                    actor_state = self._state_with_token_readout(
                        replay_state,
                        batch["token_embeddings"],
                        batch["token_mask"],
                        target=False,
                    )
            actor_ref = self._maybe_drop_reference(reference_action, training=True)
            actor_mean = self._actor(
                actor_state,
                actor_ref,
                base_action=reference_action,
                apply_representation_dropout=True,
                representation_source_mode=self._cfg.representation_source_mode,
            )
            if self._cfg.stochastic_actor:
                std = self._actor.std()
                metrics["actor_std"] = float(std.mean().detach().item())
                # Always consume the same RNG draw in both ablation arms so the
                # later target-noise stream remains matched for a fixed seed.
                sampled_actor_action = actor_mean + std * torch.randn_like(actor_mean)
                # Change only the point at which Actor-Q is evaluated. Rollout
                # sampling and target smoothing stay unchanged. The historical
                # RLT path uses the reparameterized sample instead.
                actor_action = (
                    actor_mean
                    if self._cfg.actor_q_use_mean_action
                    else sampled_actor_action
                )
            else:
                actor_action = actor_mean
            metrics["actor_q_uses_mean_action"] = float(
                self._cfg.actor_q_use_mean_action or not self._cfg.stochastic_actor
            )

            q_actor = self._critic1(
                actor_state,
                actor_action,
                apply_representation_dropout=True,
                representation_source_mode=self._cfg.representation_source_mode,
            )
            # BC target: prefer the decoupled per-transition target (lets us
            # condition on the VLA ref while anchoring to the mplib insertion
            # action). Falls back to the legacy reference/action modes.
            if "bc_target" in batch:
                bc_target = batch["bc_target"]
            else:
                bc_target = action if self._cfg.bc_target_mode == "action" else reference_action
            actor_bc_weight = batch.get(
                "actor_bc_weight",
                torch.ones(reference_action.shape[0], device=reference_action.device),
            ).to(dtype=reference_action.dtype)
            if actor_bc_weight.ndim != 1 or actor_bc_weight.shape[0] != reference_action.shape[0]:
                raise ValueError(
                    "actor_bc_weight must have shape [batch], got "
                    f"{tuple(actor_bc_weight.shape)} for batch {reference_action.shape[0]}"
                )
            bc_anchor = actor_mean if self._cfg.stochastic_actor else actor_action
            if self._cfg.actor_output_mode == "residual":
                # Express BC in correction space. This is algebraically equal
                # to final-action MSE, but makes the source-dependent semantics
                # explicit: VLA samples target zero correction; intervention
                # samples target (a_expert - a_ref).
                predicted_correction = bc_anchor - reference_action
                target_correction = bc_target - reference_action
                bc_per_sample = ((predicted_correction - target_correction) ** 2).mean(dim=(1, 2))
                metrics["residual_l1"] = float(predicted_correction.detach().abs().mean().item())
                metrics["residual_linf"] = float(predicted_correction.detach().abs().max().item())
                target_residual_l1 = target_correction.detach().abs().mean(dim=(1, 2))
                metrics["bc_target_residual_l1"] = float(
                    (target_residual_l1 * actor_bc_weight).sum().div(actor_bc_weight.sum().clamp_min(1.0)).item()
                )
                metrics["bc_target_residual_l1_all"] = float(target_residual_l1.mean().item())
            else:
                bc_per_sample = ((bc_anchor - bc_target) ** 2).mean(dim=(1, 2))
            bc_weight_sum = actor_bc_weight.sum()
            bc_term = (bc_per_sample * actor_bc_weight).sum() / bc_weight_sum.clamp_min(1.0)
            metrics["bc_active_fraction"] = float(
                (actor_bc_weight > 0.0).float().mean().detach().item()
            )
            metrics["bc_sample_weight_mean"] = float(actor_bc_weight.mean().detach().item())
            actor_q_raw_term = -q_actor.mean()
            if self._cfg.actor_q_normalize:
                lmbda = self._cfg.actor_bc_alpha / q_actor.detach().abs().mean().clamp_min(1e-3)
                actor_q_scale = self._cfg.actor_q_weight * lmbda
                metrics["actor_lambda"] = float(lmbda.detach().item())
            else:
                actor_q_scale = torch.as_tensor(
                    self._cfg.actor_q_weight,
                    dtype=q_actor.dtype,
                    device=q_actor.device,
                )
            actor_q_term = actor_q_scale * actor_q_raw_term
            actor_loss = actor_q_term + effective_bc_beta * bc_term

            anchor_term: torch.Tensor | None = None
            if self._cfg.residual_anchor_weight > 0.0:
                # Apply the VLA anchor to samples with zero Actor BC weight.
                actor_vla_deviation = bc_anchor - reference_action
                anchor_mask = (actor_bc_weight <= 0.0).to(dtype=actor_vla_deviation.dtype)
                anchor_per_sample = (actor_vla_deviation**2).mean(dim=(1, 2))
                anchor_term = (anchor_per_sample * anchor_mask).sum() / anchor_mask.sum().clamp_min(1.0)
                actor_loss = actor_loss + self._cfg.residual_anchor_weight * anchor_term
                metrics["vla_anchor_term"] = float(anchor_term.detach().item())
                metrics["vla_anchor_weight"] = float(self._cfg.residual_anchor_weight)

            # Match consecutive-step deltas to the BC target in normalized action space.
            # Nonpositive delta_dims selects all but the last action dimension.
            delta_term: torch.Tensor | None = None
            if self._cfg.delta_weight > 0.0 and self._cfg.chunk_size >= 2:
                d = self._cfg.delta_dims if self._cfg.delta_dims > 0 else max(self._cfg.action_dim - 1, 1)
                if self._cfg.actor_output_mode == "residual":
                    pred_seq = (bc_anchor - reference_action)[:, :, :d]
                    tgt_seq = (bc_target - reference_action)[:, :, :d]
                else:
                    pred_seq = bc_anchor[:, :, :d]
                    tgt_seq = bc_target[:, :, :d]
                pred_delta = pred_seq[:, 1:, :] - pred_seq[:, :-1, :]
                tgt_delta = tgt_seq[:, 1:, :] - tgt_seq[:, :-1, :]
                delta_per_sample = ((pred_delta - tgt_delta) ** 2).mean(dim=(1, 2))
                if self._cfg.delta_mask_with_actor_bc:
                    delta_weight_sum = actor_bc_weight.sum()
                    delta_term = (
                        (delta_per_sample * actor_bc_weight).sum()
                        / delta_weight_sum.clamp_min(1.0)
                    )
                    metrics["delta_active_fraction"] = float(
                        (actor_bc_weight > 0.0).float().mean().detach().item()
                    )
                else:
                    delta_term = delta_per_sample.mean()
                    metrics["delta_active_fraction"] = 1.0
                actor_loss = actor_loss + self._cfg.delta_weight * delta_term
                metrics["delta_term"] = float(delta_term.detach().item())

            metrics["actor_q_raw_term"] = float(actor_q_raw_term.detach().item())
            metrics["bc_weighted_term"] = float(
                (effective_bc_beta * bc_term).detach().item()
            )
            if delta_term is not None:
                metrics["delta_weighted_term"] = float(
                    (self._cfg.delta_weight * delta_term).detach().item()
                )

            grad_components: dict[str, tuple[torch.Tensor | None, ...]] = {}
            actor_params = tuple(p for p in self._actor.parameters() if p.requires_grad)
            if diagnostic_step:
                # These are gradients with respect to the same Actor parameters.
                # Positive scalar loss weights do not change cosine direction,
                # so one raw gradient per term is sufficient for both raw and
                # exact weighted norms.
                grad_components["q"] = torch.autograd.grad(
                    actor_q_raw_term,
                    actor_params,
                    retain_graph=True,
                    allow_unused=True,
                )
                grad_components["bc"] = torch.autograd.grad(
                    bc_term,
                    actor_params,
                    retain_graph=True,
                    allow_unused=True,
                )
                if delta_term is not None:
                    grad_components["delta"] = torch.autograd.grad(
                        delta_term,
                        actor_params,
                        retain_graph=True,
                        allow_unused=True,
                    )
                if anchor_term is not None:
                    grad_components["anchor"] = torch.autograd.grad(
                        anchor_term,
                        actor_params,
                        retain_graph=True,
                        allow_unused=True,
                    )
                self._record_actor_gradient_diagnostics(
                    metrics,
                    grad_components,
                    q_weight=float(actor_q_scale.detach().item()),
                    bc_weight=effective_bc_beta,
                    delta_weight=self._cfg.delta_weight,
                    anchor_weight=self._cfg.residual_anchor_weight,
                )

            self._actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            if diagnostic_step:
                metrics["actor_grad_total_norm"] = self._parameter_grad_norm(actor_params)
                component_sum = metrics["actor_grad_component_sum_norm"]
                metrics["actor_grad_cancellation_ratio"] = (
                    metrics["actor_grad_total_norm"] / max(component_sum, 1e-12)
                )
                metrics["actor_grad_diagnostics_step"] = float(self._update_step)
            self._actor_opt.step()

            self._polyak_update()

            metrics["actor_loss"] = float(actor_loss.detach().item())
            metrics["actor_q_term"] = float(actor_q_term.detach().item())
            metrics["actor_q_weight"] = float(self._cfg.actor_q_weight)
            metrics["bc_term"] = float(bc_term.detach().item())
            metrics["bc_beta"] = effective_bc_beta
            metrics["q_actor_mean"] = float(q_actor.detach().mean().item())

        return metrics

    # ------------------------------------------------------------------
    # Internals.
    # ------------------------------------------------------------------

    def _state_with_token_readout(
        self,
        replay_state: torch.Tensor,
        token_embeddings: torch.Tensor,
        token_mask: torch.Tensor,
        *,
        target: bool,
    ) -> torch.Tensor:
        """Replace MeanPool in `[MeanPool, proprio]` with learned 4-query z."""
        readout = self._token_readout_target if target else self._token_readout
        if readout is None:
            raise RuntimeError("Token readout requested while it is disabled.")
        if replay_state.ndim != 2 or replay_state.shape[1] != self._cfg.state_dim:
            raise ValueError(
                f"replay_state must be [batch, {self._cfg.state_dim}], got {tuple(replay_state.shape)}"
            )
        if token_embeddings.device.type == "cuda" and torch.cuda.is_bf16_supported():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = readout(token_embeddings, token_mask)
        else:
            # Unsupported GPUs and CPU tests use the module's fp32 parameter
            # dtype rather than relying on fragile fp16 attention kernels.
            z = readout(token_embeddings.float(), token_mask)
        z = z.to(dtype=replay_state.dtype)
        proprio = replay_state[:, self._cfg.representation_dim :]
        return torch.cat([z, proprio], dim=-1)

    @staticmethod
    def _gradient_norm(grads: tuple[torch.Tensor | None, ...]) -> float:
        squared_norm = sum(
            (grad.detach().double().square().sum() for grad in grads if grad is not None),
            start=torch.zeros((), dtype=torch.float64, device=next(
                (grad.device for grad in grads if grad is not None), torch.device("cpu")
            )),
        )
        return float(squared_norm.sqrt().item())

    @staticmethod
    def _gradient_cosine(
        lhs: tuple[torch.Tensor | None, ...],
        rhs: tuple[torch.Tensor | None, ...],
    ) -> float:
        dot = 0.0
        lhs_sq = 0.0
        rhs_sq = 0.0
        for lhs_grad, rhs_grad in zip(lhs, rhs, strict=True):
            if lhs_grad is not None:
                lhs_sq += float(lhs_grad.detach().double().square().sum().item())
            if rhs_grad is not None:
                rhs_sq += float(rhs_grad.detach().double().square().sum().item())
            if lhs_grad is not None and rhs_grad is not None:
                dot += float((lhs_grad.detach().double() * rhs_grad.detach().double()).sum().item())
        denom = (lhs_sq * rhs_sq) ** 0.5
        return dot / denom if denom > 1e-24 else 0.0

    @classmethod
    def _parameter_grad_norm(cls, params: tuple[torch.nn.Parameter, ...]) -> float:
        return cls._gradient_norm(tuple(param.grad for param in params))

    @classmethod
    def _record_actor_gradient_diagnostics(
        cls,
        metrics: dict[str, float],
        components: dict[str, tuple[torch.Tensor | None, ...]],
        *,
        q_weight: float,
        bc_weight: float,
        delta_weight: float,
        anchor_weight: float,
    ) -> None:
        weights = {
            "q": q_weight,
            "bc": bc_weight,
            "delta": delta_weight,
            "anchor": anchor_weight,
        }
        weighted_norms: dict[str, float] = {}
        for name, grads in components.items():
            raw_norm = cls._gradient_norm(grads)
            weighted_norm = abs(weights[name]) * raw_norm
            metrics[f"actor_grad_{name}_raw_norm"] = raw_norm
            metrics[f"actor_grad_{name}_weighted_norm"] = weighted_norm
            weighted_norms[name] = weighted_norm

        for lhs, rhs in (("q", "bc"), ("q", "delta"), ("bc", "delta")):
            if lhs in components and rhs in components:
                metrics[f"actor_grad_cos_{lhs}_{rhs}"] = cls._gradient_cosine(
                    components[lhs], components[rhs]
                )

        component_sum = sum(weighted_norms.values())
        q_norm = weighted_norms.get("q", 0.0)
        metrics["actor_grad_component_sum_norm"] = component_sum
        metrics["actor_grad_bc_to_q_ratio"] = weighted_norms.get("bc", 0.0) / max(q_norm, 1e-12)
        if "delta" in weighted_norms:
            metrics["actor_grad_delta_to_q_ratio"] = weighted_norms["delta"] / max(q_norm, 1e-12)

    def _maybe_drop_reference(self, reference_action: torch.Tensor, *, training: bool) -> torch.Tensor:
        """Zero out the reference action for a fraction of the batch.

        During training (`training=True`), apply per-batch-element dropout with
        probability `reference_dropout`. During evaluation we keep the
        reference action as-is. In residual mode this only drops the network's
        conditioning copy; the undropped VLA action remains the additive skip
        connection. The target-actor pathway also uses the non-dropped version.
        """
        if not training or self._cfg.reference_dropout <= 0:
            return reference_action
        mask = (
            torch.rand(reference_action.shape[0], 1, 1, device=reference_action.device)
            > self._cfg.reference_dropout
        ).float()
        return reference_action * mask

    def _polyak_update(self) -> None:
        tau = self._cfg.tau
        with torch.no_grad():
            for source, target in (
                (self._actor, self._actor_target),
                (self._critic1, self._critic1_target),
                (self._critic2, self._critic2_target),
                (self._token_readout, self._token_readout_target),
            ):
                if source is None or target is None:
                    continue
                for p, p_t in zip(source.parameters(), target.parameters(), strict=True):
                    p_t.data.mul_(1 - tau).add_(tau * p.data)

    # ------------------------------------------------------------------
    # Checkpointing.
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        result = {
            "actor": self._actor.state_dict(),
            "actor_target": self._actor_target.state_dict(),
            "critic1": self._critic1.state_dict(),
            "critic2": self._critic2.state_dict(),
            "critic1_target": self._critic1_target.state_dict(),
            "critic2_target": self._critic2_target.state_dict(),
            "actor_opt": self._actor_opt.state_dict(),
            "critic_opt": self._critic_opt.state_dict(),
            "update_step": self._update_step,
            "config": dataclasses.asdict(self._cfg),
        }
        if self._token_readout is not None:
            result["token_readout"] = self._token_readout.state_dict()
            result["token_readout_target"] = self._token_readout_target.state_dict()
        return result

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._actor.load_state_dict(state["actor"])
        self._actor_target.load_state_dict(state["actor_target"])
        self._critic1.load_state_dict(state["critic1"])
        self._critic2.load_state_dict(state["critic2"])
        self._critic1_target.load_state_dict(state["critic1_target"])
        self._critic2_target.load_state_dict(state["critic2_target"])
        if self._token_readout is not None:
            if "token_readout" not in state or "token_readout_target" not in state:
                raise ValueError("Online-token-readout checkpoint is missing readout weights.")
            self._token_readout.load_state_dict(state["token_readout"])
            self._token_readout_target.load_state_dict(state["token_readout_target"])
        self._actor_opt.load_state_dict(state["actor_opt"])
        self._critic_opt.load_state_dict(state["critic_opt"])
        self._update_step = int(state.get("update_step", 0))
