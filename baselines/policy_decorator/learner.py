"""Policy Decorator residual SAC, independent of the RLT TD3 objective.

The defaults follow ``policy_decorator/online/pi_dec_diffusion_maniskill2_rgbd.py``
(upstream commit 92ba9ba). The caller supplies frozen observation features and
normalized base action chunks. There is no learned token readout, BC loss,
reference dropout, intervention, or offline/Cal-QL objective in this learner.

Two contracts must be selected explicitly when adapting the official recipe:

* Official critics see the *unclipped* base-plus-residual action, while the
  environment clips it. This mode requires ``batch['critic_action']``. The
  ``clipped`` adaptation instead uses the existing replay's executed ``action``
  and clips actor/target actions consistently.
* Official rewards are chunk sums minus one and gamma is applied once per
  decision. ``reward_shift=0, discount_mode='replay'`` consumes the common
  benchmark's already-aggregated rewards and per-transition discounts as-is.

Entropy is measured on the unit residual in [-1, 1], as in the official code;
the residual bound does NOT enter its log-probability or target entropy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
import dataclasses
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional


@dataclasses.dataclass(frozen=True)
class ResidualSACConfig:
    state_dim: int
    action_dim: int
    chunk_size: int
    hidden_dim: int = 256
    num_hidden_layers: int = 3
    # Explicit architecture adaptations; defaults remain the official PD MLP.
    activation: Literal["relu", "tanh"] = "relu"
    use_layernorm: bool = False
    optimizer: Literal["adam", "adamw"] = "adam"
    weight_decay: float = 0.0
    actor_input: Literal["obs", "obs_base_action"] = "obs"
    residual_scale: float = 0.05
    critic_action_mode: Literal["unclipped", "clipped"] = "unclipped"
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    alpha_lr: float = 1e-4
    batch_size: int = 256
    gamma: float = 0.97
    discount_mode: Literal["per_chunk", "replay"] = "per_chunk"
    reward_shift: float = -1.0
    tau: float = 0.01
    policy_frequency: int = 1
    target_network_frequency: int = 1
    # Default is ordinary SAC. An offline objective can explicitly request the
    # Cal-QL-style max-min-Q backup and omit entropy from its Bellman target.
    backup_entropy: bool = True
    target_action_samples: int = 1
    autotune: bool = True
    # Official autotuning initializes log(alpha)=0; fixed-alpha mode uses 0.2.
    initial_alpha: float = 1.0
    fixed_alpha: float = 0.2
    target_entropy: float | None = None
    log_std_min: float = -20.0
    log_std_max: float = 2.0
    log_prob_correction: Literal["official_epsilon", "stable_exact"] = "official_epsilon"
    max_grad_norm: float = 50.0
    # Collector-owned settings, recorded with checkpoints. All counts below
    # are chunk decisions (summed across environments), NOT primitive steps.
    learning_starts: int = 8000
    progressive_exploration_steps: int = 30_000
    training_frequency: int = 64
    utd: float = 0.25
    action_low: float = -1.0
    action_high: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "state_dim",
            "action_dim",
            "chunk_size",
            "hidden_dim",
            "num_hidden_layers",
            "batch_size",
            "policy_frequency",
            "target_network_frequency",
            "target_action_samples",
            "training_frequency",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learning_starts", "progressive_exploration_steps"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "residual_scale",
            "actor_lr",
            "critic_lr",
            "alpha_lr",
            "initial_alpha",
            "fixed_alpha",
            "max_grad_norm",
            "utd",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("gamma must be in [0, 1] and tau in (0, 1]")
        if not all(math.isfinite(v) for v in (self.log_std_min, self.log_std_max, self.reward_shift)):
            raise ValueError("log standard deviation bounds and reward_shift must be finite")
        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min must be below log_std_max")
        if self.log_prob_correction not in ("official_epsilon", "stable_exact"):
            raise ValueError("Unknown tanh log-probability correction")
        if self.target_entropy is not None and not math.isfinite(self.target_entropy):
            raise ValueError("target_entropy must be finite")
        if not isinstance(self.backup_entropy, bool):
            raise ValueError("backup_entropy must be a bool")
        if self.activation not in ("relu", "tanh") or self.optimizer not in ("adam", "adamw"):
            raise ValueError("Unsupported activation or optimizer")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.actor_input not in ("obs", "obs_base_action"):
            raise ValueError(f"Unknown actor_input: {self.actor_input}")
        if self.critic_action_mode not in ("unclipped", "clipped"):
            raise ValueError(f"Unknown critic_action_mode: {self.critic_action_mode}")
        if self.discount_mode not in ("per_chunk", "replay"):
            raise ValueError(f"Unknown discount_mode: {self.discount_mode}")
        if self.action_low != -1.0 or self.action_high != 1.0:
            raise ValueError("Residual SAC requires normalized actions in [-1, 1]")


def progressive_exploration_probability(decision_steps: int, horizon: int) -> float:
    """Probability of enabling a whole residual chunk, not its amplitude.

    A zero horizon explicitly disables progressive exploration (always on).
    Count every online chunk decision, including those with residual disabled.
    """
    if decision_steps < 0 or horizon < 0:
        raise ValueError("decision_steps and horizon must be nonnegative")
    return 1.0 if horizon == 0 else min(float(decision_steps) / horizon, 1.0)


@dataclasses.dataclass(frozen=True)
class ResidualAction:
    """Single-chunk collection result with unambiguous replay semantics."""

    action: np.ndarray  # clipped, normalized action sent to the environment
    critic_action: np.ndarray  # unclipped sum or clipped action, per config
    residual: np.ndarray  # unit residual after the progressive mask
    enabled: bool
    enable_probability: float


def _backbone(input_dim: int, cfg: ResidualSACConfig) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(cfg.num_hidden_layers):
        # Upstream uses standard nn.Linear initialization for hidden layers.
        layers.append(nn.Linear(input_dim, cfg.hidden_dim))
        if cfg.use_layernorm:
            layers.append(nn.LayerNorm(cfg.hidden_dim))
        layers.append(nn.ReLU() if cfg.activation == "relu" else nn.Tanh())
        input_dim = cfg.hidden_dim
    return nn.Sequential(*layers)


def _output_layer(input_dim: int, output_dim: int) -> nn.Linear:
    layer = nn.Linear(input_dim, output_dim)
    nn.init.orthogonal_(layer.weight, gain=0.01)
    nn.init.zeros_(layer.bias)
    return layer


class ResidualActor(nn.Module):
    """SAC distribution over unit residual chunks, with state-dependent std."""

    def __init__(self, cfg: ResidualSACConfig):
        super().__init__()
        self.cfg = cfg
        action_size = cfg.chunk_size * cfg.action_dim
        input_size = cfg.state_dim + (action_size if cfg.actor_input == "obs_base_action" else 0)
        self.backbone = _backbone(input_size, cfg)
        self.fc_mean = _output_layer(cfg.hidden_dim, action_size)
        self.fc_logstd = _output_layer(cfg.hidden_dim, action_size)

    def forward(self, state: torch.Tensor, reference_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inp = state
        if self.cfg.actor_input == "obs_base_action":
            inp = torch.cat((state, reference_action.flatten(start_dim=1)), dim=1)
        features = self.backbone(inp)
        mean = self.fc_mean(features)
        log_std = self.cfg.log_std_min + 0.5 * (self.cfg.log_std_max - self.cfg.log_std_min) * (
            self.fc_logstd(features).tanh() + 1
        )
        return mean, log_std

    def sample(
        self, state: torch.Tensor, reference_action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return unit residual, log probability [B], and deterministic mean."""
        mean, log_std = self(state, reference_action)
        distribution = torch.distributions.Normal(mean, log_std.exp())
        raw = distribution.rsample()
        residual = raw.tanh()
        if self.cfg.log_prob_correction == "official_epsilon":
            # Match the official PD objective, including its epsilon near
            # saturation. The exact stable alternative is an explicit variant.
            log_jacobian = torch.log(1 - residual.square() + 1e-6)
        else:
            log_jacobian = 2 * (math.log(2) - raw - functional.softplus(-2 * raw))
        log_probability = (distribution.log_prob(raw) - log_jacobian).sum(dim=1)
        shape = (-1, self.cfg.chunk_size, self.cfg.action_dim)
        return residual.reshape(shape), log_probability, mean.tanh().reshape(shape)

    def mean_action(self, state: torch.Tensor, reference_action: torch.Tensor) -> torch.Tensor:
        mean, _ = self(state, reference_action)
        return mean.tanh().reshape(-1, self.cfg.chunk_size, self.cfg.action_dim)


class ResidualCritic(nn.Module):
    def __init__(self, cfg: ResidualSACConfig):
        super().__init__()
        self.backbone = _backbone(cfg.state_dim + cfg.chunk_size * cfg.action_dim, cfg)
        self.output = _output_layer(cfg.hidden_dim, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.output(self.backbone(torch.cat((state, action.flatten(start_dim=1)), dim=1))).squeeze(-1)


class ResidualSACAgent:
    """Learner using the shared chunk replay tensor interface.

    Observation features and both reference actions are detached on entry.
    ``discount`` and ``bootstrap`` remain separate; truncation decisions belong
    to the collector. Extra BC/replay metadata never adds an imitation loss.
    """

    def __init__(self, cfg: ResidualSACConfig, *, device: str | torch.device = "cpu"):
        self._cfg = cfg
        self._device = torch.device(device)
        self._actor = ResidualActor(cfg).to(self._device)
        self._critic1 = ResidualCritic(cfg).to(self._device)
        self._critic2 = ResidualCritic(cfg).to(self._device)
        self._critic1_target = copy.deepcopy(self._critic1).requires_grad_(requires_grad=False)
        self._critic2_target = copy.deepcopy(self._critic2).requires_grad_(requires_grad=False)
        optimizer_type = torch.optim.Adam if cfg.optimizer == "adam" else torch.optim.AdamW
        self._actor_opt = optimizer_type(self._actor.parameters(), lr=cfg.actor_lr, weight_decay=cfg.weight_decay)
        self._critic_parameters = tuple(self._critic1.parameters()) + tuple(self._critic2.parameters())
        self._critic_opt = optimizer_type(self._critic_parameters, lr=cfg.critic_lr, weight_decay=cfg.weight_decay)
        alpha = cfg.initial_alpha if cfg.autotune else cfg.fixed_alpha
        self._log_alpha = torch.tensor(math.log(alpha), device=self._device, requires_grad=cfg.autotune)
        self._alpha_opt = torch.optim.Adam([self._log_alpha], lr=cfg.alpha_lr) if cfg.autotune else None
        self._target_entropy = (
            -float(cfg.chunk_size * cfg.action_dim) if cfg.target_entropy is None else cfg.target_entropy
        )
        self._update_step = 0

    @property
    def cfg(self) -> ResidualSACConfig:
        return self._cfg

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def update_step(self) -> int:
        return self._update_step

    @property
    def alpha(self) -> torch.Tensor:
        return self._log_alpha.exp().detach()

    @property
    def uses_online_token_readout(self) -> bool:
        return False

    @property
    def token_readout_token_count(self) -> int:
        return 0

    def _tensor(self, value: Any) -> torch.Tensor:
        return torch.as_tensor(value, dtype=torch.float32, device=self._device).detach()

    def _validate_state_action(self, state: torch.Tensor, action: torch.Tensor) -> None:
        if state.ndim != 2 or state.shape[1] != self.cfg.state_dim:
            raise ValueError(f"state must have shape [B, {self.cfg.state_dim}], got {tuple(state.shape)}")
        if action.shape != (state.shape[0], self.cfg.chunk_size, self.cfg.action_dim):
            raise ValueError("action must have shape [B, chunk_size, action_dim]")
        if state.shape[0] == 0 or not torch.isfinite(state).all() or not torch.isfinite(action).all():
            raise ValueError("state/action must contain finite, nonempty batches")

    def _compose(self, reference_action: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        action = reference_action + self.cfg.residual_scale * residual
        return action.clamp(-1, 1) if self.cfg.critic_action_mode == "clipped" else action

    def sample_action_tensor(
        self, state: torch.Tensor, reference_action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (unit residual, log probability, composed critic action).

        Actor gradients are retained; input features and references are frozen.
        This public interface does not apply the collection-only progress mask.
        """
        state_t, reference_t = self._tensor(state), self._tensor(reference_action)
        self._validate_state_action(state_t, reference_t)
        residual, log_probability, _ = self._actor.sample(state_t, reference_t)
        return residual, log_probability, self._compose(reference_t, residual)

    def critic_values(
        self, state: torch.Tensor, action: torch.Tensor, *, target: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Critic values with action gradients, for explicit objective extensions.

        Target network parameters are frozen. The caller chooses whether action
        gradients are needed (use torch.no_grad() for Bellman target sampling).
        """
        state_t = self._tensor(state)
        action_t = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        self._validate_state_action(state_t, action_t)
        q1, q2 = (self._critic1_target, self._critic2_target) if target else (self._critic1, self._critic2)
        return q1(state_t, action_t), q2(state_t, action_t)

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
        """Return one clipped action chunk; evaluation always enables residual.

        Progressive collection must use ``collect_action`` instead. This method
        never adds TD3-style Gaussian noise or applies a training schedule.
        """
        if token_embeddings is not None or token_mask is not None:
            raise ValueError("Residual SAC expects frozen features in state, not an online token readout")
        state_t, reference_t = self._tensor(state).unsqueeze(0), self._tensor(reference_action).unsqueeze(0)
        self._validate_state_action(state_t, reference_t)
        residual = (
            self._actor.sample(state_t, reference_t)[0]
            if exploration
            else self._actor.mean_action(state_t, reference_t)
        )
        return self._compose(reference_t, residual).clamp(-1, 1).squeeze(0).cpu().numpy()

    @torch.no_grad()
    def collect_action(
        self,
        state: np.ndarray,
        reference_action: np.ndarray,
        *,
        decision_steps: int,
        learning_started: bool,
        rng: np.random.Generator,
    ) -> ResidualAction:
        """Official progressive exploration including random prelearning warmup.

        The caller owns decision counters and learning readiness. At a given
        decision use the already-incremented total, as upstream does. A shared
        gate must account for which decisions were eligible outside this agent.
        """
        state_t, reference_t = self._tensor(state).unsqueeze(0), self._tensor(reference_action).unsqueeze(0)
        self._validate_state_action(state_t, reference_t)
        probability = progressive_exploration_probability(decision_steps, self.cfg.progressive_exploration_steps)
        enabled = bool(rng.random() < probability)
        if not enabled:
            residual = torch.zeros_like(reference_t)
        elif learning_started:
            residual = self._actor.sample(state_t, reference_t)[0]
        else:
            residual = self._tensor(rng.uniform(-1, 1, size=reference_t.shape))
        critic_action = self._compose(reference_t, residual)
        return ResidualAction(
            action=critic_action.clamp(-1, 1).squeeze(0).cpu().numpy(),
            critic_action=critic_action.squeeze(0).cpu().numpy(),
            residual=residual.squeeze(0).cpu().numpy(),
            enabled=enabled,
            enable_probability=probability,
        )

    @torch.no_grad()
    def evaluate_q(
        self, state: np.ndarray | torch.Tensor, action: np.ndarray | torch.Tensor
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate actions already expressed in the configured critic domain."""
        state_t, action_t = self._tensor(state), self._tensor(action)
        if state_t.ndim == 1:
            state_t = state_t.unsqueeze(0)
        if action_t.ndim == 2:
            action_t = action_t.unsqueeze(0)
        if state_t.shape[0] == 1 and action_t.shape[0] != 1:
            state_t = state_t.expand(action_t.shape[0], -1)
        self._validate_state_action(state_t, action_t)
        return self._critic1(state_t, action_t).cpu().numpy(), self._critic2(state_t, action_t).cpu().numpy()

    def _prepare_batch(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        keys = ["state", "action", "reference_action", "next_reference_action", "reward", "next_state", "bootstrap"]
        if self.cfg.discount_mode == "replay":
            keys.append("discount")
        if self.cfg.critic_action_mode == "unclipped":
            if "critic_action" not in batch:
                raise ValueError(
                    "unclipped critic mode requires batch['critic_action']; clipped replay is insufficient"
                )
            keys.append("critic_action")
        data = {key: self._tensor(batch[key]) for key in keys}
        self._validate_state_action(data["state"], data["action"])
        self._validate_state_action(data["state"], data["reference_action"])
        self._validate_state_action(data["next_state"], data["next_reference_action"])
        if data["next_state"].shape != data["state"].shape:
            raise ValueError("state and next_state shapes must match")
        if "critic_action" in data:
            self._validate_state_action(data["state"], data["critic_action"])
        # Base predictions may extend beyond the execution interval. Preserve
        # the raw base for composition and clip only the final action, including
        # when the residual is zero. Never silently clip base inputs in replay.
        for key in ("action",):
            if (data[key].abs() > 1 + 1e-5).any():
                raise ValueError(f"{key} must be normalized to [-1, 1]")
        for key in ("reward", "bootstrap", "discount"):
            if key not in data:
                continue
            if data[key].shape != (data["state"].shape[0],) or not torch.isfinite(data[key]).all():
                raise ValueError(f"{key} must be a finite vector with shape [B]")
        if not ((data["bootstrap"] == 0) | (data["bootstrap"] == 1)).all():
            raise ValueError("bootstrap must contain only 0 or 1")
        if "discount" in data and not ((data["discount"] >= 0) & (data["discount"] <= 1)).all():
            raise ValueError("discount must be in [0, 1]")
        return data

    @torch.no_grad()
    def _target(self, data: Mapping[str, torch.Tensor]) -> torch.Tensor:
        samples = self.cfg.target_action_samples
        next_state = data["next_state"].repeat_interleave(samples, dim=0)
        next_reference = data["next_reference_action"].repeat_interleave(samples, dim=0)
        residual, log_probability, _ = self._actor.sample(next_state, next_reference)
        next_action = self._compose(next_reference, residual)
        candidate_q = torch.minimum(
            self._critic1_target(next_state, next_action),
            self._critic2_target(next_state, next_action),
        ).reshape(-1, samples)
        # Select by raw min(Q1,Q2), then gather the *same* action's entropy.
        # Maximizing each critic independently or maximizing Q-alpha*logp
        # instead would define a different backup from the Cal-QL recipe.
        next_q, best_index = candidate_q.max(dim=1)
        if self.cfg.backup_entropy:
            selected_log_probability = (
                log_probability.reshape(-1, samples).gather(1, best_index.unsqueeze(1)).squeeze(1)
            )
            next_q = next_q - self.alpha * selected_log_probability
        discount = data["discount"] if self.cfg.discount_mode == "replay" else self.cfg.gamma
        return data["reward"] + self.cfg.reward_shift + data["bootstrap"] * discount * next_q

    @torch.no_grad()
    def compute_target(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Expose the actual stochastic SAC target for diagnostics/tests."""
        return self._target(self._prepare_batch(batch))

    def update(
        self,
        batch: Mapping[str, Any],
        *,
        extra_critic_loss: Callable[[ResidualSACAgent, Mapping[str, Any]], tuple[torch.Tensor, dict[str, float]]]
        | None = None,
    ) -> dict[str, float]:
        """One update, optionally adding an explicitly supplied critic objective.

        The extension receives frozen standard inputs plus original auxiliary
        batch fields, and returns a scalar loss and diagnostic metrics. It is
        added before the same critic optimizer step. PD never supplies one;
        this hook alone does not constitute a Cal-QL implementation.
        """
        data = self._prepare_batch(batch)
        target = self._target(data)
        action = data["critic_action"] if self.cfg.critic_action_mode == "unclipped" else data["action"]
        q1, q2 = self._critic1(data["state"], action), self._critic2(data["state"], action)
        critic_loss = functional.mse_loss(q1, target) + functional.mse_loss(q2, target)
        extra_metrics: dict[str, float] = {}
        if extra_critic_loss is not None:
            extra_loss, extra_metrics = extra_critic_loss(self, {**batch, **data})
            if extra_loss.ndim != 0 or not torch.isfinite(extra_loss):
                raise ValueError("extra_critic_loss must return a finite scalar tensor")
            critic_loss = critic_loss + extra_loss
        self._critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        # Upstream clips each critic separately.
        q1_norm = nn.utils.clip_grad_norm_(self._critic1.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True)
        q2_norm = nn.utils.clip_grad_norm_(self._critic2.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True)
        self._critic_opt.step()
        self._update_step += 1
        metrics = {
            "critic_loss": float(critic_loss.detach()),
            "q1_mean": float(q1.detach().mean()),
            "q2_mean": float(q2.detach().mean()),
            "target_q_mean": float(target.mean()),
            "critic1_grad_norm": float(q1_norm),
            "critic2_grad_norm": float(q2_norm),
        }
        metrics.update({f"extra/{key}": float(value) for key, value in extra_metrics.items()})
        if self._update_step % self.cfg.policy_frequency == 0:
            for parameter in self._critic_parameters:
                parameter.requires_grad_(requires_grad=False)
            try:
                residual, log_probability, _ = self._actor.sample(data["state"], data["reference_action"])
                policy_action = self._compose(data["reference_action"], residual)
                q = torch.minimum(
                    self._critic1(data["state"], policy_action), self._critic2(data["state"], policy_action)
                )
                actor_loss = (self.alpha * log_probability - q).mean()
                self._actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_norm = nn.utils.clip_grad_norm_(
                    self._actor.parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True
                )
                self._actor_opt.step()
            finally:
                for parameter in self._critic_parameters:
                    parameter.requires_grad_(requires_grad=True)
            metrics.update(
                actor_loss=float(actor_loss.detach()),
                actor_grad_norm=float(actor_norm),
                entropy=float(-log_probability.detach().mean()),
                residual_l1=float(residual.detach().abs().mean() * self.cfg.residual_scale),
            )
            if self._alpha_opt is not None:
                # Upstream re-samples after the actor update for alpha tuning.
                with torch.no_grad():
                    _, updated_log_probability, _ = self._actor.sample(data["state"], data["reference_action"])
                alpha_loss = -(self._log_alpha * (updated_log_probability + self._target_entropy)).mean()
                self._alpha_opt.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self._alpha_opt.step()
                metrics["alpha_loss"] = float(alpha_loss.detach())
        if self._update_step % self.cfg.target_network_frequency == 0:
            with torch.no_grad():
                for source, target_network in (
                    (self._critic1, self._critic1_target),
                    (self._critic2, self._critic2_target),
                ):
                    for parameter, target_parameter in zip(
                        source.parameters(), target_network.parameters(), strict=True
                    ):
                        target_parameter.lerp_(parameter, self.cfg.tau)
        metrics["alpha"] = float(self.alpha)
        return metrics

    def update_critics_from(self, other: ResidualSACAgent) -> None:
        """Transfer only critic weights and synchronize targets; reset optimizer.

        This is an explicit warm-start boundary, not a resumable checkpoint.
        It never transfers the auxiliary actor, entropy state or update count.
        """
        architecture_fields = (
            "state_dim",
            "action_dim",
            "chunk_size",
            "hidden_dim",
            "num_hidden_layers",
            "activation",
            "use_layernorm",
            "critic_action_mode",
        )
        if any(getattr(self.cfg, field) != getattr(other.cfg, field) for field in architecture_fields):
            raise ValueError("Critic architecture/action-domain mismatch during warm start")
        self._critic1.load_state_dict(other._critic1.state_dict())
        self._critic2.load_state_dict(other._critic2.state_dict())
        self._critic1_target.load_state_dict(self._critic1.state_dict())
        self._critic2_target.load_state_dict(self._critic2.state_dict())
        self._critic_opt.state.clear()

    def state_dict(self) -> dict[str, Any]:
        return {
            "method": "policy_decorator_residual_sac",
            "format_version": 1,
            "config": dataclasses.asdict(self.cfg),
            "update_step": self.update_step,
            "actor": self._actor.state_dict(),
            "critic1": self._critic1.state_dict(),
            "critic2": self._critic2.state_dict(),
            "critic1_target": self._critic1_target.state_dict(),
            "critic2_target": self._critic2_target.state_dict(),
            "actor_opt": self._actor_opt.state_dict(),
            "critic_opt": self._critic_opt.state_dict(),
            "log_alpha": self._log_alpha.detach().clone(),
            "alpha_opt": None if self._alpha_opt is None else self._alpha_opt.state_dict(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("method") != "policy_decorator_residual_sac" or state.get("format_version") != 1:
            raise ValueError("Not a supported Policy Decorator residual SAC checkpoint")
        if state.get("config") != dataclasses.asdict(self.cfg):
            raise ValueError("Residual SAC checkpoint config does not match this agent")
        for name in ("actor", "critic1", "critic2", "critic1_target", "critic2_target", "actor_opt", "critic_opt"):
            getattr(self, f"_{name}").load_state_dict(state[name])
        with torch.no_grad():
            self._log_alpha.copy_(self._tensor(state["log_alpha"]))
        if self._alpha_opt is not None:
            self._alpha_opt.load_state_dict(state["alpha_opt"])
        self._update_step = int(state["update_step"])

    def save(self, path: str | Path) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: str | Path, *, device: str | torch.device = "cpu") -> ResidualSACAgent:
        state = torch.load(path, map_location=device, weights_only=True)
        agent = cls(ResidualSACConfig(**state["config"]), device=device)
        agent.load_state_dict(state)
        return agent
