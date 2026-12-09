"""PLD residual-specialist components adapted for chunked control.

PLD: https://arxiv.org/abs/2511.00091 (Algorithm 1 and appendix).
Cal-QL: https://github.com/nakamotoo/Cal-QL/blob/main/JaxCQL/conservative_sac.py

This module covers successful-Base replay, calibrated conservative critic
initialization and balanced online replay. Its scope is the residual specialist
stage; recovery-data generation and VLA distillation are separate PLD stages.
Encoders are configured externally. The chunked-control adaptation uses
replay-provided discounts, clipped critic actions and configurable optimizer
settings. Training recipes specify the encoder and Cal-QL configuration.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import math
from typing import Any, Literal

import numpy as np
import torch

from baselines.pld.learner import PLDAgent
from baselines.pld.learner import PLDAgent as AuxiliarySACAgent
from baselines.policy_decorator.learner import ResidualSACAgent
from baselines.policy_decorator.learner import ResidualSACConfig
from baselines.policy_decorator.replay import ReplayBatch
from baselines.policy_decorator.replay import ReplayBuffer
from baselines.policy_decorator.replay import Transition


@dataclasses.dataclass(frozen=True)
class PLDConfig:
    """PLD specialist configuration with Cal-QL initialization settings.

    Fields set to ``None`` require an explicit value in the training recipe.
    Cal-QL backup defaults follow the linked Cal-QL reference implementation.
    """

    successful_base_episodes: int = 50
    warmup_episodes: int = 100
    offline_fraction: float = 0.5
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    learning_rate: float = 3e-4
    initial_temperature: float = 1.0
    target_entropy_factor: float = 0.5
    residual_scale: float = 0.5  # LIBERO; PLD reports 0.1 for Simpler.
    critic_to_actor_ratio: int = 2
    hidden_dim: int = 256
    num_hidden_layers: int = 3
    max_grad_norm: float = 1.0
    encoder_choice: str = "frozen_pretrained_resnet10"
    weight_decay: float = 0.0  # AdamW weight decay for this adaptation.
    calql_steps: int | None = None
    probing_max_steps: int | None = None
    calql_alpha: float | None = None
    calql_temperature: float | None = None
    calql_num_actions: int | None = None
    offline_actor_training: Literal["sac"] | None = None
    calql_backup_entropy: bool = False
    calql_max_target_backup: bool = True

    def __post_init__(self) -> None:
        for name in (
            "successful_base_episodes",
            "batch_size",
            "critic_to_actor_ratio",
            "hidden_dim",
            "num_hidden_layers",
        ):
            if (
                isinstance(getattr(self, name), bool)
                or not isinstance(getattr(self, name), int)
                or getattr(self, name) <= 0
            ):
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.warmup_episodes, bool)
            or not isinstance(self.warmup_episodes, int)
            or self.warmup_episodes < 0
        ):
            raise ValueError("warmup_episodes must be a nonnegative integer")
        if isinstance(self.offline_fraction, bool) or not 0 < self.offline_fraction < 1:
            raise ValueError("offline_fraction must be strictly between zero and one")
        if (
            isinstance(self.gamma, bool)
            or isinstance(self.tau, bool)
            or not 0 < self.gamma <= 1
            or not 0 < self.tau <= 1
        ):
            raise ValueError("gamma/tau are outside their valid ranges")
        for name in (
            "learning_rate",
            "initial_temperature",
            "target_entropy_factor",
            "residual_scale",
            "max_grad_norm",
        ):
            if (
                isinstance(getattr(self, name), bool)
                or not math.isfinite(getattr(self, name))
                or getattr(self, name) <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.weight_decay, bool) or not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        for name in ("calql_steps", "calql_num_actions"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer; zero is an ablation, not initialization")
        if self.probing_max_steps is not None and (
            isinstance(self.probing_max_steps, bool)
            or not isinstance(self.probing_max_steps, int)
            or self.probing_max_steps < 0
        ):
            raise ValueError("probing_max_steps must be a nonnegative integer")
        for name in ("calql_alpha", "calql_temperature"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        if self.offline_actor_training not in (None, "sac"):
            raise ValueError("Only explicit offline_actor_training='sac' is implemented")
        if self.encoder_choice not in ("frozen_pretrained_resnet10", "frozen_base_vision"):
            raise ValueError("encoder_choice must be frozen_pretrained_resnet10 or frozen_base_vision")
        for name in ("calql_backup_entropy", "calql_max_target_backup"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        offline_count = self.batch_size * self.offline_fraction
        if not math.isclose(offline_count, round(offline_count), abs_tol=1e-9):
            raise ValueError("batch_size must admit the requested exact offline fraction")
        if not 1 <= round(offline_count) < self.batch_size:
            raise ValueError("Both offline and online replay must contribute to each batch")

    def validate_for_run(self) -> None:
        if self.encoder_choice not in ("frozen_pretrained_resnet10", "frozen_base_vision"):
            raise ValueError("encoder_choice must be frozen_pretrained_resnet10 or frozen_base_vision")
        required = (
            "calql_steps",
            "probing_max_steps",
            "calql_alpha",
            "calql_temperature",
            "calql_num_actions",
            "offline_actor_training",
        )
        missing = [name for name in required if getattr(self, name) is None]
        if missing:
            raise ValueError(
                "Unresolved PLD reproduction choices require explicit configuration: " + ", ".join(missing)
            )

    def make_sac_config(self, state_dim: int, action_dim: int, chunk_size: int) -> ResidualSACConfig:
        return make_pld_sac_config(state_dim, action_dim, chunk_size, config=self)


def make_pld_sac_config(
    state_dim: int, action_dim: int, chunk_size: int, *, config: PLDConfig | None = None
) -> ResidualSACConfig:
    """PLD head configuration; image encoding and rollout protocol are external."""
    cfg = config or PLDConfig()
    return ResidualSACConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        chunk_size=chunk_size,
        hidden_dim=cfg.hidden_dim,
        num_hidden_layers=cfg.num_hidden_layers,
        activation="tanh",
        use_layernorm=True,
        optimizer="adamw",
        weight_decay=cfg.weight_decay,
        actor_input="obs_base_action",
        residual_scale=cfg.residual_scale,
        critic_action_mode="clipped",
        log_prob_correction="stable_exact",
        actor_lr=cfg.learning_rate,
        critic_lr=cfg.learning_rate,
        alpha_lr=cfg.learning_rate,
        batch_size=cfg.batch_size,
        gamma=cfg.gamma,
        discount_mode="replay",
        reward_shift=0.0,
        tau=cfg.tau,
        policy_frequency=cfg.critic_to_actor_ratio,
        target_network_frequency=1,
        initial_alpha=cfg.initial_temperature,
        target_entropy=-cfg.target_entropy_factor * action_dim * chunk_size,
        max_grad_norm=cfg.max_grad_norm,
        learning_starts=0,
        progressive_exploration_steps=0,
        training_frequency=1,
        utd=1.0,
    )


def monte_carlo_returns(
    episode: Sequence[Transition], *, tail_value: float | None = None, reward_shift: float = 0.0
) -> np.ndarray:
    """Finite trajectory returns using each chunk's actual discount and boundary.

    A bootstrapping timeout has no exact observed Monte Carlo tail. Callers must
    supply one explicitly rather than silently treating a timeout as terminal.
    ``reward`` must already contain discounted within-chunk primitive rewards.
    """
    if not math.isfinite(reward_shift):
        raise ValueError("reward_shift must be finite")
    if not episode:
        raise ValueError("Cannot calculate returns for an empty episode")
    if tail_value is not None and not math.isfinite(tail_value):
        raise ValueError("tail_value must be finite")
    for index, transition in enumerate(episode):
        if not math.isfinite(transition.reward) or not 0 <= transition.discount <= 1:
            raise ValueError("Rewards and discounts must be finite; discounts must be in [0, 1]")
        if transition.terminated and transition.bootstrap:
            raise ValueError("A terminated transition cannot bootstrap")
        if index < len(episode) - 1 and (transition.terminated or transition.truncated or not transition.bootstrap):
            raise ValueError("An episode contains a boundary before its final transition")
    final = episode[-1]
    if not (final.terminated or final.truncated):
        raise ValueError("Expected a complete episode ending in termination or truncation")
    if final.bootstrap and tail_value is None:
        raise ValueError("A bootstrapping timeout requires an explicit tail_value")
    result = np.empty(len(episode), dtype=np.float32)
    continuation = 0.0 if tail_value is None else float(tail_value)
    for index in range(len(episode) - 1, -1, -1):
        transition = episode[index]
        continuation = (
            transition.reward + reward_shift + transition.discount * float(transition.bootstrap) * continuation
        )
        result[index] = continuation
    return result


def _join_batches(first: ReplayBatch, second: ReplayBatch, permutation: np.ndarray) -> ReplayBatch:
    if first.keys() != second.keys():
        raise ValueError("Offline and online replay disagree on batch fields")
    return ReplayBatch({key: np.concatenate((first[key], second[key]), axis=0)[permutation] for key in first})


class SuccessfulBaseReplay:
    """Immutable, uniform transition replay from complete autonomous successes.

    This retains only successes; all failed attempts still belong in the
    collector's interaction budget. Sources are checked positively, so human,
    scripted, specialist and unknown sources cannot silently enter this pool.
    Stored arrays are copied and read-only; sampled arrays are independent.
    """

    def __init__(
        self,
        episodes: Sequence[Sequence[Transition]],
        *,
        required_successes: int = 50,
        seed: int = 0,
        reward_shift: float = 0.0,
    ):
        if (
            isinstance(required_successes, bool)
            or not isinstance(required_successes, int)
            or required_successes <= 0
            or len(episodes) != required_successes
        ):
            raise ValueError(f"Expected exactly {required_successes} complete successful base episodes")
        self._rng = np.random.default_rng(seed)
        self.successful_episodes = len(episodes)
        self.reward_shift = reward_shift
        transitions: list[Transition] = []
        returns = []
        episode_ids = set()
        for episode in episodes:
            if not episode:
                raise ValueError("Successful base episodes cannot be empty")
            if any(transition.source not in ("base", "pld_base") for transition in episode):
                raise ValueError("Offline PLD replay requires autonomous base-policy source; HIL is prohibited")
            if any(transition.episode_success is not True for transition in episode):
                raise ValueError("Every offline transition must be labeled episode_success=True")
            episode_id = episode[0].episode_id
            if isinstance(episode_id, bool) or not isinstance(episode_id, int) or episode_id < 0:
                raise ValueError("Autonomous base episodes need a nonnegative integer episode_id")
            if episode_id in episode_ids or any(t.episode_id != episode_id for t in episode):
                raise ValueError("Offline trajectories need unique, consistent episode IDs")
            episode_ids.add(episode_id)
            for index, transition in enumerate(episode):
                for name in ("token_embeddings", "token_mask", "next_token_embeddings", "next_token_mask"):
                    if getattr(transition, name) is not None:
                        raise ValueError("PLD replay accepts fixed visual features, not raw VLA token inputs")
                # Provenance labels alone cannot turn an altered policy action
                # into an autonomous Base demonstration. Check executed slots;
                # the shared benchmark may repeat-pad the terminal tail.
                steps = transition.executed_steps
                if transition.critic_action is None:
                    raise ValueError("Offline replay requires critic_action provenance")
                if not np.array_equal(transition.action[:steps], np.clip(transition.reference_action[:steps], -1, 1)):
                    raise ValueError("Autonomous Base action differs from its clipped reference")
                if not np.array_equal(transition.critic_action[:steps], transition.reference_action[:steps]):
                    raise ValueError("Autonomous Base critic_action differs from its reference")
                if index and (
                    not np.array_equal(episode[index - 1].next_state, transition.state)
                    or not np.array_equal(episode[index - 1].next_reference_action, transition.reference_action)
                ):
                    raise ValueError("Post-gate trajectories must be contiguous and complete")
            returns.append(monte_carlo_returns(episode, reward_shift=reward_shift))
            transitions.extend(episode)
        first = transitions[0]
        if first.state.ndim != 1 or first.action.ndim != 2:
            raise ValueError("Expected state [D] and action [chunk, action_dim]")
        # Validate through the isolated replay contract, never the production replay.
        validator = ReplayBuffer(
            capacity=len(transitions),
            state_dim=first.state.shape[0],
            action_dim=first.action.shape[1],
            chunk_size=first.action.shape[0],
            seed=seed,
        )
        for transition in transitions:
            validator.add(transition)
        columns = {}
        for name in (
            "state",
            "next_state",
            "action",
            "critic_action",
            "reference_action",
            "next_reference_action",
            "reward",
            "bootstrap",
            "discount",
        ):
            array = np.array([getattr(t, name) for t in transitions], dtype=np.float32, copy=True)
            array.flags.writeable = False
            columns[name] = array
        self._columns = columns
        self._returns = np.concatenate(returns)
        self._returns.flags.writeable = False
        self.size = len(transitions)

    def __len__(self) -> int:
        return self.size

    def _sample_indices(self, batch_size: int) -> np.ndarray:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        return self._rng.integers(0, self.size, size=batch_size)

    def _batch(self, indices: np.ndarray) -> ReplayBatch:
        return ReplayBatch({name: value[indices] for name, value in self._columns.items()})

    def sample(self, batch_size: int) -> ReplayBatch:
        return self._batch(self._sample_indices(batch_size))

    def sample_calql(self, batch_size: int, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        indices = self._sample_indices(batch_size)
        batch = self._batch(indices).to_torch(device)
        batch["mc_returns"] = torch.as_tensor(self._returns[indices], device=device)
        # Auxiliary Cal-QL learns full actions, not residuals about the base.
        batch["reference_action"] = torch.zeros_like(batch["reference_action"])
        batch["next_reference_action"] = torch.zeros_like(batch["next_reference_action"])
        return batch

    def sample_balanced(
        self, online_buffer: ReplayBuffer, batch_size: int, *, offline_fraction: float = 0.5
    ) -> ReplayBatch:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not 0 < offline_fraction < 1:
            raise ValueError("offline_fraction must be strictly between zero and one")
        offline_count = batch_size * offline_fraction
        if not math.isclose(offline_count, round(offline_count), abs_tol=1e-9):
            raise ValueError("batch_size must admit the requested exact offline fraction")
        offline_count = round(offline_count)
        if offline_count < 1 or offline_count >= batch_size:
            raise ValueError("Both offline and online replay must contribute to each batch")
        return _join_batches(
            self.sample(offline_count),
            online_buffer.sample(batch_size - offline_count),
            self._rng.permutation(batch_size),
        )


class SuccessReplay:
    """Collection-time builder that seals the successful base data at its quota."""

    def __init__(self, *, required_successes: int = 50, seed: int = 0, reward_shift: float = 0.0):
        if isinstance(required_successes, bool) or not isinstance(required_successes, int) or required_successes <= 0:
            raise ValueError("required_successes must be a positive integer")
        self.required_successes, self.seed = required_successes, seed
        if not math.isfinite(reward_shift):
            raise ValueError("reward_shift must be finite")
        self.reward_shift = reward_shift
        self._episodes: list[tuple[Transition, ...]] = []
        self._sealed: SuccessfulBaseReplay | None = None

    @property
    def successful_episodes(self) -> int:
        return len(self._episodes)

    @property
    def size(self) -> int:
        return sum(len(episode) for episode in self._episodes)

    def add_episode(self, transitions: Sequence[Transition], *, success: bool) -> bool:
        if self._sealed is not None:
            raise RuntimeError("Successful replay is sealed; online data belongs in a separate buffer")
        if not isinstance(success, bool):
            raise ValueError("success must be a bool")
        if not success:
            return False
        if transitions and any(episode[0].episode_id == transitions[0].episode_id for episode in self._episodes):
            raise ValueError("Successful Base pool must not count the same episode twice")
        # Validate before retaining, then own immutable array copies.
        SuccessfulBaseReplay([transitions], required_successes=1, seed=self.seed, reward_shift=self.reward_shift)
        copied = []
        for transition in transitions:
            values = {}
            for field in dataclasses.fields(Transition):
                value = getattr(transition, field.name)
                if isinstance(value, np.ndarray):
                    value = value.copy()
                    value.flags.writeable = False
                values[field.name] = value
            copied.append(Transition(**values))
        self._episodes.append(tuple(copied))
        if self.successful_episodes == self.required_successes:
            self._sealed = SuccessfulBaseReplay(
                self._episodes,
                required_successes=self.required_successes,
                seed=self.seed,
                reward_shift=self.reward_shift,
            )
        return True

    def freeze(self) -> SuccessfulBaseReplay:
        if self._sealed is None:
            raise ValueError(f"Need {self.required_successes} successes; collected {self.successful_episodes}")
        return self._sealed

    def sample(self, batch_size: int, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
        return self.freeze().sample_calql(batch_size, device)

    def sample_mixed(
        self,
        online_buffer: ReplayBuffer,
        batch_size: int,
        device: str | torch.device = "cpu",
        *,
        offline_fraction: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        return (
            self.freeze().sample_balanced(online_buffer, batch_size, offline_fraction=offline_fraction).to_torch(device)
        )


def calibrated_cql_penalty(
    q_data: torch.Tensor,
    q_random: torch.Tensor,
    q_current: torch.Tensor,
    q_next: torch.Tensor,
    current_log_prob: torch.Tensor,
    next_log_prob: torch.Tensor,
    mc_returns: torch.Tensor,
    *,
    action_size: int,
    alpha: float,
    temperature: float,
) -> torch.Tensor:
    """One critic's importance-sampled Cal-QL penalty from the official source.

    All Q candidates are evaluated at the current transition's observation.
    Only current/next *policy* candidates are clamped by that transition's MC
    return. Uniform-action candidates are deliberately not clamped. The gradient
    of a policy Q below the floor is zero; random-Q gradients remain available.
    """
    if action_size <= 0 or not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("action_size, alpha and temperature must be positive")
    if q_data.ndim != 1 or mc_returns.shape != q_data.shape:
        raise ValueError("q_data and mc_returns must have matching shape [B]")
    expected = q_random.shape
    if len(expected) != 2 or expected[0] != len(q_data) or expected[1] < 1:
        raise ValueError("Candidate Q values must have shape [B, N] with N positive")
    if any(value.shape != expected for value in (q_current, q_next, current_log_prob, next_log_prob)):
        raise ValueError("All candidate Q values and log probabilities must share shape [B, N]")
    floor = mc_returns.detach().unsqueeze(1)
    random_log_density = -action_size * math.log(2.0)
    candidates = torch.cat(
        (
            q_random - random_log_density,
            torch.maximum(q_next, floor) - next_log_prob.detach(),
            torch.maximum(q_current, floor) - current_log_prob.detach(),
        ),
        dim=1,
    )
    conservative_value = temperature * torch.logsumexp(candidates / temperature, dim=1)
    return alpha * (conservative_value - q_data).mean()


class CalQLCriticLoss:
    """Candidate sampling and twin calibrated penalties for the SAC extension."""

    def __init__(self, *, alpha: float, temperature: float, num_actions: int):
        if isinstance(num_actions, bool) or not isinstance(num_actions, int) or num_actions <= 0:
            raise ValueError("num_actions must be a positive integer")
        for name, value in (("alpha", alpha), ("temperature", temperature)):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.alpha, self.temperature, self.num_actions = alpha, temperature, num_actions

    def __call__(self, agent: ResidualSACAgent, batch: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        state = torch.as_tensor(batch["state"], dtype=torch.float32, device=agent.device).detach()
        next_state = torch.as_tensor(batch["next_state"], dtype=torch.float32, device=agent.device).detach()
        action_key = "critic_action" if agent.cfg.critic_action_mode == "unclipped" else "action"
        action = torch.as_tensor(batch[action_key], dtype=torch.float32, device=agent.device).detach()
        mc_returns = torch.as_tensor(batch["mc_returns"], dtype=torch.float32, device=agent.device).detach()
        batch_size, count = state.shape[0], self.num_actions
        current = state.repeat_interleave(count, dim=0)
        following = next_state.repeat_interleave(count, dim=0)
        zeros = torch.zeros((batch_size * count, agent.cfg.chunk_size, agent.cfg.action_dim), device=agent.device)
        with torch.no_grad():
            _, current_logp, current_action = agent.sample_action_tensor(current, zeros)
            _, next_logp, next_action = agent.sample_action_tensor(following, zeros)
            random_action = torch.empty_like(zeros).uniform_(-1, 1)
        data_values = agent.critic_values(state, action)
        random_values = agent.critic_values(current, random_action)
        current_values = agent.critic_values(current, current_action)
        # Official Cal-QL evaluates the next-policy action at CURRENT state.
        next_values = agent.critic_values(current, next_action)
        losses = [
            calibrated_cql_penalty(
                data_values[index],
                random_values[index].reshape(batch_size, count),
                current_values[index].reshape(batch_size, count),
                next_values[index].reshape(batch_size, count),
                current_logp.reshape(batch_size, count),
                next_logp.reshape(batch_size, count),
                mc_returns,
                action_size=agent.cfg.chunk_size * agent.cfg.action_dim,
                alpha=self.alpha,
                temperature=self.temperature,
            )
            for index in (0, 1)
        ]
        loss = losses[0] + losses[1]
        return loss, {"calql_penalty": float(loss.detach()), "mc_return_mean": float(mc_returns.mean())}


def initialize_critics(
    agent: PLDAgent,
    replay: SuccessfulBaseReplay | SuccessReplay,
    config: PLDConfig,
    *,
    callback: Callable[[int, dict[str, float]], None] | None = None,
    pd_matched: bool = False,
) -> dict[str, float]:
    """Train a full-action auxiliary Cal-QL agent, then copy only its critics.

    The auxiliary actor is trained by SAC and discarded. The online residual
    actor, entropy parameter and actor optimizer remain fresh. The training
    configuration supplies the Cal-QL settings.
    """
    config.validate_for_run()
    if not isinstance(agent, PLDAgent):
        raise TypeError("PLD initialization requires a PLDAgent, not a PD learner")
    expected = config.make_sac_config(agent.cfg.state_dim, agent.cfg.action_dim, agent.cfg.chunk_size)
    # The runner may explicitly record these sampler choices. PLDConfig owns
    # the optimization recipe, while sampler bounds/Jacobian come from its
    # separately validated learner configuration and transfer to the auxiliary.
    expected = dataclasses.replace(
        expected,
        **{name: getattr(agent.cfg, name) for name in ("log_std_min", "log_std_max", "log_prob_correction")},
    )
    if not pd_matched and agent.cfg != expected:
        raise ValueError("Online learner config does not match the configured PLD protocol")
    if agent.update_step != 0:
        raise ValueError("PLD critic initialization requires a fresh online residual actor")
    if not pd_matched and agent.cfg.critic_action_mode != "clipped":
        raise ValueError("This PLD implementation uses the clipped execution-action critic domain")
    if isinstance(replay, SuccessReplay):
        replay = replay.freeze()
    if replay.reward_shift != agent.cfg.reward_shift:
        raise ValueError("Cal-QL MC returns and SAC reward_shift disagree")
    if replay.successful_episodes != config.successful_base_episodes:
        raise ValueError("Offline replay success count differs from the configured PLD protocol")
    overrides: dict[str, Any] = {
        "actor_input": "obs",
        "residual_scale": 1.0,
        "policy_frequency": 1,
        "critic_action_mode": "clipped",
        "learning_starts": 0,
        "progressive_exploration_steps": 0,
        "backup_entropy": config.calql_backup_entropy,
        "target_action_samples": config.calql_num_actions if config.calql_max_target_backup else 1,
    }
    if pd_matched:
        from baselines.pld.learner import PDMatchedPLDAgent

        if not isinstance(agent, PDMatchedPLDAgent):
            raise ValueError("PD adaptation requires its explicit learner class")
        overrides["critic_action_mode"] = agent.cfg.critic_action_mode
        auxiliary = PDMatchedPLDAgent(dataclasses.replace(agent.cfg, **overrides), device=agent.device)
    else:
        auxiliary = AuxiliarySACAgent(dataclasses.replace(agent.cfg, **overrides), device=agent.device)
    loss = CalQLCriticLoss(
        alpha=config.calql_alpha, temperature=config.calql_temperature, num_actions=config.calql_num_actions
    )
    metrics: dict[str, float] = {}
    for step in range(config.calql_steps):
        metrics = auxiliary.update(replay.sample_calql(config.batch_size, agent.device), extra_critic_loss=loss)
        if callback is not None:
            callback(step + 1, metrics)
    agent.update_critics_from(auxiliary)
    return {**metrics, "calql_steps": float(config.calql_steps), "transferred_critics_only": 1.0}


pretrain_and_transfer = initialize_critics
