"""Shared, no-intervention chunk collector for external residual methods.

Uses the existing ManiSkill environment, frozen OpenPI adapter and ChunkTransition
contract. Method-specific exploration and learning belong to the caller. In
particular, bootstrap feature inference never samples an action or advances an
exploration schedule. Geometry is used only by the supplied benchmark gate.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
from typing import Any

import numpy as np

from baselines.policy_decorator.replay import Transition as ChunkTransition


@dataclasses.dataclass
class RolloutCounters:
    control_steps: int = 0
    eligible_control_steps: int = 0
    eligible_decisions: int = 0
    base_prefix_steps: int = 0
    probing_steps: int = 0
    residual_enabled_decisions: int = 0


@dataclasses.dataclass
class EpisodeResult:
    transitions: list[ChunkTransition]
    record: dict[str, Any]


def collect_episode(
    *,
    env: Any,
    adapter: Any,
    args: Any,
    episode_id: int,
    counters: RolloutCounters,
    gate: Callable[[Any, Any], bool],
    gate_each_step: bool,
    choose_action: Callable[[np.ndarray, np.ndarray, int], Any] | None,
    on_transition: Callable[[ChunkTransition], None] | None = None,
    probing_steps: int = 0,
    control_budget: int = 0,
    source: str = "residual_sac",
    warmup: bool = False,
    discount_mode: str = "replay",
    gamma: float | None = None,
    reward_shift: float = 0.0,
    reset_episode_id: int | None = None,
) -> EpisodeResult:
    """Collect one episode with the benchmark's reset and handoff conventions.

    ``choose_action=None`` executes the frozen Base. Probing is measured in
    actual control steps *after* the shared gate (or from reset in global mode),
    and its transitions are excluded from replay. ``control_budget`` is an
    absolute cap across the supplied counters, including pre-gate/probing steps.
    The action chooser is called only when its action can actually be executed.
    It may return an ndarray or a ResidualAction carrying exploration metadata.
    """
    if probing_steps < 0 or control_budget < 0:
        raise ValueError("Probing and control budgets must be non-negative.")
    if discount_mode not in ("replay", "per_chunk"):
        raise ValueError("Unknown discount convention.")
    if getattr(args, "intervention_enabled", False):
        raise ValueError("External residual simulation collector forbids expert/HIL intervention.")
    if control_budget and counters.control_steps >= control_budget:
        raise ValueError("Control budget was exhausted before reset.")
    gamma = float(args.discount_gamma if gamma is None else gamma)
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1].")
    # Keep replay episode IDs unique when a separate collection phase precedes
    # a matched training reset sequence. Historical callers retain their IDs.
    reset_episode = episode_id if reset_episode_id is None else reset_episode_id
    if not isinstance(reset_episode, int) or isinstance(reset_episode, bool) or reset_episode < 0:
        raise ValueError("Reset episode must be a nonnegative integer")
    reset_index = reset_episode % args.seed_cycle_length if args.seed_cycle_length > 0 else reset_episode
    obs = env.reset(episode_idx=reset_index)
    shape = (int(args.chunk_size), int(args.action_dim))
    if min(shape) <= 0:
        raise ValueError("chunk_size and action_dim must be positive.")
    active = not args.handoff_enabled
    gate_step = 0 if active else None
    remaining_probe = int(probing_steps)
    before = dataclasses.asdict(counters)
    transitions: list[ChunkTransition] = []
    cached_features = None
    success = False
    terminated = truncated = False
    post_gate_steps = 0
    residual_l1: list[float] = []
    saturation: list[float] = []

    def infer(observation):
        reference = adapter.infer_reference(observation)
        action = np.asarray(reference.reference_action[: shape[0], : shape[1]], dtype=np.float32)
        state = np.asarray(
            adapter.build_rl_state(reference.pooled_embedding, reference.raw_proprio_state), dtype=np.float32
        )
        if action.shape != shape or not np.isfinite(action).all() or not np.isfinite(state).all():
            raise ValueError("Non-finite or incorrectly shaped Base action/features.")
        # Preserve the actual Base proposal. The composed action is clipped once
        # at the actuator boundary; clipping the Base first changes a residual.
        return state, action

    while not (terminated or truncated):
        if not active and gate(env, args):
            active = True
            gate_step = int(env.control_steps)
        state, reference = cached_features if cached_features is not None else infer(obs)
        cached_features = None
        is_probe = bool(active and remaining_probe > 0)
        eligible = bool(active and not is_probe)
        enabled = False
        if eligible:
            counters.eligible_decisions += 1
        if eligible and choose_action is not None:
            chosen = choose_action(state, reference, counters.eligible_decisions)
            if isinstance(chosen, np.ndarray):
                planned = chosen
                critic_action = chosen.copy()
                enabled = True
            else:
                planned = chosen.action
                critic_action = chosen.critic_action.copy()
                enabled = bool(chosen.enabled)
            counters.residual_enabled_decisions += int(enabled)
        else:
            planned = reference.copy()
            critic_action = reference.copy()
        planned = np.asarray(planned, dtype=np.float32)
        if planned.shape != shape or not np.isfinite(planned).all():
            raise ValueError("Invalid residual action chunk.")
        planned = np.clip(planned, args.action_low, args.action_high)
        if eligible:
            residual_l1.append(float(np.mean(np.abs(planned - np.clip(reference, args.action_low, args.action_high)))))
            saturation.append(float(np.mean((planned <= args.action_low) | (planned >= args.action_high))))
        reward_sum = 0.0
        executed: list[np.ndarray] = []
        for index in range(shape[0]):
            obs, reward, done, info = env.step(planned[index])
            executed.append(planned[index].copy())
            counters.control_steps += 1
            if active:
                post_gate_steps += 1
            if eligible:
                counters.eligible_control_steps += 1
            elif is_probe:
                counters.probing_steps += 1
                remaining_probe -= 1
            else:
                counters.base_prefix_steps += 1
            weight = gamma**index if discount_mode == "replay" else 1.0
            reward_sum += weight * float(reward)
            success = success or bool(info.get("success", done))
            terminated = bool(info.get("terminated", False)) or bool(done)
            truncated = bool(info.get("truncated", False)) or bool(env.timeout())
            if args.max_rl_steps_after_handoff > 0 and post_gate_steps >= args.max_rl_steps_after_handoff:
                truncated = truncated or not terminated
            if control_budget and counters.control_steps >= control_budget:
                truncated = truncated or not terminated
            # The shared replay represents terminal success as termination even
            # when it happens on the time limit; it forbids both flags at once.
            truncated = truncated and not terminated
            if terminated or truncated:
                break
            if is_probe and remaining_probe == 0:
                break
            if not active and gate_each_step and gate(env, args):
                active = True
                gate_step = int(env.control_steps)
                # Interrupt Base at exactly the same gate crossing as the
                # existing collector, discard the stale tail, replan there.
                break
        if eligible:
            bootstrap = bool(not terminated and (not truncated or args.bootstrap_on_timeout))
            if bootstrap:
                cached_features = infer(obs)
                next_state, next_reference = cached_features
            else:
                next_state, next_reference = state.copy(), np.zeros_like(reference)
            # Preserve each benchmark's declared terminal-tail convention.
            stored_action = planned.copy()
            stored_critic_action = np.asarray(critic_action, dtype=np.float32).copy()
            if not args.store_planned_action_chunk and len(executed) < shape[0]:
                stored_action[len(executed) :] = executed[-1]
                stored_critic_action[len(executed) :] = stored_critic_action[len(executed) - 1]
            transition = ChunkTransition(
                state=state.copy(),
                action=stored_action,
                reference_action=reference.copy(),
                next_reference_action=next_reference.copy(),
                reward=reward_sum + reward_shift,
                next_state=next_state.copy(),
                terminated=terminated,
                truncated=truncated,
                critic_action=stored_critic_action,
                bootstrap=bootstrap,
                discount=float(gamma ** (len(executed) if discount_mode == "replay" else 1)),
                executed_steps=len(executed),
                actor_bc_weight=0.0,
                episode_id=episode_id,
                is_warmup=warmup,
                source=source,
            )
            transitions.append(transition)
            if on_transition is not None:
                on_transition(transition)
    for transition in transitions:
        transition.episode_success = success
    after = dataclasses.asdict(counters)
    record = {
        "episode_id": episode_id,
        "reset_seed": int(args.seed + reset_index),
        "success": success,
        "terminated": terminated,
        "truncated": truncated,
        "handoff_step": gate_step,
        "replay_transitions": len(transitions),
        "source": source,
        "warmup": warmup,
        "requested_probing_steps": probing_steps,
        "residual_l1": float(np.mean(residual_l1)) if residual_l1 else 0.0,
        "action_saturation_fraction": float(np.mean(saturation)) if saturation else 0.0,
        **{key: after[key] - before[key] for key in after},
        "cumulative": after,
    }
    return EpisodeResult(transitions=transitions, record=record)
