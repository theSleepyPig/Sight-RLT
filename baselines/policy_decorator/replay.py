"""Uniform PD replay retaining both policy-space and actuator-space actions.

Official PD queries Q with the un-clipped Base+residual proposal. The actuator
still clips to [-1,1]. Keeping separate arrays prevents this algorithm detail
from changing the production RLT replay schema or losing saturated proposals.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from openpi.rlt.replay_buffer import ChunkTransition


@dataclasses.dataclass
class Transition(ChunkTransition):
    critic_action: np.ndarray | None = None


class ReplayBatch(dict):
    def to_torch(self, device="cpu"):
        return {key: torch.as_tensor(value, device=device) for key, value in self.items()}


class ReplayBuffer:
    def __init__(self, capacity, state_dim, action_dim, chunk_size, *, seed=0, sample_strategy="uniform"):
        if sample_strategy != "uniform":
            raise ValueError("Policy Decorator uses uniform replay")
        if any(
            not isinstance(v, int) or isinstance(v, bool) or v <= 0
            for v in (capacity, state_dim, action_dim, chunk_size)
        ):
            raise ValueError("Replay dimensions must be positive integers")
        self.capacity, self.size, self._cursor = capacity, 0, 0
        self._rng = np.random.default_rng(seed)
        shapes = dict.fromkeys(("state", "next_state"), (state_dim,))
        shapes.update(
            dict.fromkeys(
                ("action", "critic_action", "reference_action", "next_reference_action"), (chunk_size, action_dim)
            )
        )
        shapes.update(dict.fromkeys(("reward", "bootstrap", "discount"), ()))
        self._arrays = {key: np.zeros((capacity, *shape), dtype=np.float32) for key, shape in shapes.items()}
        self._episode_ids = np.full(capacity, -1, dtype=np.int64)
        self._outcomes = np.full(capacity, -1, dtype=np.int8)

    def add(self, transition):
        if transition.terminated and transition.truncated:
            raise ValueError("Termination takes precedence over timeout")
        if transition.terminated and transition.bootstrap:
            raise ValueError("Terminal transition cannot bootstrap")
        if not 0 <= transition.discount <= 1 or not 1 <= transition.executed_steps <= self._arrays["action"].shape[1]:
            raise ValueError("Invalid chunk discount or executed step count")
        if transition.critic_action is None:
            raise ValueError("PD replay requires the actual policy-space critic_action")
        values = {}
        for key, array in self._arrays.items():
            value = np.asarray(getattr(transition, key), dtype=np.float32)
            if value.shape != array.shape[1:] or not np.isfinite(value).all():
                raise ValueError(f"Invalid {key} shape or values")
            values[key] = value
        if (np.abs(values["action"]) > 1 + 1e-5).any():
            raise ValueError("Actuator actions must be in [-1,1]")
        for key, value in values.items():
            self._arrays[key][self._cursor] = value
        self._episode_ids[self._cursor] = transition.episode_id
        self._outcomes[self._cursor] = -1 if transition.episode_success is None else int(transition.episode_success)
        self._cursor = (self._cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        if self.size == 0 or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("Sampling needs nonempty replay and positive batch_size")
        indices = self._rng.integers(0, self.size, size=batch_size)
        return ReplayBatch({key: array[indices] for key, array in self._arrays.items()})

    def label_episode_outcome(self, episode_id, *, success):
        indices = np.flatnonzero(self._episode_ids[: self.size] == episode_id)
        self._outcomes[indices] = int(success)
        return int(indices.size)
