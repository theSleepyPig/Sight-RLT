"""Runtime composition of frozen VLA + pooler + TD3 actor.

This is the object you'd hand to an evaluator: it knows how to take a single
`obs_dict` from LIBERO, ask the VLA for a reference action chunk and prefix
embeddings, pool them, and let the TD3 actor produce the refined chunk.

Note that this module does NOT handle replay storage / TD3 updates. Use it for
evaluation, and for the rollout side of training (the training loop also calls
`infer_chunk()` but additionally records into the replay buffer).
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np

from openpi.rlt import openpi_adapter as _openpi_adapter
from openpi.rlt import td3 as _td3

logger = logging.getLogger("openpi.rlt.policy")


@dataclasses.dataclass
class ChunkDecision:
    """One refined chunk + the bookkeeping needed to push it into the buffer later."""

    # The action chunk that will actually be sent to the env. Shape [chunk_size, action_dim].
    action: np.ndarray
    # The reference chunk produced by the VLA (already truncated to chunk_size).
    reference_action: np.ndarray
    # The RL state `x = concat(z_pool, proprio_state)` at this chunk boundary.
    state: np.ndarray
    # Pooled VLA embedding only (kept separately in case AE-mode wants it).
    pooled_embedding: np.ndarray
    # Raw proprio used to build `state` (kept for debugging / logging).
    raw_proprio_state: np.ndarray
    # Wallclock from the VLA call.
    policy_timing: dict
    # Leading frozen VLA hidden states retained only when the TD3 agent owns an
    # online learned token readout.  None for all historical MeanPool/AE runs.
    token_embeddings: np.ndarray | None = None
    token_mask: np.ndarray | None = None


class RLTPolicy:
    """Frozen VLA + pooler + TD3 actor."""

    def __init__(
        self,
        adapter: _openpi_adapter.RLTBaseAdapter,
        agent: _td3.TD3Agent,
        *,
        chunk_size: int,
        action_dim: int,
    ):
        self._adapter = adapter
        self._agent = agent
        self._chunk_size = int(chunk_size)
        self._action_dim = int(action_dim)

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def adapter(self) -> _openpi_adapter.RLTBaseAdapter:
        return self._adapter

    @property
    def agent(self) -> _td3.TD3Agent:
        return self._agent

    def infer_chunk(
        self,
        obs_dict: dict,
        *,
        exploration: bool = False,
        representation_override: np.ndarray | None = None,
        advance_readout_history: bool = True,
    ) -> ChunkDecision:
        """One chunk boundary: VLA forward + pool + actor refine.

        Args:
            obs_dict: LIBERO obs dict (image, wrist_image, state, prompt).
            exploration: if True, add TD3 exploration noise on top of the actor's output.
            representation_override: optional training/evaluation-only feature
                replacing the frozen VLA pooled embedding while preserving the
                same proprioception and VLA reference-action conditioning.
            advance_readout_history: False for bootstrap-only next-state previews.
        """
        if advance_readout_history:
            ref_step = self._adapter.infer_reference(obs_dict)
        else:
            ref_step = self._adapter.infer_reference(obs_dict, advance_readout_history=False)

        # Truncate the VLA reference action chunk to the RL chunk size. The VLA
        # itself predicts `action_horizon` (e.g. 10) actions; we only execute /
        # learn over the first `chunk_size` (e.g. 5) of those, matching the
        # replan cadence of `examples/libero/main.py`.
        reference_chunk = ref_step.reference_action[: self._chunk_size, : self._action_dim].astype(np.float32)

        representation = (
            ref_step.pooled_embedding
            if representation_override is None
            else np.asarray(representation_override, dtype=np.float32).reshape(-1)
        )
        state = self._adapter.build_rl_state(representation, ref_step.raw_proprio_state)
        token_embeddings: np.ndarray | None = None
        token_mask: np.ndarray | None = None
        if self._agent.uses_online_token_readout:
            token_count = self._agent.token_readout_token_count
            if ref_step.prefix_embeddings.shape[0] < token_count:
                raise ValueError(
                    "VLA prefix is shorter than the configured online readout: "
                    f"{ref_step.prefix_embeddings.shape[0]} < {token_count}"
                )
            token_embeddings = np.asarray(
                ref_step.prefix_embeddings[:token_count], dtype=np.float32
            )
            token_mask = np.asarray(ref_step.prefix_mask[:token_count], dtype=np.bool_)
        action_chunk = self._agent.select_action(
            state,
            reference_chunk,
            exploration=exploration,
            token_embeddings=token_embeddings,
            token_mask=token_mask,
        )

        return ChunkDecision(
            action=action_chunk,
            reference_action=reference_chunk,
            state=state,
            pooled_embedding=representation,
            raw_proprio_state=ref_step.raw_proprio_state,
            policy_timing=ref_step.policy_timing,
            token_embeddings=token_embeddings,
            token_mask=token_mask,
        )
