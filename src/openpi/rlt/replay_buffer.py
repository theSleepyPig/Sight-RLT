"""Chunk-level numpy replay buffer for RLT-B1 / B3.

Each transition is one chunk boundary -> chunk boundary jump:

  x_t       = concat(z_rl_t, proprio_state_t)              # [state_dim]
  a_t       = executed action chunk                         # [chunk_size, action_dim]
  a_ref_t   = VLA reference chunk for the same time         # [chunk_size, action_dim]
  a_ref_next= VLA reference chunk at the next boundary      # [chunk_size, action_dim]
  reward    = sum of in-chunk rewards (already discounted)  # scalar
  x_next    = state at the NEXT chunk boundary              # [state_dim]
  terminated= true MDP terminal (e.g. success)               # bool
  truncated = time/artificial episode boundary              # bool
  bootstrap = whether the TD target may use x_next           # bool
  discount  = gamma ** number of executed low-level steps    # scalar

We do NOT try to be fancy with a PyTorch tensor store; numpy is fine for
small/medium buffers and the bottleneck is the JAX VLA forward, not replay
sampling.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import numpy as np

logger = logging.getLogger("openpi.rlt.replay")


@dataclasses.dataclass
class ChunkTransition:
    """One stored transition. Field shapes match `ChunkReplayBuffer` layout."""

    state: np.ndarray  # [state_dim]
    action: np.ndarray  # [chunk_size, action_dim]
    reference_action: np.ndarray  # [chunk_size, action_dim] -- actor CONDITIONING input (VLA ref)
    next_reference_action: np.ndarray  # [chunk_size, action_dim] -- VLA ref at the next boundary
    reward: float
    next_state: np.ndarray  # [state_dim]
    terminated: bool
    truncated: bool
    bootstrap: bool
    discount: float
    executed_steps: int
    # BC regularizer target (what the actor's mean is pulled toward). Decoupled
    # from `reference_action` so we can condition on the VLA ref (matching
    # inference) while anchoring BC to the successful mplib insertion action.
    # None -> falls back to `reference_action` (legacy behavior).
    bc_target: np.ndarray | None = None  # [chunk_size, action_dim]
    # Per-transition Actor BC mask/weight. Critics always train on the sample.
    # 1 = trusted action supervision; 0 = no Actor BC (e.g. failed rollout).
    # The scalar global ``bc_beta`` is applied after this per-sample mask.
    actor_bc_weight: float = 1.0
    # --- stratified-sampling metadata (openpi-RLT style) ---------------------
    # Episode index this chunk was collected in (for the "recent online" pool).
    episode_id: int = 0
    # True if collected during the warmup phase (VLA reference / demo quality).
    # These form the "warmup_demo" anchor pool. Online TD3 chunks are False.
    is_warmup: bool = False
    # Who produced the executed action this chunk: "td3" (the actor itself, incl.
    # the post-handback insertion segment), "mplib" (scripted intervention), or
    # "online"/other. Used to give TD3's OWN successful insertions a dedicated
    # batch share (so the critic can credit-assign to the policy's own actions).
    # Default "online" keeps the legacy behavior (td3_success pool stays empty).
    source: str = "online"
    # Sampling-only label: include this transition in the replay success pool
    # without changing its sparse reward or TD target. This lets every retained
    # chunk from an observed successful suffix receive success-pool coverage,
    # while only the true terminal chunk keeps reward > 0.
    success_anchor: bool = False
    # Terminal outcome of the complete episode that produced this transition.
    # None is used while an episode is still in flight. Outcome-balanced replay
    # samples every post-handoff chunk from successful/failed episodes, rather
    # than treating only the sparse terminal reward as a success sample.
    episode_success: bool | None = None
    # Optional raw VLA token states for an online learned readout.  They stay
    # in CPU replay (float16) and are transferred only for sampled minibatches.
    token_embeddings: np.ndarray | None = None  # [token_count, token_dim]
    token_mask: np.ndarray | None = None  # [token_count], bool
    next_token_embeddings: np.ndarray | None = None  # [token_count, token_dim]
    next_token_mask: np.ndarray | None = None  # [token_count], bool


@dataclasses.dataclass
class ChunkBatch:
    """A sampled minibatch ready for TD3 update."""

    state: np.ndarray  # [B, state_dim]
    action: np.ndarray  # [B, chunk_size, action_dim]
    reference_action: np.ndarray  # [B, chunk_size, action_dim]
    next_reference_action: np.ndarray  # [B, chunk_size, action_dim]
    reward: np.ndarray  # [B]
    next_state: np.ndarray  # [B, state_dim]
    terminated: np.ndarray  # [B], bool
    truncated: np.ndarray  # [B], bool
    bootstrap: np.ndarray  # [B], bool
    discount: np.ndarray  # [B]
    executed_steps: np.ndarray  # [B]
    bc_target: np.ndarray  # [B, chunk_size, action_dim]
    actor_bc_weight: np.ndarray  # [B]
    outcome_known: np.ndarray  # [B], bool
    episode_success: np.ndarray  # [B], bool (meaningful where outcome_known)
    token_embeddings: np.ndarray | None = None  # [B, token_count, token_dim]
    token_mask: np.ndarray | None = None  # [B, token_count]
    next_token_embeddings: np.ndarray | None = None  # [B, token_count, token_dim]
    next_token_mask: np.ndarray | None = None  # [B, token_count]

    def to_torch(self, device):
        """Convert to a dict of torch tensors on the given device."""
        import torch

        resolved_device = torch.device(device)

        result = {
            "state": torch.as_tensor(self.state, dtype=torch.float32, device=device),
            "action": torch.as_tensor(self.action, dtype=torch.float32, device=device),
            "reference_action": torch.as_tensor(self.reference_action, dtype=torch.float32, device=device),
            "next_reference_action": torch.as_tensor(
                self.next_reference_action, dtype=torch.float32, device=device
            ),
            "reward": torch.as_tensor(self.reward, dtype=torch.float32, device=device),
            "next_state": torch.as_tensor(self.next_state, dtype=torch.float32, device=device),
            "terminated": torch.as_tensor(self.terminated, dtype=torch.bool, device=device),
            "truncated": torch.as_tensor(self.truncated, dtype=torch.bool, device=device),
            "bootstrap": torch.as_tensor(self.bootstrap, dtype=torch.bool, device=device),
            "discount": torch.as_tensor(self.discount, dtype=torch.float32, device=device),
            "executed_steps": torch.as_tensor(self.executed_steps, dtype=torch.int64, device=device),
            "bc_target": torch.as_tensor(self.bc_target, dtype=torch.float32, device=device),
            "actor_bc_weight": torch.as_tensor(
                self.actor_bc_weight, dtype=torch.float32, device=device
            ),
            "outcome_known": torch.as_tensor(self.outcome_known, dtype=torch.bool, device=device),
            "episode_success": torch.as_tensor(
                self.episode_success, dtype=torch.bool, device=device
            ),
        }
        if self.token_embeddings is not None:
            # Replay is float16 to keep the full 100k control buffer feasible.
            # Keep sampled tokens at fp16 on CUDA so batch=256 remains feasible;
            # the readout executes under bf16 autocast on supported GPUs. CPU
            # tests use float32 because CPU fp16 attention support is limited.
            token_dtype = torch.float16 if resolved_device.type == "cuda" else torch.float32
            result.update(
                {
                    "token_embeddings": torch.as_tensor(
                        self.token_embeddings, dtype=token_dtype, device=device
                    ),
                    "token_mask": torch.as_tensor(
                        self.token_mask, dtype=torch.bool, device=device
                    ),
                    "next_token_embeddings": torch.as_tensor(
                        self.next_token_embeddings, dtype=token_dtype, device=device
                    ),
                    "next_token_mask": torch.as_tensor(
                        self.next_token_mask, dtype=torch.bool, device=device
                    ),
                }
            )
        return result


class ChunkReplayBuffer:
    """A fixed-capacity ring buffer over `ChunkTransition`s."""

    def __init__(
        self,
        capacity: int,
        state_dim: int,
        action_dim: int,
        chunk_size: int,
        *,
        seed: int = 0,
        sample_strategy: str = "uniform",
        warmup_demo_ratio: float = 0.3,
        recent_online_ratio: float = 0.4,
        success_ratio: float = 0.2,
        td3_success_ratio: float = 0.0,
        source_mplib_ratio: float = 0.5,
        source_td3_ratio: float = 0.2,
        recent_episode_window: int = 20,
        token_count: int = 0,
        token_dim: int = 0,
        error_on_overwrite: bool = False,
    ):
        self._capacity = int(capacity)
        self._state_dim = int(state_dim)
        self._action_dim = int(action_dim)
        self._chunk_size = int(chunk_size)
        self._token_count = int(token_count)
        self._token_dim = int(token_dim)
        self._error_on_overwrite = bool(error_on_overwrite)
        if (self._token_count == 0) != (self._token_dim == 0):
            raise ValueError("token_count and token_dim must both be zero or both be positive.")
        if self._token_count < 0 or self._token_dim < 0:
            raise ValueError("token_count and token_dim must be non-negative.")

        if sample_strategy not in (
            "uniform",
            "stratified",
            "source_stratified",
            "outcome_balanced",
        ):
            raise ValueError(f"Unknown sample_strategy: {sample_strategy!r}")
        self._sample_strategy = sample_strategy
        self._warmup_demo_ratio = float(warmup_demo_ratio)
        self._recent_online_ratio = float(recent_online_ratio)
        self._success_ratio = float(success_ratio)
        self._td3_success_ratio = float(td3_success_ratio)
        self._source_mplib_ratio = float(source_mplib_ratio)
        self._source_td3_ratio = float(source_td3_ratio)
        self._recent_episode_window = int(recent_episode_window)
        if sample_strategy == "source_stratified":
            ratios = (self._source_mplib_ratio, self._source_td3_ratio, self._success_ratio)
            if any(ratio < 0.0 or ratio > 1.0 for ratio in ratios):
                raise ValueError("source-stratified replay ratios must be in [0, 1].")
            if sum(ratios) > 1.0:
                raise ValueError("source-stratified replay ratios must sum to <= 1.")

        self._state = np.zeros((self._capacity, self._state_dim), dtype=np.float32)
        self._action = np.zeros((self._capacity, self._chunk_size, self._action_dim), dtype=np.float32)
        self._reference_action = np.zeros(
            (self._capacity, self._chunk_size, self._action_dim), dtype=np.float32
        )
        self._next_reference_action = np.zeros(
            (self._capacity, self._chunk_size, self._action_dim), dtype=np.float32
        )
        self._bc_target = np.zeros(
            (self._capacity, self._chunk_size, self._action_dim), dtype=np.float32
        )
        self._actor_bc_weight = np.ones((self._capacity,), dtype=np.float32)
        self._reward = np.zeros((self._capacity,), dtype=np.float32)
        self._next_state = np.zeros((self._capacity, self._state_dim), dtype=np.float32)
        self._terminated = np.zeros((self._capacity,), dtype=np.bool_)
        self._truncated = np.zeros((self._capacity,), dtype=np.bool_)
        self._bootstrap = np.zeros((self._capacity,), dtype=np.bool_)
        self._discount = np.zeros((self._capacity,), dtype=np.float32)
        self._executed_steps = np.zeros((self._capacity,), dtype=np.int32)
        self._episode_id = np.zeros((self._capacity,), dtype=np.int64)
        self._is_warmup = np.zeros((self._capacity,), dtype=np.bool_)
        self._is_td3 = np.zeros((self._capacity,), dtype=np.bool_)
        self._is_mplib = np.zeros((self._capacity,), dtype=np.bool_)
        self._is_success_anchor = np.zeros((self._capacity,), dtype=np.bool_)
        self._outcome_known = np.zeros((self._capacity,), dtype=np.bool_)
        self._episode_success = np.zeros((self._capacity,), dtype=np.bool_)

        self._token_embeddings: np.ndarray | None = None
        self._token_mask: np.ndarray | None = None
        self._next_token_embeddings: np.ndarray | None = None
        self._next_token_mask: np.ndarray | None = None
        if self._token_count > 0:
            token_shape = (self._capacity, self._token_count, self._token_dim)
            self._token_embeddings = np.zeros(token_shape, dtype=np.float16)
            self._next_token_embeddings = np.zeros(token_shape, dtype=np.float16)
            self._token_mask = np.zeros(
                (self._capacity, self._token_count), dtype=np.bool_
            )
            self._next_token_mask = np.zeros(
                (self._capacity, self._token_count), dtype=np.bool_
            )

        self._size = 0
        self._cursor = 0
        self._total_added = 0
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Properties.
    # ------------------------------------------------------------------

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def size(self) -> int:
        return self._size

    @property
    def total_added(self) -> int:
        return self._total_added

    @property
    def state_dim(self) -> int:
        return self._state_dim

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def token_count(self) -> int:
        return self._token_count

    @property
    def token_dim(self) -> int:
        return self._token_dim

    @property
    def token_replay_capacity_gib(self) -> float:
        if self._token_count == 0:
            return 0.0
        replay_bytes = self._capacity * self._token_count * (
            2 * self._token_dim * np.dtype(np.float16).itemsize
            + 2 * np.dtype(np.bool_).itemsize
        )
        return replay_bytes / (1024**3)

    def __len__(self) -> int:
        return self._size

    # ------------------------------------------------------------------
    # Insertion / sampling.
    # ------------------------------------------------------------------

    def add(self, transition: ChunkTransition) -> None:
        if self._error_on_overwrite and self._size >= self._capacity:
            raise RuntimeError(
                "Replay capacity reached and error_on_overwrite=True; refusing to change "
                "the experimental replay distribution by overwriting old transitions."
            )
        idx = self._cursor
        self._validate_shapes(transition)
        self._state[idx] = transition.state
        self._action[idx] = transition.action
        self._reference_action[idx] = transition.reference_action
        self._next_reference_action[idx] = transition.next_reference_action
        self._bc_target[idx] = (
            transition.reference_action if transition.bc_target is None else transition.bc_target
        )
        self._actor_bc_weight[idx] = float(transition.actor_bc_weight)
        self._reward[idx] = transition.reward
        self._next_state[idx] = transition.next_state
        self._terminated[idx] = transition.terminated
        self._truncated[idx] = transition.truncated
        self._bootstrap[idx] = transition.bootstrap
        self._discount[idx] = transition.discount
        self._executed_steps[idx] = transition.executed_steps
        self._episode_id[idx] = int(transition.episode_id)
        self._is_warmup[idx] = bool(transition.is_warmup)
        self._is_td3[idx] = (transition.source == "td3")
        self._is_mplib[idx] = (transition.source == "mplib")
        self._is_success_anchor[idx] = bool(transition.success_anchor)
        self._outcome_known[idx] = transition.episode_success is not None
        self._episode_success[idx] = bool(transition.episode_success)
        if self._token_embeddings is not None:
            self._token_embeddings[idx] = transition.token_embeddings
            self._token_mask[idx] = transition.token_mask
            self._next_token_embeddings[idx] = transition.next_token_embeddings
            self._next_token_mask[idx] = transition.next_token_mask

        self._cursor = (self._cursor + 1) % self._capacity
        self._size = min(self._size + 1, self._capacity)
        self._total_added += 1

    def sample(self, batch_size: int) -> ChunkBatch:
        if self._size == 0:
            raise ValueError("Cannot sample from an empty buffer.")
        if self._sample_strategy == "stratified":
            idx = self._sample_stratified_indices(batch_size)
        elif self._sample_strategy == "source_stratified":
            idx = self._sample_source_stratified_indices(batch_size)
        elif self._sample_strategy == "outcome_balanced":
            idx = self._sample_outcome_balanced_indices(batch_size)
        else:
            idx = self._rng.integers(0, self._size, size=batch_size)
        return ChunkBatch(
            state=self._state[idx],
            action=self._action[idx],
            reference_action=self._reference_action[idx],
            next_reference_action=self._next_reference_action[idx],
            reward=self._reward[idx],
            next_state=self._next_state[idx],
            terminated=self._terminated[idx],
            truncated=self._truncated[idx],
            bootstrap=self._bootstrap[idx],
            discount=self._discount[idx],
            executed_steps=self._executed_steps[idx],
            bc_target=self._bc_target[idx],
            actor_bc_weight=self._actor_bc_weight[idx],
            outcome_known=self._outcome_known[idx],
            episode_success=self._episode_success[idx],
            token_embeddings=(
                self._token_embeddings[idx] if self._token_embeddings is not None else None
            ),
            token_mask=self._token_mask[idx] if self._token_mask is not None else None,
            next_token_embeddings=(
                self._next_token_embeddings[idx]
                if self._next_token_embeddings is not None
                else None
            ),
            next_token_mask=(
                self._next_token_mask[idx] if self._next_token_mask is not None else None
            ),
        )

    def _sample_from_pool(self, pool: np.ndarray, count: int) -> np.ndarray:
        if count <= 0 or pool.size == 0:
            return np.empty((0,), dtype=np.int64)
        return self._rng.choice(pool, size=count, replace=True)

    def label_episode_outcome(self, episode_id: int, *, success: bool) -> int:
        """Attach a terminal outcome to every retained chunk from an episode."""
        if self._size == 0:
            return 0
        indices = np.flatnonzero(self._episode_id[: self._size] == int(episode_id))
        self._outcome_known[indices] = True
        self._episode_success[indices] = bool(success)
        return int(indices.size)

    def _sample_outcome_balanced_indices(self, batch_size: int) -> np.ndarray:
        """Sample equal transition counts from successful and failed episodes.

        Pools contain *all* outcome-labeled transitions, not only terminal
        rewards. Until both outcomes exist, fall back to uniform replay so
        early warmup cannot manufacture a missing class.
        """
        valid = slice(0, self._size)
        all_indices = np.arange(self._size, dtype=np.int64)
        success_pool = np.flatnonzero(
            self._outcome_known[valid] & self._episode_success[valid]
        )
        failure_pool = np.flatnonzero(
            self._outcome_known[valid] & ~self._episode_success[valid]
        )
        if success_pool.size == 0 or failure_pool.size == 0:
            return self._rng.choice(all_indices, size=batch_size, replace=True)

        n_success = batch_size // 2
        n_failure = batch_size - n_success
        result = np.concatenate(
            [
                self._sample_from_pool(success_pool, n_success),
                self._sample_from_pool(failure_pool, n_failure),
            ]
        )
        self._rng.shuffle(result)
        return result

    def _sample_stratified_indices(self, batch_size: int) -> np.ndarray:
        """openpi-RLT-style stratified replay.

        Each batch is composed of fixed fractions drawn from four (overlapping)
        pools so high-value anchors never get diluted by the flood of online
        failures:

          * warmup_demo  : chunks collected during warmup (VLA-quality anchors)
          * recent_online: online TD3 chunks from the most recent episodes
                           (on-policy freshness)
          * success      : chunks that received reward > 0 (sparse success ->
                           keeps the critic's positive Q anchor alive)
          * uniform      : remainder, drawn from the whole buffer

        Empty pools (e.g. no online/success data yet during warmup) are simply
        backfilled with uniform samples, so this never crashes early on.
        """
        valid = slice(0, self._size)
        episode_id = self._episode_id[valid]
        is_warmup = self._is_warmup[valid]
        is_td3 = self._is_td3[valid]
        reward = self._reward[valid]
        all_indices = np.arange(self._size, dtype=np.int64)

        max_episode_id = int(episode_id.max()) if episode_id.size else 0
        recent_start = max_episode_id - max(self._recent_episode_window, 1) + 1

        warmup_demo_pool = np.flatnonzero(is_warmup)
        recent_online_pool = np.flatnonzero((~is_warmup) & (episode_id >= recent_start))
        success_pool = np.flatnonzero((reward > 0.0) | self._is_success_anchor[valid])

        n_warmup = int(round(batch_size * self._warmup_demo_ratio))
        n_recent = int(round(batch_size * self._recent_online_ratio))
        n_success = int(round(batch_size * self._success_ratio))

        # Dedicated pool for the policy's OWN successful insertions (source=td3 &
        # reward>0). Gated on td3_success_ratio>0 so default behavior is identical
        # to before (no extra pool, td3_success_ratio defaults to 0.0).
        n_td3 = int(round(batch_size * self._td3_success_ratio)) if self._td3_success_ratio > 0 else 0
        td3_success_pool = (
            np.flatnonzero((reward > 0.0) & is_td3) if n_td3 > 0 else np.empty((0,), dtype=np.int64)
        )

        n_uniform = max(batch_size - n_warmup - n_recent - n_success - n_td3, 0)

        parts = [
            self._sample_from_pool(warmup_demo_pool, n_warmup),
            self._sample_from_pool(recent_online_pool, n_recent),
            self._sample_from_pool(success_pool, n_success),
            self._sample_from_pool(td3_success_pool, n_td3),
            self._sample_from_pool(all_indices, n_uniform),
        ]
        parts = [p for p in parts if p.size > 0]
        result = np.concatenate(parts) if parts else np.empty((0,), dtype=np.int64)
        if result.size < batch_size:
            backfill = self._sample_from_pool(all_indices, batch_size - result.size)
            result = np.concatenate([result, backfill])
        self._rng.shuffle(result)
        return result[:batch_size]

    def _sample_source_stratified_indices(self, batch_size: int) -> np.ndarray:
        """Sample fixed mplib/TD3/success shares plus a uniform remainder.

        This is intended for censored intervention replay. A failed autonomous
        episode can contain many more chunks than one successful mplib suffix,
        so sampling by raw buffer frequency would let a small number of timeout
        episodes overwhelm the expert corrections.
        """
        valid = slice(0, self._size)
        all_indices = np.arange(self._size, dtype=np.int64)
        mplib_pool = np.flatnonzero(self._is_mplib[valid])
        td3_pool = np.flatnonzero(self._is_td3[valid])
        success_pool = np.flatnonzero(
            (self._reward[valid] > 0.0) | self._is_success_anchor[valid]
        )

        n_mplib = round(batch_size * self._source_mplib_ratio)
        n_td3 = round(batch_size * self._source_td3_ratio)
        n_success = round(batch_size * self._success_ratio)
        n_uniform = max(batch_size - n_mplib - n_td3 - n_success, 0)

        parts = [
            self._sample_from_pool(mplib_pool, n_mplib),
            self._sample_from_pool(td3_pool, n_td3),
            self._sample_from_pool(success_pool, n_success),
            self._sample_from_pool(all_indices, n_uniform),
        ]
        parts = [part for part in parts if part.size > 0]
        result = np.concatenate(parts) if parts else np.empty((0,), dtype=np.int64)
        if result.size < batch_size:
            result = np.concatenate(
                [result, self._sample_from_pool(all_indices, batch_size - result.size)]
            )
        self._rng.shuffle(result)
        return result[:batch_size]

    # ------------------------------------------------------------------
    # Internals / IO.
    # ------------------------------------------------------------------

    def _validate_shapes(self, transition: ChunkTransition) -> None:
        if transition.state.shape != (self._state_dim,):
            raise ValueError(
                f"state shape mismatch: expected ({self._state_dim},), got {transition.state.shape}"
            )
        if transition.next_state.shape != (self._state_dim,):
            raise ValueError(
                f"next_state shape mismatch: expected ({self._state_dim},), got {transition.next_state.shape}"
            )
        expected_chunk = (self._chunk_size, self._action_dim)
        if transition.action.shape != expected_chunk:
            raise ValueError(
                f"action shape mismatch: expected {expected_chunk}, got {transition.action.shape}"
            )
        if transition.reference_action.shape != expected_chunk:
            raise ValueError(
                f"reference_action shape mismatch: expected {expected_chunk}, got {transition.reference_action.shape}"
            )
        if transition.next_reference_action.shape != expected_chunk:
            raise ValueError(
                "next_reference_action shape mismatch: "
                f"expected {expected_chunk}, got {transition.next_reference_action.shape}"
            )
        if transition.terminated and transition.bootstrap:
            raise ValueError("A truly terminated transition cannot bootstrap.")
        if transition.terminated and transition.truncated:
            raise ValueError("A transition cannot be both terminated and truncated.")
        if not 1 <= transition.executed_steps <= self._chunk_size:
            raise ValueError(
                f"executed_steps must be in [1, {self._chunk_size}], got {transition.executed_steps}"
            )
        if not np.isfinite(transition.actor_bc_weight) or transition.actor_bc_weight < 0.0:
            raise ValueError(
                f"actor_bc_weight must be finite and non-negative, got {transition.actor_bc_weight}"
            )
        token_values = (
            transition.token_embeddings,
            transition.token_mask,
            transition.next_token_embeddings,
            transition.next_token_mask,
        )
        if self._token_count == 0:
            if any(value is not None for value in token_values):
                raise ValueError("Transition contains tokens but replay token storage is disabled.")
        else:
            if any(value is None for value in token_values):
                raise ValueError("Token-enabled replay requires current and next tokens/masks.")
            expected_tokens = (self._token_count, self._token_dim)
            expected_mask = (self._token_count,)
            if transition.token_embeddings.shape != expected_tokens:
                raise ValueError(
                    "token_embeddings shape mismatch: "
                    f"expected {expected_tokens}, got {transition.token_embeddings.shape}"
                )
            if transition.next_token_embeddings.shape != expected_tokens:
                raise ValueError(
                    "next_token_embeddings shape mismatch: "
                    f"expected {expected_tokens}, got {transition.next_token_embeddings.shape}"
                )
            if transition.token_mask.shape != expected_mask:
                raise ValueError(
                    f"token_mask shape mismatch: expected {expected_mask}, got {transition.token_mask.shape}"
                )
            if transition.next_token_mask.shape != expected_mask:
                raise ValueError(
                    "next_token_mask shape mismatch: "
                    f"expected {expected_mask}, got {transition.next_token_mask.shape}"
                )
            if not np.any(transition.token_mask) or not np.any(transition.next_token_mask):
                raise ValueError("Each token mask must contain at least one valid token.")

    def stats(self) -> dict[str, Any]:
        """Quick diagnostic stats (mainly for logging)."""
        if self._size == 0:
            return {"size": 0}
        valid = slice(0, self._size)
        result = {
            "size": int(self._size),
            "capacity": int(self._capacity),
            "total_added": int(self._total_added),
            "ring_overwrites": max(int(self._total_added - self._capacity), 0),
            "reward_mean": float(self._reward[valid].mean()),
            "reward_min": float(self._reward[valid].min()),
            "reward_max": float(self._reward[valid].max()),
            "terminated_frac": float(self._terminated[valid].mean()),
            "truncated_frac": float(self._truncated[valid].mean()),
            "bootstrap_frac": float(self._bootstrap[valid].mean()),
            "discount_mean": float(self._discount[valid].mean()),
            "executed_steps_mean": float(self._executed_steps[valid].mean()),
            "warmup_frac": float(self._is_warmup[valid].mean()),
            "success_frac": float((self._reward[valid] > 0.0).mean()),
            "success_pool_frac": float(
                ((self._reward[valid] > 0.0) | self._is_success_anchor[valid]).mean()
            ),
            "outcome_known_frac": float(self._outcome_known[valid].mean()),
            "successful_episode_transition_frac": float(
                (self._outcome_known[valid] & self._episode_success[valid]).mean()
            ),
            "mplib_frac": float(self._is_mplib[valid].mean()),
            "td3_frac": float(self._is_td3[valid].mean()),
            "td3_success_frac": float(((self._reward[valid] > 0.0) & self._is_td3[valid]).mean()),
            "actor_bc_active_frac": float((self._actor_bc_weight[valid] > 0.0).mean()),
            "sample_strategy": self._sample_strategy,
        }
        if self._token_count > 0:
            # Two fp16 token tensors plus two bool masks at full capacity.
            result.update(
                {
                    "token_count": self._token_count,
                    "token_dim": self._token_dim,
                    "token_replay_capacity_gib": self.token_replay_capacity_gib,
                }
            )
        return result
