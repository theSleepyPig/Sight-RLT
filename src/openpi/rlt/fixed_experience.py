"""Lossless, ordered experience tape for frozen-readout ablations.

Only load tapes produced locally: the event stream uses pickle, like torch
optimizer checkpoints. Recording is installed only in the dedicated process.
"""

# ruff: noqa: SLF001 -- isolated instrumentation of existing trainer/buffer internals

from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import hashlib
import json
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np
import torch

from openpi.rlt import replay_buffer as rb
from openpi.rlt import td3


def state_key(state):
    return hashlib.sha256(np.asarray(state, dtype=np.float32).tobytes()).hexdigest()


def batch_at(buffer, indices):
    """Use the existing buffer layout without drawing another minibatch."""
    values = {}
    for field in dataclasses.fields(rb.ChunkBatch):
        array = getattr(buffer, "_" + field.name)
        values[field.name] = None if array is None else array[indices]
    return rb.ChunkBatch(**values)


def draw_indices(buffer, size):
    if not buffer.size:
        raise ValueError("Cannot sample an empty replay")
    strategy = buffer._sample_strategy
    if strategy == "uniform":
        return buffer._rng.integers(0, buffer.size, size=size)
    return getattr(buffer, f"_sample_{strategy}_indices")(size)


def rng_state():
    return {
        "cpu": torch.get_rng_state().numpy(),
        "cuda": [x.cpu().numpy() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
    }


def restore_rng(value):
    torch.set_rng_state(torch.from_numpy(value["cpu"]))
    if value["cuda"]:
        if len(value["cuda"]) != torch.cuda.device_count():
            raise ValueError("Replay must expose the same number of CUDA devices as collection")
        torch.cuda.set_rng_state_all([torch.from_numpy(x) for x in value["cuda"]])


def backend_settings():
    return {
        "torch_version": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def restore_backend(settings):
    if settings["torch_version"] != torch.__version__:
        raise ValueError("Replay PyTorch version differs from collection")
    torch.set_float32_matmul_precision(settings["matmul_precision"])
    torch.backends.cudnn.allow_tf32 = settings["cudnn_allow_tf32"]
    torch.backends.cudnn.benchmark = settings["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = settings["cudnn_deterministic"]
    torch.use_deterministic_algorithms(settings["deterministic_algorithms"])


def read_events(path):
    with Path(path).open("rb") as file:
        while True:
            try:
                yield pickle.load(file)
            except EOFError:
                return


def assert_agent_close(actual, expected, *, atol=1e-6, rtol=1e-5):
    """Compare targets and optimizer state as well as policy weights."""

    def compare(a, b):
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=atol, rtol=rtol)
        elif isinstance(a, dict):
            if a.keys() != b.keys():
                raise AssertionError("Checkpoint keys differ")
            for key in a:
                compare(a[key], b[key])
        elif isinstance(a, list | tuple):
            if len(a) != len(b):
                raise AssertionError("Checkpoint lengths differ")
            for x, y in zip(a, b, strict=True):
                compare(x, y)
        elif a != b:
            raise AssertionError(f"Checkpoint values differ: {a!r} != {b!r}")

    compare(actual, {k: expected[k] for k in actual})


class Recorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "boundaries").mkdir()
        self.file = (self.directory / "events.pkl").open("wb")
        self.boundaries = {}
        self.fingerprints = {}
        self.saved = set()
        self.episode = -1
        self.pending_ids = None
        self.agent = None
        self.updates = 0
        self.transitions = 0

    def emit(self, kind, **values):
        pickle.dump(dict(kind=kind, episode=self.episode, **values), self.file, protocol=5)
        self.file.flush()

    def observe(self, adapter, step):
        state = adapter.build_rl_state(step.pooled_embedding, step.raw_proprio_state)
        key = state_key(state)
        values = {
            "tokens": np.asarray(step.prefix_embeddings, dtype=np.float32),
            "mask": np.asarray(step.prefix_mask, dtype=bool),
            "proprio": np.asarray(step.raw_proprio_state, dtype=np.float32),
        }
        # Compress exactly: bf16-produced hidden is representable in fp16, but
        # retain fp32 if any value would change. MeanPool uses original states.
        half = values["tokens"].astype(np.float16)
        if np.array_equal(half.astype(np.float32), values["tokens"]):
            values["tokens"] = half
        digest = hashlib.sha256()
        for value in values.values():
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
        fingerprint = digest.hexdigest()
        if key in self.fingerprints and self.fingerprints[key] != fingerprint:
            raise ValueError("Same pooled state maps to different hidden across episodes")
        self.fingerprints[key] = fingerprint
        if key in self.boundaries:
            old = self.boundaries[key]
            if any(not np.array_equal(old[k], values[k]) for k in values):
                raise ValueError("Same pooled state maps to different hidden; ambiguous boundary")
        self.boundaries[key] = values

    def save_boundary(self, state):
        key = state_key(state)
        if key not in self.saved:
            if key not in self.boundaries:
                raise ValueError("Transition has no captured VLA hidden; unsupported preload/state transform")
            np.savez_compressed(self.directory / "boundaries" / f"{key}.npz", **self.boundaries[key])
            self.saved.add(key)
        return key

    @contextmanager
    def installed(self, trainer, adapter_class):
        recorder = self
        original_replay = rb.ChunkReplayBuffer
        original_init = td3.TD3Agent.__init__
        original_update = td3.TD3Agent.update
        original_infer = adapter_class.infer_reference
        original_episode = trainer._run_episode

        class RecordingReplay(original_replay):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.stable_ids = np.full(self.capacity, -1, dtype=np.int64)
                recorder.emit("buffer", kwargs=kwargs)

            def add(self, transition):
                current = recorder.save_boundary(transition.state)
                following = recorder.save_boundary(transition.next_state)
                slot, identity = self._cursor, self.total_added
                super().add(transition)
                self.stable_ids[slot] = identity
                recorder.emit("add", identity=identity, current=current, following=following, transition=transition)
                recorder.transitions += 1

            def label_episode_outcome(self, episode_id, *, success):
                result = super().label_episode_outcome(episode_id, success=success)
                recorder.emit("label", episode_id=episode_id, success=success)
                return result

            def sample(self, batch_size):
                if recorder.pending_ids is not None:
                    raise RuntimeError("Unconsumed sampled batch")
                indices = draw_indices(self, batch_size)
                recorder.pending_ids = self.stable_ids[indices].copy()
                return batch_at(self, indices)

        def initialize(agent, cfg, **kwargs):
            original_init(agent, cfg, **kwargs)
            if recorder.agent is not None:
                raise RuntimeError("Only one learner may be recorded")
            recorder.agent = agent
            torch.save(agent.state_dict(), recorder.directory / "initial.pt")
            (recorder.directory / "backend.json").write_text(json.dumps(backend_settings(), indent=2) + "\n")

        def update(agent, batch, **kwargs):
            if recorder.pending_ids is None:
                raise RuntimeError("Update without a recorded batch")
            recorder.emit("update", ids=recorder.pending_ids, kwargs=kwargs, rng=rng_state())
            recorder.pending_ids = None
            result = original_update(agent, batch, **kwargs)
            recorder.updates += 1
            return result

        def infer(adapter, *args, **kwargs):
            result = original_infer(adapter, *args, **kwargs)
            recorder.observe(adapter, result)
            return result

        def episode(**kwargs):
            recorder.episode = kwargs["ep_idx"]
            recorder.boundaries.clear()
            recorder.emit("episode_begin")
            result = original_episode(**kwargs)
            if result[0].get("error"):
                raise RuntimeError(f"Collection episode failed: {result[0]['error']}")
            recorder.emit("episode_end", update_step=recorder.agent.update_step)
            recorder.boundaries.clear()
            return result

        try:
            with (
                patch.object(rb, "ChunkReplayBuffer", RecordingReplay),
                patch.object(td3.TD3Agent, "__init__", initialize),
                patch.object(td3.TD3Agent, "update", update),
                patch.object(adapter_class, "infer_reference", infer),
                patch.object(trainer, "_run_episode", episode),
            ):
                yield
            if recorder.pending_ids is not None or not recorder.updates:
                raise RuntimeError("Incomplete tape or no learner updates")
            recorder.emit("complete", updates=recorder.updates, transitions=recorder.transitions)
        finally:
            self.file.close()


def replay_events(tape, agent, transform, on_episode):
    """Consume adds/labels/updates in order; never sample from future data."""
    buffer = None
    slots = {}
    slot_ids = {}
    complete = False
    for event in read_events(Path(tape) / "events.pkl"):
        kind = event["kind"]
        if complete:
            raise ValueError("Events after completion marker")
        if kind == "buffer":
            if buffer is not None:
                raise ValueError("Multiple buffers in tape")
            options = dict(event["kwargs"], state_dim=agent.cfg.state_dim)
            buffer = rb.ChunkReplayBuffer(**options)
        elif kind == "add":
            identity, slot = event["identity"], buffer._cursor
            if identity != buffer.total_added:
                raise ValueError("Transition IDs are not monotonically increasing")
            if slot in slot_ids:
                del slots[slot_ids[slot]]
            slots[identity], slot_ids[slot] = slot, identity
            transition = event["transition"]
            transition.state = transform(event["current"], transition.state)
            transition.next_state = transform(event["following"], transition.next_state)
            buffer.add(transition)
        elif kind == "label":
            buffer.label_episode_outcome(event["episode_id"], success=event["success"])
        elif kind == "update":
            if any(int(i) not in slots for i in event["ids"]):
                raise ValueError("Update references future or overwritten experience")
            batch = batch_at(buffer, np.asarray([slots[int(i)] for i in event["ids"]]))
            restore_rng(event["rng"])
            agent.update(batch.to_torch(agent.device), **event["kwargs"])
        elif kind == "episode_end":
            if agent.update_step != event["update_step"]:
                raise ValueError("Episode update count differs")
            on_episode(event["episode"] + 1, agent)
        elif kind == "complete":
            if agent.update_step != event["updates"] or buffer.total_added != event["transitions"]:
                raise ValueError("Tape counters differ")
            complete = True
        elif kind != "episode_begin":
            raise ValueError(f"Unknown event {kind}")
    if not complete:
        raise ValueError("Incomplete/truncated tape")
