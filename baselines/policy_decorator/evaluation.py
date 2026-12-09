"""Paired Base/PD evaluation with checkpointed task and fixed per-episode noise."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from baselines.policy_decorator.bench import BENCH_FIELDS
from baselines.policy_decorator.bench import BenchSpec
from baselines.policy_decorator.bench import validate_no_hil
from baselines.policy_decorator.experiment import evaluate_agent
from baselines.policy_decorator.learner import ResidualSACAgent
from baselines.policy_decorator.learner import ResidualSACConfig


class _CheckedAdapter:
    """Validate saved feature semantics even if an episode never enters the gate."""

    def __init__(self, adapter, state_dim, saved_contract):
        self._adapter = adapter
        self._state_dim = state_dim
        self._saved_contract = saved_contract

    def __getattr__(self, name):
        return getattr(self._adapter, name)

    def infer_reference(self, *args, **kwargs):
        step = self._adapter.infer_reference(*args, **kwargs)
        actual = getattr(self._adapter, "representation_spec", None)
        if self._saved_contract is not None and actual != self._saved_contract:
            raise ValueError("Evaluation visual representation contract differs from training")
        # Validate at inference, including Base-only prefixes where no RL state is requested.
        self.build_rl_state(step.pooled_embedding, step.raw_proprio_state)
        return step

    def build_rl_state(self, *args, **kwargs):
        state = np.asarray(self._adapter.build_rl_state(*args, **kwargs), dtype=np.float32)
        if state.shape != (self._state_dim,) or not np.isfinite(state).all():
            raise ValueError("Evaluation feature state differs from checkpoint dimensions or is nonfinite")
        return state


def read_checkpoint(path):
    path = Path(path).expanduser().resolve()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    resolved = payload.get("resolved_config", {})
    if resolved.get("schema_version") != 2 or resolved.get("method") != "policy_decorator":
        raise ValueError("Expected an isolated visual Policy Decorator schema-2 checkpoint")
    if payload.get("experiment_method") != "policy_decorator":
        raise ValueError("Checkpoint method identity mismatch")
    if payload.get("config") != resolved.get("learner"):
        raise ValueError("Checkpoint and resolved learner configurations disagree")
    if resolved.get("representation") != {"mode": "frozen_base_vision"}:
        raise ValueError("Checkpoint does not use the frozen Base vision adapter")
    cfg = ResidualSACConfig(**payload["config"])
    with torch.random.fork_rng(devices=[]):
        agent = ResidualSACAgent(cfg)
        agent.load_state_dict(payload)
    audit = resolved["bench"]
    values = copy.deepcopy(audit["effective_bench_values"])
    if values.keys() - BENCH_FIELDS:
        raise ValueError("Unexpected saved benchmark fields")
    validate_no_hil(values)
    if cfg.action_dim != values["action_dim"] or cfg.chunk_size != values["chunk_size"]:
        raise ValueError("Saved action dimensions mismatch")
    scope = audit["rollout_scope"]
    if scope not in ("common_gate", "global") or (scope == "global" and values["handoff_enabled"]):
        raise ValueError("Saved rollout scope and gate conflict")
    spec = BenchSpec(
        values,
        audit["source_args_path"],
        audit["source_args_sha256"],
        scope,
        copy.deepcopy(audit["source_bench_values"]),
        tuple(audit["not_inherited_source_keys"]),
    )
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "checkpoint": str(path),
        "checkpoint_sha256": digest,
        "training_updates": agent.update_step,
        "trained": agent.update_step > 0,
        "bench": spec.as_dict(),
        "learner": payload["config"],
        "representation_contract": resolved.get("representation_contract"),
        "task_preflight": resolved.get("task_preflight"),
        "base_asset_identity": resolved.get("base_asset_identity"),
        "validation_status": "checkpoint schema/weights checked; no simulator or Base inference",
    }
    return payload, cfg, spec, metadata


def evaluate_checkpoint(
    path,
    *,
    output_dir,
    episodes=10,
    seed=1007,
    flow_seed=0,
    flow_seed_mode="sequential_v1",
    device="cuda",
    base_policy_dir=None,
    require_cuda=True,
    adapter_factory=None,
    env_factory=None,
    gate=None,
    gate_each_step=None,
    evaluate_base=True,
):
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes <= 0:
        raise ValueError("Evaluation episodes must be a positive integer")
    for name, value in (("seed", seed), ("flow_seed", flow_seed)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"Evaluation {name} must be a nonnegative integer")
    if seed + episodes > 2**32 or flow_seed + episodes > 2**63:
        raise ValueError("Evaluation seed range exceeds environment or Base RNG bounds")
    if flow_seed_mode not in ("sequential_v1", "benchmark_v1"):
        raise ValueError("Unknown evaluation flow seed mode")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output}")
    payload, cfg, spec, metadata = read_checkpoint(path)
    if not metadata["trained"]:
        raise ValueError("This checkpoint has no learning updates; refusing to report it as trained PD")
    if require_cuda and (not str(device).startswith("cuda") or not torch.cuda.is_available()):
        raise RuntimeError("CUDA is unavailable; use checkpoint dry-run for CPU preflight")
    if base_policy_dir is not None:
        spec = dataclasses.replace(
            spec, values=spec.values | {"base_policy_dir": str(Path(base_policy_dir).expanduser().resolve())}
        )
    if adapter_factory is None:
        from baselines.policy_decorator.task import fingerprint_base_assets
        from baselines.policy_decorator.visual_adapter import build_visual_adapter

        if metadata["base_asset_identity"] is None:
            raise ValueError(
                "Checkpoint lacks the full Base weight/normalization identity required for real evaluation"
            )
        fingerprint_base_assets(spec, expected=metadata["base_asset_identity"])
        adapter_factory = build_visual_adapter
    adapter = _CheckedAdapter(adapter_factory(spec, device=device), cfg.state_dim, metadata["representation_contract"])
    agent = ResidualSACAgent(cfg, device=device)
    agent.load_state_dict(payload)
    output.mkdir(parents=True)
    metadata.update(
        episodes=episodes,
        eval_seed=seed,
        eval_flow_seed=flow_seed,
        eval_flow_seed_mode=flow_seed_mode,
        evaluate_base=evaluate_base,
        effective_bench=spec.as_dict(),
    )
    (output / "evaluation_config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def log(record):
        with (output / "episodes.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")

    summary = evaluate_agent(
        agent,
        spec,
        adapter,
        episodes=episodes,
        seed=seed,
        flow_seed=flow_seed,
        flow_seed_mode=flow_seed_mode,
        env_factory=env_factory,
        gate=gate,
        gate_each_step=gate_each_step,
        on_record=log,
        collection=payload["resolved_config"].get("collection"),
        evaluate_base=evaluate_base,
    )
    summary.update(
        checkpoint_sha256=metadata["checkpoint_sha256"], training_updates=agent.update_step, evaluation_updates=0
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
