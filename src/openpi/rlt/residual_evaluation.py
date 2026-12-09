"""Standalone deterministic evaluation from an embedded residual run contract.

No original args file is reread and no optimizer update is performed. Saved
normalization statistics take precedence over the original, possibly changed,
statistics file. Environment/base-model assets still need to be available.
"""

from __future__ import annotations

from collections.abc import Callable
import copy
import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openpi.rlt import residual_bench
from openpi.rlt.residual_rollout import RolloutCounters
from openpi.rlt.residual_rollout import collect_episode
from openpi.rlt.residual_sac import ResidualSACAgent
from openpi.rlt.residual_sac import ResidualSACConfig


def _validate_evaluation(episodes: int, seed: int) -> None:
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes <= 0:
        raise ValueError("episodes must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")


def _saved_bench(resolved: dict[str, Any], cfg: ResidualSACConfig, *, seed: int) -> residual_bench.BenchSpec:
    audit = resolved["bench"]
    values = copy.deepcopy(audit["effective_bench_values"])
    unknown = values.keys() - residual_bench.BENCH_FIELDS
    if unknown:
        raise ValueError(f"Unexpected saved benchmark fields: {sorted(unknown)}")
    required = {
        "base_policy_config",
        "base_policy_dir",
        "env_id",
        "control_mode",
        "state_mode",
        "reward_mode",
        "chunk_size",
        "action_dim",
        "max_steps",
        "seed",
        "seed_cycle_length",
        "sim_freq",
        "control_freq",
        "handoff_enabled",
    }
    if missing := required - values.keys():
        raise ValueError(f"Incomplete embedded benchmark contract: {sorted(missing)}")
    residual_bench.validate_no_hil(values)
    scope = audit["rollout_scope"]
    if scope not in ("common_gate", "global"):
        raise ValueError("Checkpoint has an unknown rollout scope")
    if scope == "global" and (values["handoff_enabled"] or values.get("max_rl_steps_after_handoff", 0)):
        raise ValueError("Global checkpoint unexpectedly contains an active gate or gated tail cap")
    if values["handoff_enabled"] and values.get("handoff_mode") not in (
        "step",
        "distance",
        "lift_height",
        "rlinf",
        "mouth_gap",
        "charger_pose",
    ):
        raise ValueError("Checkpoint has an unknown gate")
    if cfg.chunk_size != values["chunk_size"] or cfg.action_dim != values["action_dim"]:
        raise ValueError("Checkpoint learner/benchmark action dimensions differ")
    if cfg.action_low != values.get("action_low", -1) or cfg.action_high != values.get("action_high", 1):
        raise ValueError("Checkpoint learner/benchmark action bounds differ")
    if values["max_steps"] <= 0 or values["control_freq"] <= 0:
        raise ValueError("Checkpoint has an invalid horizon or control frequency")
    # Only the held-out reset sequence changes. Gate, scope, action cadence,
    # termination, cameras, frozen Base and action transforms stay checkpointed.
    values.update(seed=seed, seed_cycle_length=0)
    return residual_bench.BenchSpec(
        values=values,
        source_path=audit["source_args_path"],
        source_sha256=audit["source_args_sha256"],
        rollout_scope=scope,
        source_values=copy.deepcopy(audit["source_bench_values"]),
        ignored_source_keys=tuple(audit["not_inherited_source_keys"]),
    )


def _read_checkpoint(path: str | Path, *, episodes: int, seed: int):
    _validate_evaluation(episodes, seed)
    path = Path(path).expanduser().resolve()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("method") != "policy_decorator_residual_sac" or state.get("format_version") != 1:
        raise ValueError("Unsupported residual SAC checkpoint format")
    resolved = state.get("resolved_config")
    if not isinstance(resolved, dict) or resolved.get("schema_version") != 1:
        raise ValueError("Evaluation requires the run's embedded resolved_config")
    method = resolved.get("method")
    if method not in ("policy_decorator", "pld") or state.get("experiment_method") != method:
        raise ValueError("Checkpoint experiment method conflicts with its embedded configuration")
    cfg = ResidualSACConfig(**state["config"])
    if state["config"] != resolved["learner"]:
        raise ValueError("Checkpoint learner configuration conflicts with resolved_config")
    spec = _saved_bench(resolved, cfg, seed=seed)
    representation = resolved["representation"]
    if representation.get("mode") not in ("base_features", "frozen_image"):
        raise ValueError("Unsupported checkpoint representation")
    if representation.get("feature_token_limit", 0) < 0:
        raise ValueError("Checkpoint feature_token_limit must be nonnegative")
    if representation["mode"] == "frozen_image" and not representation.get("image_encoder_name"):
        raise ValueError("Frozen image representation requires a saved encoder identity")
    if representation["mode"] == "base_features" and (
        representation.get("image_encoder_name") or representation.get("image_encoder_source")
    ):
        raise ValueError("Base features cannot silently enable an image encoder")
    norm = state.get("rl_state_norm")
    if representation.get("rl_state_norm_path") and norm is None:
        raise ValueError("Checkpoint is missing the normalization payload used during training")
    if norm is not None:
        if not isinstance(norm, dict):
            raise ValueError("Embedded normalization must be a payload dictionary")
        for prefix in ("feature", "proprio"):
            mean = np.asarray(norm[f"{prefix}_mean"], dtype=np.float32)
            std = np.asarray(norm[f"{prefix}_std"], dtype=np.float32)
            if mean.ndim != 1 or std.shape != mean.shape or not np.isfinite(mean).all():
                raise ValueError("Invalid embedded normalization dimensions/mean")
            if not np.isfinite(std).all() or (std <= 0).any():
                raise ValueError("Embedded normalization standard deviation must be finite and positive")
        if len(norm["feature_mean"]) + len(norm["proprio_mean"]) != cfg.state_dim:
            raise ValueError("Embedded normalization dimensions disagree with learner state_dim")
    # Validate actual residual weights/optimizer schemas even in dry-run, without
    # importing a simulator or loading the frozen VLA. Preserve caller RNG state.
    with torch.random.fork_rng(devices=[]):
        validation_agent = ResidualSACAgent(cfg)
        validation_agent.load_state_dict(state)
    with path.open("rb") as stream:
        checkpoint_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "schema_version": 1,
        "checkpoint": str(path),
        "checkpoint_sha256": checkpoint_sha256,
        "experiment_method": method,
        "training_updates": int(state["update_step"]),
        "episodes": episodes,
        "seed": seed,
        "seed_cycle_length": 0,
        "rollout_scope": spec.rollout_scope,
        "training_benchmark": copy.deepcopy(resolved["bench"]),
        "evaluation_benchmark": spec.as_dict(),
        "learner": dataclasses.asdict(cfg),
        "representation": copy.deepcopy(representation),
        "normalization_source": "checkpoint_payload" if norm is not None else "none",
        "normalization_payload": copy.deepcopy(norm),
        "deterministic_residual": True,
        "progressive_exploration": False,
        "online_updates": False,
        "online_intervention": False,
        "pld_probing_steps": 0,
        "original_args_reread": False,
        "runtime_assets_verified": False,
        "validation_status": "Interface evaluation; use scripts/run.py for the shared benchmark evaluation protocol.",
    }
    return state, cfg, spec, metadata


def inspect_checkpoint(path: str | Path, *, episodes: int = 10, seed: int = 1007) -> dict[str, Any]:
    """CPU-only preflight: no VLA, simulator, GPU requirement or output writes."""
    return _read_checkpoint(path, episodes=episodes, seed=seed)[3]


def _build_adapter(spec, representation, norm_payload, device):
    return residual_bench.build_adapter(
        spec,
        representation=representation["mode"],
        feature_token_limit=representation["feature_token_limit"],
        image_encoder_name=representation["image_encoder_name"],
        image_encoder_source=representation["image_encoder_source"],
        device=device,
        rl_state_norm_path=None,
        rl_state_norm_payload=norm_payload,
    )


class _StateCheckedAdapter:
    """Check the feature contract even when an episode never reaches the gate."""

    def __init__(self, adapter, state_dim: int):
        self.adapter = adapter
        self.state_dim = state_dim

    def infer_reference(self, observation):
        return self.adapter.infer_reference(observation)

    def build_rl_state(self, features, proprio):
        state = np.asarray(self.adapter.build_rl_state(features, proprio), dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError("Runtime observation features do not match the checkpoint state_dim/finite contract")
        return state


def evaluate_checkpoint(
    checkpoint: str | Path,
    *,
    output_dir: str | Path,
    episodes: int = 10,
    seed: int = 1007,
    device: str = "cuda",
    require_cuda: bool = True,
    env_factory: Callable[[residual_bench.BenchSpec], Any] | None = None,
    adapter_factory: Callable[[residual_bench.BenchSpec, dict, dict | None, str], Any] | None = None,
    gate: Callable | None = None,
    gate_each_step: bool | None = None,
) -> dict[str, Any]:
    """Evaluate the saved residual mean without modifying weights or replay.

    Factories support CPU interface tests. The environment factory receives the
    evaluation seed in its BenchSpec, avoiding mislabeled training resets.
    """
    out = Path(output_dir).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation directory: {out}")
    state, cfg, spec, metadata = _read_checkpoint(checkpoint, episodes=episodes, seed=seed)
    if require_cuda and (not str(device).startswith("cuda") or not torch.cuda.is_available()):
        raise RuntimeError("CUDA is unavailable; use --dry-run for checkpoint/interface preflight")
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = ResidualSACAgent(cfg, device=device)
    agent.load_state_dict(state)
    agent_updates = agent.update_step
    adapter = (adapter_factory or _build_adapter)(spec, metadata["representation"], state.get("rl_state_norm"), device)
    adapter = _StateCheckedAdapter(adapter, cfg.state_dim)
    args = spec.to_common_args()
    gate = residual_bench.handoff_ready if gate is None else gate
    gate_each_step = residual_bench.gate_checks_each_step(args) if gate_each_step is None else gate_each_step
    env = (env_factory or residual_bench.build_env)(spec)
    try:
        out.mkdir(parents=True)
        metadata.update(
            device=str(device),
            injected_runtime=bool(env_factory or adapter_factory),
            runtime_assets_verified=not bool(env_factory or adapter_factory),
        )
        (out / "evaluation_config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        counters = RolloutCounters()
        records = []
        for episode in range(episodes):
            result = collect_episode(
                env=env,
                adapter=adapter,
                args=args,
                episode_id=episode,
                counters=counters,
                gate=gate,
                gate_each_step=gate_each_step,
                choose_action=lambda features, reference, _decision: agent.select_action(features, reference),
                source="evaluation",
                discount_mode=cfg.discount_mode,
                gamma=cfg.gamma,
            )
            records.append(result.record)
            with (out / "episodes.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result.record, ensure_ascii=False) + "\n")
        if agent.update_step != agent_updates:
            raise RuntimeError("Evaluation unexpectedly changed the learner update count")
        summary = {
            "status": "evaluated",
            "checkpoint": metadata["checkpoint"],
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "method": metadata["experiment_method"],
            "episodes": episodes,
            "seed": seed,
            "successes": sum(row["success"] for row in records),
            "success_rate": float(np.mean([row["success"] for row in records])),
            "rollout_scope": spec.rollout_scope,
            "counters": dataclasses.asdict(counters),
            "training_updates": agent_updates,
            "evaluation_updates": 0,
            "records": records,
            "validation_status": metadata["validation_status"],
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        return summary
    finally:
        env.close()
