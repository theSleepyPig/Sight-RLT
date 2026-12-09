"""Evaluate a trained PLD specialist against its matched frozen Base."""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from baselines.evaluation_controls import evaluate_base as base_enabled
from baselines.pld.core import PLDConfig
from baselines.pld.experiment import evaluate_agent
from baselines.pld.learner import build_agent
from baselines.pld.visual_adapter import validate_representation
from baselines.policy_decorator.bench import BENCH_FIELDS
from baselines.policy_decorator.bench import BenchSpec
from baselines.policy_decorator.bench import validate_no_hil
from baselines.policy_decorator.learner import ResidualSACConfig


class CheckedAdapter:
    """Check the exact saved visual contract even in Base-only gate prefixes."""

    def __init__(self, adapter, state_dim, contract):
        self.adapter, self.state_dim, self.contract = adapter, state_dim, contract

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def infer_reference(self, *args, **kwargs):
        result = self.adapter.infer_reference(*args, **kwargs)
        actual = getattr(self.adapter, "representation_spec", None)
        if self.contract is not None and actual != self.contract:
            raise ValueError("PLD evaluation visual representation differs from the trained contract")
        self.build_rl_state(result.pooled_embedding, result.raw_proprio_state)
        return result

    def build_rl_state(self, *args, **kwargs):
        state = np.asarray(self.adapter.build_rl_state(*args, **kwargs), dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError("PLD evaluation features have wrong dimensions or nonfinite values")
        return state


def read_checkpoint(path):
    """CPU inspection reconstructs only saved state, without opening historical args."""
    path = Path(path).expanduser().resolve()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Expected a PLD checkpoint dictionary")
    resolved = payload.get("resolved_config", {})
    if resolved.get("schema_version") != 1 or resolved.get("method") != "pld_specialist":
        raise ValueError("Expected isolated PLD specialist schema-1 checkpoint; legacy prototypes are unsupported")
    if payload.get("experiment_method") != "pld_specialist":
        raise ValueError("PLD checkpoint method identity mismatch")
    if payload.get("config") != resolved.get("learner"):
        raise ValueError("PLD checkpoint and resolved learner configurations disagree")
    cfg = ResidualSACConfig(**payload["config"])
    pld = PLDConfig(**resolved["pld"])
    pld.validate_for_run()
    expected = pld.make_sac_config(cfg.state_dim, cfg.action_dim, cfg.chunk_size)
    expected = dataclasses.replace(
        expected, **{key: getattr(cfg, key) for key in ("log_std_min", "log_std_max", "log_prob_correction")}
    )
    if resolved.get("adaptation") == "pd_v23":
        expected = ResidualSACConfig(
            state_dim=cfg.state_dim,
            action_dim=cfg.action_dim,
            chunk_size=cfg.chunk_size,
            **resolved["requested_learner"],
        )
    if resolved.get("adaptation") not in (None, "pd_v23"):
        raise ValueError("Unknown saved PLD adaptation")
    if cfg != expected or pld.probing_max_steps != 0:
        raise ValueError("Saved learner differs from the declared shared-protocol PLD recipe")
    representation = validate_representation(resolved["representation"])
    with torch.random.fork_rng(devices=[]):
        agent = build_agent(cfg, adaptation=resolved.get("adaptation"))
        agent.load_state_dict(payload)
    audit = resolved["bench"]
    values = copy.deepcopy(audit["effective_bench_values"])
    if values.keys() - BENCH_FIELDS:
        raise ValueError("Unexpected saved benchmark fields")
    validate_no_hil(values)
    if cfg.action_dim != values["action_dim"] or cfg.chunk_size != values["chunk_size"]:
        raise ValueError("Saved PLD action dimensions disagree with the task")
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
    stages = payload.get("pld_stage_counters", {})
    count_keys = (
        "warmup_episodes",
        "online_episodes",
        "online_updates",
        "warmup_updates",
        "calql_updates",
        "successful_base_episodes",
        "residual_enabled_decisions",
    )
    if not isinstance(stages, dict) or not isinstance(stages.get("critic_initialized"), bool):
        raise ValueError("Missing PLD stage provenance")
    for key in count_keys:
        value = stages.get(key)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"Invalid PLD stage counter: {key}")
    if stages["warmup_updates"] + stages["online_updates"] != agent.update_step:
        raise ValueError("PLD stage updates disagree with the saved learner")
    collected = payload.get("collection_counters", {})
    if stages["residual_enabled_decisions"] != collected.get("residual_enabled_decisions"):
        raise ValueError("PLD residual stage count disagrees with collection counters")
    initialized = stages["critic_initialized"]
    if initialized and (
        stages["successful_base_episodes"] != pld.successful_base_episodes or stages["calql_updates"] != pld.calql_steps
    ):
        raise ValueError("PLD critic initialization lacks the declared success quota or Cal-QL updates")
    if stages["warmup_episodes"] > pld.warmup_episodes:
        raise ValueError("PLD warmup count exceeds the declared phase")
    trained = (
        initialized
        and stages["warmup_episodes"] == pld.warmup_episodes
        and stages["online_episodes"] > 0
        and stages["online_updates"] > 0
        and stages["residual_enabled_decisions"] > 0
    )
    if stages["online_updates"] and not trained:
        raise ValueError("PLD online updates conflict with preceding phase completion")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "checkpoint": str(path),
        "checkpoint_sha256": digest,
        "training_updates": agent.update_step,
        "trained": bool(trained),
        "pld_stage_counters": stages,
        "bench": spec.as_dict(),
        "learner": payload["config"],
        "representation": representation,
        "representation_contract": resolved.get("representation_contract"),
        "base_asset_identity": resolved.get("base_asset_identity"),
        "encoder_identity": resolved.get("encoder_identity"),
        "task_preflight": resolved.get("task_preflight"),
        "validation_status": "CPU checkpoint validation only; no Base or simulator loaded",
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
    encoder_checkpoint=None,
    require_cuda=True,
    adapter_factory=None,
    env_factory=None,
    gate=None,
    gate_each_step=None,
    evaluate_base=None,
):
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes <= 0:
        raise ValueError("Evaluation episodes must be a positive integer")
    for name, value in (("seed", seed), ("flow_seed", flow_seed)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"Evaluation {name} must be a nonnegative integer")
    if seed + episodes > 2**32 or flow_seed + episodes > 2**32:
        raise ValueError("Evaluation seed range exceeds environment or Base RNG bounds")
    if flow_seed_mode not in ("sequential_v1", "benchmark_v1"):
        raise ValueError("Unknown evaluation flow_seed_mode")
    evaluate_base = base_enabled("pld", evaluate_base)
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {output}")
    payload, cfg, spec, metadata = read_checkpoint(path)
    if not metadata["trained"]:
        raise ValueError(
            "PLD specialist has no completed online residual learning; initialization/warmup is insufficient"
        )
    if require_cuda and (not str(device).startswith("cuda") or not torch.cuda.is_available()):
        raise RuntimeError("CUDA is unavailable; use eval --dry-run for CPU inspection")
    if base_policy_dir is not None:
        spec = dataclasses.replace(
            spec, values=spec.values | {"base_policy_dir": str(Path(base_policy_dir).expanduser().resolve())}
        )
    representation = dict(metadata["representation"])
    if encoder_checkpoint is not None:
        representation["encoder_checkpoint"] = str(Path(encoder_checkpoint).expanduser().resolve())
    if adapter_factory is None:
        from baselines.pld.visual_adapter import build_visual_adapter
        from baselines.pld.visual_adapter import fingerprint_encoder
        from baselines.policy_decorator.task import fingerprint_base_assets

        if metadata["base_asset_identity"] is None or metadata["encoder_identity"] is None:
            raise ValueError("Real PLD evaluation requires saved Base and encoder content identities")
        fingerprint_base_assets(spec, expected=metadata["base_asset_identity"])
        fingerprint_encoder(representation, expected=metadata["encoder_identity"])
        adapter_factory = build_visual_adapter
    adapter = CheckedAdapter(
        adapter_factory(spec, representation, device=device), cfg.state_dim, metadata["representation_contract"]
    )
    agent = build_agent(cfg, adaptation=payload["resolved_config"].get("adaptation"), device=device)
    agent.load_state_dict(payload)
    output.mkdir(parents=True)
    metadata.update(
        episodes=episodes,
        evaluate_base=evaluate_base,
        eval_seed=seed,
        eval_flow_seed=flow_seed,
        eval_flow_seed_mode=flow_seed_mode,
        effective_bench=spec.as_dict(),
        effective_representation=representation,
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
        online_updates=metadata["pld_stage_counters"]["online_updates"],
        env_factory=env_factory,
        gate=gate,
        gate_each_step=gate_each_step,
        on_record=log,
        evaluate_base=evaluate_base,
    )
    summary.update(
        checkpoint_sha256=metadata["checkpoint_sha256"],
        training_updates=agent.update_step,
        online_updates=metadata["pld_stage_counters"]["online_updates"],
        evaluation_updates=0,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
