"""Isolated Policy Decorator experiment orchestration on a frozen Base bench.

The learner owns its published SAC defaults. The saved benchmark supplies only
the environment, Base checkpoint, action contract and optional geometry gate.
Smoke evaluation checks the evaluation interface by pairing Base and the
trained residual on the same reset/noise seeds.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openpi.rlt.checkpoint_schedule import should_save_episode, validate_schedule

from baselines.policy_decorator import bench
from baselines.policy_decorator.collector import RolloutCounters
from baselines.policy_decorator.collector import collect_episode
from baselines.policy_decorator.learner import ResidualSACAgent
from baselines.policy_decorator.learner import ResidualSACConfig
from baselines.policy_decorator.replay import ReplayBuffer


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0
    num_episodes: int | None = None
    max_control_steps: int = 0
    replay_capacity: int = 100_000
    checkpoint_mode: str = "evaluation"
    checkpoint_episodes: tuple[int, ...] = (440, 460, 480, 500)
    checkpoint_every_episodes: int = 20
    eval_episodes: int = 10
    eval_seed: int = 1007
    eval_flow_seed: int = 0
    require_cuda: bool = True
    updates_per_episode: int = 0
    updates_per_chunk: int = 0
    warmup_episodes: int = 0
    defer_online_updates_until_episode_end: bool = False

    def __post_init__(self):
        validate_schedule(self.checkpoint_mode, self.checkpoint_episodes, self.checkpoint_every_episodes)
        for name in (
            "seed",
            "max_control_steps",
            "checkpoint_every_episodes",
            "eval_episodes",
            "eval_seed",
            "eval_flow_seed",
            "updates_per_episode",
            "updates_per_chunk",
            "warmup_episodes",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in ("num_episodes", "replay_capacity"):
            value = getattr(self, name)
            if name == "num_episodes" and value is None:
                continue
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.require_cuda, bool):
            raise ValueError("require_cuda must be a bool")
        if not isinstance(self.defer_online_updates_until_episode_end, bool):
            raise ValueError("defer_online_updates_until_episode_end must be a bool")
        if self.updates_per_chunk and self.updates_per_episode:
            raise ValueError("Choose only one explicit chunk/episode update schedule")
        if self.defer_online_updates_until_episode_end and not self.updates_per_chunk:
            raise ValueError("Deferred online replay requires explicit updates_per_chunk")


def _checked_dataclass(cls, values):
    if not isinstance(values, dict):
        raise ValueError(f"{cls.__name__} parameters must be a JSON object")
    unknown = set(values) - {field.name for field in dataclasses.fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} parameters: {sorted(unknown)}")
    return cls(**values)


def collection_config(spec: bench.BenchSpec, overrides: dict[str, Any] | None = None) -> dict[str, bool]:
    """Explicit learning/collection conventions; physical task values stay pinned."""
    defaults = {
        "bootstrap_on_timeout": bool(spec.values.get("bootstrap_on_timeout", False)),
        "store_planned_action_chunk": bool(spec.values.get("store_planned_action_chunk", False)),
    }
    if overrides is None:
        return defaults
    if not isinstance(overrides, dict) or set(overrides) - set(defaults):
        raise ValueError("Collection overrides allow only timeout bootstrap and planned replay tail")
    if any(type(value) is not bool for value in overrides.values()):
        raise ValueError("Collection overrides must be booleans")
    return defaults | overrides


def _collection_args(spec: bench.BenchSpec, overrides: dict[str, Any] | None = None):
    args = copy.copy(spec.to_common_args())
    for key, value in collection_config(spec, overrides).items():
        setattr(args, key, value)
    return args


def resolve_plan(spec: bench.BenchSpec, plan: dict[str, Any], *, state_dim: int) -> dict[str, Any]:
    """Materialize method defaults and expose every requested deviation."""
    unknown = set(plan) - {"method", "learner", "pipeline", "representation", "collection", "notes"}
    if unknown:
        raise ValueError(f"Unknown experiment sections: {sorted(unknown)}")
    if plan.get("method", "policy_decorator") != "policy_decorator":
        raise ValueError("This isolated package implements only policy_decorator")
    pipeline = _checked_dataclass(PipelineConfig, plan.get("pipeline", {}))
    if pipeline.num_episodes is None:
        pipeline = dataclasses.replace(pipeline, num_episodes=int(spec.values.get("num_episodes", 500)))
    dimensions = {
        "state_dim": state_dim,
        "action_dim": int(spec.values["action_dim"]),
        "chunk_size": int(spec.values["chunk_size"]),
    }
    requested_learner = plan.get("learner", {})
    if not isinstance(requested_learner, dict):
        raise ValueError("Learner parameters must be a JSON object")
    if set(requested_learner) & set(dimensions):
        raise ValueError("Learner dimensions are inferred from the benchmark and frozen visual adapter")
    defaults = dataclasses.asdict(ResidualSACConfig(**dimensions))
    learner = _checked_dataclass(ResidualSACConfig, defaults | requested_learner)
    if learner.action_low != spec.values.get("action_low", -1.0) or learner.action_high != spec.values.get(
        "action_high", 1.0
    ):
        raise ValueError("Learner and benchmark actuator bounds disagree")
    if pipeline.replay_capacity < learner.batch_size:
        raise ValueError("replay_capacity must be at least learner.batch_size")
    representation = {"mode": "frozen_base_vision"}
    requested_representation = plan.get("representation", {})
    if not isinstance(requested_representation, dict):
        raise ValueError("Representation parameters must be a JSON object")
    unknown_representation = set(requested_representation) - set(representation)
    if unknown_representation:
        raise ValueError(f"Unknown representation settings: {sorted(unknown_representation)}")
    representation.update(requested_representation)
    if representation["mode"] != "frozen_base_vision":
        raise ValueError("Policy Decorator requires representation.mode='frozen_base_vision'")
    max_episode_steps = int(spec.values["max_steps"])
    if spec.values.get("handoff_enabled") and spec.values.get("max_rl_steps_after_handoff", 0) > 0:
        max_episode_steps = min(max_episode_steps, int(spec.values["max_rl_steps_after_handoff"]))
    maximum_decisions = pipeline.num_episodes * math.ceil(max_episode_steps / learner.chunk_size)
    if pipeline.max_control_steps:
        # Every retained decision needs at least one real control step.
        maximum_decisions = min(maximum_decisions, pipeline.max_control_steps)
    warnings = [
        "Frozen pi0.5 vision features replace the official frozen Diffusion Policy encoder; this is a Base adaptation.",
        "Geometry gates are a shared benchmark adaptation, not human intervention.",
        "SAC reward_shift is applied once inside the learner; collector reward_shift is zero.",
        "Learning/exploration/training_frequency/UTD clocks count retained chunk decisions: "
        "from reset in global scope, after handoff in common_gate scope.",
        "The rollout budget counts every physical step, including the Base prefix; a shape probe takes no physical steps.",
    ]
    if learner.critic_action_mode == "clipped":
        warnings.append("Clipped Q actions deviate from the official unclipped base-plus-residual Q actions.")
    if maximum_decisions < learner.learning_starts:
        warnings.append("Even the optimistic eligible-decision upper bound cannot reach learning_starts.")
    if maximum_decisions < learner.progressive_exploration_steps:
        warnings.append(
            "Even the optimistic chunk budget cannot finish the progressive exploration clock; "
            "the original method clock is preserved, not silently shortened."
        )
    if maximum_decisions < learner.batch_size:
        warnings.append("Even the optimistic eligible-decision upper bound cannot fill one learner batch.")
    pipeline_values = dataclasses.asdict(pipeline)
    if pipeline.updates_per_episode:
        warnings.append(
            "Episode-based update budget overrides per-chunk UTD/training_frequency; "
            "learning_starts still counts retained chunks and updates occur only after collection ends."
        )
    else:
        # Preserve the saved/default contract of already-launched UTD versions.
        pipeline_values.pop("updates_per_episode")
    # Keep already-completed default UTD pipeline snapshots byte-compatible.
    for key in ("updates_per_chunk", "warmup_episodes", "defer_online_updates_until_episode_end"):
        if not pipeline_values[key]:
            pipeline_values.pop(key)
    if pipeline.updates_per_chunk:
        warnings.append(
            "Explicit UPC schedule overrides UTD/frequency/learning_starts; updates start at batch readiness, including Base-only warmup, with no post-warmup catchup."
        )
    implementation = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name in ("bench.py", "collector.py", "learner.py", "replay.py", "visual_adapter.py", "experiment.py")
        if (path := Path(__file__).with_name(name)).is_file()
    }
    return {
        "schema_version": 2,
        "method": "policy_decorator",
        "bench": spec.as_dict(),
        "pipeline": pipeline_values,
        "learner": dataclasses.asdict(learner),
        "representation": representation,
        "collection": collection_config(spec, plan.get("collection")),
        "learner_overrides": {
            key: {"reference": defaults[key], "effective": value}
            for key, value in requested_learner.items()
            if value != defaults[key]
        },
        "reward_discount_audit": {
            "source_bench_gamma": spec.values.get("discount_gamma"),
            "effective_gamma": learner.gamma,
            "effective_discount_mode": learner.discount_mode,
            "learner_reward_shift_per_chunk": learner.reward_shift,
            "collector_reward_shift": 0.0,
            "critic_action_mode": learner.critic_action_mode,
            "environment_actions": "clipped",
        },
        "readiness": {
            "optimistic_maximum_eligible_decisions": maximum_decisions,
            "can_possibly_reach_learning_starts": maximum_decisions >= learner.learning_starts,
            "actual_gate_occupancy_known": False,
        },
        "adaptation_notes": warnings,
        "notes": plan.get("notes", ""),
        "implementation_sha256": implementation,
        "validation_status": "Validation coverage: CPU interfaces; learning performance requires training and benchmark evaluation.",
    }


def _seed_adapter(adapter, seed: int) -> bool:
    """Use the Base's independent flow stream when available, plus a fallback."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    if hasattr(adapter, "set_seed"):
        adapter.set_seed(seed)
        return True
    return False


def evaluate_agent(
    agent: ResidualSACAgent,
    spec: bench.BenchSpec,
    adapter,
    *,
    episodes: int,
    seed: int,
    flow_seed: int,
    flow_seed_mode: str = "sequential_v1",
    env_factory=None,
    gate=None,
    gate_each_step: bool | None = None,
    env=None,
    on_record=None,
    collection: dict[str, Any] | None = None,
    evaluate_base: bool = True,
) -> dict[str, Any]:
    """Paired deterministic residual/Base evaluation with reset flow streams.

    The resolved bench snapshot is authoritative: its original args file is
    never reopened. This function owns and closes only environments it builds.
    Simulator seeding is checked with a real environment; supplied test
    environments exercise the evaluation control flow.
    """
    if agent.update_step <= 0:
        raise ValueError("Cannot evaluate an untrained checkpoint as a learned Policy Decorator residual")
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes <= 0:
        raise ValueError("Evaluation episodes must be a positive integer")
    for name, value in (("seed", seed), ("flow_seed", flow_seed)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"Evaluation {name} must be a nonnegative integer")
    if flow_seed_mode not in ("sequential_v1", "benchmark_v1"):
        raise ValueError("Unknown evaluation flow seed mode")
    eval_spec = dataclasses.replace(spec, values=spec.values | {"seed": seed, "seed_cycle_length": 0})
    args = _collection_args(eval_spec, collection)
    gate = bench.handoff_ready if gate is None else gate
    if gate_each_step is None:
        gate_each_step = bench.gate_checks_each_step(args)
    owns_env = env is None
    if env is None:
        env = (env_factory or bench.build_env)(eval_spec)
    paired = {}
    independent_flow_rng = False
    try:
        for policy_name in ("base", "residual") if evaluate_base else ("residual",):
            counters = RolloutCounters()
            evaluations = []
            for episode in range(episodes):
                if flow_seed_mode == "benchmark_v1":
                    sequence = np.random.SeedSequence([flow_seed, seed + episode])
                    episode_flow_seed = int(sequence.generate_state(1, dtype=np.uint64)[0]) % (2**63 - 1)
                else:
                    episode_flow_seed = flow_seed + episode
                independent_flow_rng = _seed_adapter(adapter, episode_flow_seed)
                result = collect_episode(
                    env=env,
                    adapter=adapter,
                    args=args,
                    episode_id=episode,
                    counters=counters,
                    gate=gate,
                    gate_each_step=gate_each_step,
                    choose_action=(
                        None
                        if policy_name == "base"
                        else lambda state, reference, _n: agent.select_action(state, reference)
                    ),
                    source=f"evaluation_{policy_name}",
                    discount_mode=agent.cfg.discount_mode,
                    gamma=agent.cfg.gamma,
                )
                record = result.record | {"policy": policy_name, "flow_seed": episode_flow_seed}
                evaluations.append(record)
                if on_record is not None:
                    on_record(record)
            paired[policy_name] = {
                "episodes": len(evaluations),
                "success_rate": float(np.mean([row["success"] for row in evaluations])),
                "records": evaluations,
            }
        return {
            "paired": evaluate_base,
            "environment_seed": seed,
            "flow_seed": flow_seed,
            "flow_seed_mode": flow_seed_mode,
            "independent_base_flow_rng": independent_flow_rng,
            "injected_environment": not owns_env,
            "base": paired.get("base"),
            "residual": paired["residual"],
            "success_rate_difference": paired["residual"]["success_rate"] - paired["base"]["success_rate"]
            if evaluate_base
            else None,
            "collection": collection_config(eval_spec, collection),
        }
    finally:
        if owns_env:
            env.close()


def run_experiment(
    spec: bench.BenchSpec,
    plan: dict[str, Any],
    *,
    output_dir: str | Path,
    device: str = "cuda",
    env=None,
    adapter=None,
    gate=None,
    gate_each_step: bool | None = None,
    asset_preflight: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train the isolated PD specialist, then perform a paired smoke evaluation.

    Injected env/adapter support CPU optimizer integration tests. Checkpoints
    store an evaluable policy and provenance; simulator/replay resume is not
    supported. An untrained actor is never evaluated as a learned residual.
    """
    preview = resolve_plan(spec, plan, state_dim=1)
    if asset_preflight is not None and not isinstance(asset_preflight, dict):
        raise ValueError("asset_preflight must be a dictionary or None")
    pipeline = PipelineConfig(**preview["pipeline"])
    out = Path(output_dir).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite experiment directory: {out}")
    if pipeline.require_cuda and (not str(device).startswith("cuda") or not torch.cuda.is_available()):
        raise RuntimeError("CUDA is unavailable. No robot-learning run was started.")
    torch.manual_seed(pipeline.seed)
    np.random.seed(pipeline.seed)
    rng = np.random.default_rng(pipeline.seed)
    args = _collection_args(spec, preview["collection"])
    owns_env = env is None
    injected_adapter = adapter is not None
    base_asset_identity = None
    if adapter is None:
        from baselines.policy_decorator.task import fingerprint_base_assets
        from baselines.policy_decorator.visual_adapter import build_visual_adapter

        # Hash the full frozen assets before loading them. A relocated path is
        # acceptable only when its contents match this saved identity at eval.
        base_asset_identity = fingerprint_base_assets(spec)
        adapter = build_visual_adapter(spec, device=device)
    if env is None:
        env = bench.build_env(spec)
    gate = bench.handoff_ready if gate is None else gate
    if gate_each_step is None:
        gate_each_step = bench.gate_checks_each_step(args)
    try:
        # This infer/reset is a shape check, not an interaction/exploration step.
        probe = adapter.infer_reference(env.reset(episode_idx=0))
        state = np.asarray(adapter.build_rl_state(probe.pooled_embedding, probe.raw_proprio_state), dtype=np.float32)
        if state.ndim != 1 or state.size == 0 or not np.isfinite(state).all():
            raise ValueError("Frozen visual adapter must supply a finite nonempty one-dimensional state")
        action = np.asarray(probe.reference_action)
        required_shape = (int(spec.values["chunk_size"]), int(spec.values["action_dim"]))
        if action.ndim != 2 or action.shape[0] < required_shape[0] or action.shape[1] < required_shape[1]:
            raise ValueError("Base reference action cannot supply the benchmark action chunk")
        if not np.isfinite(action[: required_shape[0], : required_shape[1]]).all():
            raise ValueError("Base reference action must be finite")
        resolved = resolve_plan(spec, plan, state_dim=int(state.size))
        cfg = ResidualSACConfig(**resolved["learner"])
        torch.manual_seed(pipeline.seed)
        agent = ResidualSACAgent(cfg, device=device)
        independent_flow_rng = _seed_adapter(adapter, pipeline.seed)
        resolved["runtime"] = {
            "torch": str(torch.__version__),
            "torch_cuda": torch.version.cuda,
            "device": str(device),
            "injected_environment": not owns_env,
            "injected_adapter": injected_adapter,
            "base_asset_identity_verified": base_asset_identity is not None,
            "independent_base_flow_rng": independent_flow_rng,
            "probe_state_dim": int(state.size),
            "probe_state_dtype": str(state.dtype),
            "probe_state_abs_max": float(np.abs(state).max()),
        }
        resolved["representation_contract"] = getattr(adapter, "representation_spec", None)
        resolved["base_asset_identity"] = base_asset_identity
        resolved["task_preflight"] = asset_preflight
        buffer = ReplayBuffer(
            pipeline.replay_capacity,
            cfg.state_dim,
            cfg.action_dim,
            cfg.chunk_size,
            seed=pipeline.seed,
            sample_strategy="uniform",
        )
        out.mkdir(parents=True)
        (out / "checkpoints").mkdir()
        if asset_preflight is not None:
            (out / "task_preflight.json").write_text(json.dumps(asset_preflight, indent=2, ensure_ascii=False) + "\n")
        (out / "resolved_config.json").write_text(json.dumps(resolved, indent=2, ensure_ascii=False) + "\n")
        (out / "requested_config.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
        counters = RolloutCounters()
        records = []
        pending_data = 0
        fractional_updates = 0.0
        latest_metrics = {}

        def append_log(name, record):
            with (out / name).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        def checkpoint(name):
            payload = agent.state_dict()
            payload.update(
                {
                    "experiment_method": "policy_decorator",
                    "resolved_config": resolved,
                    "collection_counters": dataclasses.asdict(counters),
                    "resume_supported": False,
                }
            )
            torch.save(payload, out / "checkpoints" / name)

        def learn(transition):
            nonlocal pending_data, fractional_updates, latest_metrics
            buffer.add(transition)
            if pipeline.updates_per_episode:
                return
            if pipeline.updates_per_chunk:
                if buffer.size < cfg.batch_size:
                    return
                for _ in range(pipeline.updates_per_chunk):
                    latest_metrics = agent.update(buffer.sample(cfg.batch_size).to_torch(device))
                append_log(
                    "learner_metrics.jsonl",
                    {
                        "control_steps": counters.control_steps,
                        "eligible_decisions": counters.eligible_decisions,
                        "updates": agent.update_step,
                        "replay_size": buffer.size,
                        "update_schedule": "per_chunk_utc",
                        **latest_metrics,
                    },
                )
                return
            pending_data += 1
            if pending_data < cfg.training_frequency:
                return
            collected = pending_data
            pending_data = 0
            if buffer.size < cfg.batch_size or counters.eligible_decisions < cfg.learning_starts:
                return
            fractional_updates += collected * cfg.utd
            updates = int(fractional_updates)
            fractional_updates -= updates
            for _ in range(updates):
                latest_metrics = agent.update(buffer.sample(cfg.batch_size).to_torch(device))
            if updates:
                append_log(
                    "learner_metrics.jsonl",
                    {
                        "control_steps": counters.control_steps,
                        "eligible_decisions": counters.eligible_decisions,
                        "updates": agent.update_step,
                        **latest_metrics,
                    },
                )

        def choose_pd(state, reference, decision):
            return agent.collect_action(
                state,
                reference,
                decision_steps=decision,
                learning_started=agent.update_step > 0,
                rng=rng,
            )

        for episode in range(pipeline.num_episodes):
            if pipeline.max_control_steps and counters.control_steps >= pipeline.max_control_steps:
                break
            updates_before_episode = agent.update_step
            warmup = episode < pipeline.warmup_episodes
            deferred = pipeline.defer_online_updates_until_episode_end and not warmup
            result = collect_episode(
                env=env,
                adapter=adapter,
                args=args,
                episode_id=episode,
                counters=counters,
                gate=gate,
                gate_each_step=gate_each_step,
                choose_action=None if warmup else choose_pd,
                on_transition=None if deferred else learn,
                control_budget=pipeline.max_control_steps,
                source="policy_decorator",
                discount_mode=cfg.discount_mode,
                gamma=cfg.gamma,
                warmup=warmup,
            )
            if deferred:
                for transition in result.transitions:
                    learn(transition)
            buffer.label_episode_outcome(episode, success=result.record["success"])
            if (
                pipeline.updates_per_episode
                and buffer.size >= cfg.batch_size
                and counters.eligible_decisions >= cfg.learning_starts
            ):
                for _ in range(pipeline.updates_per_episode):
                    latest_metrics = agent.update(buffer.sample(cfg.batch_size).to_torch(device))
                append_log(
                    "learner_metrics.jsonl",
                    {
                        "episode": episode,
                        "control_steps": counters.control_steps,
                        "eligible_decisions": counters.eligible_decisions,
                        "updates": agent.update_step,
                        "update_schedule": "per_episode",
                        "episode_updates": agent.update_step - updates_before_episode,
                        **latest_metrics,
                    },
                )
            record = result.record | {
                "phase": "warmup" if warmup else "online",
                "updates": agent.update_step,
                "replay_size": buffer.size,
                "learner": latest_metrics,
            }
            if pipeline.updates_per_chunk:
                record.update(
                    update_schedule="per_chunk_utc",
                    episode_updates=agent.update_step - updates_before_episode,
                    defer_online_updates_until_episode_end=deferred,
                )
            if pipeline.updates_per_episode:
                record.update(update_schedule="per_episode", episode_updates=agent.update_step - updates_before_episode)
            records.append(record)
            append_log("episode_metrics.jsonl", record)
            if should_save_episode(
                episode + 1, pipeline.checkpoint_mode, pipeline.checkpoint_episodes, pipeline.checkpoint_every_episodes
            ):
                checkpoint(f"residual_ep{episode + 1:05d}.pt")
        if pipeline.checkpoint_mode != "evaluation":
            checkpoint("residual_final.pt")
        summary = {
            "schema_version": 2,
            "status": "trained" if agent.update_step else "collected_no_updates",
            "method": "policy_decorator",
            "episodes": len(records),
            "updates": agent.update_step,
            "counters": dataclasses.asdict(counters),
            "records": records,
            "performance_verified": False,
            "readiness": {
                "learning_starts_reached": counters.eligible_decisions >= cfg.learning_starts,
                "decisions_until_learning_starts": max(cfg.learning_starts - counters.eligible_decisions, 0),
                "replay_batch_available": buffer.size >= cfg.batch_size,
                "pending_training_decisions": pending_data,
                "fractional_update_credit": fractional_updates,
                "actual_optimizer_updates": agent.update_step,
            },
        }
        if pipeline.eval_episodes and agent.update_step:
            # Keep the resolved snapshot authoritative even if source args were
            # moved or edited while training. Rebuild the real env for its seed.
            if owns_env:
                env.close()
                env = None
            summary["smoke_evaluation"] = evaluate_agent(
                agent,
                spec,
                adapter,
                episodes=pipeline.eval_episodes,
                seed=pipeline.eval_seed,
                flow_seed=pipeline.eval_flow_seed,
                env=env,
                gate=gate,
                gate_each_step=gate_each_step,
                on_record=lambda record: append_log("evaluation.jsonl", record),
                collection=resolved["collection"],
            )
        else:
            summary["smoke_evaluation"] = {
                "skipped": True,
                "reason": "untrained_checkpoint" if not agent.update_step else "disabled",
            }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        return summary
    finally:
        if owns_env and env is not None:
            env.close()
