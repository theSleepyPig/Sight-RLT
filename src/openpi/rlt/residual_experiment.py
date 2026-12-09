"""Method-specific residual experiments on the existing frozen-Base benchmark.

This is an additive runner. It imports environment/gate/adapter contracts, never
the TD3 optimization recipe. All parameter overrides and original benchmark
arguments are saved before training. GPU/physics learning quality is a separate
validation step from the CPU integration tests.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from openpi.rlt import residual_bench
from openpi.rlt.replay_buffer import ChunkReplayBuffer
from openpi.rlt.residual_rollout import RolloutCounters
from openpi.rlt.residual_rollout import collect_episode
from openpi.rlt.residual_sac import ResidualSACAgent
from openpi.rlt.residual_sac import ResidualSACConfig


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0
    num_episodes: int | None = None
    max_control_steps: int = 0
    replay_capacity: int = 100_000
    checkpoint_every_episodes: int = 20
    eval_episodes: int = 10
    eval_seed: int = 1007
    # These checks concern the new method, not legacy warmup/BC settings.
    require_cuda: bool = True

    def __post_init__(self):
        for name in ("seed", "max_control_steps", "checkpoint_every_episodes", "eval_episodes", "eval_seed"):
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


def _checked_dataclass(cls, values):
    known = {field.name for field in dataclasses.fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} parameters: {sorted(unknown)}")
    return cls(**values)


def resolve_plan(spec: residual_bench.BenchSpec, plan: dict[str, Any], *, state_dim: int) -> dict[str, Any]:
    """Resolve every default; reject misspelled or silently ignored parameters."""
    unknown = set(plan) - {"method", "learner", "pipeline", "pld", "representation", "notes"}
    if unknown:
        raise ValueError(f"Unknown experiment sections: {sorted(unknown)}")
    method = plan.get("method", "policy_decorator")
    if method not in ("policy_decorator", "pld"):
        raise ValueError("method must be policy_decorator or pld")
    pipeline = _checked_dataclass(PipelineConfig, plan.get("pipeline", {}))
    if method == "pld" and "replay_capacity" not in plan.get("pipeline", {}):
        pipeline = dataclasses.replace(pipeline, replay_capacity=250_000)
    if pipeline.num_episodes is None:
        pipeline = dataclasses.replace(pipeline, num_episodes=int(spec.values.get("num_episodes", 500)))
    dimensions = {"state_dim": state_dim, "action_dim": int(spec.values["action_dim"]),
                  "chunk_size": int(spec.values["chunk_size"])}
    if set(plan.get("learner", {})) & set(dimensions):
        raise ValueError("Learner dimensions are inferred from the benchmark and frozen adapter.")
    pld_config = None
    if method == "pld":
        from openpi.rlt.pld import PLDConfig
        from openpi.rlt.pld import make_pld_sac_config

        pld_config = _checked_dataclass(PLDConfig, plan.get("pld", {}))
        learner = make_pld_sac_config(**dimensions, config=pld_config)
        # Keep the offline and online objectives on the same reward, discount
        # and architecture. Published PLD fields have one configuration owner.
        operational_overrides = {
            "training_frequency", "utd", "log_std_min", "log_std_max",
            "backup_entropy", "target_action_samples",
        }
        conflicting = [
            key for key, value in plan.get("learner", {}).items()
            if key not in operational_overrides and getattr(learner, key, object()) != value
        ]
        if conflicting:
            raise ValueError(
                "PLD learner overrides conflict with its declared recipe; configure the pld section instead: "
                + ", ".join(sorted(conflicting))
            )
        offline_count = learner.batch_size * pld_config.offline_fraction
        if not math.isclose(offline_count, round(offline_count), abs_tol=1e-9):
            raise ValueError("PLD batch_size must admit the exact offline_fraction")
    else:
        if plan.get("pld"):
            raise ValueError("PLD settings cannot be supplied to Policy Decorator.")
        learner = ResidualSACConfig(**dimensions)
    # Existing replay stores actuator-space actions, so Q uses that same domain.
    # Keep method reward/discount defaults unless explicitly overridden.
    learner_values = dataclasses.asdict(learner) | {"critic_action_mode": "clipped"} | plan.get("learner", {})
    learner = _checked_dataclass(ResidualSACConfig, learner_values)
    if learner.critic_action_mode != "clipped":
        raise ValueError("This shared replay runner requires critic_action_mode='clipped'.")
    if learner.action_low != spec.values.get("action_low", -1.0) or learner.action_high != spec.values.get("action_high", 1.0):
        raise ValueError("Learner and benchmark actuator bounds disagree.")
    representation = {
        "mode": "frozen_image" if method == "pld" else "base_features",
        "feature_token_limit": 0,
        "image_encoder_name": "resnet10" if method == "pld" else "",
        "image_encoder_source": "",
        "rl_state_norm_path": None,
    }
    unknown_representation = set(plan.get("representation", {})) - set(representation)
    if unknown_representation:
        raise ValueError(f"Unknown representation settings: {sorted(unknown_representation)}")
    representation.update(plan.get("representation", {}))
    if representation["mode"] == "base_features" and (
        representation["image_encoder_name"] or representation["image_encoder_source"]
    ):
        raise ValueError("base_features cannot also select an independent image encoder")
    if method == "pld" and (
        representation["mode"] != "frozen_image" or representation["image_encoder_name"] != "resnet10"
    ):
        raise ValueError("This PLD implementation declares a frozen pretrained ResNet10 adapter.")
    if representation["mode"] not in ("base_features", "frozen_image"):
        raise ValueError("Unsupported representation mode.")
    if representation["feature_token_limit"] < 0:
        raise ValueError("feature_token_limit must be nonnegative")
    total_possible_decisions = pipeline.num_episodes * math.ceil(spec.values["max_steps"] / dimensions["chunk_size"])
    warnings = []
    if method == "policy_decorator" and total_possible_decisions < learner.learning_starts:
        warnings.append("Even ungated maximum rollout length cannot reach learning_starts; use a declared development override.")
    warnings.extend([
        "Geometry gates are shared benchmark adapters, not human intervention.",
        "Q uses clipped actuator actions; official PD uses unclipped sums before ClipAction.",
        "SAC reward_shift is applied only inside the learner; collector never adds it again.",
        "Curriculum/training_frequency/UTD count retained post-gate chunk decisions, not Base forward calls.",
        "This PLD adaptation uses a frozen visual encoder and an auxiliary Cal-QL actor."
        if method == "pld" else
        "PD uses the selected frozen pi0.5 feature adapter in place of the official frozen Diffusion Policy encoder.",
    ])
    implementation_files = ["residual_bench.py", "residual_rollout.py", "residual_sac.py", "residual_experiment.py"]
    if method == "pld":
        implementation_files.append("pld.py")
    implementation = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in implementation_files
    }
    return {
        "schema_version": 1, "method": method, "bench": spec.as_dict(),
        "pipeline": dataclasses.asdict(pipeline), "learner": dataclasses.asdict(learner),
        "representation": representation, "pld": dataclasses.asdict(pld_config) if pld_config else None,
        "reward_discount_audit": {
            "source_bench_gamma": spec.values.get("discount_gamma"),
            "effective_gamma": learner.gamma,
            "effective_discount_mode": learner.discount_mode,
            "learner_reward_shift_per_chunk": learner.reward_shift,
            "collector_reward_shift": 0.0,
        },
        "adaptation_notes": warnings, "notes": plan.get("notes", ""),
        "implementation_sha256": implementation,
        "validation_status": "Validation coverage: CPU interfaces; learning performance requires training and benchmark evaluation.",
    }


def run_experiment(
    spec: residual_bench.BenchSpec,
    plan: dict[str, Any],
    *,
    output_dir: str | Path,
    device: str = "cuda",
    env=None,
    adapter=None,
    gate=None,
    gate_each_step: bool | None = None,
) -> dict[str, Any]:
    """Run PD or the PLD specialist stages, followed by a matched smoke eval.

    Injected env/adapter permit a real CPU optimizer/replay integration test.
    Exact simulator resumption is deliberately unsupported: checkpoints are
    evaluable policies and carry full provenance, not resumable replay snapshots.
    """
    preview = resolve_plan(spec, plan, state_dim=1)
    pipeline = PipelineConfig(**preview["pipeline"])
    if pipeline.require_cuda and (not str(device).startswith("cuda") or not torch.cuda.is_available()):
        raise RuntimeError("CUDA is unavailable. Dry-run/CPU tests remain usable; no robot-learning run was started.")
    if preview["method"] == "pld":
        from openpi.rlt.pld import PLDConfig

        PLDConfig(**preview["pld"]).validate_for_run()
    out = Path(output_dir).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite experiment directory: {out}")
    torch.manual_seed(pipeline.seed)
    np.random.seed(pipeline.seed)
    rng = np.random.default_rng(pipeline.seed)
    args = spec.to_common_args()
    representation = preview["representation"]
    owns_env = env is None
    if adapter is None:
        adapter = residual_bench.build_adapter(
            spec, representation=representation["mode"], device=device,
            feature_token_limit=representation["feature_token_limit"],
            image_encoder_name=representation["image_encoder_name"],
            image_encoder_source=representation["image_encoder_source"],
            rl_state_norm_path=representation["rl_state_norm_path"],
        )
    if env is None:
        env = residual_bench.build_env(spec)
    gate = residual_bench.handoff_ready if gate is None else gate
    if gate_each_step is None:
        gate_each_step = residual_bench.gate_checks_each_step(args)
    try:
        # No physical step, no exploration decision, no replay insertion.
        probe = adapter.infer_reference(env.reset(episode_idx=0))
        state = adapter.build_rl_state(probe.pooled_embedding, probe.raw_proprio_state)
        resolved = resolve_plan(spec, plan, state_dim=int(state.size))
        encoder_source = Path(representation["image_encoder_source"]).expanduser()
        resolved["image_encoder_file_sha256"] = (
            hashlib.sha256(encoder_source.read_bytes()).hexdigest()
            if representation["image_encoder_source"] and encoder_source.is_file() else None
        )
        resolved["runtime"] = {"torch": str(torch.__version__), "torch_cuda": torch.version.cuda, "device": device}
        cfg = ResidualSACConfig(**resolved["learner"])
        torch.manual_seed(pipeline.seed)
        agent = ResidualSACAgent(cfg, device=device)
        buffer = ChunkReplayBuffer(
            pipeline.replay_capacity, cfg.state_dim, cfg.action_dim, cfg.chunk_size,
            seed=pipeline.seed, sample_strategy="uniform",
        )
        out.mkdir(parents=True)
        (out / "checkpoints").mkdir()
        (out / "resolved_config.json").write_text(json.dumps(resolved, indent=2, ensure_ascii=False) + "\n")
        (out / "requested_config.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
        counters = RolloutCounters()
        records = []
        pending_data = 0
        fractional_updates = 0.0
        latest_metrics = {}
        pld_config = None
        success_replay = None
        initialized = False
        warmup_done = 0
        if resolved["method"] == "pld":
            from openpi.rlt.pld import PLDConfig
            from openpi.rlt.pld import SuccessReplay

            pld_config = PLDConfig(**resolved["pld"])
            success_replay = SuccessReplay(required_successes=pld_config.successful_base_episodes, seed=pipeline.seed)

        def append_log(name, record):
            with (out / name).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        def checkpoint(name):
            payload = agent.state_dict()
            payload.update({"experiment_method": resolved["method"], "resolved_config": resolved,
                            "collection_counters": dataclasses.asdict(counters), "resume_supported": False})
            if hasattr(adapter, "rl_state_norm_payload"):
                payload["rl_state_norm"] = adapter.rl_state_norm_payload
            torch.save(payload, out / "checkpoints" / name)

        def learn(transition):
            nonlocal pending_data, fractional_updates, latest_metrics
            buffer.add(transition)
            pending_data += 1
            if pending_data < cfg.training_frequency:
                return
            collected = pending_data
            pending_data = 0
            if buffer.size < cfg.batch_size:
                return
            if resolved["method"] == "policy_decorator" and counters.eligible_decisions < cfg.learning_starts:
                return
            fractional_updates += collected * cfg.utd
            updates = int(fractional_updates)
            fractional_updates -= updates
            for _ in range(updates):
                if success_replay is None:
                    batch = buffer.sample(cfg.batch_size).to_torch(device)
                else:
                    batch = success_replay.sample_mixed(
                        buffer, cfg.batch_size, device=device, offline_fraction=pld_config.offline_fraction
                    )
                latest_metrics = agent.update(batch)
            if updates:
                append_log("learner_metrics.jsonl", {"control_steps": counters.control_steps,
                                                     "updates": agent.update_step, **latest_metrics})

        def choose_pd(state, reference, decision):
            return agent.collect_action(
                state, reference, decision_steps=decision,
                learning_started=(agent.update_step > 0), rng=rng,
            )

        def choose_pld(state, reference, _decision):
            return agent.select_action(state, reference, exploration=True)

        for episode in range(pipeline.num_episodes):
            if pipeline.max_control_steps and counters.control_steps >= pipeline.max_control_steps:
                break
            probing = 0
            warmup = False
            chooser = choose_pd
            on_transition = learn
            source = "policy_decorator"
            phase = "online"
            if pld_config is not None:
                if success_replay.successful_episodes < pld_config.successful_base_episodes:
                    phase, source, chooser, on_transition = "base_success_collection", "base", None, None
                else:
                    if not initialized:
                        from openpi.rlt.pld import pretrain_and_transfer

                        pretrain_metrics = pretrain_and_transfer(
                            agent, success_replay, pld_config,
                            callback=lambda step, row: append_log("calql_metrics.jsonl", {"step": step, **row}),
                        )
                        append_log("stage_events.jsonl", {"phase": "critic_initialized", **pretrain_metrics})
                        initialized = True
                        checkpoint("pld_after_critic_init.pt")
                    if warmup_done < pld_config.warmup_episodes:
                        phase, source, chooser, warmup = "base_warmup", "base", None, True
                        warmup_done += 1
                    else:
                        source = "pld_specialist"
                        probing = int(rng.integers(0, pld_config.probing_max_steps + 1))
                        chooser = choose_pld
            result = collect_episode(
                env=env, adapter=adapter, args=args, episode_id=episode, counters=counters,
                gate=gate, gate_each_step=gate_each_step, choose_action=chooser, on_transition=on_transition,
                probing_steps=probing, control_budget=pipeline.max_control_steps, source=source, warmup=warmup,
                discount_mode=cfg.discount_mode, gamma=cfg.gamma,
            )
            buffer.label_episode_outcome(episode, success=result.record["success"])
            if phase == "base_success_collection":
                # A Base success before reaching a common gate is valid task
                # success, but supplies no training transition in that scope.
                accepted = bool(result.transitions) and success_replay.add_episode(
                    result.transitions, success=result.record["success"]
                )
                result.record["offline_episode_accepted"] = accepted
                result.record["success_without_eligible_transition"] = bool(
                    result.record["success"] and not result.transitions
                )
            record = result.record | {"phase": phase, "updates": agent.update_step,
                                      "replay_size": buffer.size, "learner": latest_metrics}
            if success_replay is not None:
                record["base_successes_collected"] = success_replay.successful_episodes
            append_log("episode_metrics.jsonl", record)
            records.append(record)
            if pipeline.checkpoint_every_episodes and (episode + 1) % pipeline.checkpoint_every_episodes == 0:
                checkpoint(f"residual_ep{episode + 1:05d}.pt")
        checkpoint("residual_final.pt")
        status = "trained" if agent.update_step else "collected_no_updates"
        if pld_config is not None and not initialized:
            status = "budget_exhausted_before_pld_initialization"
        elif pld_config is not None and not any(r["phase"] == "online" for r in records):
            status = "pld_warmup_only"
        summary = {
            "status": status, "method": resolved["method"], "episodes": len(records),
            "updates": agent.update_step, "counters": dataclasses.asdict(counters),
            "base_successes_collected": success_replay.successful_episodes if success_replay else None,
            "pld_warmup_episodes": warmup_done, "records": records,
            "performance_verified": False,
        }
        # This small evaluation is interface validation, not the final paper protocol.
        if pipeline.eval_episodes and status == "trained":
            eval_args = dataclasses.replace(args, seed=pipeline.eval_seed, seed_cycle_length=0)
            eval_counters = RolloutCounters()
            # Env.reset uses its construction seed. Rebuild for actual evaluation
            # so changing only eval_args does not falsely label train scenes as held-out.
            if owns_env:
                env.close()
                eval_spec = residual_bench.load_bench(
                    spec.source_path, rollout_scope=spec.rollout_scope,
                    overrides=spec.values | {"seed": pipeline.eval_seed, "seed_cycle_length": 0},
                )
                env = residual_bench.build_env(eval_spec)
            evaluations = []
            for episode in range(pipeline.eval_episodes):
                result = collect_episode(
                    env=env, adapter=adapter, args=eval_args, episode_id=episode, counters=eval_counters,
                    gate=gate, gate_each_step=gate_each_step,
                    choose_action=lambda state, reference, _n: agent.select_action(state, reference),
                    source="evaluation", discount_mode=cfg.discount_mode, gamma=cfg.gamma,
                )
                evaluations.append(result.record)
                append_log("evaluation.jsonl", result.record)
            summary["smoke_evaluation"] = {
                "episodes": len(evaluations), "success_rate": float(np.mean([r["success"] for r in evaluations])),
                "records": evaluations,
            }
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        return summary
    finally:
        if owns_env:
            env.close()
