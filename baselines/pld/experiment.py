"""Budgeted PLD specialist stages on the isolated shared visual benchmark.

The default H-step adaptation counts all collection and training in one budget.
V3 explicitly excludes initial Base collection while retaining total-cost logs.
The frozen successful-Base pool and Cal-QL initialization are distinct from
online replay. A warmup-only run is never reported as a trained specialist.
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

from openpi.rlt.checkpoint_schedule import should_save_episode, validate_schedule

from baselines.pld.core import PLDConfig
from baselines.pld.core import SuccessReplay
from baselines.pld.core import pretrain_and_transfer
from baselines.pld.learner import PLDAgent
from baselines.pld.learner import ResidualSACConfig
from baselines.pld.learner import build_agent
from baselines.policy_decorator import bench
from baselines.policy_decorator.collector import RolloutCounters
from baselines.policy_decorator.collector import collect_episode
from baselines.policy_decorator.experiment import _collection_args
from baselines.policy_decorator.experiment import collection_config
from baselines.policy_decorator.replay import ReplayBuffer


@dataclasses.dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0
    num_episodes: int | None = None
    max_control_steps: int = 0
    replay_capacity: int = 50_000
    checkpoint_mode: str = "evaluation"
    checkpoint_episodes: tuple[int, ...] = (440, 460, 480, 500)
    checkpoint_every_episodes: int = 20
    eval_episodes: int = 10
    eval_seed: int = 1007
    eval_flow_seed: int = 0
    require_cuda: bool = True
    exclude_base_collection_from_budget: bool = False
    restart_training_reset_after_collection: bool = False
    updates_per_chunk: int = 0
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
            "updates_per_chunk",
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
        if not isinstance(self.exclude_base_collection_from_budget, bool):
            raise ValueError("exclude_base_collection_from_budget must be a bool")
        if not isinstance(self.restart_training_reset_after_collection, bool):
            raise ValueError("restart_training_reset_after_collection must be a bool")
        if self.restart_training_reset_after_collection and not self.exclude_base_collection_from_budget:
            raise ValueError("Restarting training resets requires separate initial collection")
        if not isinstance(self.defer_online_updates_until_episode_end, bool):
            raise ValueError("defer_online_updates_until_episode_end must be a bool")
        if self.defer_online_updates_until_episode_end and not self.updates_per_chunk:
            raise ValueError("Deferred online replay requires explicit updates_per_chunk")
        for name in ("seed", "eval_seed", "eval_flow_seed"):
            if getattr(self, name) >= 2**32:
                raise ValueError(f"{name} must fit the NumPy seed range")


def _checked_dataclass(cls, values):
    if not isinstance(values, dict):
        raise ValueError(f"{cls.__name__} parameters must be a JSON object")
    unknown = set(values) - {field.name for field in dataclasses.fields(cls)}
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} parameters: {sorted(unknown)}")
    return cls(**values)


def resolve_plan(spec: bench.BenchSpec, plan: dict[str, Any], *, state_dim: int) -> dict[str, Any]:
    """Resolve the PLD recipe without loading an environment or asset."""
    from baselines.pld.visual_adapter import validate_representation

    if not isinstance(plan, dict):
        raise ValueError("Experiment plan must be a JSON object")
    unknown = set(plan) - {
        "method",
        "pld",
        "learner",
        "pipeline",
        "representation",
        "notes",
        "adaptation",
        "collection",
    }
    if unknown:
        raise ValueError(f"Unknown experiment sections: {sorted(unknown)}")
    if plan.get("method", "pld_specialist") != "pld_specialist":
        raise ValueError("This package implements only pld_specialist")
    adaptation = plan.get("adaptation")
    if adaptation not in (None, "pd_v23"):
        raise ValueError("Unknown PLD adaptation")
    pld = _checked_dataclass(PLDConfig, plan.get("pld", {}))
    pld.validate_for_run()
    if pld.probing_max_steps != 0:
        raise ValueError(
            "Shared-takeover specialist requires probing_max_steps=0; delayed probing needs a separate protocol version"
        )
    pipeline = _checked_dataclass(PipelineConfig, plan.get("pipeline", {}))
    if pipeline.updates_per_chunk and adaptation != "pd_v23":
        raise ValueError("Per-chunk updates require the explicit PD numerical adaptation")
    if pipeline.num_episodes is None:
        pipeline = dataclasses.replace(pipeline, num_episodes=int(spec.values.get("num_episodes", 500)))
    for seed_name in ("eval_seed", "eval_flow_seed"):
        if getattr(pipeline, seed_name) + max(pipeline.eval_episodes - 1, 0) >= 2**32:
            raise ValueError(f"Evaluation {seed_name} sequence exceeds the seed range")
    cfg = pld.make_sac_config(state_dim, int(spec.values["action_dim"]), int(spec.values["chunk_size"]))
    requested = plan.get("learner", {})
    if not isinstance(requested, dict):
        raise ValueError("Learner parameters must be a JSON object")
    # V1 owns its learner recipe in `pld`; the explicit PD adaptation owns
    # its numerical recipe in `learner` and uses `pld` for stage/Cal-QL settings.
    optional = {"log_std_min", "log_std_max", "log_prob_correction"}
    if adaptation is None and set(requested) - optional:
        raise ValueError(
            "PLD learner overrides allow only log_std_min, log_std_max and log_prob_correction; use pld for recipe settings"
        )
    defaults = dataclasses.asdict(cfg)
    if adaptation == "pd_v23":
        if set(requested) & {"state_dim", "action_dim", "chunk_size"}:
            raise ValueError("Learner dimensions are inferred")
        cfg = ResidualSACConfig(state_dim=state_dim, action_dim=cfg.action_dim, chunk_size=cfg.chunk_size, **requested)
        if cfg.actor_input != "obs_base_action" or cfg.discount_mode != "per_chunk":
            raise ValueError("PD-matched PLD requires Base-action conditioning and per-chunk discount")
        if cfg.autotune or cfg.optimizer != "adam":
            raise ValueError("PD-matched PLD requires Adam and fixed entropy")
    else:
        cfg = dataclasses.replace(cfg, **requested)
    if cfg.action_low != spec.values.get("action_low", -1.0) or cfg.action_high != spec.values.get("action_high", 1.0):
        raise ValueError("Learner and benchmark actuator bounds disagree")
    if not math.isclose(pld.batch_size * pld.offline_fraction, round(pld.batch_size * pld.offline_fraction)):
        raise ValueError("batch_size must admit the exact offline_fraction")
    if (
        min(round(pld.batch_size * pld.offline_fraction), pld.batch_size - round(pld.batch_size * pld.offline_fraction))
        < 1
    ):
        raise ValueError("Mixed replay requires at least one offline and one online sample")
    representation = validate_representation(plan.get("representation", {}))
    expected_mode = "frozen_base_vision" if adaptation else "frozen_resnet10"
    if representation["mode"] != expected_mode:
        raise ValueError("PLD adaptation and visual representation disagree")
    if adaptation == "pd_v23" and pld.encoder_choice != "frozen_base_vision":
        raise ValueError("PD adaptation requires frozen Base vision")
    minimum_episodes = pld.successful_base_episodes + pld.warmup_episodes + 1
    if pipeline.exclude_base_collection_from_budget:
        minimum_episodes = pld.warmup_episodes + 1
    warnings = [
        "This PLD residual-specialist adaptation controls H-step action chunks.",
        "Encoder weights, freezing and image preprocessing follow the resolved representation configuration.",
        "The offline pool contains only complete autonomous Base successes after the shared gate; failed attempts still consume budget.",
        "All collection, Base prefixes, probing and warmup share one episode and physical-control-step budget.",
        "Base warmup executes Base actions while training residual SAC from fixed offline/online mixed replay.",
        "Cal-QL uses an auxiliary full-action actor; only critics are copied into the fresh residual learner.",
        "Probing is disabled in this shared-takeover specialist to preserve the common gate; recovery-data probing is a separate protocol.",
        "Residual scale and Cal-QL settings are specified in the resolved learner configuration.",
    ]
    if adaptation == "pd_v23":
        warnings = [
            "PD V23 numerical/visual recipe with PLD success pool, Cal-QL and balanced replay; not native PLD.",
            "All collection failures, warmup and online episodes share the 500-episode physical budget.",
            "PD update/exploration clocks begin after success-pool collection and count warmup plus online chunks.",
            "MC calibration includes the same per-chunk reward shift as the SAC target, exactly once.",
            "Cal-QL auxiliary full-action actor is discarded; only critics transfer; no probing or SFT.",
        ]
    if pipeline.updates_per_chunk:
        warnings[0] = (
            "Task-local PD numerical/visual recipe with PLD success pool, Cal-QL and balanced replay; not native PLD."
        )
        warnings.append(
            f"PD per-chunk schedule: {pipeline.updates_per_chunk} updates per eligible chunk once online replay "
            "reaches batch_size; training_frequency/learning_starts/UTD do not control this schedule. "
            "Warmup updates immediately; configured online deferral holds replay insertion and updates until episode end."
        )
    if pipeline.exclude_base_collection_from_budget:
        warnings = [w for w in warnings if "budget" not in w]
        warnings.append(
            "Initial successful-Base collection, including failed attempts, is recorded separately and excluded "
            "from episode/control-step budgets. Warmup plus online RL consume those budgets."
        )
    if pipeline.num_episodes < minimum_episodes:
        warnings.append(
            "Episode budget cannot reach an online residual episode even if every Base collection episode succeeds."
        )
    implementation = {}
    for package, names in (
        (Path(__file__).parent, ("core.py", "learner.py", "visual_adapter.py", "experiment.py")),
        (
            Path(__file__).parent.parent / "policy_decorator",
            ("bench.py", "collector.py", "learner.py", "replay.py", "task.py", "visual_adapter.py"),
        ),
    ):
        for name in names:
            path = package / name
            if path.is_file():
                implementation[f"{package.name}/{name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    pipeline_values = dataclasses.asdict(pipeline)
    # Preserve historical V1/V2 resolved recipes and checkpoint validation.
    if not pipeline.exclude_base_collection_from_budget:
        pipeline_values.pop("exclude_base_collection_from_budget")
    if not pipeline.restart_training_reset_after_collection:
        pipeline_values.pop("restart_training_reset_after_collection")
    # Omit new opt-in scheduling fields from all historical resolved recipes.
    if not pipeline.updates_per_chunk:
        pipeline_values.pop("updates_per_chunk")
        pipeline_values.pop("defer_online_updates_until_episode_end")
    return {
        "schema_version": 1,
        **({"adaptation": adaptation, "requested_learner": requested} if adaptation else {}),
        "method": "pld_specialist",
        **({"collection": collection_config(spec, plan["collection"])} if "collection" in plan else {}),
        "bench": spec.as_dict(),
        "pipeline": pipeline_values,
        "pld": dataclasses.asdict(pld),
        "learner": dataclasses.asdict(cfg),
        "representation": representation,
        "learner_overrides": {
            key: {"reference": defaults[key], "effective": value}
            for key, value in requested.items()
            if value != defaults[key]
        },
        "reward_discount_audit": {
            "source_bench_gamma": spec.values.get("discount_gamma"),
            "effective_gamma": cfg.gamma,
            "effective_discount_mode": cfg.discount_mode,
            "learner_reward_shift": cfg.reward_shift,
            "collector_reward_shift": 0.0,
            "critic_action_mode": cfg.critic_action_mode,
            "environment_actions": "clipped",
        },
        "readiness": {
            "minimum_episodes_before_one_online_episode": minimum_episodes,
            "can_possibly_reach_online_episode": pipeline.num_episodes >= minimum_episodes,
            "base_success_rate_known": False,
        },
        "adaptation_notes": warnings,
        "notes": plan.get("notes", ""),
        "implementation_sha256": implementation,
        "validation_status": "CPU interface tests do not establish simulator learning performance",
    }


def _seed_adapter(adapter, seed: int) -> bool:
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    if hasattr(adapter, "set_seed"):
        adapter.set_seed(seed)
        return True
    return False


def evaluate_agent(
    agent: PLDAgent,
    spec: bench.BenchSpec,
    adapter,
    *,
    episodes: int,
    seed: int,
    flow_seed: int,
    flow_seed_mode: str = "sequential_v1",
    online_updates: int | None = None,
    env_factory=None,
    gate=None,
    gate_each_step: bool | None = None,
    env=None,
    on_record=None,
    evaluate_base: bool = True,
) -> dict[str, Any]:
    """Pair Base with deterministic residual on identical reset/flow seeds."""
    if not isinstance(agent, PLDAgent):
        raise TypeError("PLD evaluation requires a PLDAgent with the isolated PLD method identity")
    actual_online = getattr(agent, "pld_online_updates", 0) if online_updates is None else online_updates
    if (
        not isinstance(actual_online, int)
        or isinstance(actual_online, bool)
        or actual_online <= 0
        or agent.update_step < actual_online
    ):
        raise ValueError(
            "Evaluation requires actual online-stage PLD updates; Cal-QL or Base warmup alone is insufficient"
        )
    if not isinstance(episodes, int) or isinstance(episodes, bool) or episodes <= 0:
        raise ValueError("Evaluation episodes must be a positive integer")
    for name, value in (("seed", seed), ("flow_seed", flow_seed)):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0 or value + episodes - 1 >= 2**32:
            raise ValueError(f"Evaluation {name} must have a valid nonnegative seed sequence")
    if flow_seed_mode not in ("sequential_v1", "benchmark_v1"):
        raise ValueError("Unknown evaluation flow_seed_mode")
    eval_spec = dataclasses.replace(spec, values=spec.values | {"seed": seed, "seed_cycle_length": 0})
    args = eval_spec.to_common_args()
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
            records = []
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
                    choose_action=None
                    if policy_name == "base"
                    else lambda state, reference, _n: agent.select_action(state, reference),
                    source=f"evaluation_{policy_name}",
                    discount_mode=agent.cfg.discount_mode,
                    gamma=agent.cfg.gamma,
                )
                record = result.record | {"policy": policy_name, "flow_seed": episode_flow_seed}
                records.append(record)
                if on_record is not None:
                    on_record(record)
            paired[policy_name] = {
                "episodes": len(records),
                "success_rate": float(np.mean([row["success"] for row in records])),
                "records": records,
            }
        return {
            "paired": evaluate_base,
            "evaluate_base": evaluate_base,
            "environment_seed": seed,
            "flow_seed": flow_seed,
            "flow_seed_mode": flow_seed_mode,
            "independent_base_flow_rng": independent_flow_rng,
            "injected_environment": not owns_env,
            "base": paired.get("base", {"episodes": 0, "success_rate": None, "records": [], "skipped": True}),
            "residual": paired["residual"],
            "success_rate_difference": (paired["residual"]["success_rate"] - paired["base"]["success_rate"])
            if evaluate_base
            else None,
        }
    finally:
        if owns_env:
            env.close()


def _finite_metrics(metrics: dict[str, Any]) -> None:
    for key, value in metrics.items():
        if isinstance(value, int | float | np.number) and not math.isfinite(float(value)):
            raise FloatingPointError(f"Non-finite learner metric: {key}")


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
    """Collect successes, initialize critics, learn during Base warmup, then RL.

    The output directory is never overwritten. Evaluation checkpoints embed
    the resolved task and full asset identities; simulator/replay resume is not
    implemented. An injected adapter/environment is an explicit CPU test seam.
    """
    preview = resolve_plan(spec, plan, state_dim=1)
    if asset_preflight is not None and not isinstance(asset_preflight, dict):
        raise ValueError("asset_preflight must be a dictionary or None")
    pipeline = PipelineConfig(**preview["pipeline"])
    pld = PLDConfig(**preview["pld"])
    out = Path(output_dir).expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite experiment directory: {out}")
    out.mkdir(parents=True)
    (out / "checkpoints").mkdir()

    def save_json(name, value):
        (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

    def append_log(name, record):
        with (out / name).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    preview["task_preflight"] = asset_preflight
    preview["runtime_pending"] = True
    save_json("requested_config.json", plan)
    save_json("resolved_config.json", preview)
    if asset_preflight is not None:
        save_json("task_preflight.json", asset_preflight)
    counters = RolloutCounters()
    stage = {
        "critic_initialized": False,
        "warmup_episodes": 0,
        "online_episodes": 0,
        "online_updates": 0,
        "warmup_updates": 0,
        "calql_updates": 0,
        "successful_base_episodes": 0,
        "base_collection_episodes": 0,
        "offline_transitions": 0,
        "online_transitions": 0,
        "residual_enabled_decisions": 0,
    }
    if pipeline.exclude_base_collection_from_budget:
        stage["base_collection_control_steps"] = 0
    owns_env = env is None
    injected_adapter = adapter is not None
    phase = "runtime_initialization"
    inference_calls = {}
    records = []
    agent = None
    try:
        if pipeline.require_cuda and (not str(device).startswith("cuda") or not torch.cuda.is_available()):
            raise RuntimeError("CUDA is unavailable. No robot-learning rollout was started.")
        torch.manual_seed(pipeline.seed)
        np.random.seed(pipeline.seed)
        rng = np.random.default_rng(pipeline.seed)
        base_identity = encoder_identity = None
        if adapter is None:
            from baselines.pld.visual_adapter import build_visual_adapter
            from baselines.pld.visual_adapter import fingerprint_encoder
            from baselines.policy_decorator.task import fingerprint_base_assets

            base_identity = fingerprint_base_assets(spec)
            encoder_identity = fingerprint_encoder(preview["representation"])
            # Persist identities before constructing potentially large runtime assets.
            preview.update(base_asset_identity=base_identity, encoder_identity=encoder_identity)
            save_json("resolved_config.json", preview)
            adapter = build_visual_adapter(spec, preview["representation"], device=device)

        class CountedAdapter:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def __getattr__(self, name):
                return getattr(self.wrapped, name)

            def infer_reference(self, *args, **kwargs):
                inference_calls[phase] = inference_calls.get(phase, 0) + 1
                return self.wrapped.infer_reference(*args, **kwargs)

        adapter = CountedAdapter(adapter)
        if env is None:
            env = bench.build_env(spec)
        args = _collection_args(spec, preview.get("collection"))
        gate = bench.handoff_ready if gate is None else gate
        if gate_each_step is None:
            gate_each_step = bench.gate_checks_each_step(args)
        probe = adapter.infer_reference(env.reset(episode_idx=0))
        state = np.asarray(adapter.build_rl_state(probe.pooled_embedding, probe.raw_proprio_state), dtype=np.float32)
        if state.ndim != 1 or state.size == 0 or not np.isfinite(state).all():
            raise ValueError("Visual adapter must supply a finite nonempty one-dimensional state")
        action = np.asarray(probe.reference_action)
        h, a = int(spec.values["chunk_size"]), int(spec.values["action_dim"])
        if action.ndim != 2 or action.shape[0] < h or action.shape[1] < a or not np.isfinite(action[:h, :a]).all():
            raise ValueError("Base reference action cannot supply the finite benchmark action chunk")
        resolved = resolve_plan(spec, plan, state_dim=int(state.size))
        cfg = ResidualSACConfig(**resolved["learner"])
        torch.manual_seed(pipeline.seed)
        agent = build_agent(cfg, adaptation=resolved.get("adaptation"), device=device)
        agent.pld_online_updates = 0
        resolved.update(
            representation_contract=getattr(adapter, "representation_spec", None),
            base_asset_identity=base_identity,
            encoder_identity=encoder_identity,
            task_preflight=asset_preflight,
            runtime={
                "torch": str(torch.__version__),
                "torch_cuda": torch.version.cuda,
                "device": str(device),
                "injected_environment": not owns_env,
                "injected_adapter": injected_adapter,
                "base_asset_identity_verified": base_identity is not None,
                "encoder_identity_verified": encoder_identity is not None,
                "independent_base_flow_rng": _seed_adapter(adapter, pipeline.seed),
                "probe_state_dim": int(state.size),
                "shape_probe_physical_steps": 0,
            },
        )
        save_json("resolved_config.json", resolved)
        buffer = ReplayBuffer(
            pipeline.replay_capacity, cfg.state_dim, cfg.action_dim, cfg.chunk_size, seed=pipeline.seed
        )
        success_pool = SuccessReplay(
            required_successes=pld.successful_base_episodes, seed=pipeline.seed, reward_shift=cfg.reward_shift
        )
        latest_metrics = {}

        def checkpoint(name):
            payload = agent.state_dict()
            payload.update(
                experiment_method="pld_specialist",
                resolved_config=resolved,
                collection_counters=dataclasses.asdict(counters),
                pld_stage_counters=stage.copy(),
                base_inference_calls_by_phase=inference_calls.copy(),
                resume_supported=False,
            )
            torch.save(payload, out / "checkpoints" / name)

        pending_data = 0
        fractional_updates = 0.0
        pd_matched = resolved.get("adaptation") == "pd_v23"
        collection_decisions = 0

        def learn(transition):
            nonlocal latest_metrics, pending_data, fractional_updates
            buffer.add(transition)
            stage["online_transitions"] += 1
            updates = 1
            if pipeline.updates_per_chunk:
                if buffer.size < cfg.batch_size:
                    return
                updates = pipeline.updates_per_chunk
            elif pd_matched:
                pending_data += 1
                if pending_data < cfg.training_frequency:
                    return
                collected, pending_data = pending_data, 0
                if buffer.size < cfg.batch_size or stage["online_transitions"] < cfg.learning_starts:
                    return
                fractional_updates += collected * cfg.utd
                updates = int(fractional_updates)
                fractional_updates -= updates
            for _ in range(updates):
                batch = success_pool.sample_mixed(
                    buffer, cfg.batch_size, device=device, offline_fraction=pld.offline_fraction
                )
                latest_metrics = agent.update(batch)
                _finite_metrics(latest_metrics)
                count_name = "warmup_updates" if phase == "base_warmup" else "online_updates"
                stage[count_name] += 1
                agent.pld_online_updates = stage["online_updates"]
            if updates:
                append_log(
                    "learner_metrics.jsonl",
                    {
                        "phase": phase,
                        "control_steps": counters.control_steps,
                        "updates": agent.update_step,
                        "online_updates": stage["online_updates"],
                        "warmup_updates": stage["warmup_updates"],
                        "learner_decisions": stage["online_transitions"],
                        **latest_metrics,
                    },
                )

        def choose_pld(state, reference, decision):
            # collect_episode increments the physical decision count before calling;
            # the PD adaptation's separate clock excludes offline collection.
            return agent.collect_action(
                state,
                reference,
                decision_steps=(
                    decision - collection_decisions
                    if pipeline.updates_per_chunk
                    else stage["online_transitions"] + 1
                    if pd_matched
                    else decision
                ),
                learning_started=agent.update_step > 0 if pd_matched else True,
                rng=rng,
            )

        def calql_callback(step, metrics):
            _finite_metrics(metrics)
            stage["calql_updates"] = step
            append_log("calql_metrics.jsonl", {"step": step, **metrics})

        def budget_progress():
            if pipeline.exclude_base_collection_from_budget:
                return (
                    stage["warmup_episodes"] + stage["online_episodes"],
                    counters.control_steps - stage["base_collection_control_steps"],
                )
            return len(records), counters.control_steps

        while budget_progress()[0] < pipeline.num_episodes:
            episode = len(records)
            updates_before_episode = agent.update_step
            if pipeline.max_control_steps and budget_progress()[1] >= pipeline.max_control_steps:
                break
            if not stage["critic_initialized"]:
                phase, source, chooser, on_transition = "base_success_collection", "pld_base", None, None
            elif stage["warmup_episodes"] < pld.warmup_episodes:
                phase, source, chooser, on_transition = "base_warmup", "pld_base", None, learn
            else:
                phase, source, chooser, on_transition = "online", "pld_specialist", choose_pld, learn
            control_budget = pipeline.max_control_steps
            if pipeline.exclude_base_collection_from_budget:
                control_budget = (
                    0
                    if phase == "base_success_collection" or not pipeline.max_control_steps
                    else pipeline.max_control_steps + stage["base_collection_control_steps"]
                )
            probing = int(rng.integers(0, pld.probing_max_steps + 1)) if phase == "online" else 0
            deferred = pipeline.defer_online_updates_until_episode_end and phase == "online"
            result = collect_episode(
                env=env,
                adapter=adapter,
                args=args,
                episode_id=episode,
                counters=counters,
                gate=gate,
                gate_each_step=gate_each_step,
                choose_action=chooser,
                on_transition=None if deferred else on_transition,
                probing_steps=probing,
                control_budget=control_budget,
                source=source,
                warmup=phase == "base_warmup",
                discount_mode=cfg.discount_mode,
                gamma=cfg.gamma,
                **(
                    {"reset_episode_id": episode if phase == "base_success_collection" else budget_progress()[0]}
                    if pipeline.restart_training_reset_after_collection
                    else {}
                ),
            )
            if deferred:
                for transition in result.transitions:
                    learn(transition)
            buffer.label_episode_outcome(episode, success=result.record["success"])
            if phase == "base_success_collection":
                collection_decisions = counters.eligible_decisions
                stage["base_collection_episodes"] += 1
                if pipeline.exclude_base_collection_from_budget:
                    stage["base_collection_control_steps"] += result.record["control_steps"]
                accepted = bool(result.transitions) and success_pool.add_episode(
                    result.transitions, success=result.record["success"]
                )
                result.record["offline_episode_accepted"] = accepted
                result.record["success_without_eligible_transition"] = bool(
                    result.record["success"] and not result.transitions
                )
                stage["successful_base_episodes"] = success_pool.successful_episodes
                stage["offline_transitions"] = success_pool.size
            elif phase == "base_warmup":
                stage["warmup_episodes"] += 1
            else:
                stage["online_episodes"] += 1
            stage["residual_enabled_decisions"] = counters.residual_enabled_decisions
            record = result.record | {
                "phase": phase,
                "updates": agent.update_step,
                "replay_size": buffer.size,
                "learner": latest_metrics,
                "pld_stage_counters": stage.copy(),
            }
            if pipeline.exclude_base_collection_from_budget:
                record["budget_episode"] = stage["warmup_episodes"] + stage["online_episodes"]
                record["budget_control_steps"] = budget_progress()[1]
            if pipeline.updates_per_chunk:
                record.update(
                    update_schedule="per_chunk_utc",
                    episode_updates=agent.update_step - updates_before_episode,
                    defer_online_updates_until_episode_end=deferred,
                )
            records.append(record)
            append_log("episode_metrics.jsonl", record)
            if not stage["critic_initialized"] and success_pool.successful_episodes == pld.successful_base_episodes:
                phase = "calql_initialization"
                success_pool.freeze()
                save_json(
                    "offline_pool_manifest.json",
                    {
                        "sealed": True,
                        "source": "autonomous_frozen_base",
                        "successful_episodes": success_pool.successful_episodes,
                        "transitions": success_pool.size,
                        "accepted_episode_ids": [
                            row["episode_id"] for row in records if row.get("offline_episode_accepted")
                        ],
                        "failed_and_unusable_attempts": stage["base_collection_episodes"]
                        - success_pool.successful_episodes,
                        "collection_counters_at_seal": dataclasses.asdict(counters),
                        "pool_reconstruction_requires_rollout": True,
                    },
                )
                metrics = pretrain_and_transfer(
                    agent,
                    success_pool,
                    pld,
                    callback=calql_callback,
                    **({"pd_matched": True} if pd_matched else {}),
                )
                _finite_metrics(metrics)
                stage["critic_initialized"] = True
                append_log(
                    "stage_events.jsonl", {"phase": "critic_initialized", **metrics, "pld_stage_counters": stage.copy()}
                )
                if pipeline.checkpoint_mode == "all":
                    checkpoint("pld_after_critic_init.pt")
            checkpoint_episode = budget_progress()[0]
            if should_save_episode(
                checkpoint_episode, pipeline.checkpoint_mode, pipeline.checkpoint_episodes,
                pipeline.checkpoint_every_episodes,
            ):
                checkpoint(f"residual_ep{checkpoint_episode:05d}.pt")
        if pipeline.checkpoint_mode != "evaluation":
            checkpoint("residual_final.pt")
        trained = stage["online_updates"] > 0 and counters.residual_enabled_decisions > 0
        if trained:
            reason = None
        elif not stage["critic_initialized"]:
            reason = "budget_exhausted_before_success_quota"
        elif stage["warmup_episodes"] < pld.warmup_episodes:
            reason = "budget_exhausted_during_base_warmup"
        else:
            reason = "budget_exhausted_before_online_updates"
        summary = {
            "schema_version": 1,
            "status": "trained" if trained else "incomplete_until_online_updates",
            "incomplete_reason": reason,
            "method": "pld_specialist",
            "episodes": len(records),
            "updates": agent.update_step,
            "counters": dataclasses.asdict(counters),
            "pld_stage_counters": stage.copy(),
            "base_inference_calls_by_phase": inference_calls.copy(),
            "base_successes_collected": success_pool.successful_episodes,
            "pld_warmup_episodes": stage["warmup_episodes"],
            "records": records,
            "performance_verified": False,
        }
        if pipeline.exclude_base_collection_from_budget:
            summary["budget_episodes"], summary["budget_control_steps"] = budget_progress()
        # Preserve the training result even if the separate development eval fails.
        summary["smoke_evaluation"] = {
            "skipped": True,
            "reason": "pending" if trained and pipeline.eval_episodes else "disabled" if trained else reason,
        }
        save_json("summary.json", summary)
        if trained and pipeline.eval_episodes:
            phase = "paired_evaluation"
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
                online_updates=stage["online_updates"],
                env=env,
                gate=gate,
                gate_each_step=gate_each_step,
                on_record=lambda row: append_log("evaluation.jsonl", row),
            )
            summary["base_inference_calls_by_phase"] = inference_calls.copy()
            save_json("summary.json", summary)
        return summary
    except Exception as exc:
        failure = {
            "schema_version": 1,
            "method": "pld_specialist",
            "status": "failed",
            "failed_phase": phase,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "episodes": len(records),
            "counters": dataclasses.asdict(counters),
            "pld_stage_counters": stage.copy(),
            "base_inference_calls_by_phase": inference_calls.copy(),
            "performance_verified": False,
        }
        save_json("failure.json", failure)
        if not (out / "summary.json").exists():
            save_json("summary.json", failure)
        raise
    finally:
        if owns_env and env is not None:
            env.close()
