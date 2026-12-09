"""Reuse saved benchmark contracts without inheriting a TD3 learning recipe.

Importing this module is CPU-light. Simulator, VLA and trainer imports happen
only when constructing a runtime or evaluating a geometry gate. A shared gate
is a disclosed benchmark adaptation; ``global`` disables that gate entirely.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

RolloutScope = Literal["common_gate", "global"]

# Explicit allowlist: optimizer, residual, replay sampling and representation
# settings from the source experiment must never become the new method's defaults.
BENCH_FIELDS = frozenset(
    {
        "base_policy_config",
        "base_policy_dir",
        "skip_norm_stats",
        "env_id",
        "obs_mode",
        "control_mode",
        "state_mode",
        "render_mode",
        "reward_mode",
        "task_description",
        "resize_size",
        "seed",
        "seed_cycle_length",
        "num_episodes",
        "max_steps",
        "sim_freq",
        "control_freq",
        "charger_clearance",
        "charger_socket_yaw_half_range_deg",
        "chunk_size",
        "action_dim",
        "action_low",
        "action_high",
        "discount_gamma",
        "bootstrap_on_timeout",
        "store_planned_action_chunk",
        "handoff_enabled",
        "handoff_mode",
        "handoff_step",
        "handoff_distance_threshold",
        "handoff_distance_require_grasp",
        "handoff_lift_height_threshold",
        "handoff_lift_require_grasp",
        "handoff_lift_upright_angle_deg",
        "handoff_lift_upright_min_clearance",
        "handoff_lift_upright_hold_steps",
        "handoff_lift_upright_max_goal_xy_distance",
        "handoff_charger_angle_threshold",
        "handoff_charger_pose_lateral_threshold",
        "handoff_charger_fallback_distance_threshold",
        "handoff_charger_fallback_angle_threshold",
        "handoff_charger_fallback_pose_lateral_threshold",
        "handoff_mouth_gap_threshold",
        "handoff_mouth_yz_margin",
        "handoff_mouth_require_grasp",
        "handoff_charger_mouth_lateral_threshold",
        "max_rl_steps_after_handoff",
        # These historical names also define the non-intervention RLinf gate.
        "intervention_rlinf_actor_x_min",
        "intervention_rlinf_actor_yz_margin",
        "intervention_rlinf_require_grasp",
        "intervention_rlinf_progress_yz_weight",
    }
)
_REQUIRED = frozenset(
    {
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
)
_FORBIDDEN_ACTIVE = (
    "intervention_enabled",
    "warmup_min_intervention_successes",
    "intervention_handback",
    "demo_h5_path",
    "demo_preload_transitions",
    "demo_mix_every_n_episodes",
    "offline_npz_dir",
    "offline_preload_transitions",
    "sft_npz_dir",
    "critical_state_dir",
)


def validate_no_hil(values: dict[str, Any]) -> None:
    """Reject online rescues, injected expert replay, and saved-state resets.

    Original shared SFT data are outside this online contract. Their use by an
    offline representation or distillation stage must be recorded separately.
    """
    active = [key for key in _FORBIDDEN_ACTIVE if values.get(key)]
    if active:
        raise ValueError(f"Autonomous residual benchmark forbids active settings: {', '.join(active)}")
    if values.get("rl_state_source", "vla_embedding") != "vla_embedding":
        raise ValueError("Residual benchmark cannot inherit privileged policy state")


@dataclasses.dataclass(frozen=True)
class BenchSpec:
    values: dict[str, Any]
    source_path: str
    source_sha256: str
    rollout_scope: RolloutScope
    source_values: dict[str, Any]
    ignored_source_keys: tuple[str, ...]

    def audit(self) -> dict[str, Any]:
        changes = {
            key: {"source": self.source_values.get(key), "effective": value}
            for key, value in self.values.items()
            if self.source_values.get(key) != value
        }
        return {
            "source_args_path": self.source_path,
            "source_args_sha256": self.source_sha256,
            "rollout_scope": self.rollout_scope,
            "source_bench_values": dict(self.source_values),
            "effective_bench_values": dict(self.values),
            "bench_changes": changes,
            "not_inherited_source_keys": list(self.ignored_source_keys),
            "policy_privileged_state": False,
            "geometry_gate": bool(self.values.get("handoff_enabled")),
            "online_intervention": False,
            "representation_inherited": False,
        }

    def as_dict(self) -> dict[str, Any]:
        return self.audit()

    def to_common_args(self):
        """Build environment/gate arguments, not a residual optimizer config."""
        common = _common()
        args = common.Args(**self.values)
        args.intervention_enabled = False
        args.rl_state_source = "vla_embedding"
        args.rl_token_ckpt = ""
        args.rl_state_norm_path = ""
        args.image_encoder_name = ""
        args.online_token_readout = False
        args.embedding_mode = "direct_pool"
        args.pooling = "mean"
        args.direct_pool_token_limit = 0
        validate_no_hil(vars(args))
        return args


def load_bench(
    path: str | Path,
    *,
    rollout_scope: RolloutScope = "common_gate",
    overrides: dict[str, Any] | None = None,
) -> BenchSpec:
    """Read actual saved args, retain only the benchmark contract, and audit changes."""
    if rollout_scope not in ("common_gate", "global"):
        raise ValueError(f"Unknown rollout scope: {rollout_scope}")
    source_path = Path(path).expanduser().resolve()
    raw = source_path.read_bytes()
    source = json.loads(raw)
    if not isinstance(source, dict):
        raise ValueError("Saved args must be a JSON object")
    validate_no_hil(source)
    missing = _REQUIRED - source.keys()
    if missing:
        raise ValueError(f"Saved benchmark args are incomplete: {sorted(missing)}")
    source_values = {key: value for key, value in source.items() if key in BENCH_FIELDS}
    values = dict(source_values)
    overrides = dict(overrides or {})
    unknown = overrides.keys() - BENCH_FIELDS
    if unknown:
        raise ValueError(f"Not benchmark overrides (configure the method separately): {sorted(unknown)}")
    values.update(overrides)
    if rollout_scope == "global":
        values["handoff_enabled"] = False
        values["max_rl_steps_after_handoff"] = 0
    if values.get("handoff_enabled") and values.get("handoff_mode") not in (
        "step",
        "distance",
        "lift_height",
        "lift_upright",
        "rlinf",
        "mouth_gap",
        "charger_pose",
    ):
        raise ValueError("Enabled benchmark gate requires a recognized handoff_mode")
    if int(values["chunk_size"]) <= 0 or int(values["action_dim"]) <= 0:
        raise ValueError("Action dimensions and chunk size must be positive")
    if int(values["max_steps"]) <= 0 or int(values["control_freq"]) <= 0:
        raise ValueError("Benchmark horizon and explicit control frequency must be positive")
    return BenchSpec(
        values=values,
        source_path=str(source_path),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        rollout_scope=rollout_scope,
        source_values=source_values,
        ignored_source_keys=tuple(sorted(source.keys() - BENCH_FIELDS)),
    )


def _common():
    from scripts.rlt import train_online_td3_maniskill

    return train_online_td3_maniskill


def build_env(spec: BenchSpec):
    """Construct the same environment wrapper without process-global monkeypatching."""
    from openpi.rlt import maniskill_env

    args = spec.to_common_args()
    from openpi.rlt.charger_kitmatched_env import socket_yaw_kwargs

    gym_kwargs: dict[str, Any] = socket_yaw_kwargs(
        args.env_id, args.base_policy_config, args.charger_socket_yaw_half_range_deg
    )
    if args.sim_freq > 0:
        gym_kwargs["sim_config"] = {"sim_freq": args.sim_freq, "control_freq": args.control_freq}
    if args.charger_clearance is not None:
        gym_kwargs["charger_clearance"] = args.charger_clearance
    env_class = maniskill_env.ManiSkillEnv
    if args.env_id == "RavensKittingYaw30Goal20Noise02-v16":
        from openpi.rlt.ravens_kitting_v16_td3 import RavensKittingV16TD3Env

        env_class = RavensKittingV16TD3Env
    return env_class(
        args.env_id,
        obs_mode=args.obs_mode,
        control_mode=args.control_mode,
        render_mode=args.render_mode,
        reward_mode=args.reward_mode,
        task_description=args.task_description or None,
        resize_size=args.resize_size,
        seed=args.seed,
        max_steps=args.max_steps,
        state_mode=args.state_mode,
        gym_kwargs=gym_kwargs,
        policy_config_name=args.base_policy_config,
    )


def handoff_ready(env, args) -> bool:
    """Evaluate the existing gate; the caller must latch activation until reset.

    Call at each decision boundary, and after each Base control step when
    ``gate_checks_each_step`` is true. On crossing, discard the remaining Base
    chunk and infer a fresh residual chunk. Env.step already refreshes the
    stable-grasp counter; this function only reads it and must not increment it.
    """
    if not args.handoff_enabled:
        return True
    if args.handoff_mode == "lift_upright":
        from openpi.rlt.lift_stable_handoff import ready

        return ready(env, args) is not None
    common = _common()
    progress = None
    grasped = False
    if args.handoff_mode in ("rlinf", "mouth_gap") and env.env_id != "PlugCharger-v1":
        progress = common._rlinf_peg_progress(  # noqa: SLF001
            env, yz_weight=args.intervention_rlinf_progress_yz_weight
        )
        grasped = env.rlinf_consecutive_grasped(min_steps=5)
    return bool(
        common._online_handoff_ready(  # noqa: SLF001
            env=env,
            args=args,
            distance=env.peg_hole_distance() if args.handoff_mode in ("distance", "charger_pose") else None,
            rlinf_progress=progress,
            grasped=grasped,
        )
    )


def gate_checks_each_step(args) -> bool:
    """Preserve the current trainer's gate crossing resolution exactly."""
    if not args.handoff_enabled:
        return False
    if args.handoff_mode in ("mouth_gap", "lift_height", "lift_upright", "charger_pose"):
        return True
    return False
