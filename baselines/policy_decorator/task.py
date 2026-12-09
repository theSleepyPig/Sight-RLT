"""Pinned benchmark inputs and CPU-only deployment checks.

The task JSON is the execution input. Historical args are provenance only and
are never reopened when launching a reproduction. No optimizer settings enter
this module; the original Base normalization remains part of the task.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Any

from baselines.policy_decorator.bench import BENCH_FIELDS
from baselines.policy_decorator.bench import BenchSpec
from baselines.policy_decorator.bench import validate_no_hil

DEFAULT_BASE_CONFIG = "pi05_maniskill_full_centeredpeg_joint_recovery100x4"
DEFAULT_BASE_ASSET = "maniskill_peginsertionside_centered3mm_joint_recovery100x4"
CENTEREDPEG_CONFIG = "pi05_maniskill_full_centeredpeg_joint_recovery100x4"
CENTEREDPEG_ASSET = "maniskill_peginsertionside_centered3mm_joint_recovery100x4"
KIT_CONFIG = "pi05_maniskill_full_ravens_kitting_lshape_joint_noise02_v16_100x4"
KIT_ASSET = "maniskill_ravens_kitting_lshape_c1p5mm_depth20_easy_v16_yaw30_goal20_noise02_nearalign_100x4"
LIFT_CONFIG = "pi05_maniskill_full_lift_stable_v8_joint_1x100_10hz_slow_once_threeview"
LIFT_ASSET = "maniskill_lift_stable_v8_joint_1x100_10hz_slow_once_threeview"
CHARGER_KITMATCHED_CONFIG = (
    "pi05_maniskill_full_charger_joint_recovery100x4_slowalign_v9_clearance1mm_sidezoom_fov045_kitmatched_v1"
)
CHARGER_KITMATCHED_ASSET = "maniskill_plugcharger_kitmatched_sidezoom_v1_recovery100x4"
THREE_VIEW_TASKS = ("lift_v1", "lift_h5_v4", "lift_gated_v5", "charger_kitmatched_v1", "charger_socket_yaw10_v1")
_TASK_ID = "centeredpeg_v1"
_PINNED = {
    "base_policy_config": DEFAULT_BASE_CONFIG,
    "env_id": "PegInsertionSideCentered3mm-v1",
    "obs_mode": "rgb",
    "control_mode": "pd_joint_delta_pos",
    "state_mode": "joint",
    "render_mode": "rgb_array",
    "reward_mode": "sparse",
    "task_description": "insert the peg in the hole",
    "resize_size": 224,
    "seed": 7,
    "seed_cycle_length": 500,
    "num_episodes": 500,
    "max_steps": 500,
    "sim_freq": 100,
    "control_freq": 10,
    "chunk_size": 5,
    "action_dim": 8,
    "action_low": -1.0,
    "action_high": 1.0,
    "discount_gamma": 0.99,
    "bootstrap_on_timeout": False,
    "store_planned_action_chunk": True,
    "skip_norm_stats": False,
    "handoff_enabled": True,
    "handoff_mode": "mouth_gap",
    "handoff_mouth_gap_threshold": 0.04,
    "handoff_mouth_yz_margin": 1.5,
    "handoff_mouth_require_grasp": True,
    "max_rl_steps_after_handoff": 0,
}

# Task identities bind each Base to its rollout and evaluation settings.
_TASKS = {'charger_kitmatched_v1': ({**_PINNED, 'base_policy_config': CHARGER_KITMATCHED_CONFIG, 'env_id': 'PlugCharger-v1', 'task_description': 'insert the charger into the receptacle', 'seed_cycle_length': 100, 'chunk_size': 10, 'store_planned_action_chunk': False, 'charger_clearance': 0.001, 'handoff_mode': 'charger_pose', 'handoff_distance_threshold': 0.04, 'handoff_charger_angle_threshold': 0.05, 'handoff_charger_pose_lateral_threshold': 0.01, 'handoff_mouth_gap_threshold': 0.03}, CHARGER_KITMATCHED_ASSET, 500), 'centeredpeg_v1': ({**_PINNED, 'base_policy_config': CENTEREDPEG_CONFIG, 'env_id': 'PegInsertionSideCentered3mm-v1', 'seed_cycle_length': 100, 'chunk_size': 10, 'store_planned_action_chunk': False}, CENTEREDPEG_ASSET, 100), 'kit_v1': ({**_PINNED, 'base_policy_config': KIT_CONFIG, 'env_id': 'RavensKittingYaw30Goal20Noise02-v16', 'task_description': 'pick up the L-shaped piece and place it completely into the matching slot', 'seed_cycle_length': 100, 'chunk_size': 10, 'store_planned_action_chunk': False, 'handoff_mouth_require_grasp': False}, KIT_ASSET, 950), 'lift_v1': ({**_PINNED, 'base_policy_config': LIFT_CONFIG, 'env_id': 'LiftPegUprightStable-v8', 'task_description': 'pick up the peg, stand it upright on the square pedestal, and release it', 'seed_cycle_length': 100, 'chunk_size': 10, 'store_planned_action_chunk': False, 'handoff_mode': 'lift_upright'}, LIFT_ASSET, 500)}

# Explicit H5 task identities keep completed H10 experiments immutable.
for _family in ("kit", "lift"):
    _parent_values, _asset, _limit = _TASKS[f"{_family}_v1"]
    _TASKS[f"{_family}_h5_v4"] = ({**_parent_values, "chunk_size": 5}, _asset, _limit)

_TASKS["kit_gated_v5"] = (dict(_TASKS["kit_v1"][0]), KIT_ASSET, 950)
_TASKS["lift_gated_v5"] = (
    {
        **_TASKS["lift_v1"][0],
        "handoff_lift_upright_angle_deg": 5.0,
        "handoff_lift_upright_min_clearance": 0.04,
        "handoff_lift_upright_hold_steps": 5,
        "handoff_lift_upright_max_goal_xy_distance": 0.05,
    },
    LIFT_ASSET,
    500,
)


_TASKS["charger_socket_yaw10_v1"] = (
    {**_TASKS["charger_kitmatched_v1"][0], "charger_socket_yaw_half_range_deg": 10.0},
    CHARGER_KITMATCHED_ASSET,
    500,
)


def _task_identity(values: dict[str, Any]) -> str:
    if values.get("charger_socket_yaw_half_range_deg") is not None:
        from openpi.rlt.charger_kitmatched_env import socket_yaw_kwargs

        socket_yaw_kwargs(values.get("env_id"), values.get("base_policy_config"), values["charger_socket_yaw_half_range_deg"])
        if values["charger_socket_yaw_half_range_deg"] != 10.0:
            raise ValueError("PD socket yaw override requires the yaw10 task")
        return "charger_socket_yaw10_v1"
    if values.get("handoff_enabled") and values.get("chunk_size") == 10:
        for family in ("kit", "lift"):
            task_id = f"{family}_gated_v5"
            pinned = _TASKS[task_id][0]
            if (
                values.get("base_policy_config") == pinned["base_policy_config"]
                and values.get("env_id") == pinned["env_id"]
            ):
                return task_id
    for task_id, (pinned, _asset, _registered_limit) in _TASKS.items():
        if (
            values.get("base_policy_config") == pinned["base_policy_config"]
            and values.get("env_id") == pinned["env_id"]
            and values.get("chunk_size") == pinned["chunk_size"]
        ):
            return task_id
    raise ValueError("Task snapshot differs from the supported pinned Base configs")


def _canonical_sha256(values: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate_values(values: dict[str, Any], *, global_scope: bool = False, task_id: str | None = None) -> None:
    validate_no_hil(values)
    unknown = values.keys() - BENCH_FIELDS
    if unknown:
        raise ValueError(f"Non-benchmark fields in task snapshot: {sorted(unknown)}")
    task_id = _task_identity(values) if task_id is None else task_id
    pinned = _TASKS[task_id][0]
    if values.get("charger_socket_yaw_half_range_deg") != pinned.get("charger_socket_yaw_half_range_deg"):
        raise ValueError("Socket yaw does not match the pinned PD task identity")
    expected = {**pinned, "handoff_enabled": False if global_scope else pinned["handoff_enabled"]}
    different = {
        key: {"expected": value, "actual": values.get(key)}
        for key, value in expected.items()
        if values.get(key) != value
    }
    if different:
        raise ValueError(f"Task snapshot differs from {task_id}: {different}")
    if not isinstance(values.get("base_policy_dir"), str) or not values["base_policy_dir"]:
        raise ValueError("Task requires an explicit Base checkpoint directory")


def load_task_config(
    path: str | Path,
    *,
    base_policy_dir: str | Path | None = None,
    rollout_scope: str = "common_gate",
) -> BenchSpec:
    """Load an immutable bench snapshot, optionally relocating the same Base.

    ``global`` is an explicit whole-task variant. All snapshot/provenance fields
    are validated before that audited change or a deployment path override.
    """
    payload = json.loads(Path(path).expanduser().read_text())
    if not isinstance(payload, dict) or set(payload) != {"format_version", "task_id", "source", "bench"}:
        raise ValueError("Task config requires only format_version, task_id, source, and bench")
    if payload["format_version"] != 1 or payload["task_id"] not in _TASKS:
        raise ValueError("Unsupported task config identity/version")
    if payload["task_id"] in ("kit_v1", "lift_v1", "kit_h5_v4", "lift_h5_v4") and rollout_scope != "global":
        raise ValueError("Custom Kit/Lift PD V1 supports only global rollout")
    if payload["task_id"] in ("kit_gated_v5", "lift_gated_v5") and rollout_scope != "common_gate":
        raise ValueError("Gated custom PD tasks require the common_gate rollout scope")
    values = payload["bench"]
    source = payload["source"]
    if not isinstance(values, dict) or not isinstance(source, dict):
        raise ValueError("Task bench and source must be JSON objects")
    if set(source) != {"args_path", "args_sha256", "bench_sha256", "ignored_source_keys"}:
        raise ValueError("Incomplete or unexpected task provenance fields")
    if not isinstance(source["args_path"], str) or not source["args_path"]:
        raise ValueError("Task provenance needs the original args path")
    for key in ("args_sha256", "bench_sha256"):
        value = source[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError(f"Invalid source {key}")
    ignored = source["ignored_source_keys"]
    if not isinstance(ignored, list) or any(not isinstance(key, str) for key in ignored):
        raise ValueError("ignored_source_keys must be a list of strings")
    if len(set(ignored)) != len(ignored) or set(ignored) & values.keys():
        raise ValueError("Ignored source keys must be unique and absent from the bench snapshot")
    if source["bench_sha256"] != _canonical_sha256(values):
        raise ValueError("Task snapshot checksum mismatch")
    _validate_values(values, task_id=payload["task_id"])
    if rollout_scope not in ("common_gate", "global"):
        raise ValueError(f"Unknown rollout scope: {rollout_scope}")
    effective = dict(values)
    if base_policy_dir is not None:
        effective["base_policy_dir"] = str(Path(base_policy_dir).expanduser().resolve())
    if rollout_scope == "global":
        effective["handoff_enabled"] = False
    return BenchSpec(
        values=effective,
        source_path=source["args_path"],
        source_sha256=source["args_sha256"],
        rollout_scope=rollout_scope,
        source_values=dict(values),
        ignored_source_keys=tuple(ignored),
    )


def _inspect_model(path: Path) -> dict[str, Any]:
    """Read the safetensors header only, never allocating model tensors."""
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw_length = stream.read(8)
        if len(raw_length) != 8:
            raise ValueError("Base model has an incomplete safetensors header")
        length = struct.unpack("<Q", raw_length)[0]
        if not 2 <= length <= min(16 * 1024 * 1024, size - 8):
            raise ValueError("Base model has an invalid safetensors header length")
        raw_header = stream.read(length)
    header = json.loads(raw_header)
    if not isinstance(header, dict):
        raise ValueError("Base safetensors header is not an object")
    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    if not tensors:
        raise ValueError("Base model contains no tensors")
    payload_size = size - 8 - length
    maximum_offset = 0
    intervals = []
    dtype_bytes = {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "I16": 2,
        "U16": 2,
        "F16": 2,
        "BF16": 2,
        "I32": 4,
        "U32": 4,
        "F32": 4,
        "I64": 8,
        "U64": 8,
        "F64": 8,
    }
    for value in tensors.values():
        offsets = value.get("data_offsets", []) if isinstance(value, dict) else []
        if len(offsets) != 2 or any(type(offset) is not int for offset in offsets):
            raise ValueError("Base model has invalid tensor offsets")
        start, end = offsets
        if not 0 <= start <= end <= payload_size:
            raise ValueError("Base model tensor payload is truncated or invalid")
        shape = value.get("shape")
        if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
            raise ValueError("Base model has invalid tensor dimensions")
        width = dtype_bytes.get(value.get("dtype"))
        if width is None or end - start != math.prod(shape) * width:
            raise ValueError("Base model tensor shape/dtype does not match its payload")
        intervals.append((start, end))
        maximum_offset = max(maximum_offset, end)
    if maximum_offset != payload_size:
        raise ValueError("Base model payload size does not match its header")
    cursor = 0
    for start, end in sorted(intervals):
        if start != cursor:
            raise ValueError("Base model tensor offsets contain gaps or overlaps")
        cursor = end
    for name, shape in {"action_in_proj.weight": [1024, 32], "action_out_proj.weight": [32, 1024]}.items():
        if tensors.get(name, {}).get("shape") != shape:
            raise ValueError(f"Base model does not match the pi0.5 action expert: {name}")
    return {
        "path": str(path),
        "bytes": size,
        "tensor_count": len(tensors),
        "header_sha256": hashlib.sha256(raw_header).hexdigest(),
        "validation": "safetensors_header_and_file_extent_only_not_full_weight_hash",
    }


def _inspect_norm(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    norm = json.loads(raw).get("norm_stats", {})
    for key, dimension in (("state", 9), ("actions", 8)):
        block = norm.get(key, {})
        for statistic in ("mean", "std", "q01", "q99"):
            values = block.get(statistic)
            if (
                not isinstance(values, list)
                or len(values) != dimension
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
            ):
                raise ValueError(f"Base normalization requires finite {key}.{statistic}[{dimension}]")
        if any(value < 0 for value in block["std"]) or any(
            high < low for low, high in zip(block["q01"], block["q99"], strict=True)
        ):
            raise ValueError(f"Base normalization has invalid {key} dispersion")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "state_dim": 9, "action_dim": 8}


def _inspect_runtime(spec: BenchSpec) -> dict[str, Any]:
    """Register the task and inspect configuration declarations without gym.make."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    from openpi.training import config

    task_id = _task_identity(spec.values)
    _pinned, asset, registered_limit = _TASKS[task_id]
    if task_id == "centeredpeg_v1":
        from openpi.rlt.widepeg_env import register_widepeg_envs

        register_widepeg_envs()
    elif task_id in ("kit_v1", "kit_h5_v4", "kit_gated_v5"):
        from openpi.rlt.ravens_kitting_noise02_env import register_easy_env

        register_easy_env()
    elif task_id in ("lift_v1", "lift_h5_v4", "lift_gated_v5"):
        from openpi.rlt.lift_peg_upright_pedestal_v8_env import register_lift_peg_upright_pedestal_v8_env

        register_lift_peg_upright_pedestal_v8_env()
    declared = config.get_config(spec.values["base_policy_config"])
    if (
        not declared.model.pi05
        or declared.model.action_horizon != 10
        or declared.data.action_dim != 8
        or declared.data.use_side_camera != (task_id in THREE_VIEW_TASKS)
        or declared.data.repo_id != asset
    ):
        raise ValueError("Installed Base config no longer matches the pinned pi0.5 task/cameras")
    runtime_env_id = spec.values["env_id"]
    if task_id in ("charger_kitmatched_v1", "charger_socket_yaw10_v1"):
        from openpi.rlt import charger_kitmatched_env
        from openpi.rlt import maniskill_env

        if spec.values["base_policy_config"] != maniskill_env.CHARGER_KITMATCHED_V1_CONFIG:
            raise ValueError("Charger kitmatched runtime mapping changed")
        charger_kitmatched_env.register_env()
        runtime_env_id = charger_kitmatched_env.ENV_ID
    registered = gym.spec(runtime_env_id)
    if registered.max_episode_steps != registered_limit:
        raise ValueError(f"Registered {task_id} task has a different time limit")
    return {
        "checked": True,
        "env_registered": True,
        "base_config_checked": True,
        "registered_max_episode_steps": registered_limit,
        "wrapper_max_steps": spec.values["max_steps"],
        "model_loaded": False,
        "environment_created": False,
        "gpu_created": False,
        "runtime_env_id": runtime_env_id,
    }


def inspect_task(spec: BenchSpec, *, check_runtime: bool = False) -> dict[str, Any]:
    """Fail early on missing/mismatched Base assets; return an auditable report."""
    if spec.rollout_scope not in ("common_gate", "global"):
        raise ValueError(f"Unknown rollout scope: {spec.rollout_scope}")
    _validate_values(spec.values, global_scope=spec.rollout_scope == "global")
    task_id = _task_identity(spec.values)
    asset = _TASKS[task_id][1]
    root = Path(spec.values["base_policy_dir"]).expanduser().resolve()
    model = _inspect_model(root / "model.safetensors")
    norm = _inspect_norm(root / "assets" / asset / "norm_stats.json")
    runtime = _inspect_runtime(spec) if check_runtime else {"checked": False}
    gate_description = (
        "privileged mouth-gap/lateral geometry + five consecutive 20-degree grasp checks"
        if spec.values["handoff_enabled"]
        else "disabled; whole task"
    )
    if task_id == "kit_gated_v5":
        gate_description = "matched KIT mouth gap<=4cm, slot-frame lateral<=9mm/axis; no grasp requirement; geometry only selects activation"
    elif task_id == "lift_gated_v5":
        gate_description = "matched Lift upright<=5deg, bottom clearance>=4cm, goal XY<=5cm, grasp stable5control steps; geometry only selects activation"
    elif task_id in ("charger_kitmatched_v1", "charger_socket_yaw10_v1") and spec.values["handoff_enabled"]:
        gate_description = "matched Charger pose distance<=4cm/angle<=0.05rad/lateral<=1cm and original grasp guard; geometry only selects activation"
    return {
        "task_id": task_id,
        "bench": spec.audit(),
        "model": model,
        "normalization": norm,
        "runtime": runtime,
        "camera_views": ["base_camera", "wide_hand_camera", "side_camera"]
        if task_id in ("charger_kitmatched_v1", "charger_socket_yaw10_v1")
        else ["render_camera", "wide_hand_camera", "side_camera"]
        if task_id in THREE_VIEW_TASKS
        else ["render_camera", "wide_hand_camera"],
        "camera_capture_size": [384, 384],
        "policy_image_size": [224, 224],
        "proprio_dim": 9,
        "base_prediction_horizon": 10,
        "executed_chunk_horizon": spec.values["chunk_size"],
        "task_policy_observation": "RGB + joint proprio + prompt; no privileged actor/critic state",
        "gate": gate_description,
    }


def fingerprint_base_assets(spec: BenchSpec, *, expected: dict[str, Any] | None = None) -> dict[str, Any]:
    """Stream full asset hashes to identify a Base independently of its path.

    This deliberately reads all model bytes. Call it before actual Base loading,
    not from the fast ``inspect_task`` preflight. An expected identity permits a
    byte-identical checkpoint relocation and rejects changed weights or norms.
    File metadata is used only to detect changes during hashing and is excluded
    from the returned identity. No tensor, model, simulator or GPU is created.
    """
    task_id = _task_identity(spec.values)
    _validate_values(spec.values, global_scope=spec.rollout_scope == "global")
    asset = _TASKS[task_id][1]
    root = Path(spec.values["base_policy_dir"]).expanduser().resolve()

    def fingerprint_file(path: Path) -> dict[str, Any]:
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            raise ValueError(f"Base asset changed while computing its identity: {path}")
        return {"sha256": digest, "bytes": after.st_size}

    identity = {
        "format_version": 1,
        "base_policy_config": spec.values["base_policy_config"],
        "model": fingerprint_file(root / "model.safetensors"),
        "normalization": {
            "asset_id": asset,
            **fingerprint_file(root / "assets" / asset / "norm_stats.json"),
        },
    }
    if expected is not None and identity != expected:
        raise ValueError("Base asset identity mismatch: checkpoint weights, normalization, or config changed")
    return identity
