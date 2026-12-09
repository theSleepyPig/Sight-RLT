"""Shared RLT geometry interface for official and Ravens-derived kitting.

Both environments expose only sparse rewards. This module translates their
common task state into a small, stable NumPy contract without changing either
environment's native success definition or any other ManiSkill task.
"""

from __future__ import annotations

from typing import Any

import numpy as np

ENV_ID = "AssemblingKits-v1"
TASK_PROMPT = "pick up the misplaced shape and insert it into the matching slot"


def geometry(env: Any) -> dict[str, Any] | None:
    """Return object, slot, TCP, and robot-base geometry for one environment.

    ``goal_mat`` uses the slot's target XY/Z position and target yaw.  The
    symmetry period is returned separately because shape orientation error must
    be evaluated modulo that period, rather than as a generic SO(3) distance.
    """
    if not all(hasattr(env, name) for name in ("obj", "goal_pos", "goal_rot")):
        return None

    obj_mat = _first_matrix(env.obj.pose.to_transformation_matrix())
    goal_pos = _first_vector(env.goal_pos, 3)
    goal_yaw = _first_scalar(env.goal_rot)
    goal_mat = _yaw_transform(goal_pos, goal_yaw)

    result: dict[str, Any] = {
        "obj_mat": obj_mat,
        "goal_mat": goal_mat,
        "obj_pos": obj_mat[:3, 3].copy(),
        "goal_pos": goal_pos,
        "object_id": _optional_object_id(env),
        "symmetry_rad": _optional_symmetry(env),
    }
    agent = getattr(env, "agent", None)
    tcp = getattr(agent, "tcp", None)
    robot = getattr(agent, "robot", None)
    if tcp is not None and hasattr(tcp, "pose"):
        result["tcp_mat"] = _first_matrix(tcp.pose.to_transformation_matrix())
    if robot is not None and hasattr(robot, "pose"):
        result["base_mat"] = _first_matrix(robot.pose.to_transformation_matrix())
    return result


def goal_distance(env: Any) -> float | None:
    """Euclidean object-origin distance to the target slot pose."""
    task_geometry = geometry(env)
    if task_geometry is None:
        return None
    return float(np.linalg.norm(task_geometry["obj_pos"] - task_geometry["goal_pos"]))


def metrics(env: Any) -> dict[str, Any] | None:
    """Expose environment-native task checks and stable scalar diagnostics.

    The booleans come from ``evaluate()`` whenever available, so this adapter
    cannot silently drift from the selected environment's success criterion.
    """
    task_geometry = geometry(env)
    if task_geometry is None:
        return None

    official = _numpy_tree(env.evaluate()) if hasattr(env, "evaluate") else {}
    obj_pos = np.asarray(task_geometry["obj_pos"], dtype=np.float64)
    goal_pos = np.asarray(task_geometry["goal_pos"], dtype=np.float64)
    position_error_xy = _official_scalar(official, "pos_diff_norm")
    if position_error_xy is None:
        position_error_xy = float(np.linalg.norm(obj_pos[:2] - goal_pos[:2]))

    rotation_error = _official_scalar(official, "rot_diff")
    if rotation_error is None:
        rotation_error = _symmetry_aware_yaw_error(
            _yaw_from_matrix(task_geometry["obj_mat"]),
            _yaw_from_matrix(task_geometry["goal_mat"]),
            task_geometry["symmetry_rad"],
        )

    position_correct = _official_bool(official, "pos_correct", fallback=position_error_xy < 0.02)
    rotation_correct = _official_bool(official, "rot_correct", fallback=rotation_error < np.deg2rad(4.0))
    in_slot = _official_bool(official, "in_slot", fallback=obj_pos[2] < 0.003)
    success = _official_bool(official, "success", fallback=position_correct and rotation_correct and in_slot)

    tcp_distance = None
    if "tcp_mat" in task_geometry:
        tcp_distance = float(np.linalg.norm(task_geometry["tcp_mat"][:3, 3] - obj_pos))
    return {
        "object_id": task_geometry["object_id"],
        "symmetry_rad": task_geometry["symmetry_rad"],
        "object_to_goal_distance_m": float(np.linalg.norm(obj_pos - goal_pos)),
        "position_error_xy_m": float(position_error_xy),
        "rotation_error_rad": float(rotation_error),
        "height_m": float(obj_pos[2]),
        "tcp_to_object_distance_m": tcp_distance,
        "position_correct": position_correct,
        "rotation_correct": rotation_correct,
        "in_slot": in_slot,
        "success": success,
    }


def metadata(env: Any) -> dict[str, Any]:
    """Return identifiers needed to audit object/kit train-test splits."""
    task_geometry = geometry(env)
    if task_geometry is None:
        return {}
    result = {
        "object_id": task_geometry["object_id"],
        "symmetry_rad": task_geometry["symmetry_rad"],
    }
    episode_idx = getattr(env, "episode_idx", None)
    if episode_idx is not None:
        result["episode_idx"] = _first_int(episode_idx)
    kit_id = getattr(env, "kit_id", None)
    if kit_id is not None:
        if isinstance(kit_id, list | tuple | np.ndarray):
            kit_id = kit_id[0]
        result["kit_id"] = str(kit_id)
    return result


def _optional_object_id(env: Any) -> int | None:
    value = getattr(env, "object_ids", None)
    return None if value is None else _first_int(value)


def _optional_symmetry(env: Any) -> float | None:
    symmetry = getattr(env, "symmetry", None)
    object_id = _optional_object_id(env)
    if symmetry is None or object_id is None:
        return None
    values = np.asarray(_to_numpy(symmetry)).reshape(-1)
    if not 0 <= object_id < values.size:
        return None
    return float(values[object_id])


def _symmetry_aware_yaw_error(yaw: float, goal_yaw: float, symmetry_rad: float | None) -> float:
    # Match the upstream task: symmetry==0 denotes a rotationally invariant
    # object, so it has no yaw error.
    if symmetry_rad is not None and symmetry_rad <= 0:
        return 0.0
    period = float(symmetry_rad) if symmetry_rad is not None else 2.0 * np.pi
    delta = abs(yaw - goal_yaw) % period
    return float(min(delta, period - delta))


def _yaw_transform(position: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    transform[:3, 3] = np.asarray(position, dtype=np.float64)
    return transform.astype(np.float32)


def _yaw_from_matrix(transform: np.ndarray) -> float:
    return float(np.arctan2(transform[1, 0], transform[0, 0]))


def _first_matrix(value: Any) -> np.ndarray:
    return np.asarray(_to_numpy(value), dtype=np.float32).reshape(-1, 4, 4)[0]


def _first_vector(value: Any, size: int) -> np.ndarray:
    return np.asarray(_to_numpy(value), dtype=np.float32).reshape(-1, size)[0]


def _first_scalar(value: Any) -> float:
    return float(np.asarray(_to_numpy(value)).reshape(-1)[0])


def _first_int(value: Any) -> int:
    return int(np.asarray(_to_numpy(value)).reshape(-1)[0])


def _official_scalar(values: dict[str, Any], key: str) -> float | None:
    return None if key not in values else _first_scalar(values[key])


def _official_bool(values: dict[str, Any], key: str, *, fallback: bool) -> bool:
    return bool(fallback) if key not in values else bool(_first_scalar(values[key]))


def _to_numpy(value: Any) -> Any:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except Exception:
        pass
    return value


def _numpy_tree(value: Any) -> Any:
    value = _to_numpy(value)
    if isinstance(value, dict):
        return {key: _numpy_tree(item) for key, item in value.items()}
    return value


__all__ = ["ENV_ID", "TASK_PROMPT", "geometry", "goal_distance", "metadata", "metrics"]
