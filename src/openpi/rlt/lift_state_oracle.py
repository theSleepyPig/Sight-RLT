"""Lift V7 oracles: historical V9 state and V12 Peg-style relative poses."""

import numpy as np

DIM = 31
SOURCE = "lift_privileged_state"
POSE_DIM = 24
POSE_SOURCE = "lift_privileged_pose"


def encode(*, goal_mat, peg_mat, tcp_mat, base_mat, linear_velocity, angular_velocity, grasped):
    """Goal origin is the desired upright rod COM; rotations are column-wise 6D.

    Layout: rod xyz/rot6d (9), TCP xyz/rot6d (9), goal-in-base rot6d (6),
    goal-frame rod linear/angular velocity (6), current native grasp flag (1).
    No reward, success flag, stable counter or future information is included.
    """
    matrices = [np.asarray(x, dtype=np.float64) for x in (goal_mat, peg_mat, tcp_mat, base_mat)]
    if any(x.shape != (4, 4) or not np.isfinite(x).all() for x in matrices):
        raise ValueError("Lift oracle requires finite 4x4 pose matrices")
    goal, peg, tcp, base = matrices
    peg_in_goal = np.linalg.inv(goal) @ peg
    tcp_in_goal = np.linalg.inv(goal) @ tcp
    goal_in_base = np.linalg.inv(base) @ goal

    def rot6d(pose):
        return np.concatenate([pose[:3, 0], pose[:3, 1]])

    linear = np.asarray(linear_velocity, dtype=np.float64).reshape(3)
    angular = np.asarray(angular_velocity, dtype=np.float64).reshape(3)
    value = np.concatenate(
        [
            peg_in_goal[:3, 3] / [0.05, 0.05, 0.20],
            rot6d(peg_in_goal),
            tcp_in_goal[:3, 3] / 0.30,
            rot6d(tcp_in_goal),
            rot6d(goal_in_base),
            goal[:3, :3].T @ linear / 0.20,
            goal[:3, :3].T @ angular,
            [float(grasped)],
        ]
    ).astype(np.float32)
    if value.shape != (DIM,) or not np.isfinite(value).all():
        raise ValueError("Invalid Lift oracle state")
    return np.clip(value, -10.0, 10.0)


def encode_pose(*, goal_mat, peg_mat, tcp_mat, base_mat):
    """Peg-style pose-only oracle; Lift geometry is fixed, so no size features."""
    matrices = [np.asarray(x, dtype=np.float64) for x in (goal_mat, peg_mat, tcp_mat, base_mat)]
    if any(x.shape != (4, 4) or not np.isfinite(x).all() for x in matrices):
        raise ValueError("Lift oracle requires finite 4x4 pose matrices")
    goal, peg, tcp, base = matrices
    peg_in_goal = np.linalg.inv(goal) @ peg
    tcp_in_goal = np.linalg.inv(goal) @ tcp
    goal_in_base = np.linalg.inv(base) @ goal

    def rot6d(pose):
        return np.concatenate([pose[:3, 0], pose[:3, 1]])

    value = np.concatenate(
        [
            peg_in_goal[:3, 3] / [0.05, 0.05, 0.20],
            rot6d(peg_in_goal),
            tcp_in_goal[:3, 3] / 0.30,
            rot6d(tcp_in_goal),
            rot6d(goal_in_base),
        ]
    ).astype(np.float32)
    if value.shape != (POSE_DIM,) or not np.isfinite(value).all():
        raise ValueError("Invalid Lift oracle pose")
    return np.clip(value, -10.0, 10.0)


def validate_source_env(source, env_id):
    """Keep historical state V9 on V7; pose-only also supports identical V8 physics."""
    if source == SOURCE and env_id != "LiftPegUprightStable-v7":
        raise ValueError("lift_privileged_state requires LiftPegUprightStable-v7")
    if source == POSE_SOURCE and env_id not in ("LiftPegUprightStable-v7", "LiftPegUprightStable-v8"):
        raise ValueError("lift_privileged_pose requires LiftPegUprightStable-v7 or LiftPegUprightStable-v8")
