"""Isolated TD3 environment adapter for the matched Ravens Kitting v16 task.

This module deliberately does not register v16 in the shared ManiSkill task
tables.  The dedicated Kit TD3 train/eval entries install this adapter only in
their own process, leaving Peg, Charger, and existing Kit entry points intact.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import numpy as np

from openpi.rlt import assembling_kits
from openpi.rlt import maniskill_env
from openpi.rlt import ravens_kitting_env
from openpi.rlt import ravens_kitting_noise02_env as v16

ENV_ID = v16.ENV_ID
BASE_CONFIG = "pi05_maniskill_full_ravens_kitting_lshape_joint_noise02_v16_100x4"
TASK_PROMPT = "pick up the L-shaped piece and place it completely into the matching slot"
MAX_EPISODE_STEPS = 500
HANDOFF_DISTANCE_M = 0.04
MIN_GRASP_STEPS = 5
LATERAL_RADIUS_M = ravens_kitting_env.POSITION_EPS
LATERAL_MARGIN = 1.5


def fixed_gym_kwargs() -> dict[str, Any]:
    """Return the exact v16 data/evaluation simulator contract."""

    root = pathlib.Path(__file__).resolve().parents[3]
    return {
        "robot_uids": "panda_wristcam",
        "asset_root": str(root / "assets" / "ravens_kitting"),
        "shape_ids": [15],
        "ravens_clearance": 0.0015,
        "size_scale_range": (0.95, 1.05),
        "sim_backend": "physx_cpu",
        "reconfiguration_freq": 1,
        "easy_layout": dataclasses.asdict(v16.Layout()),
        "sim_config": {"sim_freq": 100, "control_freq": 10},
        "sensor_configs": {"shader_pack": "default", "width": 384, "height": 384},
    }


class RavensKittingV16TD3Env(maniskill_env.ManiSkillEnv):
    """v16-only environment with a stable-grasp 4 cm TD3 handoff distance.

    The dedicated entries select the existing Peg ``mouth_gap`` gate so its
    per-control-step crossing and stable-grasp behavior remain unchanged. The
    proxy geometry below maps Kit's vertical object-bottom gap and slot-frame
    XY errors onto Peg's axial and two lateral coordinates. Thus the switch
    occurs when vertical gap <=4 cm and each lateral error <=1.5 times Kit's
    native 6 mm position tolerance, without adding a shared trainer interface.
    """

    def __init__(self, env_id: str = ENV_ID, **kwargs: Any):
        if env_id != ENV_ID:
            raise ValueError(f"Kit v16 TD3 adapter only supports {ENV_ID}, got {env_id!r}.")
        v16.register_easy_env()

        requested_gym_kwargs = dict(kwargs.pop("gym_kwargs", None) or {})
        expected = fixed_gym_kwargs()
        requested_sim = requested_gym_kwargs.pop("sim_config", None)
        if requested_sim is not None and requested_sim != expected["sim_config"]:
            raise ValueError(f"Kit v16 TD3 requires sim/control frequencies 100/10 Hz; got {requested_sim!r}.")
        if requested_gym_kwargs:
            raise ValueError(
                "Kit v16 TD3 gym parameters are fixed by its matched data contract; "
                f"unexpected overrides: {sorted(requested_gym_kwargs)}"
            )
        super().__init__(env_id, gym_kwargs=expected, **kwargs)

    def object_grasped(self, *, max_angle: float | None = None) -> bool | None:
        env = self._env.unwrapped
        obj = getattr(env, "obj", None)
        if obj is None or not hasattr(env.agent, "is_grasping"):
            return None
        try:
            if max_angle is None:
                value = env.agent.is_grasping(obj)
            else:
                value = env.agent.is_grasping(obj, max_angle=float(max_angle))
            return bool(np.asarray(maniskill_env._to_numpy(value)).reshape(-1)[0])  # noqa: SLF001
        except Exception:
            return None

    def peg_hole_distance(self) -> float | None:
        return assembling_kits.goal_distance(self._env.unwrapped)

    def peg_hole_geometry(self) -> dict[str, np.ndarray] | None:
        geometry = assembling_kits.geometry(self._env.unwrapped)
        if geometry is None:
            return None
        obj_pos = np.asarray(geometry["obj_pos"], dtype=np.float64)
        goal_pos = np.asarray(geometry["goal_pos"], dtype=np.float64)
        goal_mat = np.asarray(geometry["goal_mat"], dtype=np.float64)
        delta_in_goal = goal_mat[:3, :3].T @ (obj_pos - goal_pos)
        vertical_gap = float(delta_in_goal[2])
        lateral_x = float(delta_in_goal[0])
        lateral_y = float(delta_in_goal[1])
        # The shared Peg mouth gate computes:
        #   p_hole = R_hole.T @ (peg_head - hole_origin)
        #   gap = -peg_half_length - p_hole.x
        # Encoding p_hole=(-vertical_gap, local_x, local_y), half_length=0,
        # and radius=Kit's 6 mm native position tolerance gives the exact Kit
        # analogue of Peg's gap + 1.5*radius per-axis lateral gate.
        return {
            "hole_mat": np.eye(4, dtype=np.float32),
            "peg_head_pos": np.asarray([-vertical_gap, lateral_x, lateral_y], dtype=np.float32),
            "hole_radius": np.asarray(LATERAL_RADIUS_M, dtype=np.float32),
            "peg_half_length": np.asarray(0.0, dtype=np.float32),
        }

    def assembling_kits_geometry(self) -> dict[str, Any] | None:
        return assembling_kits.geometry(self._env.unwrapped)

    def assembling_kits_metrics(self) -> dict[str, Any] | None:
        return assembling_kits.metrics(self._env.unwrapped)

    def task_metadata(self) -> dict[str, Any]:
        return assembling_kits.metadata(self._env.unwrapped)


def install_for(module: Any) -> None:
    """Install the v16 adapter in one dedicated train/eval module process."""

    module._maniskill_env.ManiSkillEnv = RavensKittingV16TD3Env  # noqa: SLF001


__all__ = [
    "BASE_CONFIG",
    "ENV_ID",
    "HANDOFF_DISTANCE_M",
    "LATERAL_MARGIN",
    "LATERAL_RADIUS_M",
    "MAX_EPISODE_STEPS",
    "MIN_GRASP_STEPS",
    "TASK_PROMPT",
    "RavensKittingV16TD3Env",
    "fixed_gym_kwargs",
    "install_for",
]
