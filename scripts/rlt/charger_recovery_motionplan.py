"""PlugCharger expert with socket-frame pre-insertion recovery paths.

The environment reset is fixed by ``env_seed``.  Variants 10--12 add one
bounded waypoint in the socket-local Y/Z plane, then return to the exact same
pre-insertion pose before the upstream insertion.  No recovery variant changes
the task goal or adds an axial X offset.
"""

# ruff: noqa: SLF001

from __future__ import annotations

import dataclasses
import logging
import math
import os

from mani_skill.envs.tasks import PlugChargerEnv
from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
import numpy as np
import sapien
from transforms3d.euler import euler2quat
import trimesh

LOG = logging.getLogger("charger_recovery_motionplan")

ALL_VARIANT_IDS = (0, 10, 11, 12)


@dataclasses.dataclass(frozen=True)
class RecoveryVariant:
    variant_id: int
    name: str
    offset_y_m: float = 0.0
    offset_z_m: float = 0.0
    rotation_y_rad: float = 0.0
    rotation_z_rad: float = 0.0
    grasp_center_x_m: float = 0.0
    grasp_center_y_m: float = 0.0
    grasp_angle_delta_rad: float = 0.0
    reach_offset_z_m: float = 0.0
    standoff_extra_m: float = 0.0

    @property
    def is_nominal(self) -> bool:
        return self.variant_id == 0

    def as_dict(self) -> dict[str, float | int | str]:
        return dataclasses.asdict(self)


def _random_translation(rng: np.random.Generator) -> tuple[float, float]:
    """Sample a direction-balanced 0.75--2.0 mm socket-frame Y/Z offset."""

    direction = float(rng.uniform(-math.pi, math.pi))
    radius = float(rng.uniform(0.00075, 0.0020))
    return radius * math.cos(direction), radius * math.sin(direction)


def get_recovery_variant(
    variant_id: int,
    *,
    traj_seed: int,
    route_seed: int | None = None,
    planner_attempt: int = 0,
) -> RecoveryVariant:
    """Return nominal or one independently sampled recovery trajectory."""

    if variant_id not in ALL_VARIANT_IDS:
        raise ValueError(f"Unknown variant {variant_id}; expected {ALL_VARIANT_IDS}")

    rng = np.random.default_rng(traj_seed)
    route_rng = np.random.default_rng(traj_seed if route_seed is None else route_seed)
    route_kwargs: dict[str, float] = {}
    if planner_attempt > 0:
        if os.environ.get("OPENPI_CHARGER_LOCK_OFFICIAL_GRASP", "0") == "1":
            # Preserve ManiSkill's exact Charger grasp center and 15-degree
            # angle by default. A caller may allow a small shift only along the
            # charger's long axis, matching Peg's retry strategy without
            # changing the lateral center or wrist orientation.
            grasp_center_x_range = float(
                os.environ.get("OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_X_RANGE_M", "0")
            )
            grasp_center_x_min = float(
                os.environ.get(
                    "OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_X_MIN_M",
                    str(-grasp_center_x_range),
                )
            )
            grasp_center_x_max = float(
                os.environ.get(
                    "OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_X_MAX_M",
                    str(grasp_center_x_range),
                )
            )
            if grasp_center_x_min > grasp_center_x_max:
                raise ValueError("official grasp center X minimum exceeds maximum")
            grasp_center_y_range = float(
                os.environ.get("OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_Y_RANGE_M", "0")
            )
            route_kwargs = {
                "grasp_center_x_m": float(route_rng.uniform(grasp_center_x_min, grasp_center_x_max)),
                "grasp_center_y_m": float(route_rng.uniform(-grasp_center_y_range, grasp_center_y_range)),
                "reach_offset_z_m": float(route_rng.uniform(-0.005, 0.005)),
                "standoff_extra_m": float(route_rng.uniform(0.0, 0.005)),
            }
        else:
            # Bounded route diversity helps fixed difficult scenes without
            # changing their reset, goal, or the recovery-offset distribution.
            route_kwargs = {
                "grasp_center_x_m": float(route_rng.uniform(-0.012, 0.012)),
                "grasp_center_y_m": float(route_rng.uniform(-0.006, 0.006)),
                "grasp_angle_delta_rad": math.radians(float(route_rng.uniform(-20.0, 20.0))),
                "reach_offset_z_m": float(route_rng.uniform(-0.015, 0.015)),
                "standoff_extra_m": float(route_rng.uniform(0.0, 0.015)),
            }

    if variant_id == 0:
        name = "nominal" if planner_attempt == 0 else "nominal_route_retry"
        return RecoveryVariant(variant_id, name, **route_kwargs)

    offset_y, offset_z = _random_translation(rng)
    if variant_id in (10, 11):
        suffix = "a" if variant_id == 10 else "b"
        return RecoveryVariant(
            variant_id,
            f"recover_random_translation_{suffix}",
            offset_y_m=offset_y,
            offset_z_m=offset_z,
            **route_kwargs,
        )

    angle_axis = "y" if bool(rng.integers(0, 2)) else "z"
    angle_sign = -1.0 if bool(rng.integers(0, 2)) else 1.0
    angle = math.radians(float(rng.uniform(0.5, 1.0))) * angle_sign
    return RecoveryVariant(
        variant_id,
        "recover_random_translation_angle",
        offset_y_m=offset_y,
        offset_z_m=offset_z,
        rotation_y_rad=angle if angle_axis == "y" else 0.0,
        rotation_z_rad=angle if angle_axis == "z" else 0.0,
        **route_kwargs,
    )


def _axis_angle_pose(axis: str, angle: float) -> sapien.Pose:
    half = angle / 2.0
    if axis == "y":
        quaternion = [math.cos(half), 0.0, math.sin(half), 0.0]
    elif axis == "z":
        quaternion = [math.cos(half), 0.0, 0.0, math.sin(half)]
    else:  # pragma: no cover
        raise ValueError(f"Unsupported rotation axis: {axis}")
    return sapien.Pose(q=quaternion)


def _perturbation_pose(variant: RecoveryVariant) -> sapien.Pose:
    pose = sapien.Pose([0.0, variant.offset_y_m, variant.offset_z_m])
    if variant.rotation_y_rad:
        pose = pose * _axis_angle_pose("y", variant.rotation_y_rad)
    if variant.rotation_z_rad:
        pose = pose * _axis_angle_pose("z", variant.rotation_z_rad)
    return pose


def _guard_zero_step_paths(planner: PandaArmMotionPlanningSolver) -> None:
    upstream_follow_path = planner.follow_path

    def follow_path_allow_zero(result, refine_steps: int = 0):
        if result["position"].shape[0] > 0:
            return upstream_follow_path(result, refine_steps=refine_steps)

        qpos = planner.robot.get_qpos()[0, : len(planner.planner.joint_vel_limits)].cpu().numpy()
        step_count = max(1, refine_steps)
        for _ in range(step_count):
            if planner.control_mode == "pd_joint_pos_vel":
                action = np.hstack([qpos, np.zeros_like(qpos), planner.gripper_state])
            else:
                action = np.hstack([qpos, planner.gripper_state])
            obs, reward, terminated, truncated, info = planner.env.step(action)
            planner.elapsed_steps += 1
            if planner.vis:
                planner.base_env.render_human()
        return obs, reward, terminated, truncated, info

    planner.follow_path = follow_path_allow_zero


def solve(
    env: PlugChargerEnv,
    seed: int | None = None,
    *,
    debug: bool = False,
    vis: bool = False,
    traj_seed: int = 0,
    route_seed: int | None = None,
    variant_id: int = 0,
    planner_attempt: int = 0,
):
    """Run the Charger expert and optionally add a local recovery waypoint."""

    env.reset(seed=seed)
    assert env.unwrapped.control_mode in ("pd_joint_pos", "pd_joint_pos_vel")
    planner = PandaArmMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
        joint_vel_limits=0.5,
        joint_acc_limits=0.5,
    )
    _guard_zero_step_paths(planner)
    env = env.unwrapped
    variant = get_recovery_variant(
        variant_id,
        traj_seed=traj_seed,
        route_seed=route_seed,
        planner_attempt=planner_attempt,
    )

    def move(target: sapien.Pose, stage: str, *, refine_steps: int = 0):
        result = planner.move_to_pose_with_screw(target, refine_steps=refine_steps)
        if result == -1:
            LOG.info(
                "env_seed=%s traj_seed=%d variant=%s failed_stage=%s",
                seed,
                traj_seed,
                variant.name,
                stage,
            )
        return result

    charger_base_pose = env.charger_base_pose.sp
    charger_base_size = np.asarray(env._base_size, dtype=np.float64) * 2.0
    obb = trimesh.primitives.Box(
        extents=charger_base_size,
        transform=charger_base_pose.to_transformation_matrix(),
    )
    approaching = np.array([0.0, 0.0, -1.0])
    target_closing = env.agent.tcp.pose.sp.to_transformation_matrix()[:3, 1]
    grasp_info = compute_grasp_info_by_obb(
        obb,
        approaching=approaching,
        target_closing=target_closing,
        depth=0.025,
    )
    center = np.asarray(grasp_info["center"], dtype=np.float64)
    charger_rotation = charger_base_pose.to_transformation_matrix()[:3, :3]
    center = (
        center
        + variant.grasp_center_x_m * charger_rotation[:, 0]
        + variant.grasp_center_y_m * charger_rotation[:, 1]
    )
    grasp_pose = env.agent.build_grasp_pose(approaching, grasp_info["closing"], center)
    grasp_pose = grasp_pose * sapien.Pose(
        q=euler2quat(0.0, math.radians(15.0) + variant.grasp_angle_delta_rad, 0.0)
    )

    result = move(
        grasp_pose * sapien.Pose([0.0, 0.0, -0.05 + variant.reach_offset_z_m]),
        "reach",
    )
    if result == -1:
        planner.close()
        return result
    result = move(grasp_pose, "grasp")
    if result == -1:
        planner.close()
        return result
    planner.close_gripper()
    if not bool(env.agent.is_grasping(env.charger)[0].item()):
        LOG.info(
            "env_seed=%s traj_seed=%d variant=%s failed_stage=grasp_contact "
            "grasp_xy=(%.4f,%.4f) angle_deg=%.2f",
            seed,
            traj_seed,
            variant.name,
            variant.grasp_center_x_m,
            variant.grasp_center_y_m,
            15.0 + math.degrees(variant.grasp_angle_delta_rad),
        )
        planner.close()
        return -1

    pre_insert_gap = float(os.environ.get("OPENPI_MANISKILL_CHARGER_MP_PRE_INSERT_GAP", "0.025"))
    pre_insert_gap += variant.standoff_extra_m
    charger_to_tcp = env.charger.pose.sp.inv() * env.agent.tcp.pose.sp
    insert_pose = env.goal_pose.sp * charger_to_tcp
    exact_pre_insert_pose = env.goal_pose.sp * sapien.Pose([-pre_insert_gap, 0.0, 0.0]) * charger_to_tcp

    if not variant.is_nominal:
        perturbed_pose = exact_pre_insert_pose * _perturbation_pose(variant)
        result = move(perturbed_pose, "perturbed_preinsert")
        if result == -1:
            planner.close()
            return result
        result = move(exact_pre_insert_pose, "recovery")
        if result == -1:
            planner.close()
            return result
    else:
        result = move(exact_pre_insert_pose, "preinsert")
        if result == -1:
            planner.close()
            return result

    result = move(exact_pre_insert_pose, "preinsert_refine", refine_steps=5)
    if result == -1:
        planner.close()
        return result
    result = move(insert_pose, "insert")
    planner.close()
    return result
