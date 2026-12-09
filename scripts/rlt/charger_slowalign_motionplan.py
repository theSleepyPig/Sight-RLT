"""Slow closed-loop PlugCharger expert for real-robot-like fine insertion.

This keeps the recovery100x4 reset/variant contract, but replaces the final
open-loop insertion with object-pose feedback, a 4 cm pre-insertion phase, and
short progressive approach/insertion segments.
"""

# ruff: noqa: SLF001

from __future__ import annotations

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

from scripts.rlt.charger_recovery_motionplan import ALL_VARIANT_IDS  # noqa: F401 - public collector contract
from scripts.rlt.charger_recovery_motionplan import _guard_zero_step_paths
from scripts.rlt.charger_recovery_motionplan import _perturbation_pose
from scripts.rlt.charger_recovery_motionplan import get_recovery_variant

LOG = logging.getLogger("charger_slowalign_motionplan")


def progressive_gap_schedule(
    pre_insert_gap: float,
    *,
    contact_step_m: float = 0.002,
) -> tuple[float, ...]:
    """Return descending charger-origin gaps with bounded contact increments."""

    if pre_insert_gap < 0.016:
        raise ValueError("pre_insert_gap must be at least the 16 mm prong length")
    if not 0 < contact_step_m <= 0.016:
        raise ValueError("contact_step_m must be in (0, 0.016]")
    # The charger prongs extend 16 mm from their origin. The first phase stays
    # outside the mouth; the second advances through contact in bounded steps.
    outside = np.linspace(float(pre_insert_gap), 0.016, num=5)
    contact = np.arange(0.016 - contact_step_m, 0.0, -contact_step_m)
    contact = np.concatenate([contact[contact > 1e-9], np.asarray([0.0])])
    return tuple(float(x) for x in np.concatenate([outside, contact]))


def shallow_recovery_gaps(
    *,
    probe_gap_m: float = 0.014,
    retreat_m: float = 0.002,
) -> tuple[float, float]:
    """Return the shallow probe and retreat gaps for an opt-in recovery demo."""

    if not 0 <= probe_gap_m < 0.016:
        raise ValueError("probe_gap_m must place the prong tips just inside the mouth")
    if not 0 < retreat_m <= 0.004:
        raise ValueError("retreat_m must be in (0, 0.004]")
    retreat_gap_m = probe_gap_m + retreat_m
    if retreat_gap_m > 0.016:
        raise ValueError("shallow recovery may retreat at most to the mouth boundary")
    return probe_gap_m, retreat_gap_m


def _pose_error(desired: sapien.Pose, actual: sapien.Pose) -> tuple[float, float]:
    relative = desired.inv() * actual
    pos_max = float(np.max(np.abs(np.asarray(relative.p, dtype=np.float64))))
    quat = np.asarray(relative.q, dtype=np.float64)
    quat_vec_norm = float(np.linalg.norm(quat[1:]))
    return pos_max, quat_vec_norm


def segment_nonconvergence_is_fatal(
    *,
    contact_phase: bool,
    contact_hard_gate: bool,
    outside_hard_gate: bool = True,
    final_segment: bool = False,
    final_hard_gate: bool = False,
) -> bool:
    """Return whether failure to match an intermediate waypoint rejects a rollout.

    Legacy versions hard-gate outside waypoints.  Newer collectors may treat
    both outside and contact waypoints as bounded attempts, then rely on the
    final target and joint-delta replay checks to reject genuinely bad paths.
    """

    return (
        (contact_phase and contact_hard_gate)
        or (not contact_phase and outside_hard_gate)
        or (final_segment and final_hard_gate)
    )


def should_stop_on_success(*, success: bool, complete_after_success: bool) -> bool:
    """Only legacy collectors stop as soon as ManiSkill's loose threshold fires."""

    return success and not complete_after_success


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
    contact_step_m: float = 0.002,
    shallow_recovery_variant_id: int | None = None,
    shallow_recovery_scale: float = 0.5,
    shallow_probe_gap_m: float = 0.014,
    shallow_retreat_m: float = 0.002,
    shallow_recovery_hard_gate: bool = True,
    shallow_realign_max_corrections: int = 4,
    perturbed_staging_gap_m: float | None = None,
):
    """Run slow closed-loop alignment and progressive Charger insertion."""

    env.reset(seed=seed)
    assert env.unwrapped.control_mode in ("pd_joint_pos", "pd_joint_pos_vel")
    velocity_limit = float(os.environ.get("OPENPI_CHARGER_SLOWALIGN_JOINT_VEL", "0.35"))
    acceleration_limit = float(os.environ.get("OPENPI_CHARGER_SLOWALIGN_JOINT_ACC", "0.35"))
    planner = PandaArmMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
        joint_vel_limits=velocity_limit,
        joint_acc_limits=acceleration_limit,
    )
    _guard_zero_step_paths(planner)
    env = env.unwrapped
    variant = get_recovery_variant(
        variant_id,
        traj_seed=traj_seed,
        route_seed=route_seed,
        planner_attempt=planner_attempt,
    )

    def move(target: sapien.Pose, stage: str, *, settle_steps: int = 0):
        result = planner.move_to_pose_with_screw(target, refine_steps=settle_steps)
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
    result = move(grasp_pose, "grasp", settle_steps=2)
    if result == -1:
        planner.close()
        return result
    gripper_close_steps = int(os.environ.get("OPENPI_CHARGER_GRIPPER_CLOSE_STEPS", "6"))
    planner.close_gripper(t=gripper_close_steps)
    if not bool(env.agent.is_grasping(env.charger)[0].item()):
        LOG.info("env_seed=%s traj_seed=%d variant=%s failed_stage=grasp_contact", seed, traj_seed, variant.name)
        planner.close()
        return -1

    pre_insert_gap = float(os.environ.get("OPENPI_CHARGER_SLOWALIGN_PRE_INSERT_GAP", "0.04"))
    pre_insert_gap += variant.standoff_extra_m
    gaps = progressive_gap_schedule(pre_insert_gap, contact_step_m=contact_step_m)
    if not 0 < shallow_recovery_scale <= 1:
        raise ValueError("shallow_recovery_scale must be in (0, 1]")
    if shallow_realign_max_corrections <= 0:
        raise ValueError("shallow_realign_max_corrections must be positive")
    contact_hard_gate = os.environ.get("OPENPI_CHARGER_SLOWALIGN_CONTACT_HARD_GATE", "1") == "1"
    outside_hard_gate = os.environ.get("OPENPI_CHARGER_SLOWALIGN_OUTSIDE_HARD_GATE", "1") == "1"
    preinsert_hard_gate = os.environ.get("OPENPI_CHARGER_SLOWALIGN_PREINSERT_HARD_GATE", "1") == "1"
    perturbed_preinsert_max_corrections = int(
        os.environ.get("OPENPI_CHARGER_SLOWALIGN_PERTURBED_PREINSERT_MAX_CORRECTIONS", "3")
    )
    preinsert_max_corrections = int(
        os.environ.get("OPENPI_CHARGER_SLOWALIGN_PREINSERT_MAX_CORRECTIONS", "8")
    )
    outside_max_corrections = int(os.environ.get("OPENPI_CHARGER_SLOWALIGN_OUTSIDE_MAX_CORRECTIONS", "2"))
    contact_max_corrections = int(os.environ.get("OPENPI_CHARGER_SLOWALIGN_CONTACT_MAX_CORRECTIONS", "3"))
    outside_position_tolerance = float(
        os.environ.get("OPENPI_CHARGER_SLOWALIGN_OUTSIDE_POSITION_TOLERANCE", "0.001")
    )
    complete_after_success = os.environ.get("OPENPI_CHARGER_SLOWALIGN_COMPLETE_AFTER_SUCCESS", "0") == "1"
    final_hard_gate = os.environ.get("OPENPI_CHARGER_SLOWALIGN_FINAL_HARD_GATE", "0") == "1"
    grasp_bias_pose = sapien.Pose()

    def move_object_closed_loop(
        desired_charger_pose: sapien.Pose,
        stage: str,
        *,
        max_corrections: int,
        position_tolerance: float,
        quaternion_tolerance: float,
    ):
        nonlocal grasp_bias_pose
        last_result = -1
        for correction_index in range(max_corrections):
            commanded_charger_pose = desired_charger_pose * grasp_bias_pose.inv()
            correction = commanded_charger_pose * env.charger.pose.sp.inv()
            target_tcp_pose = correction * env.agent.tcp.pose.sp
            last_result = move(
                target_tcp_pose,
                f"{stage}_correction_{correction_index}",
                settle_steps=2,
            )
            if last_result == -1:
                return last_result, False
            if not bool(env.agent.is_grasping(env.charger)[0].item()):
                LOG.info("env_seed=%s traj_seed=%d variant=%s failed_stage=%s_grasp_lost", seed, traj_seed, variant.name, stage)
                return -1, False
            actual_charger_pose = env.charger.pose.sp
            observed_bias = commanded_charger_pose.inv() * actual_charger_pose
            pos_error, quat_error = _pose_error(desired_charger_pose, actual_charger_pose)
            LOG.debug(
                "env_seed=%s variant=%s stage=%s correction=%d pos_error=%.6f quat_vec=%.6f",
                seed,
                variant.name,
                stage,
                correction_index,
                pos_error,
                quat_error,
            )
            grasp_bias_pose = observed_bias
            if pos_error <= position_tolerance and quat_error <= quaternion_tolerance:
                return last_result, True
        return last_result, False

    desired_pre_insert = env.goal_pose.sp * sapien.Pose([-gaps[0], 0.0, 0.0])
    if not variant.is_nominal:
        perturbation = _perturbation_pose(variant)
        if perturbed_staging_gap_m is not None:
            if perturbed_staging_gap_m <= gaps[0]:
                raise ValueError("perturbed_staging_gap_m must exceed the pre-insert gap")
            desired_perturbed_staging = (
                env.goal_pose.sp * sapien.Pose([-perturbed_staging_gap_m, 0.0, 0.0]) * perturbation
            )
            result, _ = move_object_closed_loop(
                desired_perturbed_staging,
                "perturbed_staging",
                max_corrections=1,
                position_tolerance=0.002,
                quaternion_tolerance=0.01,
            )
            if result == -1:
                planner.close()
                return result
        desired_perturbed = desired_pre_insert * perturbation
        result, _ = move_object_closed_loop(
            desired_perturbed,
            "perturbed_preinsert",
            max_corrections=perturbed_preinsert_max_corrections,
            position_tolerance=0.001,
            quaternion_tolerance=0.01,
        )
        if result == -1:
            planner.close()
            return result

    # Outside contact, explicitly estimate and compensate in-hand pose bias.
    result, aligned = move_object_closed_loop(
        desired_pre_insert,
        "preinsert_align",
        max_corrections=preinsert_max_corrections,
        position_tolerance=0.0005,
        quaternion_tolerance=0.005,
    )
    if result == -1 or (not aligned and preinsert_hard_gate):
        LOG.info("env_seed=%s traj_seed=%d variant=%s failed_stage=preinsert_not_aligned", seed, traj_seed, variant.name)
        planner.close()
        return -1
    if not aligned:
        LOG.info(
            "env_seed=%s traj_seed=%d variant=%s stage=preinsert_not_aligned_continuing",
            seed,
            traj_seed,
            variant.name,
        )

    def scaled_perturbation(scale: float) -> sapien.Pose:
        scaled = type(variant)(
            **{
                **variant.as_dict(),
                "offset_y_m": variant.offset_y_m * scale,
                "offset_z_m": variant.offset_z_m * scale,
                "rotation_y_rad": variant.rotation_y_rad * scale,
                "rotation_z_rad": variant.rotation_z_rad * scale,
            }
        )
        return _perturbation_pose(scaled)

    # Advance from 4 cm to the 16 mm mouth boundary, then through contact in
    # bounded steps. Every target is recomputed from the observed charger pose.
    for segment_index, gap in enumerate(gaps[1:], start=1):
        desired = env.goal_pose.sp * sapien.Pose([-gap, 0.0, 0.0])
        contact_phase = gap < 0.016
        result, converged = move_object_closed_loop(
            desired,
            f"progressive_insert_{segment_index:02d}_gap_{gap:.3f}",
            max_corrections=contact_max_corrections if contact_phase else outside_max_corrections,
            position_tolerance=0.0015 if contact_phase else outside_position_tolerance,
            quaternion_tolerance=0.01,
        )
        if result == -1:
            planner.close()
            return result

        # V9 opts only its fourth trajectory into one simple recovery example:
        # make one shallow, slightly misaligned probe at the mouth, retreat to
        # the boundary, align there, and then resume the ordinary insertion.
        if shallow_recovery_variant_id == variant.variant_id and math.isclose(gap, 0.016, abs_tol=1e-9):
            probe_gap, retreat_gap = shallow_recovery_gaps(
                probe_gap_m=shallow_probe_gap_m,
                retreat_m=shallow_retreat_m,
            )
            offset = scaled_perturbation(shallow_recovery_scale)
            recovery_stages = (
                ("shallow_probe", env.goal_pose.sp * sapien.Pose([-probe_gap, 0.0, 0.0]) * offset, 1, False),
                ("shallow_retreat", env.goal_pose.sp * sapien.Pose([-retreat_gap, 0.0, 0.0]) * offset, 1, False),
                (
                    "shallow_realign",
                    env.goal_pose.sp * sapien.Pose([-retreat_gap, 0.0, 0.0]),
                    shallow_realign_max_corrections,
                    shallow_recovery_hard_gate,
                ),
            )
            for recovery_stage, recovery_target, corrections, require_alignment in recovery_stages:
                result, recovery_aligned = move_object_closed_loop(
                    recovery_target,
                    recovery_stage,
                    max_corrections=corrections,
                    position_tolerance=0.0005,
                    quaternion_tolerance=0.005,
                )
                if result == -1 or (require_alignment and not recovery_aligned):
                    LOG.info(
                        "env_seed=%s traj_seed=%d variant=%s failed_stage=%s aligned=%s",
                        seed,
                        traj_seed,
                        variant.name,
                        recovery_stage,
                        recovery_aligned,
                    )
                    planner.close()
                    return -1
            LOG.info(
                "env_seed=%s traj_seed=%d variant=%s shallow_recovery_complete "
                "probe_gap=%.4f retreat_gap=%.4f scale=%.3f realign_max_corrections=%d realigned=%s",
                seed,
                traj_seed,
                variant.name,
                probe_gap,
                retreat_gap,
                shallow_recovery_scale,
                shallow_realign_max_corrections,
                recovery_aligned,
            )
        success_now = bool(env.evaluate()["success"][0].item())
        if should_stop_on_success(success=success_now, complete_after_success=complete_after_success):
            break
        final_segment = math.isclose(gap, 0.0, abs_tol=1e-9)
        if not converged and segment_nonconvergence_is_fatal(
            contact_phase=contact_phase,
            contact_hard_gate=contact_hard_gate,
            outside_hard_gate=outside_hard_gate,
            final_segment=final_segment,
            final_hard_gate=final_hard_gate,
        ):
            LOG.info(
                "env_seed=%s traj_seed=%d variant=%s failed_stage=segment_%d_not_converged gap=%.4f",
                seed,
                traj_seed,
                variant.name,
                segment_index,
                gap,
            )
            planner.close()
            return -1
        if not converged:
            LOG.info(
                "env_seed=%s traj_seed=%d variant=%s stage=segment_%d_not_converged_continuing gap=%.4f",
                seed,
                traj_seed,
                variant.name,
                segment_index,
                gap,
            )

    success = bool(env.evaluate()["success"][0].item())
    LOG.info(
        "env_seed=%s traj_seed=%d variant=%s slowalign_success=%s elapsed_steps=%d",
        seed,
        traj_seed,
        variant.name,
        success,
        planner.elapsed_steps,
    )
    planner.close()
    return result if success else -1
