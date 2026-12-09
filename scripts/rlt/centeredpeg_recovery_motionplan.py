"""Parameterized CenteredPeg expert with local pre-insertion recovery paths.

The task goal and environment reset are unchanged.  ``env_seed`` controls the
scene, while ``traj_seed`` only selects a bounded waypoint perturbation outside
the hole.  Every recovery trajectory returns to the same exact pre-insertion
pose before running ManiSkill's original refinement and insertion sequence.
"""

from __future__ import annotations

import dataclasses
import logging
import math

from mani_skill.envs.tasks import PegInsertionSideEnv
from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
import numpy as np
import sapien

LOG = logging.getLogger("centeredpeg_recovery_motionplan")


@dataclasses.dataclass(frozen=True)
class RecoveryVariant:
    """One reproducible perturbation of the pre-insertion waypoint."""

    variant_id: int
    name: str
    offset_x_m: float = 0.0
    offset_y_m: float = 0.0
    offset_z_m: float = 0.0
    rotation_y_rad: float = 0.0
    rotation_z_rad: float = 0.0
    grasp_offset_x_m: float = 0.0
    reach_offset_z_m: float = 0.0
    standoff_offset_x_m: float = 0.0

    @property
    def is_nominal(self) -> bool:
        return self.variant_id == 0

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "variant_id": self.variant_id,
            "variant": self.name,
            "offset_x_m": self.offset_x_m,
            "offset_y_m": self.offset_y_m,
            "offset_z_m": self.offset_z_m,
            "rotation_y_rad": self.rotation_y_rad,
            "rotation_z_rad": self.rotation_z_rad,
            "grasp_offset_x_m": self.grasp_offset_x_m,
            "reach_offset_z_m": self.reach_offset_z_m,
            "standoff_offset_x_m": self.standoff_offset_x_m,
        }


DEFAULT_VARIANT_IDS = tuple(range(10))
RANDOM_RECOVERY_VARIANT_IDS = (10, 11, 12)
CONTINUOUS_HOLE_VARIANT_IDS = tuple(range(13, 22))
ALL_VARIANT_IDS = (*DEFAULT_VARIANT_IDS, *RANDOM_RECOVERY_VARIANT_IDS, *CONTINUOUS_HOLE_VARIANT_IDS)


def _random_translation(rng: np.random.Generator) -> tuple[float, float]:
    """Sample a direction-balanced 0.75--2.0 mm Y/Z recovery offset."""

    direction = float(rng.uniform(-math.pi, math.pi))
    radius = float(rng.uniform(0.00075, 0.0020))
    return radius * math.cos(direction), radius * math.sin(direction)


def _random_yz_annulus(
    rng: np.random.Generator,
    radius_min_m: float,
    radius_max_m: float,
) -> tuple[float, float]:
    """Sample uniformly by area in an annulus around the insertion axis."""

    direction = float(rng.uniform(-math.pi, math.pi))
    radius = math.sqrt(float(rng.uniform(radius_min_m**2, radius_max_m**2)))
    return radius * math.cos(direction), radius * math.sin(direction)


def _random_tilt(
    rng: np.random.Generator,
    angle_min_deg: float,
    angle_max_deg: float,
) -> tuple[float, float]:
    """Sample a signed tilt around one axis tangent to the hole."""

    angle = math.radians(float(rng.uniform(angle_min_deg, angle_max_deg)))
    if bool(rng.integers(0, 2)):
        angle = -angle
    if bool(rng.integers(0, 2)):
        return angle, 0.0
    return 0.0, angle


def get_recovery_variant(
    variant_id: int,
    *,
    traj_seed: int,
    route_seed: int | None = None,
    planner_attempt: int = 0,
) -> RecoveryVariant:
    """Return a nominal, bucketed recovery, or random recovery path.

    Variant IDs define balanced direction/range buckets, while ``traj_seed``
    samples the exact magnitude within that bucket. Variants 1--4 use 0.75--
    1.25 mm offsets, variants 5--8 use 1.5--2.0 mm offsets, and variant 9 is a
    reproducible mixed Y/Z + 0.5--1.0 degree angular perturbation. All offsets
    are applied while the peg is still outside the hole. Variants 10 and 11
    independently sample a direction-balanced 0.75--2.0 mm Y/Z translation;
    variant 12 adds a signed 0.5--1.0 degree rotation around Y or Z.
    """

    if variant_id not in ALL_VARIANT_IDS:
        raise ValueError(f"Unknown recovery variant {variant_id}; expected one of {ALL_VARIANT_IDS}")
    rng = np.random.default_rng(traj_seed)
    route_rng = np.random.default_rng(traj_seed if route_seed is None else route_seed)
    route_kwargs: dict[str, float] = {}
    if planner_attempt > 0:
        # Retry only within the same environment. These bounded changes offer
        # alternative IK/screw paths without changing the object poses or goal.
        route_kwargs = {
            # Move the grasp point along the peg's long axis. The previous
            # +/-3 mm interval repeatedly hit the same bad grasp region for
            # some fixed scenes (notably env_seed=8). These limits stay on the
            # shortest possible peg while covering meaningfully different
            # grasp locations.
            "grasp_offset_x_m": float(route_rng.uniform(-0.025, 0.035)),
            "reach_offset_z_m": float(route_rng.uniform(-0.015, 0.015)),
            "standoff_offset_x_m": float(route_rng.uniform(-0.010, 0.0)),
        }
    if variant_id == 0:
        name = "nominal" if planner_attempt == 0 else "nominal_route_retry"
        return RecoveryVariant(0, name, **route_kwargs)

    if variant_id in (10, 11):
        offset_y, offset_z = _random_translation(rng)
        suffix = "a" if variant_id == 10 else "b"
        return RecoveryVariant(
            variant_id,
            f"recover_random_translation_{suffix}",
            offset_y_m=offset_y,
            offset_z_m=offset_z,
            **route_kwargs,
        )
    if variant_id == 12:
        offset_y, offset_z = _random_translation(rng)
        angle_axis = "y" if bool(rng.integers(0, 2)) else "z"
        angle_sign = -1.0 if bool(rng.integers(0, 2)) else 1.0
        angle = math.radians(float(rng.uniform(0.5, 1.0))) * angle_sign
        return RecoveryVariant(
            12,
            "recover_random_translation_angle",
            offset_y_m=offset_y,
            offset_z_m=offset_z,
            rotation_y_rad=angle if angle_axis == "y" else 0.0,
            rotation_z_rad=angle if angle_axis == "z" else 0.0,
            **route_kwargs,
        )

    if variant_id in CONTINUOUS_HOLE_VARIANT_IDS:
        # This recipe deliberately spends only 30% of its budget on easy and
        # medium translations. The rest covers coupled translation/tilt and
        # axial approach or back-off states that the fixed Y/Z buckets omit.
        if variant_id == 13:
            offset_y, offset_z = _random_yz_annulus(rng, 0.0005, 0.0010)
            return RecoveryVariant(
                variant_id,
                "recover_hole_easy_yz",
                offset_y_m=offset_y,
                offset_z_m=offset_z,
                **route_kwargs,
            )
        if variant_id in (14, 15):
            offset_y, offset_z = _random_yz_annulus(rng, 0.0010, 0.0020)
            return RecoveryVariant(
                variant_id,
                f"recover_hole_medium_yz_{variant_id - 13}",
                offset_y_m=offset_y,
                offset_z_m=offset_z,
                **route_kwargs,
            )
        if variant_id in (16, 17, 18):
            offset_y, offset_z = _random_yz_annulus(rng, 0.0015, 0.0025)
            rotation_y, rotation_z = _random_tilt(rng, 0.5, 1.5)
            return RecoveryVariant(
                variant_id,
                f"recover_hole_hard_yz_tilt_{variant_id - 15}",
                offset_y_m=offset_y,
                offset_z_m=offset_z,
                rotation_y_rad=rotation_y,
                rotation_z_rad=rotation_z,
                **route_kwargs,
            )
        if variant_id in (19, 20):
            offset_y, offset_z = _random_yz_annulus(rng, 0.00075, 0.00175)
            rotation_y, rotation_z = _random_tilt(rng, 0.25, 1.0)
            if variant_id == 19:
                # Move closer to the entrance, then back off to the exact
                # standoff before retrying the insertion.
                offset_x = float(rng.uniform(0.002, 0.007))
                name = "recover_hole_axial_near_backoff"
            else:
                # Begin farther outside and approach the exact standoff.
                offset_x = -float(rng.uniform(0.003, 0.010))
                name = "recover_hole_axial_far_approach"
            return RecoveryVariant(
                variant_id,
                name,
                offset_x_m=offset_x,
                offset_y_m=offset_y,
                offset_z_m=offset_z,
                rotation_y_rad=rotation_y,
                rotation_z_rad=rotation_z,
                **route_kwargs,
            )

        offset_y, offset_z = _random_yz_annulus(rng, 0.0020, 0.0030)
        rotation_y, rotation_z = _random_tilt(rng, 0.8, 1.8)
        offset_x = float(rng.uniform(-0.004, 0.006))
        return RecoveryVariant(
            variant_id,
            "recover_hole_hard_xyz_tilt",
            offset_x_m=offset_x,
            offset_y_m=offset_y,
            offset_z_m=offset_z,
            rotation_y_rad=rotation_y,
            rotation_z_rad=rotation_z,
            **route_kwargs,
        )

    small_offset = float(rng.uniform(0.00075, 0.00125))
    large_offset = float(rng.uniform(0.0015, 0.0020))
    variants = {
        1: RecoveryVariant(1, "recover_y_pos_1mm", offset_y_m=small_offset, **route_kwargs),
        2: RecoveryVariant(2, "recover_y_neg_1mm", offset_y_m=-small_offset, **route_kwargs),
        3: RecoveryVariant(3, "recover_z_pos_1mm", offset_z_m=small_offset, **route_kwargs),
        4: RecoveryVariant(4, "recover_z_neg_1mm", offset_z_m=-small_offset, **route_kwargs),
        5: RecoveryVariant(5, "recover_y_pos_2mm", offset_y_m=large_offset, **route_kwargs),
        6: RecoveryVariant(6, "recover_y_neg_2mm", offset_y_m=-large_offset, **route_kwargs),
        7: RecoveryVariant(7, "recover_z_pos_2mm", offset_z_m=large_offset, **route_kwargs),
        8: RecoveryVariant(8, "recover_z_neg_2mm", offset_z_m=-large_offset, **route_kwargs),
    }
    if variant_id in variants:
        return variants[variant_id]

    y_sign, z_sign, angle_sign, angle_axis = rng.choice([-1.0, 1.0], size=4)
    mixed_y = float(rng.uniform(0.00075, 0.00125)) * float(y_sign)
    mixed_z = float(rng.uniform(0.00075, 0.00125)) * float(z_sign)
    angle = math.radians(float(rng.uniform(0.5, 1.0))) * float(angle_sign)
    return RecoveryVariant(
        9,
        "recover_mixed_yz_angle",
        offset_y_m=mixed_y,
        offset_z_m=mixed_z,
        rotation_y_rad=angle if angle_axis > 0 else 0.0,
        rotation_z_rad=angle if angle_axis < 0 else 0.0,
        **route_kwargs,
    )


def _axis_angle_pose(axis: str, angle: float) -> sapien.Pose:
    half = angle / 2.0
    if axis == "y":
        quaternion = [math.cos(half), 0.0, math.sin(half), 0.0]
    elif axis == "z":
        quaternion = [math.cos(half), 0.0, 0.0, math.sin(half)]
    else:  # pragma: no cover - private helper only has two callers
        raise ValueError(f"Unsupported rotation axis: {axis}")
    return sapien.Pose(q=quaternion)


def _perturbation_pose(variant: RecoveryVariant) -> sapien.Pose:
    pose = sapien.Pose([variant.offset_x_m, variant.offset_y_m, variant.offset_z_m])
    if variant.rotation_y_rad:
        pose = pose * _axis_angle_pose("y", variant.rotation_y_rad)
    if variant.rotation_z_rad:
        pose = pose * _axis_angle_pose("z", variant.rotation_z_rad)
    return pose


def _pose_position_list(pose: sapien.Pose) -> list[float]:
    position = pose.p[0].detach().cpu().numpy()
    return np.round(position, 5).tolist()


def _pose_quaternion_list(pose: sapien.Pose) -> list[float]:
    quaternion = pose.q[0].detach().cpu().numpy()
    return np.round(quaternion, 5).tolist()


def _guard_zero_step_paths(planner: PandaArmMotionPlanningSolver) -> None:
    """Make successful zero-length screw plans produce one recorded no-op step.

    MPLib can report ``Success`` with an empty position array when the target is
    already within tolerance. ManiSkill's upstream ``follow_path`` assumes at
    least one waypoint and otherwise returns uninitialized ``obs`` variables.
    Keeping the current arm target for one control step preserves collector and
    replay alignment without changing the requested pose.
    """

    upstream_follow_path = planner.follow_path

    def follow_path_allow_zero(result, refine_steps: int = 0):
        if result["position"].shape[0] > 0:
            return upstream_follow_path(result, refine_steps=refine_steps)

        LOG.info("MPLib returned a successful zero-step path; recording one no-op control step")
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
    env: PegInsertionSideEnv,
    seed: int | None = None,
    *,
    debug: bool = False,
    vis: bool = False,
    traj_seed: int = 0,
    route_seed: int | None = None,
    variant_id: int = 0,
    planner_attempt: int = 0,
):
    """Run ManiSkill's expert, optionally adding one local recovery waypoint."""

    env.reset(seed=seed)
    assert env.unwrapped.control_mode in ["pd_joint_pos", "pd_joint_pos_vel"], env.unwrapped.control_mode
    planner = PandaArmMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
        joint_vel_limits=0.75,
        joint_acc_limits=0.75,
    )
    _guard_zero_step_paths(planner)
    env = env.unwrapped
    variant = get_recovery_variant(
        variant_id,
        traj_seed=traj_seed,
        route_seed=route_seed,
        planner_attempt=planner_attempt,
    )

    finger_length = 0.025
    obb = get_actor_obb(env.peg)
    approaching = np.array([0, 0, -1])
    target_closing = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    peg_init_pose = env.peg.pose

    grasp_info = compute_grasp_info_by_obb(
        obb,
        approaching=approaching,
        target_closing=target_closing,
        depth=finger_length,
    )
    closing, center = grasp_info["closing"], grasp_info["center"]
    grasp_pose = env.agent.build_grasp_pose(approaching, closing, center)
    grasp_offset_x = -max(0.05, env.peg_half_sizes[0, 0].item() / 2 + 0.01) + variant.grasp_offset_x_m
    grasp_offset = sapien.Pose([grasp_offset_x, 0, 0])
    grasp_pose = grasp_pose * grasp_offset

    reach_pose = grasp_pose * sapien.Pose([0, 0, -0.05 + variant.reach_offset_z_m])
    result = planner.move_to_pose_with_screw(reach_pose)
    if result == -1:
        LOG.info("env_seed=%s traj_seed=%d variant=%s failed_stage=reach", seed, traj_seed, variant.name)
        return result
    result = planner.move_to_pose_with_screw(grasp_pose)
    if result == -1:
        LOG.info("env_seed=%s traj_seed=%d variant=%s failed_stage=grasp", seed, traj_seed, variant.name)
        return result
    planner.close_gripper()
    grasped = bool(env.agent.is_grasping(env.peg)[0].item())
    LOG.debug(
        "env_seed=%s traj_seed=%d stage=post_grasp grasped=%s peg_p=%s tcp_p=%s goal_p=%s",
        seed,
        traj_seed,
        grasped,
        _pose_position_list(env.peg.pose),
        _pose_position_list(env.agent.tcp.pose),
        _pose_position_list(env.goal_pose),
    )
    if not grasped:
        LOG.info(
            "env_seed=%s traj_seed=%d variant=%s failed_stage=grasp_contact",
            seed,
            traj_seed,
            variant.name,
        )
        planner.close()
        return -1

    insert_pose = env.goal_pose * peg_init_pose.inv() * grasp_pose
    pre_insert_offset = sapien.Pose([-0.01 - env.peg_half_sizes[0, 0].item() + variant.standoff_offset_x_m, 0, 0])
    exact_pre_insert_pose = insert_pose * pre_insert_offset

    if variant.is_nominal:
        pre_insert_pose = exact_pre_insert_pose
        result = planner.move_to_pose_with_screw(pre_insert_pose)
        if result == -1:
            LOG.info("env_seed=%s traj_seed=%d variant=%s failed_stage=preinsert", seed, traj_seed, variant.name)
            return result
    else:
        perturbed_pre_insert_pose = exact_pre_insert_pose * _perturbation_pose(variant)
        result = planner.move_to_pose_with_screw(perturbed_pre_insert_pose)
        if result == -1:
            LOG.info(
                "env_seed=%s traj_seed=%d variant=%s failed_stage=perturbed_preinsert",
                seed,
                traj_seed,
                variant.name,
            )
            return result

        # This is the supervised recovery segment: the task goal is unchanged,
        # and the expert corrects the bounded offset before making contact.
        pre_insert_pose = exact_pre_insert_pose
        result = planner.move_to_pose_with_screw(pre_insert_pose)
        if result == -1:
            LOG.info("env_seed=%s traj_seed=%d variant=%s failed_stage=recovery", seed, traj_seed, variant.name)
            return result

    LOG.debug(
        "env_seed=%s traj_seed=%d stage=post_preinsert grasped=%s peg_p=%s tcp_p=%s",
        seed,
        traj_seed,
        bool(env.agent.is_grasping(env.peg)[0].item()),
        _pose_position_list(env.peg.pose),
        _pose_position_list(env.agent.tcp.pose),
    )

    # Tighten the peg pose at standoff using the current physical peg/TCP
    # transform. The peg settles several millimetres away from its commanded
    # pose in some grasps because of gravity and in-hand compliance. Reissuing
    # the same ideal pose cannot remove that static error, so estimate the
    # command-to-actual bias outside the hole and feed it forward.
    desired_pre_insert_peg_pose = env.goal_pose * pre_insert_offset
    commanded_pre_insert_peg_pose = desired_pre_insert_peg_pose
    grasp_bias_pose = sapien.Pose()
    for refine_index in range(8):
        correction = commanded_pre_insert_peg_pose * env.peg.pose.inv()
        pre_insert_pose = correction * env.agent.tcp.pose
        result = planner.move_to_pose_with_screw(pre_insert_pose)
        if result == -1:
            LOG.info(
                "env_seed=%s traj_seed=%d variant=%s failed_stage=refine_%d",
                seed,
                traj_seed,
                variant.name,
                refine_index,
            )
            return result
        pose_error = desired_pre_insert_peg_pose.inv() * env.peg.pose
        grasp_bias_pose = commanded_pre_insert_peg_pose.inv() * env.peg.pose
        position_error = np.asarray(_pose_position_list(pose_error))
        quaternion_error = np.asarray(_pose_quaternion_list(pose_error))
        LOG.debug(
            "env_seed=%s traj_seed=%d stage=post_refine_%d grasped=%s error_p=%s error_q=%s bias_p=%s",
            seed,
            traj_seed,
            refine_index,
            bool(env.agent.is_grasping(env.peg)[0].item()),
            _pose_position_list(pose_error),
            _pose_quaternion_list(pose_error),
            _pose_position_list(grasp_bias_pose),
        )
        if np.max(np.abs(position_error)) < 0.0005 and np.linalg.norm(quaternion_error[1:]) < 0.005:
            break
        commanded_pre_insert_peg_pose = desired_pre_insert_peg_pose * grasp_bias_pose.inv()

    # The upstream solver performs one long open-loop insertion against contact
    # forces. Some valid fixed scenes stop partway even though the joint target
    # has finished. Advance along the hole axis in short closed-loop segments,
    # recomputing the TCP correction from the current physical peg pose each
    # time. This also preserves the refinements when the peg shifts in-hand.
    pre_insert_x = -0.01 - env.peg_half_sizes[0, 0].item() + variant.standoff_offset_x_m
    for insert_index, insert_x in enumerate(np.linspace(pre_insert_x, 0.0, num=25)[1:]):
        desired_peg_pose = env.goal_pose * sapien.Pose([float(insert_x), 0, 0])
        segment_converged = False
        commanded_peg_pose = desired_peg_pose * grasp_bias_pose.inv()
        for correction_index in range(3):
            correction = commanded_peg_pose * env.peg.pose.inv()
            target_tcp_pose = correction * env.agent.tcp.pose
            result = planner.move_to_pose_with_screw(target_tcp_pose)
            if result == -1:
                LOG.info(
                    "env_seed=%s traj_seed=%d variant=%s failed_stage=insert_segment_%d_correction_%d",
                    seed,
                    traj_seed,
                    variant.name,
                    insert_index,
                    correction_index,
                )
                return result
            pose_error = desired_peg_pose.inv() * env.peg.pose
            observed_bias_pose = commanded_peg_pose.inv() * env.peg.pose
            LOG.debug(
                "env_seed=%s traj_seed=%d stage=insert_%d_correction_%d error_p=%s error_q=%s",
                seed,
                traj_seed,
                insert_index,
                correction_index,
                _pose_position_list(pose_error),
                _pose_quaternion_list(pose_error),
            )
            if bool(env.evaluate()["success"][0].item()):
                break
            position_error = np.asarray(_pose_position_list(pose_error))
            quaternion_error = np.asarray(_pose_quaternion_list(pose_error))
            segment_converged = bool(
                np.max(np.abs(position_error)) < 0.002 and np.linalg.norm(quaternion_error[1:]) < 0.01
            )
            if segment_converged:
                break
            # Adapt the feed-forward estimate while approaching the hole.
            grasp_bias_pose = observed_bias_pose
            commanded_peg_pose = desired_peg_pose * grasp_bias_pose.inv()
        if bool(env.evaluate()["success"][0].item()):
            break
        if not segment_converged:
            LOG.info(
                "env_seed=%s traj_seed=%d variant=%s failed_stage=insert_segment_%d_not_converged",
                seed,
                traj_seed,
                variant.name,
                insert_index,
            )
            planner.close()
            return -1
    final_info = result[-1] if isinstance(result, tuple) and result else None
    LOG.info(
        "env_seed=%s traj_seed=%d variant=%s planner_attempt=%d final_grasped=%s peg_p=%s tcp_p=%s final_info=%s",
        seed,
        traj_seed,
        variant.name,
        planner_attempt,
        bool(env.agent.is_grasping(env.peg)[0].item()),
        _pose_position_list(env.peg.pose),
        _pose_position_list(env.agent.tcp.pose),
        final_info,
    )
    planner.close()
    return result
