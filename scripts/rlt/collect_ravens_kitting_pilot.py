#!/usr/bin/env python3
"""Collect strict-seed motion-planned ``RavensKitting-v1`` trajectories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import gymnasium as gym
import imageio
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from mani_skill.utils.wrappers.record import RecordEpisode
import numpy as np
from PIL import Image
from PIL import ImageDraw
import sapien
from transforms3d.euler import euler2quat

from openpi.rlt import assembling_kits
from openpi.rlt import ravens_kitting_env

RECOVERY_VARIANT_NAMES = (
    "nominal",
    "alternate_grasp",
    "yaw_realign",
    "contact_backoff_realign",
)

# Variant 2 starts only after the grasped piece has been staged 60 mm above
# the slot, so it can safely teach global in-plane rotation without scraping
# the fixture.  Put 180 degrees first so the one-seed smoke exercises the
# hardest orientation; the 100-seed collection then cycles through all bins.
YAW_RECOVERY_DEGREES = (180.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 135.0, -135.0)
PRE_RELEASE_TILT_TOLERANCE_RAD = np.deg2rad(0.35)


def _to_rgb8(value: Any) -> np.ndarray:
    """Convert one batched or unbatched ManiSkill RGB image to uint8 HWC."""
    try:
        import torch

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
    except Exception:
        pass
    image = np.asarray(value)
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"Expected HWC RGB/RGBA image, got shape={image.shape}.")
    image = image[..., :3]
    if np.issubdtype(image.dtype, np.floating):
        image = image * 255.0
    return image.clip(0, 255).astype(np.uint8)


def _dual_view_frame(obs: dict[str, Any]) -> np.ndarray:
    """Compose the policy's base and wrist observations left-to-right."""
    sensors = obs["sensor_data"]
    base_name = next(name for name in ("3rd_view_camera", "base_camera") if name in sensors)
    wrist_name = next(name for name in ("wide_hand_camera", "hand_camera") if name in sensors)
    base = _to_rgb8(sensors[base_name]["rgb"])
    wrist = _to_rgb8(sensors[wrist_name]["rgb"])
    if base.shape[:2] != wrist.shape[:2]:
        raise ValueError(f"Base/wrist image sizes differ: {base.shape} versus {wrist.shape}.")
    frame = np.concatenate((base, wrist), axis=1)
    # Compact in-frame labels keep the two panels unambiguous without changing
    # their dimensions or the camera pixels used by the recorded observation.
    frame[:22, :62] = 0
    frame[:22, base.shape[1] : base.shape[1] + 72] = 0
    canvas = Image.fromarray(frame)
    draw = ImageDraw.Draw(canvas)
    draw.text((7, 5), "BASE", fill=(255, 255, 255))
    draw.text((base.shape[1] + 7, 5), "WRIST", fill=(255, 255, 255))
    return np.asarray(canvas)


class DualViewVideoRecorder(gym.Wrapper):
    """Stream base+wrist observations to one temporary MP4 per attempt."""

    def __init__(self, env: gym.Env, *, output_dir: Path, fps: int):
        super().__init__(env)
        self.output_dir = output_dir
        self.fps = fps
        self._temporary_path = output_dir / ".base_wrist_current.mp4"
        self._writer: Any | None = None

    def _close_writer(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def reset(self, **kwargs):
        self._close_writer()
        self._temporary_path.unlink(missing_ok=True)
        obs, info = self.env.reset(**kwargs)
        self._writer = imageio.get_writer(self._temporary_path, fps=self.fps, quality=5)
        self._writer.append_data(_dual_view_frame(obs))
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self._writer is not None:
            self._writer.append_data(_dual_view_frame(obs))
        return obs, reward, terminated, truncated, info

    def flush_dual_video(self, *, name: str, save: bool) -> str | None:
        self._close_writer()
        if not self._temporary_path.exists():
            return None
        if not save:
            self._temporary_path.unlink()
            return None
        destination = self.output_dir / f"{name}_base_wrist.mp4"
        self._temporary_path.replace(destination)
        return destination.name

    def close(self) -> None:
        self._close_writer()
        self._temporary_path.unlink(missing_ok=True)
        super().close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-success", type=int, default=4)
    parser.add_argument("--shape-ids", type=str, default="15")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=50,
        help="Maximum route attempts for each required reset seed; failed seeds are never skipped.",
    )
    parser.add_argument("--max-episode-steps", type=int, default=350)
    parser.add_argument("--camera-size", type=int, default=384)
    parser.add_argument("--video-fps", type=int, default=10)
    parser.add_argument(
        "--keep-failure-videos",
        type=int,
        default=1,
        help="Keep this many rejected-attempt videos for grasp debugging.",
    )
    parser.add_argument("--asset-root", type=Path, default=None)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/smoke/ravens_kitting/maniskill_ravens_kitting_pilot4"),
    )
    return parser.parse_args()


def _scalar(value: Any) -> float:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
    except Exception:
        pass
    return float(np.asarray(value).reshape(-1)[0])


def _pose_above(pose: sapien.Pose, height: float) -> sapien.Pose:
    position = np.asarray(pose.p, dtype=np.float64).copy()
    position[2] += float(height)
    return sapien.Pose(p=position, q=pose.q)


def _object_tilt_error(base_env: Any) -> float:
    """Return the object's angular deviation from upright, independent of yaw."""
    rotation = np.asarray(base_env.obj.pose.sp.to_transformation_matrix(), dtype=np.float64)[:3, :3]
    return float(np.arccos(np.clip(rotation[2, 2], -1.0, 1.0)))


def _guard_zero_step_paths(planner: PandaArmMotionPlanningSolver) -> None:
    """Treat an already-reached MPLib target as a short hold, not an error."""
    upstream_follow_path = planner.follow_path

    def follow_path_allow_zero(result, refine_steps: int = 0):
        if result["position"].shape[0] > 0:
            return upstream_follow_path(result, refine_steps=refine_steps)

        arm_qpos = planner.robot.get_qpos()[0, : len(planner.planner.joint_vel_limits)].cpu().numpy()
        action = np.hstack([arm_qpos, planner.gripper_state])
        step_count = max(1, refine_steps)
        for _ in range(step_count):
            obs, reward, terminated, truncated, info = planner.env.step(action)
            planner.elapsed_steps += 1
            if planner.vis:
                planner.base_env.render_human()
        return obs, reward, terminated, truncated, info

    planner.follow_path = follow_path_allow_zero


def _route_variant(route_attempt: int) -> dict[str, float | bool]:
    """Deterministic grasp/transport variation without changing the reset seed."""
    offset_fractions = (0.0, -0.2, 0.2, -0.4, 0.4, -0.6, 0.6)
    pair_index = route_attempt // 2
    return {
        "grasp_long_axis_fraction": offset_fractions[pair_index % len(offset_fractions)],
        "flip_closing_axis": bool(route_attempt % 2),
        "reach_height_m": 0.08 + 0.02 * ((pair_index // len(offset_fractions)) % 4),
        "transport_height_m": 0.10 + 0.03 * ((pair_index // len(offset_fractions)) % 4),
    }


def recovery_variant_spec(seed: int, recovery_variant: int) -> dict[str, float | int | str | bool]:
    """Return one deterministic, balanced recovery curriculum variant."""
    if recovery_variant not in range(len(RECOVERY_VARIANT_NAMES)):
        raise ValueError(f"recovery_variant must be in [0, {len(RECOVERY_VARIANT_NAMES) - 1}], got {recovery_variant}")
    sign = 1.0 if int(seed) % 2 == 0 else -1.0
    spec: dict[str, float | int | str | bool] = {
        "variant_id": int(recovery_variant),
        "variant_name": RECOVERY_VARIANT_NAMES[recovery_variant],
        "grasp_route_offset": 2 if recovery_variant == 1 else 0,
        "offset_x_m": 0.0,
        "offset_y_m": 0.0,
        "yaw_error_deg": 0.0,
        "yaw_error_rad": 0.0,
        "contact_prelude": False,
        "training_segment": "full",
    }
    if recovery_variant == 2:
        yaw_error_deg = YAW_RECOVERY_DEGREES[(int(seed) - 7) % len(YAW_RECOVERY_DEGREES)]
        spec.update(
            yaw_error_deg=yaw_error_deg,
            yaw_error_rad=np.deg2rad(yaw_error_deg),
            training_segment="recovery_only",
        )
    elif recovery_variant == 3:
        spec.update(
            offset_x_m=sign * 0.0025,
            offset_y_m=-sign * 0.0015,
            yaw_error_deg=-sign * 2.0,
            yaw_error_rad=-sign * np.deg2rad(2.0),
            contact_prelude=True,
            training_segment="recovery_only",
        )
    return spec


def _goal_pose_with_planar_error(
    goal_position: np.ndarray,
    goal_yaw: float,
    spec: dict[str, float | int | str | bool],
) -> sapien.Pose:
    """Apply an XY error in the goal frame plus a world-yaw error."""
    cosine, sine = np.cos(goal_yaw), np.sin(goal_yaw)
    local_x = float(spec["offset_x_m"])
    local_y = float(spec["offset_y_m"])
    position = np.asarray(goal_position, dtype=np.float64).copy()
    position[0] += cosine * local_x - sine * local_y
    position[1] += sine * local_x + cosine * local_y
    yaw = goal_yaw + float(spec["yaw_error_rad"])
    return sapien.Pose(p=position, q=euler2quat(0.0, 0.0, yaw))


def _yaw_offset_waypoints(yaw_error_rad: float, *, reverse: bool) -> tuple[float, ...]:
    """Split a large yaw correction into screw-plannable 30-degree steps."""
    max_step = np.deg2rad(30.0)
    count = max(1, int(np.ceil(abs(float(yaw_error_rad)) / max_step)))
    endpoints = np.linspace(0.0, float(yaw_error_rad), count + 1)
    if reverse:
        endpoints = endpoints[::-1]
    return tuple(float(value) for value in endpoints[1:])


def _move_held_object_through_yaw_offsets(
    planner: PandaArmMotionPlanningSolver,
    base_env: Any,
    *,
    goal_position: np.ndarray,
    goal_yaw: float,
    object_height: float,
    yaw_offsets: tuple[float, ...],
) -> int | None:
    """Move a grasped piece through safe-height yaw waypoints."""
    last_result = None
    for yaw_offset in yaw_offsets:
        desired_object_pose = sapien.Pose(
            p=goal_position,
            q=euler2quat(0.0, 0.0, goal_yaw + yaw_offset),
        )
        target_tcp_pose = desired_object_pose * base_env.obj.pose.sp.inv() * base_env.agent.tcp.pose.sp
        last_result = planner.move_to_pose_with_screw(
            _pose_above(target_tcp_pose, object_height),
            refine_steps=4,
        )
        if last_result == -1:
            # Some goal/seed combinations put the wrist outside the local IK
            # basin partway through a large rotation (seed 68 at +135 deg is
            # one concrete case). Keep the same object-space waypoint and use
            # collision-aware joint-space planning as a route fallback.
            last_result = planner.move_to_pose_with_RRTConnect(
                _pose_above(target_tcp_pose, object_height),
                refine_steps=4,
            )
        if last_result == -1:
            return -1
        if not bool(_scalar(base_env.agent.is_grasping(base_env.obj, max_angle=85.0))):
            return -1
    return last_result


def _planned_grasp_pose(
    base_env: Any,
    shape_id: int,
    *,
    route_attempt: int,
) -> tuple[sapien.Pose, dict[str, Any]]:
    """Build an axis-aligned grasp through the shape's largest filled region."""
    fixture_path = Path(base_env.asset_root) / "fixtures" / f"{shape_id:02d}.json"
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    center_x, center_y, half_x, half_y = fixture["grasp_rectangle"]
    minimum_z, maximum_z = (float(row[2]) for row in fixture["bounds_m"])
    route = _route_variant(route_attempt)
    closing_axis = fixture["grasp_closing_axis_local"]
    if closing_axis == [1.0, 0.0]:
        center_y += float(route["grasp_long_axis_fraction"]) * half_y
    else:
        center_x += float(route["grasp_long_axis_fraction"]) * half_x
    # Grip near the top edge, not at half-height. At half-height the Panda
    # fingertips overlap the 20 mm fixture wall during release and opening the
    # jaws kicks the aligned piece sideways. A 3 mm top margin retains enough
    # side contact while keeping the fingertips above the rim.
    center_local = np.asarray([center_x, center_y, maximum_z - 0.003], dtype=np.float64)
    size_scale = _scalar(base_env.shape_scales)
    center_local[:2] *= size_scale
    closing_local = np.asarray([*closing_axis, 0.0], dtype=np.float64)
    if route["flip_closing_axis"]:
        closing_local *= -1
    object_pose = base_env.obj.pose.sp
    object_rotation = np.asarray(object_pose.to_transformation_matrix(), dtype=np.float64)[:3, :3]
    center_world = np.asarray((object_pose * sapien.Pose(p=center_local)).p, dtype=np.float64)
    closing_world = object_rotation @ closing_local
    closing_world /= np.linalg.norm(closing_world)
    approaching = np.asarray([0.0, 0.0, -1.0])
    grasp_pose = base_env.agent.build_grasp_pose(approaching, closing_world, center_world)
    return grasp_pose, {
        "grasp_center_local_m": center_local.tolist(),
        "grasp_center_world_m": center_world.tolist(),
        "grasp_closing_local": closing_local.tolist(),
        "grasp_closing_world": closing_world.tolist(),
        "grasp_width_m": float(fixture["grasp_width_m"]) * size_scale,
        "shape_scale": size_scale,
        "route_attempt": route_attempt,
        **route,
    }


def solve_one(
    env: gym.Env,
    *,
    seed: int,
    shape_id: int,
    route_attempt: int,
    recovery_variant: int = 0,
    motion_profile: str = "legacy",
) -> dict[str, Any]:
    """Use task geometry to pick, align above the rim, release, and settle."""
    if motion_profile not in (
        "legacy", "lowalign_drop_v1", "lowalign_release_v2", "rim_only_release_v4", "rim_release_4mm_v5",
        "rim_release_1mm_capped_v6", "rim_release_2mm_capped_v7", "mouth_align6_release1_v8",
        "mouth_align8_release1_v9", "mouth_align8_loose_release1_v10", "mouth_align8_gate1p5_release1_v11",
    ):
        raise ValueError(f"Unknown Kit motion profile: {motion_profile}")
    env.reset(seed=seed, options={"shape_id": int(shape_id)})
    base_env = env.unwrapped
    # Keep adjacent planner waypoints near 0.03 rad apart at either the raw
    # pilot's 20 Hz or the LeRobot interface's 10 Hz. Without this scaling,
    # lowering the control rate doubles joint-space jumps and makes otherwise
    # successful tight-clearance paths diverge during joint-delta replay.
    joint_motion_limit = min(0.6, 0.03 / float(base_env.control_timestep))
    planner = PandaArmMotionPlanningSolver(
        env,
        debug=False,
        vis=False,
        base_pose=base_env.agent.robot.pose,
        visualize_target_grasp_pose=False,
        print_env_info=False,
        joint_vel_limits=joint_motion_limit,
        joint_acc_limits=joint_motion_limit,
    )
    _guard_zero_step_paths(planner)
    last_result = None
    failure_stage = None
    recovery_spec = recovery_variant_spec(seed, recovery_variant)
    grasp_diagnostics: dict[str, Any] = {}

    def task_metadata() -> dict[str, Any]:
        result = assembling_kits.metadata(base_env)
        result["reset_seed"] = seed
        result["shape_scale"] = _scalar(base_env.shape_scales)
        result["clearance_m"] = float(base_env.clearance)
        result["recovery_variant"] = recovery_spec
        return result

    try:
        # Advance physics before reading the object pose. The spawn pose is not
        # a grasp target: contacts and gravity may move the object after reset.
        failure_stage = "settle"
        planner.open_gripper(t=12)
        grasp_pose, grasp_diagnostics = _planned_grasp_pose(base_env, shape_id, route_attempt=route_attempt)
        grasp_diagnostics["recovery_variant"] = recovery_spec
        grasp_diagnostics["motion_profile"] = motion_profile
        grasp_diagnostics["planner_joint_motion_limit"] = joint_motion_limit
        grasp_diagnostics["object_pose_after_settle"] = base_env.obj.pose.raw_pose[0].detach().cpu().numpy().tolist()
        grasp_diagnostics["initial_grasp_target_world_m"] = np.asarray(grasp_pose.p).tolist()

        failure_stage = "reach"
        pre_grasp_pose = _pose_above(grasp_pose, float(grasp_diagnostics["reach_height_m"]))
        grasp_diagnostics["reach_planner"] = "screw"
        last_result = planner.move_to_pose_with_screw(pre_grasp_pose)
        if last_result == -1:
            grasp_diagnostics["reach_planner"] = "RRTConnect"
            last_result = planner.move_to_pose_with_RRTConnect(pre_grasp_pose, refine_steps=3)
        if last_result == -1:
            raise RuntimeError("pre-grasp motion planning failed with screw and RRTConnect")

        # Re-read the live object pose after reaching the pre-grasp waypoint.
        # This prevents a stale reset-time pose from being used for contact.
        refined_grasp_pose, refined_diagnostics = _planned_grasp_pose(
            base_env,
            shape_id,
            route_attempt=route_attempt,
        )
        grasp_diagnostics["object_pose_before_grasp"] = base_env.obj.pose.raw_pose[0].detach().cpu().numpy().tolist()
        grasp_diagnostics["refined_grasp_target_world_m"] = np.asarray(refined_grasp_pose.p).tolist()
        grasp_diagnostics["object_motion_during_reach_m"] = float(
            np.linalg.norm(
                np.asarray(refined_diagnostics["grasp_center_world_m"])
                - np.asarray(grasp_diagnostics["grasp_center_world_m"])
            )
        )
        grasp_diagnostics.update({f"refined_{key}": value for key, value in refined_diagnostics.items()})
        last_result = planner.move_to_pose_with_screw(refined_grasp_pose, refine_steps=3)
        if last_result == -1:
            raise RuntimeError("grasp motion planning failed")

        failure_stage = "grasp"
        planner.close_gripper(t=20)
        grasp_diagnostics["object_z_after_close_m"] = _scalar(base_env.obj.pose.p[:, 2])
        grasp_diagnostics["contact_grasped_after_close"] = bool(
            _scalar(base_env.agent.is_grasping(base_env.obj, max_angle=85.0))
        )
        grasp_diagnostics["finger_qpos_after_close"] = (
            base_env.agent.robot.get_qpos()[0, -2:].detach().cpu().numpy().tolist()
        )

        failure_stage = "lift"
        object_z_before_lift = _scalar(base_env.obj.pose.p[:, 2])
        last_result = planner.move_to_pose_with_screw(_pose_above(base_env.agent.tcp.pose.sp, 0.07), refine_steps=3)
        if last_result == -1:
            raise RuntimeError("post-grasp lift planning failed")
        object_z_after_lift = _scalar(base_env.obj.pose.p[:, 2])
        grasp_diagnostics["object_z_after_lift_m"] = object_z_after_lift
        grasp_diagnostics["object_lift_delta_m"] = object_z_after_lift - object_z_before_lift
        grasp_diagnostics["contact_grasped_after_lift"] = bool(
            _scalar(base_env.agent.is_grasping(base_env.obj, max_angle=85.0))
        )
        if object_z_after_lift - object_z_before_lift < 0.03:
            raise RuntimeError(f"object did not lift with gripper: {grasp_diagnostics}")

        goal_position = base_env.goal_pos[0].detach().cpu().numpy()
        goal_yaw = _scalar(base_env.goal_rot)
        goal_object_pose = sapien.Pose(p=goal_position, q=euler2quat(0.0, 0.0, goal_yaw))

        failure_stage = "transport"
        target_tcp_pose = goal_object_pose * base_env.obj.pose.sp.inv() * base_env.agent.tcp.pose.sp
        transport_height = (
            0.055 if motion_profile in (
                "lowalign_drop_v1", "lowalign_release_v2", "rim_only_release_v4", "rim_release_4mm_v5",
                "rim_release_1mm_capped_v6", "rim_release_2mm_capped_v7", "mouth_align6_release1_v8",
                "mouth_align8_release1_v9", "mouth_align8_loose_release1_v10", "mouth_align8_gate1p5_release1_v11",
            )
            else float(grasp_diagnostics["transport_height_m"])
        )
        grasp_diagnostics["effective_transport_height_m"] = transport_height
        grasp_diagnostics["transport_planner"] = "screw"
        last_result = planner.move_to_pose_with_screw(
            _pose_above(target_tcp_pose, transport_height)
        )
        if last_result == -1:
            # A straight Cartesian screw can be infeasible even when the same
            # grasp and goal poses are connected in joint space (seed 30 is a
            # concrete example). Preserve screw as the deterministic fast path,
            # then let the Kit-only expert search a collision-aware joint-space
            # route without changing the reset seed, target pose, or success
            # criterion.
            grasp_diagnostics["transport_planner"] = "RRTConnect"
            last_result = planner.move_to_pose_with_RRTConnect(
                _pose_above(target_tcp_pose, transport_height),
                refine_steps=3,
            )
        if last_result == -1:
            raise RuntimeError("transport motion planning failed with screw and RRTConnect")

        # Recovery-only episodes are staged by the expert but training starts
        # after the deliberate error has been created. The collector replays
        # the complete prefix to reproduce the physical state, then slices it
        # away so the policy is never supervised to create the error itself.
        if recovery_variant in (2, 3):
            failure_stage = "recovery_prelude"
            if recovery_variant == 2:
                yaw_error_rad = float(recovery_spec["yaw_error_rad"])
                construction_offsets = _yaw_offset_waypoints(yaw_error_rad, reverse=False)
                recovery_offsets = _yaw_offset_waypoints(yaw_error_rad, reverse=True)
                grasp_diagnostics["yaw_construction_waypoints_deg"] = [
                    float(np.rad2deg(value)) for value in construction_offsets
                ]
                grasp_diagnostics["yaw_recovery_waypoints_deg"] = [
                    float(np.rad2deg(value)) for value in recovery_offsets
                ]

                # First descend while aligned, then create the large yaw error
                # in <=30-degree increments at 60 mm clearance. A single 180
                # degree Cartesian screw is outside the Panda's local IK basin.
                aligned_tcp_pose = goal_object_pose * base_env.obj.pose.sp.inv() * base_env.agent.tcp.pose.sp
                last_result = planner.move_to_pose_with_screw(
                    _pose_above(aligned_tcp_pose, 0.060),
                    refine_steps=4,
                )
                if last_result == -1:
                    raise RuntimeError("large-yaw recovery staging descent failed")
                last_result = _move_held_object_through_yaw_offsets(
                    planner,
                    base_env,
                    goal_position=goal_position,
                    goal_yaw=goal_yaw,
                    object_height=0.060,
                    yaw_offsets=construction_offsets,
                )
                if last_result == -1:
                    raise RuntimeError("large-yaw recovery prelude rotation failed")
            else:
                erroneous_object_pose = _goal_pose_with_planar_error(goal_position, goal_yaw, recovery_spec)
                erroneous_tcp_pose = erroneous_object_pose * base_env.obj.pose.sp.inv() * base_env.agent.tcp.pose.sp
                last_result = planner.move_to_pose_with_screw(
                    _pose_above(erroneous_tcp_pose, 0.035),
                    refine_steps=4,
                )
                if last_result == -1:
                    raise RuntimeError("contact-recovery prelude positioning failed")

            if recovery_variant == 3:
                erroneous_tcp_pose = erroneous_object_pose * base_env.obj.pose.sp.inv() * base_env.agent.tcp.pose.sp
                contact_height = ravens_kitting_env.WALL_HEIGHT - 0.0002
                last_result = planner.move_to_pose_with_screw(
                    _pose_above(erroneous_tcp_pose, contact_height),
                    refine_steps=4,
                )
                if last_result == -1:
                    raise RuntimeError("contact-recovery prelude descent failed")
                grasp_diagnostics["contact_recovery_pose"] = assembling_kits.metrics(base_env)

            grasp_diagnostics["training_start_step"] = int(planner.elapsed_steps)
            grasp_diagnostics["recovery_start_pose"] = assembling_kits.metrics(base_env)
            if recovery_variant == 2:
                # These waypoints are retained in the training episode: they
                # teach a closed-loop large-yaw correction before descent.
                failure_stage = "large_yaw_realign"
                last_result = _move_held_object_through_yaw_offsets(
                    planner,
                    base_env,
                    goal_position=goal_position,
                    goal_yaw=goal_yaw,
                    object_height=0.060,
                    yaw_offsets=recovery_offsets,
                )
                if last_result == -1:
                    raise RuntimeError("large-yaw recovery rotation failed")
            else:
                last_result = planner.move_to_pose_with_screw(
                    _pose_above(base_env.agent.tcp.pose.sp, 0.012),
                    refine_steps=4,
                )
                if last_result == -1:
                    raise RuntimeError("contact recovery backoff failed")
                if not bool(_scalar(base_env.agent.is_grasping(base_env.obj, max_angle=85.0))):
                    raise RuntimeError("piece was lost during contact recovery backoff")
        else:
            grasp_diagnostics["training_start_step"] = 0

        failure_stage = "align"
        # Re-estimate the live object-to-TCP transform after every move. First
        # converge while the piece clears the rim, then insert its bottom 1 mm
        # while it is still grasped. The high grasp point keeps the fingertips
        # above the fixture during this final motion and avoids a free-fall
        # placement into the 1 mm-clearance slot.
        hover_height = ravens_kitting_env.WALL_HEIGHT + 0.001
        release_height = ravens_kitting_env.WALL_HEIGHT - 0.001
        free_space_fine_height = ravens_kitting_env.WALL_HEIGHT + 0.008
        alignment_history: list[dict[str, Any]] = []
        if motion_profile in (
            "mouth_align6_release1_v8", "mouth_align8_release1_v9", "mouth_align8_loose_release1_v10",
            "mouth_align8_gate1p5_release1_v11",
        ):
            # The only alignment is safely above the rim. The final descent is a
            # single downward approach followed immediately by opening; it is
            # never a held insertion into the fixture.
            align_clearance = 0.006 if motion_profile == "mouth_align6_release1_v8" else 0.008
            loose_gate = motion_profile in ("mouth_align8_loose_release1_v10", "mouth_align8_gate1p5_release1_v11")
            align_xy_tolerance = (
                0.0015 if motion_profile == "mouth_align8_gate1p5_release1_v11" else 0.0013 if loose_gate else 0.0007
            )
            align_yaw_tolerance = np.deg2rad(0.8 if loose_gate else 0.6)
            alignment_stages = ((ravens_kitting_env.WALL_HEIGHT + align_clearance, align_xy_tolerance, align_yaw_tolerance, 0.001, 5),)
        elif motion_profile in (
            "rim_only_release_v4", "rim_release_4mm_v5", "rim_release_1mm_capped_v6",
            "rim_release_2mm_capped_v7",
        ):
            # One feed-forward waypoint clears the rim and brings the piece
            # near the slot. Do not run a closed-loop alignment gate here.
            target_tcp_pose = goal_object_pose * base_env.obj.pose.sp.inv() * base_env.agent.tcp.pose.sp
            last_result = planner.move_to_pose_with_screw(
                _pose_above(target_tcp_pose, 0.035),
                refine_steps=4,
            )
            if last_result == -1:
                raise RuntimeError("35 mm pre-rim approach planning failed")
            # Correct only once near the rim, then open the gripper. The v5
            # clearance keeps the piece off the wall while correcting, so the
            # 1 mm-contact oscillation seen in v4 is not taught to the policy.
            if motion_profile in ("rim_release_1mm_capped_v6", "rim_release_2mm_capped_v7"):
                # A looser clearance-safe gate and hard five-move budget keep
                # contact correction from becoming a long training trajectory.
                rim_correction_height = (
                    hover_height if motion_profile == "rim_release_1mm_capped_v6"
                    else ravens_kitting_env.WALL_HEIGHT + 0.002
                )
                alignment_stages = ((rim_correction_height, 0.0007, np.deg2rad(0.6), 0.0006, 5),)
            else:
                rim_correction_height = (
                    hover_height if motion_profile == "rim_only_release_v4" else ravens_kitting_env.WALL_HEIGHT + 0.004
                )
                alignment_stages = ((rim_correction_height, 0.0004, np.deg2rad(0.3), 0.001, 15),)
        elif motion_profile == "lowalign_release_v2":
            # Make only a loose approach at 35 mm, precisely align just above
            # the rim, then open at 1 mm clearance. No shallow insertion or
            # contact-unload move is taught to the policy.
            alignment_stages = (
                (0.035, 0.0015, np.deg2rad(1.5), 0.0035, 6),
                (free_space_fine_height, 0.0004, np.deg2rad(0.3), 0.0025, 12),
                (hover_height, 0.0004, np.deg2rad(0.3), 0.0, 15),
            )
        elif motion_profile == "lowalign_drop_v1":
            # One safe transport, low pre-place alignment, then a shallow
            # vertical place. The final corrections only compensate loaded
            # TCP/object tracking error; they are not a slow peg-style insert.
            alignment_stages = (
                (0.035, 0.0005, np.deg2rad(0.3), 0.0035, 12),
                (free_space_fine_height, 0.0004, np.deg2rad(0.3), 0.0025, 12),
                (release_height, 0.0004, np.deg2rad(0.3), 0.0, 5),
            )
        else:
            alignment_stages = (
                (0.060, 0.0015, np.deg2rad(1.5), 0.0040, 5),
                (0.035, 0.0005, np.deg2rad(0.3), 0.0035, 12),
                # Enter the last 8 mm above the rim only after tight XY/yaw
                # convergence. With a 1 mm one-sided gap, descending from the old
                # 1.2 mm gate can put the piece on the wall; contact then makes
                # subsequent Cartesian corrections ineffective (seed 31).
                (free_space_fine_height, 0.0004, np.deg2rad(0.3), 0.0025, 12),
                # Large-yaw recovery can leave a repeatable 4--5 mm vertical
                # tracking offset after XY/yaw converge. More closed-loop
                # corrections preserve the target pose and avoid rejecting an
                # otherwise valid grasp solely due to the iteration budget.
                (hover_height, 0.0004, np.deg2rad(0.3), 0.0, 25),
                (release_height, 0.0004, np.deg2rad(0.3), 0.0, 10),
            )
        grasp_diagnostics["alignment_history"] = alignment_history
        for height, position_tolerance, rotation_tolerance, z_tolerance, max_corrections in alignment_stages:
            desired_object_z = ravens_kitting_env.BOARD_THICKNESS + height
            commanded_height = height
            stage_converged = False
            for correction in range(max_corrections):
                target_tcp_pose = goal_object_pose * base_env.obj.pose.sp.inv() * base_env.agent.tcp.pose.sp
                last_result = planner.move_to_pose_with_screw(
                    _pose_above(target_tcp_pose, commanded_height),
                    refine_steps=4,
                )
                if last_result == -1:
                    raise RuntimeError(f"alignment motion planning failed at height={height} correction={correction}")
                current_metrics = assembling_kits.metrics(base_env)
                if current_metrics is None:
                    raise RuntimeError("alignment metrics unavailable")
                tilt_error = _object_tilt_error(base_env)
                alignment_history.append(
                    {
                        "height_m": height,
                        "commanded_height_m": commanded_height,
                        "correction": correction,
                        "position_error_xy_m": current_metrics["position_error_xy_m"],
                        "rotation_error_rad": current_metrics["rotation_error_rad"],
                        "tilt_error_rad": tilt_error,
                        "object_z_m": current_metrics["height_m"],
                    }
                )
                if height == hover_height:
                    wall_top = ravens_kitting_env.BOARD_THICKNESS + ravens_kitting_env.WALL_HEIGHT
                    height_correct = wall_top + 0.0002 <= current_metrics["height_m"] <= wall_top + 0.005
                elif height == release_height:
                    target_z = ravens_kitting_env.BOARD_THICKNESS + release_height
                    height_correct = abs(current_metrics["height_m"] - target_z) <= 0.0006
                else:
                    height_correct = abs(current_metrics["height_m"] - desired_object_z) <= z_tolerance
                stage_converged = (
                    current_metrics["position_error_xy_m"] <= position_tolerance
                    and current_metrics["rotation_error_rad"] <= rotation_tolerance
                    and tilt_error <= rotation_tolerance
                    and height_correct
                )
                if stage_converged:
                    break
                # Compensate the systematic TCP/object height tracking offset
                # observed under gripper load instead of retrying the same
                # ineffective height command.
                z_error = desired_object_z - current_metrics["height_m"]
                commanded_height += float(np.clip(z_error, -0.005, 0.005))
            if not stage_converged:
                raise RuntimeError(
                    f"live object alignment did not converge at height={height}: {alignment_history[-1]}"
                )
        grasp_diagnostics["near_rim_metrics"] = assembling_kits.metrics(base_env)
        if motion_profile in (
            "mouth_align6_release1_v8", "mouth_align8_release1_v9", "mouth_align8_loose_release1_v10",
            "mouth_align8_gate1p5_release1_v11",
        ):
            target_tcp_pose = goal_object_pose * base_env.obj.pose.sp.inv() * base_env.agent.tcp.pose.sp
            final_clearance = 0.001 if motion_profile == "mouth_align6_release1_v8" else 0.002
            last_result = planner.move_to_pose_with_screw(
                _pose_above(target_tcp_pose, ravens_kitting_env.WALL_HEIGHT + final_clearance),
                refine_steps=4,
            )
            if last_result == -1:
                raise RuntimeError("final approach above rim failed")
            grasp_diagnostics["final_approach_metrics"] = assembling_kits.metrics(base_env)
        # Shallow insertion can leave fixture contact preloaded. Retract 1 mm
        # without changing XY/orientation before opening, keeping the piece at
        # the rim while removing the stored force that could kick it sideways.
        if motion_profile not in (
            "lowalign_release_v2", "rim_only_release_v4", "rim_release_4mm_v5", "rim_release_1mm_capped_v6",
            "rim_release_2mm_capped_v7", "mouth_align6_release1_v8", "mouth_align8_release1_v9",
            "mouth_align8_loose_release1_v10", "mouth_align8_gate1p5_release1_v11",
        ):
            last_result = planner.move_to_pose_with_screw(
                _pose_above(base_env.agent.tcp.pose.sp, 0.001),
                refine_steps=3,
            )
            if last_result == -1:
                raise RuntimeError("pre-release contact unload failed")
        pre_release_metrics = assembling_kits.metrics(base_env)
        if pre_release_metrics is None:
            raise RuntimeError("pre-release metrics unavailable")
        pre_release_tilt = _object_tilt_error(base_env)
        grasp_diagnostics["pre_release_metrics"] = pre_release_metrics
        grasp_diagnostics["pre_release_tilt_error_rad"] = pre_release_tilt
        grasp_diagnostics["pre_release_tilt_tolerance_rad"] = PRE_RELEASE_TILT_TOLERANCE_RAD
        capped_rim_profile = motion_profile in (
            "rim_release_1mm_capped_v6", "rim_release_2mm_capped_v7", "mouth_align6_release1_v8",
            "mouth_align8_release1_v9", "mouth_align8_loose_release1_v10",
        )
        pre_release_xy_tolerance = 0.0007 if capped_rim_profile else 0.0005
        pre_release_yaw_tolerance = np.deg2rad(0.6 if capped_rim_profile else 0.3)
        if motion_profile == "mouth_align8_loose_release1_v10":
            pre_release_xy_tolerance = 0.0013
            pre_release_yaw_tolerance = np.deg2rad(0.8)
        elif motion_profile == "mouth_align8_gate1p5_release1_v11":
            pre_release_xy_tolerance = 0.0015
            pre_release_yaw_tolerance = np.deg2rad(0.8)
        final_height_valid = True
        if motion_profile in (
            "mouth_align6_release1_v8", "mouth_align8_release1_v9", "mouth_align8_loose_release1_v10",
            "mouth_align8_gate1p5_release1_v11",
        ):
            wall_top = ravens_kitting_env.BOARD_THICKNESS + ravens_kitting_env.WALL_HEIGHT
            final_height_valid = wall_top + 0.0001 <= pre_release_metrics["height_m"] <= wall_top + 0.003
        if (
            pre_release_metrics["position_error_xy_m"] > pre_release_xy_tolerance
            or pre_release_metrics["rotation_error_rad"] > pre_release_yaw_tolerance
            or pre_release_tilt > PRE_RELEASE_TILT_TOLERANCE_RAD
            or not final_height_valid
        ):
            raise RuntimeError("piece shifted while unloading fixture contact")

        failure_stage = "release"
        planner.open_gripper(t=20)
        current_tcp = base_env.agent.tcp.pose.sp
        last_result = planner.move_to_pose_with_screw(_pose_above(current_tcp, 0.08), refine_steps=3)
        if last_result == -1:
            raise RuntimeError("post-release retreat failed")

        metrics = assembling_kits.metrics(base_env)
        metadata = task_metadata()
        success = bool(metrics and metrics["success"])
        return {
            "success": success,
            "failure_stage": None if success else failure_stage,
            "metrics": metrics,
            "metadata": metadata,
            "grasp_diagnostics": grasp_diagnostics,
            "elapsed_steps": int(planner.elapsed_steps),
        }
    except Exception as exc:
        return {
            "success": False,
            "failure_stage": failure_stage,
            "error": f"{type(exc).__name__}: {exc}",
            "metrics": assembling_kits.metrics(base_env),
            "metadata": task_metadata(),
            "grasp_diagnostics": grasp_diagnostics,
            "elapsed_steps": int(planner.elapsed_steps),
        }
    finally:
        planner.close()


def main() -> None:
    args = parse_args()
    shape_ids = [int(value.strip()) for value in args.shape_ids.split(",") if value.strip()]
    if not shape_ids or any(shape_id < 0 or shape_id >= 20 for shape_id in shape_ids):
        raise ValueError(f"shape-ids must contain values in [0, 20), got {shape_ids}.")
    if args.num_success <= 0 or args.max_attempts <= 0:
        raise ValueError("num-success and max-attempts must both be positive.")
    if args.keep_failure_videos < 0:
        raise ValueError("keep-failure-videos must be non-negative.")

    if args.asset_root is None:
        from mani_skill import ASSET_DIR

        asset_root = Path(ASSET_DIR) / "tasks" / "ravens_kitting"
    else:
        asset_root = args.asset_root.resolve()
    if not (asset_root / "manifest.json").exists():
        raise FileNotFoundError(f"Missing {asset_root / 'manifest.json'}. Run prepare_ravens_kitting_assets.py first.")

    ravens_kitting_env.register_ravens_kitting_env()
    run_dir = (args.output_root / time.strftime("pilot4_%Y%m%d_%H%M%S")).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    raw_env = gym.make(
        ravens_kitting_env.ENV_ID,
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode=None,
        reward_mode="sparse",
        max_episode_steps=args.max_episode_steps,
        asset_root=str(asset_root),
        shape_ids=shape_ids,
        sim_backend="physx_cpu",
        sensor_configs={"width": args.camera_size, "height": args.camera_size, "shader_pack": "default"},
    )
    record_env = RecordEpisode(
        raw_env,
        output_dir=str(run_dir),
        trajectory_name="trajectory",
        save_trajectory=True,
        save_video=False,
        save_on_reset=False,
        record_reward=True,
        source_type="motionplanning",
        source_desc="OpenPI RLT Ravens-derived physical-slot kitting pilot",
        video_fps=args.video_fps,
    )
    env = DualViewVideoRecorder(record_env, output_dir=run_dir, fps=args.video_fps)

    attempts: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    failure_videos = 0
    global_attempt_idx = 0
    try:
        for seed_offset in range(args.num_success):
            seed = args.seed + seed_offset
            shape_id = shape_ids[seed_offset % len(shape_ids)]
            seed_accepted = False
            for route_attempt in range(args.max_attempts):
                result = solve_one(env, seed=seed, shape_id=shape_id, route_attempt=route_attempt)
                row = {
                    "attempt_idx": global_attempt_idx,
                    "route_attempt": route_attempt,
                    "seed": seed,
                    "shape_id": shape_id,
                    **result,
                }
                global_attempt_idx += 1
                attempts.append(row)
                if result["success"]:
                    accepted_idx = len(accepted)
                    stem = f"accepted_{accepted_idx:02d}_seed{seed}_shape{shape_id:02d}"
                    record_env.flush_trajectory(save=True)
                    row["video"] = env.flush_dual_video(name=stem, save=True)
                    accepted.append(row)
                    seed_accepted = True
                    print(
                        f"accepted {len(accepted)}/{args.num_success}: {stem} "
                        f"route_attempt={route_attempt} metrics={result['metrics']}",
                        flush=True,
                    )
                    break
                record_env.flush_trajectory(save=False)
                if failure_videos < args.keep_failure_videos:
                    failure_stem = (
                        f"rejected_{global_attempt_idx - 1:03d}_seed{seed}_route{route_attempt:02d}_shape{shape_id:02d}"
                    )
                    row["video"] = env.flush_dual_video(name=failure_stem, save=True)
                    failure_videos += 1
                else:
                    env.flush_dual_video(name="discarded", save=False)
                print(
                    f"rejected seed={seed} route_attempt={route_attempt} shape={shape_id} "
                    f"stage={result.get('failure_stage')} error={result.get('error')}",
                    flush=True,
                )
            if not seed_accepted:
                print(
                    f"seed {seed} exhausted {args.max_attempts} route attempts; "
                    "stopping without skipping to the next seed",
                    flush=True,
                )
                break
    finally:
        env.close()

    manifest = {
        "env_id": ravens_kitting_env.ENV_ID,
        "asset_root": str(asset_root),
        "requested_successes": args.num_success,
        "accepted_successes": len(accepted),
        "complete": len(accepted) == args.num_success,
        "required_seeds": list(range(args.seed, args.seed + args.num_success)),
        "accepted_seeds": [row["seed"] for row in accepted],
        "max_attempts_per_seed": args.max_attempts,
        "shape_ids": shape_ids,
        "accepted": accepted,
        "attempts": attempts,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest: {manifest_path}", flush=True)
    if len(accepted) != args.num_success:
        raise RuntimeError(f"Collected only {len(accepted)}/{args.num_success} successes.")


if __name__ == "__main__":
    main()
