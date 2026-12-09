"""Short, full-episode near-mouth alignment curriculum, isolated from old Kit.

Keep v11's grasp/release expert. Replace its aligned high transport endpoint
with one of four near-mouth approach poses, then retain its single alignment
gate. No error-creation loop, contact/backoff, teleport or truncated episode.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import sapien
from scipy.spatial.transform import Rotation, Slerp
from transforms3d.euler import euler2quat

from scripts.rlt import collect_ravens_kitting_pilot as parent
from openpi.rlt import assembling_kits, ravens_kitting_env

PROFILE = "nearalign_v13_100x4_exactlocalfix9"
VARIANT_NAMES = ("nominal", "xy_align", "yaw_align", "xy_yaw_align")
ALIGN_CLEARANCE_M = 0.008
TRANSPORT_CLEARANCE_M = 0.035
ALIGN_BUDGET_SECONDS = 5.0
MAX_CORRECTIONS = 5


def ensure_short_path_endpoint(path, result):
    """Old MPLib TOPP uses int(duration/step): 0/1 samples omit the endpoint.

    Preserve the planner's path and duration. An absolute-qpos controller must
    still receive its terminal target on a short move, without teleportation.
    """
    times, position, velocity, acceleration, duration = result
    if len(position) >= 2:
        return result
    endpoints = np.asarray(path)[[0, -1]].copy()
    return np.array([0.0, duration]), endpoints, np.zeros_like(endpoints), np.zeros_like(endpoints), duration


def variant_spec(seed: int, variant: int, approach_attempt: int = 0) -> dict[str, Any]:
    if variant not in range(4):
        raise ValueError("variant must be 0--3")
    entropy = [13, seed, variant] + ([approach_attempt] if approach_attempt else [])
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    angle = float(rng.uniform(-np.pi, np.pi))
    radius = float(rng.uniform(0.006, 0.010)) if variant == 1 else float(rng.uniform(0.004, 0.007)) if variant == 3 else 0.0
    yaw = float(rng.choice([-1, 1]) * rng.uniform(20, 45)) if variant == 2 else float(rng.choice([-1, 1]) * rng.uniform(15, 30)) if variant == 3 else 0.0
    return {
        "variant_id": variant, "variant_name": VARIANT_NAMES[variant],
        "offset_x_m": radius * np.cos(angle), "offset_y_m": radius * np.sin(angle),
        "yaw_error_deg": yaw, "yaw_error_rad": float(np.deg2rad(yaw)),
        "training_segment": "full", "training_start_step": 0,
        "align_clearance_m": ALIGN_CLEARANCE_M,
        "align_budget_seconds": ALIGN_BUDGET_SECONDS,
        "max_corrections": MAX_CORRECTIONS,
        "approach_attempt": approach_attempt,
    }


def approach_object_pose(goal_position, goal_yaw: float, spec) -> sapien.Pose:
    rotation = np.array([[np.cos(goal_yaw), -np.sin(goal_yaw)], [np.sin(goal_yaw), np.cos(goal_yaw)]])
    position = np.asarray(goal_position, dtype=np.float64).copy()
    position[:2] += rotation @ np.array([spec["offset_x_m"], spec["offset_y_m"]])
    position[2] += ravens_kitting_env.WALL_HEIGHT + ALIGN_CLEARANCE_M
    return sapien.Pose(p=position, q=euler2quat(0, 0, goal_yaw + spec["yaw_error_rad"]))


def object_waypoints(start: sapien.Pose, target: sapien.Pose):
    """Continuous object-space interpolation, no intermediate endpoint holds."""
    rotations = Rotation.from_quat([np.roll(start.q, -1), np.roll(target.q, -1)])
    angle = (rotations[0].inv() * rotations[1]).magnitude()
    count = max(1, int(np.ceil(angle / np.deg2rad(10))))
    fractions = np.linspace(0, 1, count + 1)[1:]
    quaternions = Slerp([0, 1], rotations)(fractions).as_quat()
    return [sapien.Pose(p=np.asarray(start.p) + t * (np.asarray(target.p) - start.p),
                        q=np.roll(q, 1)) for t, q in zip(fractions, quaternions, strict=True)]


def solve_one(env, *, seed: int, shape_id: int, route_attempt: int, variant: int):
    spec = variant_spec(seed, variant, approach_attempt=route_attempt // 2)
    diagnostics: dict[str, Any] = {"profile": PROFILE, "spec": spec}
    original_planner = parent.PandaArmMotionPlanningSolver
    original_spec = parent.recovery_variant_spec

    class NearPlanner(original_planner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.staged = False
            self.alignment_start = None
            self.alignment_finished = False
            original_topp = self.planner.TOPP

            def terminal_topp(path, step=0.1, verbose=False):
                result = original_topp(path, step, verbose)
                if len(result[1]) < 2:
                    diagnostics["short_path_endpoint_fixes"] = diagnostics.get("short_path_endpoint_fixes", 0) + 1
                return ensure_short_path_endpoint(path, result)

            # Instance-local: never patch installed MPLib or another task.
            self.planner.TOPP = terminal_topp

        def _is_transport(self, pose) -> bool:
            # Identify v11's *object-space* 55 mm transport endpoint, not an
            # arbitrary screw-call index (RRT and zero paths change those).
            base = self.base_env
            desired_obj = pose * base.agent.tcp.pose.sp.inv() * base.obj.pose.sp
            goal = base.goal_pos[0].detach().cpu().numpy()
            return (
                not self.staged
                and np.linalg.norm(np.asarray(desired_obj.p)[:2] - goal[:2]) < 0.0001
                and abs(float(desired_obj.p[2]) - float(goal[2]) - 0.055) < 0.0001
            )

        def _stage_on_nearby_goal_branch(self, target_tcp, near_tcp, refine_steps):
            # Dry IK only: choose an erroneous endpoint close to an aligned
            # goal solution *before* moving there. Independently sampled RRT
            # endpoints can force an 8--18 s arm-branch switch at the mouth.
            base = self.base_env
            current = self.robot.get_qpos()[0].detach().cpu().numpy().copy()
            idx = np.asarray(self.planner.move_group_joint_indices)
            goal = base.goal_pos[0].detach().cpu().numpy()
            goal_obj = approach_object_pose(goal, parent._scalar(base.goal_rot), variant_spec(seed, 0))
            goal_tcp = goal_obj * base.obj.pose.sp.inv() * base.agent.tcp.pose.sp

            def ik(pose, qpos, trials):
                pose = self._transform_pose_for_planning(pose)
                raw = self.planner.transform_goal_to_wrt_base(np.r_[pose.p, pose.q])
                return self.planner.IK(raw, qpos, n_init_qpos=trials, threshold=0.0001)

            status, goals = ik(goal_tcp, current, 12)
            if status != "Success":
                raise RuntimeError("aligned mouth has no valid IK branch")
            pairs = []
            for qgoal in sorted(goals, key=lambda q: np.linalg.norm(q[idx] - current[idx]))[:4]:
                status, endpoints = ik(near_tcp, qgoal, 8)
                if status != "Success":
                    continue
                for endpoint in endpoints:
                    delta = np.asarray(endpoint)[idx] - np.asarray(qgoal)[idx]
                    if np.max(np.abs(delta)) <= 0.8:
                        score = np.linalg.norm(delta) + 0.02 * np.linalg.norm(endpoint[idx] - current[idx])
                        pairs.append((score, endpoint, qgoal))
            if not pairs:
                raise RuntimeError("no short shared IK branch for approach and alignment")
            _, endpoint, qgoal = min(pairs, key=lambda pair: pair[0])
            diagnostics["paired_ik_arm_delta_max_rad"] = float(np.max(np.abs(endpoint[idx] - qgoal[idx])))
            status, safe_endpoints = ik(target_tcp, endpoint, 12)
            if status != "Success":
                return -1
            safe_endpoint = min(safe_endpoints, key=lambda q: np.linalg.norm(q[idx] - endpoint[idx]))
            planned = self.planner.plan_qpos_to_qpos([safe_endpoint], current,
                                                    time_step=float(base.control_timestep))
            if planned["status"] != "Success":
                return -1
            return self.follow_path(planned, refine_steps=refine_steps)

        def _exact_local_move(self, pose, refine_steps=2):
            """Choose a nearby exact IK terminal target, never a long branch swap."""
            current = self.robot.get_qpos()[0].detach().cpu().numpy().copy()
            idx = np.asarray(self.planner.move_group_joint_indices)
            pose = self._transform_pose_for_planning(pose)
            raw = self.planner.transform_goal_to_wrt_base(np.r_[pose.p, pose.q])
            status, solutions = self.planner.IK(raw, current, n_init_qpos=12, threshold=0.0001)
            if status != "Success":
                return -1
            target = min(solutions, key=lambda q: np.linalg.norm(q[idx] - current[idx]))
            if np.max(np.abs(target[idx] - current[idx])) > 0.8:
                return -1
            planned = self.planner.plan_qpos_to_qpos([target], current,
                                                    time_step=float(self.base_env.control_timestep))
            if planned["status"] != "Success":
                return -1
            if self.alignment_start is not None and not self.alignment_finished:
                seconds = (self.elapsed_steps - self.alignment_start + len(planned["position"]) + refine_steps) * float(self.base_env.control_timestep)
                if seconds > ALIGN_BUDGET_SECONDS + 1e-6:
                    raise RuntimeError("exact local alignment plan exceeds remaining five-second budget")
            diagnostics["exact_local_moves"] = diagnostics.get("exact_local_moves", 0) + 1
            return self.follow_path(planned, refine_steps=refine_steps)

        def _move(self, pose, method, **kwargs):
            base = self.base_env
            staging = self._is_transport(pose)
            if staging:
                goal = base.goal_pos[0].detach().cpu().numpy()
                yaw = parent._scalar(base.goal_rot)
                target_obj = approach_object_pose(goal, yaw, spec)
                near_tcp = target_obj * base.obj.pose.sp.inv() * base.agent.tcp.pose.sp
                # One collision-safe feed-forward transport pass. It retains
                # the variant's XY/yaw error: no alignment, gate or dwell here.
                safe_obj = sapien.Pose(p=np.asarray(target_obj.p) + [0, 0, TRANSPORT_CLEARANCE_M - ALIGN_CLEARANCE_M],
                                       q=target_obj.q)
                pose = safe_obj * base.obj.pose.sp.inv() * base.agent.tcp.pose.sp
                # A no-refine endpoint is still moving under the PD tracker.
                # Two control steps stabilize arrival, not a second alignment.
                kwargs["refine_steps"] = 0
                diagnostics["transport_clearance_m"] = TRANSPORT_CLEARANCE_M
                diagnostics["approach_target_object_pose"] = np.r_[target_obj.p, target_obj.q].tolist()
            elif self.staged and not self.alignment_finished:
                desired_obj = pose * base.agent.tcp.pose.sp.inv() * base.obj.pose.sp
                rim = ravens_kitting_env.BOARD_THICKNESS + ravens_kitting_env.WALL_HEIGHT
                if float(desired_obj.p[2]) >= rim + 0.005:
                    if self.alignment_start is None:
                        self.alignment_start = self.elapsed_steps
                    # No extra endpoint dwell: keep just two tracking steps.
                    kwargs["refine_steps"] = min(kwargs.get("refine_steps", 0), 2)
            result = None
            if staging and method.__name__ == "move_to_pose_with_RRTConnect":
                result = self._stage_on_nearby_goal_branch(pose, near_tcp, kwargs.get("refine_steps", 0))
            if self.staged and self.gripper_state == self.CLOSED:
                # The only alignment and the single final descent use precise
                # nearby terminal goals, not integrated screw approximations.
                result = self._exact_local_move(pose, refine_steps=kwargs.get("refine_steps", 0))
            if (
                result is None
                and
                self.alignment_start is not None and not self.alignment_finished
                and method.__name__ == "move_to_pose_with_screw"
            ):
                planned = method(pose, dry_run=True, **kwargs)
                if planned != -1:
                    result = self.follow_path(planned, refine_steps=kwargs.get("refine_steps", 0))
                    waypoints = []
                else:
                    target_obj = pose * base.agent.tcp.pose.sp.inv() * base.obj.pose.sp
                    waypoints = object_waypoints(base.obj.pose.sp, target_obj)
                diagnostics["rotation_interpolation_segments"] = diagnostics.get("rotation_interpolation_segments", 0) + len(waypoints)
                for index, waypoint in enumerate(waypoints):
                    waypoint_tcp = waypoint * base.obj.pose.sp.inv() * base.agent.tcp.pose.sp
                    step_kwargs = dict(kwargs)
                    step_kwargs["refine_steps"] = kwargs.get("refine_steps", 0) if index == len(waypoints) - 1 else 0
                    result = method(waypoint_tcp, **step_kwargs)
                    if result == -1:
                        break
                    elapsed = (self.elapsed_steps - self.alignment_start) * float(base.control_timestep)
                    if elapsed > ALIGN_BUDGET_SECONDS + 1e-6:
                        diagnostics["alignment_seconds"] = elapsed
                        raise RuntimeError("near-mouth alignment exceeded five-second budget")
            elif result is None:
                result = method(pose, **kwargs)
            if (
                result == -1 and self.staged and self.gripper_state == self.OPEN
                and method.__name__ == "move_to_pose_with_screw"
            ):
                diagnostics["empty_gripper_retreat_rrt_fallbacks"] = diagnostics.get("empty_gripper_retreat_rrt_fallbacks", 0) + 1
                result = super().move_to_pose_with_RRTConnect(pose, **kwargs)
            if staging and result != -1:
                # Descend once, still with the intended XY/yaw error. Re-read
                # the live attachment transform, then begin the ONLY alignment.
                near_tcp = target_obj * base.obj.pose.sp.inv() * base.agent.tcp.pose.sp
                result = self._exact_local_move(near_tcp, refine_steps=2)
                if result == -1:
                    raise RuntimeError("single safe-pass to near-mouth descent failed")
                self.staged = True
                diagnostics["approach_end_step"] = int(self.elapsed_steps)
                diagnostics["approach_actual"] = assembling_kits.metrics(base)
                actual = diagnostics["approach_actual"]
                if actual["position_error_xy_m"] > 0.020:
                    raise RuntimeError("approach too far from slot for short local alignment")
                expected_xy = np.hypot(spec["offset_x_m"], spec["offset_y_m"])
                if expected_xy and actual["position_error_xy_m"] < expected_xy - 0.003:
                    raise RuntimeError("approach did not reproduce its intended XY diversity")
                if spec["yaw_error_deg"] and abs(np.rad2deg(actual["rotation_error_rad"]) - abs(spec["yaw_error_deg"])) > 8:
                    raise RuntimeError("approach did not reproduce its intended yaw diversity")
                rim = ravens_kitting_env.BOARD_THICKNESS + ravens_kitting_env.WALL_HEIGHT
                if not rim + 0.005 <= actual["height_m"] <= rim + 0.012:
                    raise RuntimeError("approach must be 5--12 mm above rim")
                if not bool(parent._scalar(base.agent.is_grasping(base.obj, max_angle=85.0))):
                    raise RuntimeError("piece lost during near-mouth approach")
            if self.alignment_start is not None and not self.alignment_finished:
                seconds = (self.elapsed_steps - self.alignment_start) * float(base.control_timestep)
                diagnostics["alignment_control_steps"] = self.elapsed_steps - self.alignment_start
                diagnostics["alignment_seconds"] = seconds
                if seconds > ALIGN_BUDGET_SECONDS + 1e-6:
                    raise RuntimeError("near-mouth alignment exceeded five-second budget")
                actual = assembling_kits.metrics(base)
                aligned = (
                    result != -1 and actual["position_error_xy_m"] <= 0.0015
                    and actual["rotation_error_rad"] <= np.deg2rad(0.8)
                    and parent._object_tilt_error(base) <= np.deg2rad(0.8)
                    and abs(actual["height_m"] - 0.033) <= 0.001
                )
                if aligned:
                    # Stop the watchdog at the *physical* alignment gate,
                    # not by guessing stage from a compensated target height.
                    self.alignment_finished = True
            return result

        def move_to_pose_with_screw(self, pose, **kwargs):
            return self._move(pose, super().move_to_pose_with_screw, **kwargs)

        def move_to_pose_with_RRTConnect(self, pose, **kwargs):
            return self._move(pose, super().move_to_pose_with_RRTConnect, **kwargs)

    # These are process-local hooks, restored even on failure; old source and
    # default semantics are unchanged. Pass variant0 to bypass legacy preludes.
    parent.PandaArmMotionPlanningSolver = NearPlanner
    parent.recovery_variant_spec = lambda _seed, _variant: spec
    try:
        result = parent.solve_one(
            env, seed=seed, shape_id=shape_id, route_attempt=route_attempt,
            recovery_variant=0, motion_profile="mouth_align8_gate1p5_release1_v11",
        )
    finally:
        parent.PandaArmMotionPlanningSolver = original_planner
        parent.recovery_variant_spec = original_spec
    history = result.get("grasp_diagnostics", {}).get("alignment_history", [])
    # Budget measures alignment only, not descent, open wait or retreat.
    result.setdefault("grasp_diagnostics", {})[PROFILE] = diagnostics
    if not diagnostics.get("approach_actual"):
        result["success"] = False
        result.setdefault("error", "near-mouth approach hook was not reached")
    if result["success"]:
        diagnostics["correction_count"] = len(history)
        if len(history) > MAX_CORRECTIONS:
            raise RuntimeError("unexpected extra alignment stage")
    return result
