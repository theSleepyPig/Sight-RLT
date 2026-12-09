"""End grasp, gravity-assisted upright placement, withdrawal and two-second hold."""

from collect_lift_stable_pilot import EpisodeFinishedError
from collect_lift_stable_pilot import StopAtBoundary
from collect_lift_stable_pilot import main
from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
import numpy as np
import sapien
from transforms3d.euler import euler2quat
from transforms3d.quaternions import axangle2quat

from openpi.rlt.lift_peg_upright_stable_env import V2_ENV_ID


def expert_steps(steps_at_20hz, control_freq, *, scale_timing=False):
    """Retain legacy step counts unless the new time-matched expert opts in."""
    return max(1, round(steps_at_20hz * control_freq / 20)) if scale_timing else steps_at_20hz


def square_alignment_yaw(rotation):
    """Smallest world-Z rotation aligning the upright peg's square edges to XY."""
    angle = np.arctan2(rotation[1, 1], rotation[0, 1])
    return round(angle / (np.pi / 2)) * (np.pi / 2) - angle


def solve(
    env,
    seed,
    *,
    transfer_yaw_search=False,
    grasp_symmetry_search=False,
    withdrawal_pose_search=False,
    scale_timing=False,
    support_height=0.0,
    align_pedestal=False,
    transfer_chain_search=False,
    placement_phase_seconds=None,
):
    env.reset(seed=seed)
    base = env.unwrapped

    def duration(steps):
        return expert_steps(steps, base.control_freq, scale_timing=scale_timing)

    planner = PandaArmMotionPlanningSolver(
        StopAtBoundary(env),
        vis=False,
        base_pose=base.agent.robot.pose,
        print_env_info=False,
        # V5 DS2 fix1: retain per-step waypoint spacing at 10 Hz so the
        # existing normalized joint-delta action bound is not saturated.
        joint_vel_limits=0.75 * base.control_freq / 20 if scale_timing else 0.75,
        joint_acc_limits=0.75,
    )
    phases = []
    diagnostics = []

    def phase(name):
        phases.append(name)
        metrics = base.evaluate()
        row = {
            "phase": name,
            "step": int(base.elapsed_steps.item()),
            "angle_degrees": float(metrics["upright_angle"].item() * 180 / np.pi),
            "peg_xyz": base.peg.pose.p[0].cpu().tolist(),
        }
        if align_pedestal:
            rotation = base.peg.pose.sp.to_transformation_matrix()[:3, :3]
            row["edge_alignment_error_degrees"] = float(abs(square_alignment_yaw(rotation)) * 180 / np.pi)
        diagnostics.append(row)
        print(row, flush=True)

    def move(name, pose, refine=4):
        phase(name)
        if placement_phase_seconds is not None and name in placement_phase_seconds:
            # Preview-only opt-in: time-stretch the existing geometric path,
            # with one hover alignment and one descent, never an alignment loop.
            seconds = float(placement_phase_seconds[name])
            if not np.isfinite(seconds) or seconds <= 0:
                raise ValueError("placement phase seconds must be positive and finite")
            result = planner.move_to_pose_with_screw(pose, dry_run=True)
            if isinstance(result, int):
                raise RuntimeError(f"motion planning failed at {name}")
            positions = np.vstack([base.agent.robot.get_qpos()[0, :7].cpu().numpy(), result["position"]])
            steps = max(len(result["position"]), round(seconds * base.control_freq))
            old_times = np.linspace(0, 1, len(positions))
            new_times = np.linspace(0, 1, steps + 1)[1:]
            result = dict(result)
            result["position"] = np.column_stack(
                [np.interp(new_times, old_times, positions[:, joint]) for joint in range(7)]
            )
            result["velocity"] = np.gradient(result["position"], base.control_timestep, axis=0)
            diagnostics[-1]["retimed_steps"] = steps
            planner.follow_path(result, refine_steps=duration(2))
        else:
            result = planner.move_to_pose_with_screw(pose, refine_steps=duration(refine))
        if isinstance(result, int):
            raise RuntimeError(f"motion planning failed at {name}")

    def upright_target(z, yaw=0.0):
        obj = base.peg.pose.sp
        axis = obj.to_transformation_matrix()[:3, 0]
        vertical = np.array([0.0, 0.0, 1.0 if axis[2] >= 0 else -1.0])
        cross = np.cross(axis, vertical)
        norm = np.linalg.norm(cross)
        correction = (
            axangle2quat(cross / norm, np.arctan2(norm, np.dot(axis, vertical))) if norm > 1e-6 else [1, 0, 0, 0]
        )
        desired_q = (sapien.Pose(q=correction) * sapien.Pose(q=obj.q)).q
        if align_pedestal:
            rotation = sapien.Pose(q=desired_q).to_transformation_matrix()[:3, :3]
            yaw += square_alignment_yaw(rotation)
        if yaw:
            desired_q = (sapien.Pose(q=euler2quat(0, 0, yaw)) * sapien.Pose(q=desired_q)).q
        xyz = base.goal_region.pose.p[0].cpu().numpy().copy()
        xyz[2] = z
        tcp_to_obj = base.agent.tcp.pose.sp.inv() * obj
        return sapien.Pose(p=xyz, q=desired_q) * tcp_to_obj.inv()

    error = None
    try:
        approach = np.array([0, 0, -1])
        hint = base.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
        grasp = compute_grasp_info_by_obb(
            get_actor_obb(base.peg), approaching=approach, target_closing=hint, depth=0.025
        )
        grasp_pose = base.agent.build_grasp_pose(approach, grasp["closing"], grasp["center"]) * sapien.Pose(
            [0.10, 0, 0]
        )
        if grasp_symmetry_search:
            # The rod and parallel fingers admit two equivalent end grasps.
            # Score the complete approach/grasp/lift chain, not only the first IK.
            # This is planning-only: no reset/perturbation or simulated recovery.
            phase("select_end_grasp")
            candidates = []
            for sign in (1, -1):
                pose = base.agent.build_grasp_pose(approach, sign * grasp["closing"], grasp["center"]) * sapien.Pose(
                    [0.10, 0, 0]
                )
                qpos = base.agent.robot.get_qpos()[0].cpu().numpy().copy()
                lengths = []
                for target in (pose * sapien.Pose([0, 0, -0.05]), pose, sapien.Pose([0, 0, 0.30]) * pose):
                    plan = planner.planner.plan_screw(
                        np.concatenate([target.p, target.q]),
                        qpos,
                        time_step=base.control_timestep,
                        use_point_cloud=planner.use_point_cloud,
                    )
                    if plan["status"] != "Success":
                        break
                    lengths.append(len(plan["position"]))
                    qpos[:7] = plan["position"][-1]
                if len(lengths) == 3:
                    candidates.append((sum(lengths), sign, pose, lengths))
            if not candidates:
                raise RuntimeError("motion planning failed for both end-grasp chains")
            _, sign, grasp_pose, _ = min(candidates, key=lambda candidate: candidate[0])
            diagnostics[-1]["grasp_candidates"] = [
                {"closing_sign": s, "chain_steps": n, "phase_steps": lengths} for n, s, _, lengths in candidates
            ]
            diagnostics[-1]["grasp_closing_sign"] = sign
        move("reach_end", grasp_pose * sapien.Pose([0, 0, -0.05]))
        move("grasp_end", grasp_pose)
        phase("close_loose")
        planner.close_gripper(t=duration(6), gripper_state=-0.6)
        lift_pose = sapien.Pose([0, 0, 0.30]) * grasp_pose
        move("lift_allow_pivot", lift_pose)
        phase("gravity_settle")
        planner.close_gripper(t=duration(20), gripper_state=-0.6)
        move("assist_wrist", base.agent.tcp.pose.sp * sapien.Pose(q=euler2quat(0, np.pi / 5, 0)))
        planner.close_gripper(t=duration(20), gripper_state=-0.6)
        if transfer_yaw_search:
            phase("transfer_upright")
            candidates = []
            yaws = (
                [0, np.pi / 2, -np.pi / 2, np.pi]
                if align_pedestal
                else [0, np.pi / 4, -np.pi / 4, np.pi / 2, -np.pi / 2, 3 * np.pi / 4, -3 * np.pi / 4, np.pi]
            )
            for yaw in yaws:
                plan = planner.move_to_pose_with_screw(upright_target(0.22 + support_height, yaw), dry_run=True)
                if not isinstance(plan, int):
                    if transfer_chain_search:
                        # Reject a transfer branch whose nominal descent is unreachable.
                        # Planning only: no environment stepping, resets or recovery injection.
                        qpos = base.agent.robot.get_qpos()[0].cpu().numpy().copy()
                        qpos[:7] = plan["position"][-1]
                        descent_steps = []
                        for z in (0.145 + support_height, 0.1205 + support_height):
                            target = upright_target(z, yaw)
                            descent = planner.planner.plan_screw(
                                np.concatenate([target.p, target.q]),
                                qpos,
                                time_step=base.control_timestep,
                                use_point_cloud=planner.use_point_cloud,
                            )
                            if descent["status"] != "Success":
                                break
                            descent_steps.append(len(descent["position"]))
                            qpos[:7] = descent["position"][-1]
                        diagnostics[-1].setdefault("descent_candidates", []).append(
                            {
                                "yaw_degrees": float(yaw * 180 / np.pi),
                                "descent_steps": descent_steps,
                                "valid": len(descent_steps) == 2,
                            }
                        )
                        if len(descent_steps) != 2:
                            continue
                    candidates.append((len(plan["position"]), yaw, plan))
            if not candidates:
                raise RuntimeError("motion planning failed for all upright transfer yaw candidates")
            length, yaw, plan = min(candidates, key=lambda candidate: candidate[0])
            diagnostics[-1]["transfer_candidates"] = [
                {"steps": n, "yaw_degrees": float(angle * 180 / np.pi)} for n, angle, _ in candidates
            ]
            diagnostics[-1]["transfer_yaw_degrees"] = float(yaw * 180 / np.pi)
            diagnostics[-1]["transfer_plan_steps"] = length
            planner.follow_path(plan, refine_steps=duration(10))
        else:
            move("transfer_upright", upright_target(0.22 + support_height), refine=10)
        move("lower_hover", upright_target(0.145 + support_height), refine=10)
        move("place", upright_target(0.1205 + support_height), refine=10)
        phase("release")
        planner.open_gripper(t=duration(8))
        if withdrawal_pose_search:
            phase("withdraw")
            candidates = []
            offsets = [[0, 0, z] for z in (0.15, 0.12, 0.10)]
            offsets += [[x, y, 0.12] for x, y in ((0.08, 0), (-0.08, 0), (0, 0.08), (0, -0.08))]
            for offset in offsets:
                plan = planner.move_to_pose_with_screw(
                    sapien.Pose(offset) * base.agent.tcp.pose.sp,
                    dry_run=True,
                )
                steps = None if isinstance(plan, int) else len(plan["position"])
                candidates.append({"offset_m": offset, "plan_steps": steps})
                # Keep legacy semantics; V5 reserves its frequency-aware 2 s hold.
                stable_steps = base.required_stable_steps if scale_timing else 40
                if steps is not None and int(base.elapsed_steps.item()) + steps + duration(4) + stable_steps <= 500:
                    diagnostics[-1]["withdrawal_candidates"] = candidates
                    diagnostics[-1]["withdrawal_offset_m"] = offset
                    planner.follow_path(plan, refine_steps=duration(4))
                    break
            else:
                diagnostics[-1]["withdrawal_candidates"] = candidates
                raise RuntimeError("motion planning failed for all budget-feasible withdrawal poses")
        else:
            move("withdraw", sapien.Pose([0, 0, 0.15]) * base.agent.tcp.pose.sp, refine=4)
        phase("wait_two_seconds")
        planner.open_gripper(t=duration(80))
    except EpisodeFinishedError:
        pass
    except RuntimeError as exc:
        error = str(exc)
    finally:
        planner.close()
    info = base.get_info()
    return {
        "seed": seed,
        "phases": phases,
        "diagnostics": diagnostics,
        "error": error,
        "metrics": {k: v.detach().cpu().reshape(-1).tolist() for k, v in info.items()},
        "success": bool(info["success"].item()),
        "steps": int(base.elapsed_steps.item()),
    }


if __name__ == "__main__":
    main(
        env_id=V2_ENV_ID,
        solver=solve,
        expert="end_grasp_gravity_assist_v2",
        stable_seconds=2.0,
        default_output="data/smoke/lift_stable_v2",
    )
