"""Small, auditable Lift Stable motion-planning pilot (no training)."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import json
from pathlib import Path

import gymnasium as gym
from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb
from mani_skill.examples.motionplanning.base_motionplanner.utils import get_actor_obb
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from mani_skill.utils.wrappers.record import RecordEpisode
import numpy as np
import sapien
from transforms3d.euler import euler2quat

from openpi.rlt.lift_peg_upright_stable_env import ENV_ID
from openpi.rlt.lift_peg_upright_stable_env import register_lift_peg_upright_stable_env


class EpisodeFinishedError(Exception):
    pass


class StopAtBoundary(gym.Wrapper):
    """Official planner otherwise keeps stepping after success/time-limit."""

    def step(self, action):
        result = super().step(action)
        if bool(result[2].any()) or bool(result[3].any()):
            raise EpisodeFinishedError
        return result


def solve(env, seed):
    env.reset(seed=seed)
    base = env.unwrapped
    planner = PandaArmMotionPlanningSolver(
        StopAtBoundary(env),
        vis=False,
        base_pose=base.agent.robot.pose,
        print_env_info=False,
        joint_vel_limits=0.6,
        joint_acc_limits=0.6,
    )
    phases = []

    def move(name, pose, refine=4):
        phases.append(name)
        print(f"phase={name} target={pose}", flush=True)
        result = planner.move_to_pose_with_screw(pose, refine_steps=refine)
        if isinstance(result, int) and result == -1:
            raise RuntimeError(f"motion planning failed at {name}")

    def place_pose(z):
        # Re-estimate grasp transform after settling, rather than assuming a
        # perfectly rigid grasp or relying on gravity to produce uprightness.
        tcp_to_peg = base.agent.tcp.pose.sp.inv() * base.peg.pose.sp
        xyz = base.goal_region.pose.p[0].cpu().numpy().copy()
        xyz[2] = z
        return sapien.Pose(p=xyz, q=desired_q) * tcp_to_peg.inv()

    error = None
    try:
        approach = np.array([0, 0, -1])
        closing_hint = base.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
        grasp = compute_grasp_info_by_obb(
            get_actor_obb(base.peg), approaching=approach, target_closing=closing_hint, depth=0.025
        )
        grasp_pose = base.agent.build_grasp_pose(approach, grasp["closing"], grasp["center"])
        initial_q = base.peg.pose.sp.q.copy()
        move("reach", grasp_pose * sapien.Pose([0, 0, -0.07]))
        move("grasp", grasp_pose)
        phases.append("close")
        planner.close_gripper(t=10)
        move("lift", sapien.Pose([0, 0, 0.30]) * grasp_pose)
        phases.append("upright_over_target")
        for yaw in [-np.pi / 2, np.pi / 2, 0, np.pi]:
            for tilt in [-np.pi / 2, np.pi / 2]:
                desired_q = (sapien.Pose(q=euler2quat(0, tilt, yaw)) * sapien.Pose(q=initial_q)).q
                plan = planner.move_to_pose_with_screw(place_pose(0.27), dry_run=True)
                if not isinstance(plan, int):
                    break
            else:
                continue
            break
        else:
            raise RuntimeError("no reachable upright placement orientation")
        planner.follow_path(plan, refine_steps=8)
        move("lower_to_hover", place_pose(0.145), refine=8)
        move("place_on_table", place_pose(0.1205), refine=10)
        phases.append("release")
        planner.open_gripper(t=8)
        move("withdraw", base.agent.tcp.pose.sp * sapien.Pose([0, 0, -0.10]))
        phases.append("wait_stable")
        planner.open_gripper(t=30)
    except EpisodeFinishedError:
        pass
    except RuntimeError as exc:
        error = str(exc)
    finally:
        planner.close()
    info = base.get_info()
    metrics = {key: value.detach().cpu().reshape(-1).tolist() for key, value in info.items()}
    return {
        "seed": seed,
        "phases": phases,
        "error": error,
        "metrics": metrics,
        "success": bool(info["success"].item()),
        "steps": int(base.elapsed_steps.item()),
    }


def main(
    *,
    env_id=ENV_ID,
    solver=solve,
    expert="center_grasp_side_yaw_screw_v1",
    stable_seconds=0.5,
    default_output="data/smoke/lift_stable_v1",
    goal_sampling=None,
    control_freq=20,
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 1007, 1008])
    parser.add_argument("--output-root", type=Path, default=Path(default_output))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--camera-size", type=int, default=256)
    args = parser.parse_args()
    output = args.output_root / datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    (output / "args.json").write_text(
        json.dumps(
            {
                "env_id": env_id,
                "seeds": args.seeds,
                "max_episode_steps": 500,
                "sim_backend": "physx_cpu",
                "control_mode": "pd_joint_pos",
                "control_freq": control_freq,
                "sim_freq": 100,
                "camera_size": args.camera_size,
                "video": args.video,
                "goal_radius": 0.045,
                "xy_tolerance": 0.008,
                "angle_degrees": 5,
                "stable_seconds": stable_seconds,
                "withdrawal_clearance": 0.0 if env_id == ENV_ID else 0.06,
                "goal_sampling": goal_sampling
                or {"mode": "relative_to_peg", "dx": [-0.02, 0.02], "dy_towards_center": [0.08, 0.12]},
                "height_tolerance": 0.005,
                "linear_speed_limit": 0.02,
                "angular_speed_limit": 0.2,
                "robot_contact_force_limit": 0.05,
                "finger_open_qpos": 0.035,
                "robot_uids": "panda_wristcam",
                "expert": expert,
            },
            indent=2,
        )
        + "\n"
    )
    register_lift_peg_upright_stable_env()
    env = gym.make(
        env_id,
        obs_mode="rgb" if args.video else "state",
        control_mode="pd_joint_pos",
        reward_mode="sparse",
        render_mode="sensors",
        sim_backend="physx_cpu",
        robot_uids="panda_wristcam",
        sim_config={"sim_freq": 100, "control_freq": control_freq},
        max_episode_steps=500,
        sensor_configs={"width": args.camera_size, "height": args.camera_size},
    )
    env = RecordEpisode(
        env,
        output_dir=str(output),
        trajectory_name="trajectory",
        save_video=args.video,
        video_fps=control_freq,
        source_type="motionplanning",
        source_desc=expert,
    )
    results = []
    try:
        for seed in args.seeds:
            result = solver(env, seed)
            results.append(result)
            print(json.dumps(result), flush=True)
            (output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    finally:
        env.close()
    print(f"Pilot: {sum(r['success'] for r in results)}/{len(results)}; output={output}", flush=True)


if __name__ == "__main__":
    main()
