#!/usr/bin/env python3
"""Collect PlugCharger slowalign v6 through the full insertion target."""

# ruff: noqa: SLF001

from __future__ import annotations

import logging
import os

import numpy as np

from scripts.rlt import collect_centeredpeg_recovery_lerobot_joint as collector
from scripts.rlt.collect_charger_recovery_lerobot_joint import _configure_charger

LOG = logging.getLogger("collect_charger_slowalign_v6_lerobot_joint")


def _configure_charger_full_insert(upstream, widepeg_env) -> None:
    """Use Charger wiring plus a replay that does not stop at early success."""

    _configure_charger(upstream, widepeg_env)

    def replay_joint_delta_to_end(
        *,
        env,
        seed: int,
        reference_records,
        solver_actions,
        arm_delta_lower,
        arm_delta_upper,
    ):
        max_actions = min(len(solver_actions), len(reference_records) - 1)
        max_accepted_frames = int(os.environ.get("OPENPI_CHARGER_SLOWALIGN_MAX_ACCEPTED_FRAMES", "0"))
        if max_accepted_frames > 0 and max_actions > max_accepted_frames:
            LOG.info(
                "Rejecting seed %d: full-insert reference has %d frames > quality cap %d",
                seed,
                max_actions,
                max_accepted_frames,
            )
            return None

        obs, _ = env.reset(seed=seed)
        replay_records = [upstream._extract_record(obs)]
        replay_actions: list[np.ndarray] = []
        last_info = {}

        for step_idx, solver_action in enumerate(solver_actions[:max_actions]):
            curr_qpos = replay_records[-1].qpos
            action = upstream._convert_solver_action_to_joint_delta(
                curr_qpos,
                solver_action,
                arm_delta_lower,
                arm_delta_upper,
            )
            obs, _reward, terminated, truncated, info = env.step(action)
            last_info = info
            replay_actions.append(action.astype(np.float32))
            replay_records.append(upstream._extract_record(obs))

            # PlugCharger reports terminated as soon as its permissive success
            # threshold fires. Continue replaying the already-planned actions;
            # only a real failure or the time limit may cut the trajectory.
            success = upstream._bool_scalar(info.get("success", False))
            if upstream._bool_scalar(truncated) or (upstream._bool_scalar(terminated) and not success):
                break
            if step_idx + 1 >= max_actions:
                break

        if len(replay_actions) != max_actions or len(replay_records) != len(replay_actions) + 1:
            LOG.info("Rejecting seed %d: full-insert replay ended before all planned actions", seed)
            return None
        if not upstream._bool_scalar(last_info.get("success", False)):
            LOG.info("Rejecting seed %d: full-insert replay did not finish successful", seed)
            return None

        base_env = env.unwrapped
        pose_error = base_env.goal_pose.sp.inv() * base_env.charger.pose.sp
        position_error = float(np.max(np.abs(np.asarray(pose_error.p, dtype=np.float64))))
        quaternion_error = float(np.linalg.norm(np.asarray(pose_error.q, dtype=np.float64)[1:]))
        if position_error > 0.0015 or quaternion_error > 0.01:
            LOG.info(
                "Rejecting seed %d: full-insert replay final error pos=%.6f quat_vec=%.6f",
                seed,
                position_error,
                quaternion_error,
            )
            return None
        return replay_records, replay_actions

    upstream._replay_joint_delta_episode = replay_joint_delta_to_end

    shared_run_variant = collector._run_variant

    def run_variant_in_fresh_envs(
        *,
        collector: object,
        solver_env: object,
        replay_env: object,
        args,
        env_seed: int,
        variant_id: int,
        traj_seed: int,
        route_seed: int,
        planner_attempt: int,
        arm_delta_lower,
        arm_delta_upper,
    ):
        """Prevent failed contact attempts from contaminating later resets."""

        del solver_env, replay_env
        isolated_solver_env = upstream._build_env(args, control_mode=args.solver_control_mode)
        isolated_replay_env = upstream._build_env(args, control_mode=args.target_control_mode)
        try:
            return shared_run_variant(
                collector=collector,
                solver_env=isolated_solver_env,
                replay_env=isolated_replay_env,
                args=args,
                env_seed=env_seed,
                variant_id=variant_id,
                traj_seed=traj_seed,
                route_seed=route_seed,
                planner_attempt=planner_attempt,
                arm_delta_lower=arm_delta_lower,
                arm_delta_upper=arm_delta_upper,
            )
        finally:
            isolated_solver_env.close()
            isolated_replay_env.close()

    collector._run_variant = run_variant_in_fresh_envs


def main() -> None:
    os.environ["OPENPI_MANISKILL_SIDE_CAMERA"] = "0"
    os.environ["OPENPI_CHARGER_LOCK_OFFICIAL_GRASP"] = "1"
    os.environ.setdefault("OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_X_RANGE_M", "0.012")
    os.environ.setdefault("OPENPI_CHARGER_OFFICIAL_GRASP_CENTER_Y_RANGE_M", "0")
    os.environ["OPENPI_CHARGER_GRIPPER_CLOSE_STEPS"] = "12"
    os.environ["OPENPI_CHARGER_SLOWALIGN_CONTACT_HARD_GATE"] = "0"
    os.environ["OPENPI_CHARGER_SLOWALIGN_OUTSIDE_HARD_GATE"] = "0"
    os.environ["OPENPI_CHARGER_SLOWALIGN_PREINSERT_HARD_GATE"] = "0"
    # The recovery offset is intentionally imperfect: visit it once, then let
    # the following centered pre-insert stage demonstrate the correction.
    os.environ["OPENPI_CHARGER_SLOWALIGN_PERTURBED_PREINSERT_MAX_CORRECTIONS"] = "1"
    os.environ["OPENPI_CHARGER_SLOWALIGN_PREINSERT_MAX_CORRECTIONS"] = "4"
    os.environ["OPENPI_CHARGER_SLOWALIGN_OUTSIDE_MAX_CORRECTIONS"] = "2"
    os.environ["OPENPI_CHARGER_SLOWALIGN_CONTACT_MAX_CORRECTIONS"] = "2"
    os.environ["OPENPI_CHARGER_SLOWALIGN_OUTSIDE_POSITION_TOLERANCE"] = "0.002"
    # ManiSkill declares success up to 5 mm from its goal. Do not stop at that
    # threshold: execute the remaining 2 mm waypoints through gap=0 and require
    # the physical charger pose to converge at the final target.
    os.environ["OPENPI_CHARGER_SLOWALIGN_COMPLETE_AFTER_SUCCESS"] = "1"
    os.environ["OPENPI_CHARGER_SLOWALIGN_FINAL_HARD_GATE"] = "1"
    os.environ["OPENPI_CHARGER_SLOWALIGN_MAX_ACCEPTED_FRAMES"] = "360"
    collector.RECOVERY_MODULE = "scripts.rlt.charger_slowalign_motionplan"
    collector.DEFAULT_REPO_ID = "maniskill_plugcharger_joint_recovery100x4_slowalign_v6"
    collector.DEFAULT_ENV_SEEDS = tuple(range(7, 107))
    collector.DEFAULT_VARIANT_IDS = (0, 10, 11, 12)
    collector.DEFAULT_VIDEO_VARIANT_IDS = (0, 10, 12)
    collector.DEFAULT_TASK = "insert the charger into the receptacle"
    collector.COLLECTOR_DESCRIPTION = (
        "Collect fixed-scene PlugCharger slow closed-loop recovery demonstrations "
        "through the full insertion target."
    )
    collector.INTERLEAVE_SELECTION_AND_COLLECTION = True
    collector._configure_collector = _configure_charger_full_insert
    collector.main()


if __name__ == "__main__":
    main()
