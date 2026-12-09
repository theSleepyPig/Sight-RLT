"""End-grasp Lift Stable pilot with Peg's target-box XY sampling rectangle."""

from collect_lift_stable_pilot import main
from collect_lift_stable_v2_pilot import solve as solve_end_grasp

from openpi.rlt.lift_peg_upright_stable_env import V4_ENV_ID


def solve(env, seed, *, grasp_symmetry_search=False, withdrawal_pose_search=False, scale_timing=False):
    result = solve_end_grasp(
        env,
        seed,
        transfer_yaw_search=True,
        grasp_symmetry_search=grasp_symmetry_search,
        withdrawal_pose_search=withdrawal_pose_search,
        scale_timing=scale_timing,
    )
    result["goal_xy_m"] = env.unwrapped.goal_region.pose.p[0, :2].cpu().tolist()
    result["initial_peg_xy_m"] = result["diagnostics"][0]["peg_xyz"][:2]
    return result


if __name__ == "__main__":
    main(
        env_id=V4_ENV_ID,
        solver=solve,
        expert="end_grasp_gravity_assist_v4_transfer_yaw_search",
        stable_seconds=2.0,
        default_output="data/smoke/lift_stable_v4",
        goal_sampling={
            "mode": "independent_uniform_xy",
            "x": [-0.05, 0.05],
            "y": [0.20, 0.40],
            "peg_distance_filter": False,
            "matched_to": "PegInsertionSide-v1 box XY",
        },
    )
