"""V8 DS4: reuse V7 fix1 geometry with one 2 s alignment and one 4 s descent."""

from collect_lift_stable_v2_pilot import solve as solve_end_grasp

from openpi.rlt.lift_peg_upright_pedestal_v8_env import PLACEMENT_PHASE_SECONDS


def solve(env, seed):
    return solve_end_grasp(
        env,
        seed,
        transfer_yaw_search=True,
        grasp_symmetry_search=True,
        withdrawal_pose_search=True,
        scale_timing=True,
        support_height=0.03,
        align_pedestal=True,
        transfer_chain_search=True,
        placement_phase_seconds=PLACEMENT_PHASE_SECONDS,
    )
