"""V7 fix1 expert: preflight the complete aligned transfer/descent chain."""

from pathlib import Path

from collect_lift_stable_v2_pilot import solve as solve_end_grasp
from collect_lift_stable_v6_pilot import main

from openpi.rlt.lift_peg_upright_pedestal_env import PEDESTAL_HEIGHT
from openpi.rlt.lift_peg_upright_pedestal_v7_env import ENV_ID
from openpi.rlt.lift_peg_upright_pedestal_v7_env import PEDESTAL_SIDE
from openpi.rlt.lift_peg_upright_pedestal_v7_env import register_lift_peg_upright_pedestal_v7_env


def solve(env, seed):
    return solve_end_grasp(
        env,
        seed,
        transfer_yaw_search=True,
        grasp_symmetry_search=True,
        withdrawal_pose_search=True,
        scale_timing=True,
        support_height=PEDESTAL_HEIGHT,
        align_pedestal=True,
        transfer_chain_search=True,
    )


if __name__ == "__main__":
    register_lift_peg_upright_pedestal_v7_env()
    source = Path(__file__).resolve()
    main(
        env_id=ENV_ID,
        pedestal_side=PEDESTAL_SIDE,
        solver=solve,
        version="V7",
        extra_sources=[source, source.parents[2] / "src/openpi/rlt/lift_peg_upright_pedestal_v7_env.py"],
    )
