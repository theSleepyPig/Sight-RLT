"""V7: smaller 8 cm pedestal; preserve V6's 10 cm task."""

import gymnasium as gym

from openpi.rlt.lift_peg_upright_pedestal_env import ENV_ID as V6_ENV_ID
from openpi.rlt.lift_peg_upright_pedestal_env import register_lift_peg_upright_pedestal_env

ENV_ID = "LiftPegUprightStable-v7"
PEDESTAL_SIDE = 0.08


def register_lift_peg_upright_pedestal_v7_env():
    if ENV_ID in gym.registry:
        return
    register_lift_peg_upright_pedestal_env()
    from mani_skill.utils.registration import REGISTERED_ENVS
    from mani_skill.utils.registration import register_env

    @register_env(ENV_ID, max_episode_steps=500)
    class LiftPegUprightPedestalV7Env(REGISTERED_ENVS[V6_ENV_ID].cls):
        pedestal_side = PEDESTAL_SIDE
