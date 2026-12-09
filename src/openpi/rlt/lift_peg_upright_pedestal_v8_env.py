"""V8: V7 physics plus the pedestal-mounted camera accepted in slow_once preview."""

import gymnasium as gym
import numpy as np

from openpi.rlt.lift_peg_upright_pedestal_v7_env import ENV_ID as PARENT_ENV_ID
from openpi.rlt.lift_peg_upright_pedestal_v7_env import register_lift_peg_upright_pedestal_v7_env

ENV_ID = "LiftPegUprightStable-v8"
SIDE_EYE_FROM_TOP = (0.20, -0.22, 0.25)
SIDE_TARGET_FROM_TOP = (0.0, 0.0, 0.06)
SIDE_FOV_DEGREES = 45.0
PLACEMENT_PHASE_SECONDS = {"lower_hover": 2.0, "place": 4.0}


def register_lift_peg_upright_pedestal_v8_env():
    if ENV_ID in gym.registry:
        return
    register_lift_peg_upright_pedestal_v7_env()
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils.registration import REGISTERED_ENVS
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.sapien_utils import look_at

    @register_env(ENV_ID, max_episode_steps=500)
    class LiftPegUprightPedestalV8Env(REGISTERED_ENVS[PARENT_ENV_ID].cls):
        @property
        def _default_sensor_configs(self):
            offset = np.array([0.0, 0.0, self.pedestal_height / 2])
            return [
                *super()._default_sensor_configs,
                CameraConfig(
                    "side_camera",
                    look_at(np.array(SIDE_EYE_FROM_TOP) + offset, np.array(SIDE_TARGET_FROM_TOP) + offset),
                    384,
                    384,
                    np.deg2rad(SIDE_FOV_DEGREES),
                    0.01,
                    100,
                    mount=self.goal_region,
                    shader_pack="default",
                ),
            ]
