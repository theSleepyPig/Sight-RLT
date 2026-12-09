"""v15: widen only v14's reset yaw bounds, retaining all spatial sampling."""
from dataclasses import dataclass
import gymnasium as gym
import numpy as np
from openpi.rlt import ravens_kitting_easy_env as v14
from openpi.rlt import ravens_kitting_env as original

ENV_ID = "RavensKittingYaw30Goal20-v15"


@dataclass(frozen=True)
class Layout(v14.Layout):
    object_yaw_deg: float = 30.0
    fixture_yaw_deg: float = 20.0


def sample_layout(seed, layout=Layout()):
    return v14.sample_layout(seed, layout)


def register_easy_env():
    if ENV_ID in gym.registry:
        return
    v14.register_easy_env()
    from mani_skill.utils.registration import REGISTERED_ENVS, register_env

    @register_env(ENV_ID, max_episode_steps=950)
    class WiderYawKit(REGISTERED_ENVS[v14.ENV_ID].cls):
        def __init__(self, easy_layout=None, **kwargs):
            self.easy_layout = Layout(**(easy_layout or {}))
            for center, spread in ((self.easy_layout.object_center, self.easy_layout.object_half_range),
                                   (self.easy_layout.fixture_center, self.easy_layout.fixture_half_range)):
                if len(center) != 2 or len(spread) != 2 or not np.isfinite([*center, *spread]).all() or min(spread) < 0:
                    raise ValueError("finite XY centers/nonnegative half ranges required")
            if not (0 <= self.easy_layout.object_yaw_deg <= 30 and 0 <= self.easy_layout.fixture_yaw_deg <= 20
                    and 0 <= self.easy_layout.robot_noise <= .02 and abs(self.easy_layout.robot_joint7) < 2.8973):
                raise ValueError("v15 bounds: object yaw<=30, target yaw<=20, noise<=0.02")
            # Bypass only v14's narrower constructor validation. Reuse its
            # unchanged geometry/reset methods and the original task initializer.
            REGISTERED_ENVS[original.ENV_ID].cls.__init__(self, **kwargs)
