"""v16: v15 geometry/layout with Peg/Charger-sized seven-joint reset noise."""
from dataclasses import dataclass
import gymnasium as gym
import numpy as np
from openpi.rlt import ravens_kitting_yaw30_env as v15
from openpi.rlt import ravens_kitting_easy_env as v14

ENV_ID = "RavensKittingYaw30Goal20Noise02-v16"


@dataclass(frozen=True)
class Layout(v15.Layout):
    robot_noise: float = 0.02
    robot_joint7_noise: float = 0.02


def sample_layout(seed, layout=Layout()):
    return v15.sample_layout(seed, layout)


def sample_joint7(seed, layout=Layout()):
    # Independent per-seed stream: identical across the four expert variants
    # and their native/delta replay, without changing geometry or joint1--6 RNG.
    rng = np.random.default_rng(np.random.SeedSequence([16, int(seed), 7]))
    return float(layout.robot_joint7 + rng.normal(0, layout.robot_joint7_noise))


def register_easy_env():
    if ENV_ID in gym.registry:
        return
    v15.register_easy_env()
    from mani_skill.utils.registration import REGISTERED_ENVS, register_env
    import torch

    @register_env(ENV_ID, max_episode_steps=950)
    class Noise02Kit(REGISTERED_ENVS[v15.ENV_ID].cls):
        def __init__(self, easy_layout=None, **kwargs):
            layout = Layout(**(easy_layout or {}))
            if not np.isfinite(layout.robot_joint7_noise) or not 0 <= layout.robot_joint7_noise <= .02:
                raise ValueError("v16 initial joint7 noise std must be in [0, 0.02] rad")
            # Parent performs all existing geometry/yaw/joint1--6 validation.
            values = dict(vars(layout))
            values.pop("robot_joint7_noise")
            self._noise02_layout = layout
            super().__init__(easy_layout=values, **kwargs)
            self.easy_layout = layout

        def _initialize_episode(self, env_idx, options):
            super()._initialize_episode(env_idx, options)
            qpos = self.agent.robot.get_qpos()[env_idx].clone()
            joints = [sample_joint7(self._episode_seed[int(i)], self._noise02_layout)
                      for i in env_idx.cpu().numpy()]
            if max(map(abs, joints), default=0) >= 2.8973:
                raise ValueError("Sampled initial joint7 outside Panda limits; do not silently clip")
            qpos[:, 6] = torch.tensor(joints, dtype=qpos.dtype, device=self.device)
            self.agent.reset(qpos)
