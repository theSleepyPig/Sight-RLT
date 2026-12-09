"""Centered3mm Peg with KIT-scale reset translations and yaw perturbations."""

ENV_ID = "PegInsertionSideCentered3mmKitMatched-v1"
LAYOUT = {
    "object_center_xy_m": [0.0, -0.15],
    "object_half_range_xy_m": [0.015, 0.035],
    "object_yaw_center_deg": 90.0,
    "object_yaw_half_range_deg": 30.0,
    "target_center_xy_m": [0.0, 0.30],
    "target_half_range_xy_m": [0.010, 0.025],
    "target_yaw_center_deg": 90.0,
    "target_yaw_half_range_deg": 20.0,
    "robot_joint_noise_std_rad": 0.02,
    "peg_half_length_range_m": [0.085, 0.125],
    "peg_half_width_range_m": [0.015, 0.025],
    "clearance_m": 0.003,
    "hole_centered": True,
}


def register_env():
    import gymnasium as gym

    if ENV_ID in gym.registry:
        return
    from openpi.rlt import widepeg_env

    widepeg_env.register_widepeg_envs()
    from mani_skill.utils.registration import REGISTERED_ENVS
    from mani_skill.utils.registration import register_env as register
    from mani_skill.utils.structs.pose import Pose
    import numpy as np
    import torch

    parent = REGISTERED_ENVS[widepeg_env.CENTEREDPEG_CAMERA_ENV_ID].cls

    @register(ENV_ID, max_episode_steps=500)
    class PegKitMatchedEnv(parent):
        def _initialize_episode(self, env_idx, options):
            # Keep all original RNG draws, geometry and robot initialization.
            super()._initialize_episode(env_idx, options)
            for actor, center, old_half, new_half, yaw_scale in (
                (self.peg, [0, -0.15], [0.1, 0.15], [0.015, 0.035], 0.5),
                (self.box, [0, 0.30], [0.05, 0.1], [0.010, 0.025], 20 / 22.5),
            ):
                pos = actor.pose.p[env_idx].clone()
                origin = pos.new_tensor(center)
                pos[:, :2] = origin + (pos[:, :2] - origin) * pos.new_tensor(new_half) / pos.new_tensor(old_half)
                q = actor.pose.q[env_idx]
                yaw = torch.atan2(
                    2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2].square() + q[:, 3].square())
                )
                delta = torch.atan2(torch.sin(yaw - np.pi / 2), torch.cos(yaw - np.pi / 2))
                angle = np.pi / 2 + yaw_scale * delta
                new_q = torch.zeros_like(q)
                new_q[:, 0], new_q[:, 3] = torch.cos(angle / 2), torch.sin(angle / 2)
                actor.set_pose(Pose.create_from_pq(p=pos, q=new_q))
