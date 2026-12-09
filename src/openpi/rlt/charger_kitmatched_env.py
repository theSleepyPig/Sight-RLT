"""Opt-in Charger reset with KIT V16 translation/yaw perturbation widths."""

ENV_ID = "PlugChargerKitMatched-v1"
LAYOUT = {
    "object_center_xy_m": [-0.063, 0.0],
    "object_half_range_xy_m": [0.015, 0.035],
    "object_yaw_center_deg": 0.0,
    "object_yaw_half_range_deg": 30.0,
    "target_center_xy_m": [0.055, 0.0],
    "target_half_range_xy_m": [0.010, 0.025],
    "target_yaw_center_deg": 180.0,
    "target_yaw_half_range_deg": 20.0,
    "robot_joint_noise_std_rad": 0.02,
}


def socket_yaw_kwargs(env_id, base_policy_config, half_range):
    """Validate the opt-in TD3 override before loading assets or making an env."""
    if half_range is None:
        return {}
    from openpi.rlt.maniskill_env import CHARGER_KITMATCHED_V1_CONFIG

    if env_id != "PlugCharger-v1" or base_policy_config != CHARGER_KITMATCHED_V1_CONFIG:
        raise ValueError("Socket yaw override requires the original KIT-matched Charger Base")
    if half_range not in (10.0, 20.0):
        raise ValueError("Socket yaw half-range must be 10 or 20 degrees")
    return {"charger_socket_yaw_half_range_deg": float(half_range)}


def register_env():
    import gymnasium as gym

    if ENV_ID in gym.registry:
        return
    from mani_skill.envs.tasks.tabletop.plug_charger import PlugChargerEnv
    from mani_skill.utils.registration import register_env as register
    from mani_skill.utils.structs.pose import Pose
    import numpy as np
    import sapien
    import torch

    @register(ENV_ID, max_episode_steps=500)
    class PlugChargerKitMatchedEnv(PlugChargerEnv):
        def __init__(self, *args, charger_socket_yaw_half_range_deg=20.0, **kwargs):
            # Explicit opt-in; the historical default and RNG draws stay intact.
            if charger_socket_yaw_half_range_deg not in (10.0, 20.0):
                raise ValueError("KIT-matched socket yaw half-range must be 10 or 20 degrees")
            self.charger_socket_yaw_half_range_deg = float(charger_socket_yaw_half_range_deg)
            super().__init__(*args, **kwargs)

        def _initialize_episode(self, env_idx, options):
            # Preserve native RNG draws and robot initialization exactly, then
            # remap only sampled XY/yaw. No extra random draws or physics steps.
            super()._initialize_episode(env_idx, options)
            for actor, center, old_half, new_half, yaw_center, yaw_scale in (
                (self.charger, [-0.063, 0], [0.037, 0.2], [0.015, 0.035], 0.0, 0.5),
                (
                    self.receptacle,
                    [0.055, 0],
                    [0.045, 0.1],
                    [0.01, 0.025],
                    np.pi,
                    self.charger_socket_yaw_half_range_deg / 22.5,
                ),
            ):
                pos = actor.pose.p[env_idx].clone()
                origin = pos.new_tensor(center)
                pos[:, :2] = origin + (pos[:, :2] - origin) * pos.new_tensor(new_half) / pos.new_tensor(old_half)
                q = actor.pose.q[env_idx]
                yaw = torch.atan2(
                    2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2].square() + q[:, 3].square())
                )
                delta = torch.atan2(torch.sin(yaw - yaw_center), torch.cos(yaw - yaw_center))
                angle = yaw_center + yaw_scale * delta
                new_q = torch.zeros_like(q)
                new_q[:, 0], new_q[:, 3] = torch.cos(angle / 2), torch.sin(angle / 2)
                actor.set_pose(Pose.create_from_pq(p=pos, q=new_q))
            self.goal_pose = self.receptacle.pose * sapien.Pose(q=[0, 0, 0, 1])
