"""Lift Stable V6: a solid square pedestal with footprint-based placement."""

import gymnasium as gym
import torch

from openpi.rlt.lift_peg_upright_stable_env import V5_ENV_ID
from openpi.rlt.lift_peg_upright_stable_env import register_lift_peg_upright_stable_env

ENV_ID = "LiftPegUprightStable-v6"
TASK_PROMPT = "pick up the peg, stand it upright on the square pedestal, and release it"
PEDESTAL_SIDE = 0.10
PEDESTAL_HEIGHT = 0.03
EDGE_MARGIN = 0.001


def bottom_footprint(positions, rotations, *, half_length=0.12, half_width=0.025):
    """Four world-space corners of the lower end face, either peg end valid."""
    signs = positions.new_tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    axis_sign = torch.where(rotations[:, 2, 0] >= 0, 1.0, -1.0)
    bottom_center = positions - rotations[:, :, 0] * (axis_sign * half_length)[:, None]
    return (
        bottom_center[:, None, :]
        + signs[None, :, 0, None] * half_width * rotations[:, None, :, 1]
        + signs[None, :, 1, None] * half_width * rotations[:, None, :, 2]
    )


def footprint_clearance(corners, pedestal_positions, *, pedestal_side=PEDESTAL_SIDE):
    """Signed minimum XY distance from any bottom corner to the square edge."""
    offsets = (corners[:, :, :2] - pedestal_positions[:, None, :2]).abs()
    return pedestal_side / 2 - offsets.amax(dim=(1, 2))


def register_lift_peg_upright_pedestal_env():
    if ENV_ID in gym.registry:
        return
    register_lift_peg_upright_stable_env()
    from mani_skill.envs.tasks.tabletop.lift_peg_upright import LiftPegUprightEnv
    from mani_skill.utils.building import actors
    from mani_skill.utils.registration import REGISTERED_ENVS
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.structs.pose import Pose
    import sapien

    parent = REGISTERED_ENVS[V5_ENV_ID].cls

    @register_env(ENV_ID, max_episode_steps=500)
    class LiftPegUprightPedestalEnv(parent):
        pedestal_side = PEDESTAL_SIDE
        pedestal_height = PEDESTAL_HEIGHT
        edge_margin = EDGE_MARGIN

        def _load_scene(self, options):
            # Retain the official table, rod physics and robot; replace only the target.
            LiftPegUprightEnv._load_scene(self, options)  # noqa: SLF001
            self.goal_region = actors.build_box(
                self.scene,
                half_sizes=[self.pedestal_side / 2, self.pedestal_side / 2, self.pedestal_height / 2],
                color=[0.12, 0.62, 0.40, 1.0],
                name="goal_pedestal",
                body_type="kinematic",
                add_collision=True,
                initial_pose=sapien.Pose(p=[0, 0.30, self.pedestal_height / 2]),
            )
            self.stable_steps = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)

        def _initialize_episode(self, env_idx, options):
            LiftPegUprightEnv._initialize_episode(self, env_idx, options)  # noqa: SLF001
            # Same RNG order and XY draws as V5; thickness does not change reset seeds.
            target = self._sample_goal_positions(env_idx)
            target[:, 2] = self.pedestal_height / 2
            self.goal_region.set_pose(Pose.create_from_pq(p=target))
            self.stable_steps[env_idx] = 0

        def _placement_metrics(self):
            metrics = super()._placement_metrics()
            positions = self.peg.pose.p
            rotations = self.peg.pose.to_transformation_matrix()[:, :3, :3]
            corners = bottom_footprint(
                positions, rotations, half_length=self.peg_half_length, half_width=self.peg_half_width
            )
            clearance = footprint_clearance(corners, self.goal_region.pose.p, pedestal_side=self.pedestal_side)
            top_z = self.goal_region.pose.p[:, 2] + self.pedestal_height / 2
            height_error = (positions[:, 2] - (top_z + self.peg_half_length)).abs()
            # A correctly positioned hovering peg is not supported. Force is on peg by pedestal.
            support_force = self.scene.get_pairwise_contact_forces(self.peg, self.goal_region)[:, 2]
            metrics.update(
                at_target=clearance >= self.edge_margin,
                on_pedestal=(height_error < 0.005) & (support_force > 0.05),
                height_error=height_error,
                footprint_clearance=clearance,
                pedestal_support_force=support_force,
                pedestal_top_z=top_z,
                bottom_min_z=corners[:, :, 2].amin(dim=1),
                bottom_max_z=corners[:, :, 2].amax(dim=1),
            )
            # Do not retain V5's table-height condition under a misleading name.
            metrics.pop("on_table")
            metrics["placement_valid"] = torch.stack(
                [
                    metrics[key]
                    for key in ("is_upright", "at_target", "on_pedestal", "is_static", "is_released", "is_withdrawn")
                ]
            ).all(dim=0)
            return metrics
