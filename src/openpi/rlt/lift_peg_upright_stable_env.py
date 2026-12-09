"""Nearby, released-and-stable placement variant; original Lift stays unchanged."""

from __future__ import annotations

import math
from typing import ClassVar

import gymnasium as gym
import torch

ENV_ID = "LiftPegUprightStable-v1"
V2_ENV_ID = "LiftPegUprightStable-v2"
V3_ENV_ID = "LiftPegUprightStable-v3"
V4_ENV_ID = "LiftPegUprightStable-v4"
V5_ENV_ID = "LiftPegUprightStable-v5"
TASK_PROMPT = "pick up the peg, stand it upright in the small target circle, and release it"


def placement_conditions(*, angle, xy_error, height_error, linear_speed, angular_speed, finger_open, contact_force):
    """All conditions must hold together, not merely once during the episode."""
    return {
        "is_upright": angle < math.radians(5),
        "at_target": xy_error < 0.008,
        "on_table": height_error < 0.005,
        "is_static": (linear_speed < 0.02) & (angular_speed < 0.2),
        "is_released": finger_open & (contact_force < 0.05),
    }


def advance_stable_steps(previous, valid):
    return torch.where(valid, previous + 1, torch.zeros_like(previous))


def register_lift_peg_upright_stable_env():
    if all(env_id in gym.registry for env_id in (ENV_ID, V2_ENV_ID, V3_ENV_ID, V4_ENV_ID, V5_ENV_ID)):
        return

    from mani_skill.envs.tasks.tabletop.lift_peg_upright import LiftPegUprightEnv
    from mani_skill.utils.building import actors
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.structs.pose import Pose
    from mani_skill.utils.structs.types import SimConfig
    import sapien
    from transforms3d.euler import euler2quat

    @register_env(ENV_ID, max_episode_steps=500)
    class LiftPegUprightStableEnv(LiftPegUprightEnv):
        SUPPORTED_ROBOTS: ClassVar[list[str]] = ["panda", "panda_wristcam"]
        SUPPORTED_REWARD_MODES: ClassVar[list[str]] = ["sparse", "none"]
        goal_radius = 0.045
        stable_seconds = 0.5

        def _load_scene(self, options):
            super()._load_scene(options)
            self.goal_region = actors.build_red_white_target(
                self.scene,
                radius=self.goal_radius,
                thickness=1e-5,
                name="goal_region",
                add_collision=False,
                body_type="kinematic",
                initial_pose=sapien.Pose(p=[0, 0, 0.001]),
            )
            self.stable_steps = torch.zeros(self.num_envs, dtype=torch.int64, device=self.device)

        @property
        def required_stable_steps(self):
            return math.ceil(self.stable_seconds * self.control_freq)

        def _initialize_episode(self, env_idx, options):
            super()._initialize_episode(env_idx, options)
            target = self._sample_goal_positions(env_idx)
            self.goal_region.set_pose(Pose.create_from_pq(p=target, q=euler2quat(0, math.pi / 2, 0)))
            self.stable_steps[env_idx] = 0

        def _sample_goal_positions(self, env_idx):
            b = len(env_idx)
            # Move towards the central table area, perpendicular to the lying rod.
            # All goal centers remain within x=[-.12,.12], y=[-.12,.12] metres.
            target = self.peg.pose.p[env_idx].clone()
            target[:, 0] += torch.rand(b, device=self.device) * 0.04 - 0.02
            direction = torch.where(target[:, 1] >= 0, -1.0, 1.0)
            target[:, 1] += direction * (0.08 + torch.rand(b, device=self.device) * 0.04)
            target[:, 2] = 0.001
            return target

        def _placement_metrics(self):
            rotation = self.peg.pose.to_transformation_matrix()[:, :3, :3]
            angle = torch.acos(rotation[:, 2, 0].abs().clamp(0, 1))
            xy_error = torch.linalg.vector_norm(self.peg.pose.p[:, :2] - self.goal_region.pose.p[:, :2], dim=1)
            height_error = (self.peg.pose.p[:, 2] - self.peg_half_length).abs()
            linear_speed = torch.linalg.vector_norm(self.peg.linear_velocity, dim=1)
            angular_speed = torch.linalg.vector_norm(self.peg.angular_velocity, dim=1)
            # A single supporting finger (or palm) must not count as release.
            contact_force = torch.zeros(self.num_envs, device=self.device)
            for link in self.agent.robot.get_links():
                force = self.scene.get_pairwise_contact_forces(link, self.peg)
                contact_force += torch.linalg.vector_norm(force, dim=1)
            finger_open = (self.agent.robot.get_qpos()[:, -2:] >= 0.035).all(dim=1)
            conditions = placement_conditions(
                angle=angle,
                xy_error=xy_error,
                height_error=height_error,
                linear_speed=linear_speed,
                angular_speed=angular_speed,
                finger_open=finger_open,
                contact_force=contact_force,
            )
            return dict(
                **conditions,
                upright_angle=angle,
                target_xy_error=xy_error,
                height_error=height_error,
                linear_speed=linear_speed,
                angular_speed=angular_speed,
                robot_contact_force=contact_force,
                placement_valid=torch.stack(list(conditions.values())).all(dim=0),
            )

        def _after_control_step(self):
            super()._after_control_step()
            # This hook precedes BaseEnv's GPU fetch. Refresh before reading poses.
            if self.gpu_sim_enabled:
                self.scene._gpu_fetch_all()  # noqa: SLF001
            self.stable_steps = advance_stable_steps(self.stable_steps, self._placement_metrics()["placement_valid"])

        def evaluate(self):
            metrics = self._placement_metrics()
            return dict(
                **metrics,
                stable_steps=self.stable_steps.clone(),
                success=metrics["placement_valid"] & (self.stable_steps >= self.required_stable_steps),
            )

        def _get_obs_extra(self, info):
            obs = super()._get_obs_extra(info)
            if self.obs_mode_struct.use_state:
                obs["goal_pos"] = self.goal_region.pose.p
                obs["stable_steps"] = self.stable_steps[:, None].float()
            return obs

        def get_state_dict(self):
            state = super().get_state_dict()
            state["stable_steps"] = self.stable_steps[:, None].clone()
            return state

        def set_state_dict(self, state, env_idx=None):
            super().set_state_dict({k: v for k, v in state.items() if k != "stable_steps"}, env_idx)
            idx = slice(None) if env_idx is None else env_idx
            if "stable_steps" in state:
                self.stable_steps[idx] = torch.as_tensor(state["stable_steps"], device=self.device).reshape(-1).long()
            else:
                # Legacy physical-state-only restores must never inherit a hold streak.
                self.stable_steps[idx] = 0

        def set_state(self, state, env_idx=None):
            # BaseEnv's flat decoder only restores physics and drops task extras.
            # Our count is the final scalar emitted by get_state_dict/get_state.
            expected = self.get_state().shape[-1]
            if state.shape[-1] != expected:
                raise ValueError(f"Expected {expected} state values including stable_steps, got {state.shape[-1]}")
            super().set_state(state, env_idx)
            idx = slice(None) if env_idx is None else env_idx
            self.stable_steps[idx] = torch.as_tensor(state[:, -1], device=self.device).long()

    @register_env(V2_ENV_ID, max_episode_steps=500)
    class LiftPegUprightStableV2Env(LiftPegUprightStableEnv):
        """Require two seconds of stable placement after release AND withdrawal."""

        stable_seconds = 2.0

        def _placement_metrics(self):
            metrics = super()._placement_metrics()
            rotation = self.peg.pose.to_transformation_matrix()[:, :3, :3]
            delta = self.agent.tcp.pose.p - self.peg.pose.p
            local = torch.einsum("bij,bj->bi", rotation.transpose(1, 2), delta)
            half_size = torch.tensor(
                [self.peg_half_length, self.peg_half_width, self.peg_half_width], device=self.device
            )
            clearance = torch.linalg.vector_norm((local.abs() - half_size).clamp(min=0), dim=1)
            metrics["tcp_clearance"] = clearance
            metrics["is_withdrawn"] = clearance >= 0.06
            metrics["placement_valid"] &= metrics["is_withdrawn"]
            return metrics

    @register_env(V3_ENV_ID, max_episode_steps=500)
    class LiftPegUprightStableV3Env(LiftPegUprightStableV2Env):
        """Fixed workspace sampling, independent of the initial peg position."""

        def _sample_goal_positions(self, env_idx):
            target = torch.zeros((len(env_idx), 3), device=self.device)
            target[:, :2] = torch.rand((len(env_idx), 2), device=self.device) * 0.24 - 0.12
            target[:, 2] = 0.001
            return target

    @register_env(V4_ENV_ID, max_episode_steps=500)
    class LiftPegUprightStableV4Env(LiftPegUprightStableV2Env):
        """Goal XY uses the same world-coordinate rectangle as Peg's box."""

        def _sample_goal_positions(self, env_idx):
            target = torch.zeros((len(env_idx), 3), device=self.device)
            scale = torch.tensor([0.10, 0.20], device=self.device)
            origin = torch.tensor([-0.05, 0.20], device=self.device)
            target[:, :2] = torch.rand((len(env_idx), 2), device=self.device) * scale + origin
            target[:, 2] = 0.001
            return target

    @register_env(V5_ENV_ID, max_episode_steps=500)
    class LiftPegUprightStableV5Env(LiftPegUprightStableV4Env):
        """Bench-matched 10 Hz; same V4 geometry and two-second release hold."""

        @property
        def _default_sim_config(self):
            return SimConfig(sim_freq=100, control_freq=10)
