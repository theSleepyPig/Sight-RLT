"""RLinf-compatible centered-hole PegInsertionSide environments.

This module vendors the small task/camera variant needed by the WidePeg
baseline without importing the full RLinf runtime.  Registration is lazy so
normal LIBERO/ManiSkill users do not need SAPIEN at import time.

The wide geometry and cameras mirror RLinf's
``PegInsertionSideWideClearanceObserverWideWrist-v1``.  The centered-3mm
variant keeps exactly the same observation/control contract while restoring
ManiSkill's official 3 mm single-side clearance:

* centered hole with 20 mm radial clearance;
* optional centered hole with the official 3 mm radial clearance;
* 384x384 third-person camera;
* 384x384 wide wrist camera mounted on Panda's ``camera_link``.
"""

from __future__ import annotations

from typing import ClassVar

import gymnasium as gym

WIDEPEG_ENV_ID = "PegInsertionSideWideClearance-v1"
WIDEPEG_CAMERA_ENV_ID = "PegInsertionSideWideClearanceObserverWideWrist-v1"
CENTEREDPEG_ENV_ID = "PegInsertionSideCentered3mm-v1"
CENTEREDPEG_CAMERA_ENV_ID = "PegInsertionSideCentered3mmObserverWideWrist-v1"
WIDEPEG_ROBOT_UID = "panda_wristcam_wide"
WIDEPEG_CLEARANCE = 0.02
CENTEREDPEG_CLEARANCE = 0.003
WIDEPEG_PROMPT = "insert the peg in the hole"


def register_widepeg_envs() -> None:
    """Register the RLinf-compatible WidePeg task and camera robot."""

    required_env_ids = {
        WIDEPEG_ENV_ID,
        WIDEPEG_CAMERA_ENV_ID,
        CENTEREDPEG_ENV_ID,
        CENTEREDPEG_CAMERA_ENV_ID,
    }
    if required_env_ids.issubset(gym.registry):
        return

    from mani_skill.agents.registration import register_agent
    from mani_skill.agents.robots.panda.panda_wristcam import PandaWristCam
    from mani_skill.envs.tasks.tabletop.peg_insertion_side import PegInsertionSideEnv
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import common
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.scene_builder.table import TableSceneBuilder
    from mani_skill.utils.structs.actor import Actor
    from mani_skill.utils.structs.pose import Pose
    import numpy as np
    import sapien
    import torch

    def build_box_with_hole(scene, inner_radius, outer_radius, depth, center=(0, 0)):
        builder = scene.create_actor_builder()
        thickness = (outer_radius - inner_radius) * 0.5
        half_center = [x * 0.5 for x in center]
        half_sizes = [
            [depth, thickness - half_center[0], outer_radius],
            [depth, thickness + half_center[0], outer_radius],
            [depth, outer_radius, thickness - half_center[1]],
            [depth, outer_radius, thickness + half_center[1]],
        ]
        offset = thickness + inner_radius
        poses = [
            sapien.Pose([0, offset + half_center[0], 0]),
            sapien.Pose([0, -offset + half_center[0], 0]),
            sapien.Pose([0, 0, offset + half_center[1]]),
            sapien.Pose([0, 0, -offset + half_center[1]]),
        ]
        material = sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#FFD289"),
            roughness=0.5,
            specular=0.5,
        )
        for half_size, pose in zip(half_sizes, poses, strict=True):
            builder.add_box_collision(pose, half_size)
            builder.add_box_visual(pose, half_size, material=material)
        return builder

    @register_agent()
    class PandaWristWideCam(PandaWristCam):
        uid = WIDEPEG_ROBOT_UID

        @property
        def _sensor_configs(self):
            configs = list(super()._sensor_configs)
            tilt = np.deg2rad(-15.0)
            configs.append(
                CameraConfig(
                    uid="wide_hand_camera",
                    pose=sapien.Pose(
                        p=[-0.055, 0.0, 0.035],
                        q=[float(np.cos(tilt / 2)), 0.0, float(np.sin(tilt / 2)), 0.0],
                    ),
                    width=384,
                    height=384,
                    fov=1.45,
                    near=0.01,
                    far=100,
                    mount=self.robot.links_map["camera_link"],
                )
            )
            return configs

    class CenteredPegSceneMixin:
        clearance = WIDEPEG_CLEARANCE

        def _load_scene(self, options: dict):
            del options
            with torch.device(self.device):
                self.table_scene = TableSceneBuilder(self)
                self.table_scene.build()
                lengths = self._batched_episode_rng.uniform(0.085, 0.125)
                radii = self._batched_episode_rng.uniform(0.015, 0.025)
                centers = np.zeros((self.num_envs, 2), dtype=np.float32)

                self.peg_half_sizes = common.to_tensor(np.vstack([lengths, radii, radii])).T
                peg_head_offsets = torch.zeros((self.num_envs, 3))
                peg_head_offsets[:, 0] = self.peg_half_sizes[:, 0]
                self.peg_head_offsets = Pose.create_from_pq(p=peg_head_offsets)
                box_hole_offsets = torch.zeros((self.num_envs, 3))
                box_hole_offsets[:, 1:] = common.to_tensor(centers)
                self.box_hole_offsets = Pose.create_from_pq(p=box_hole_offsets)
                self.box_hole_radii = common.to_tensor(radii + self.clearance)

                pegs = []
                boxes = []
                for index in range(self.num_envs):
                    scene_idxs = [index]
                    length = lengths[index]
                    radius = radii[index]

                    builder = self.scene.create_actor_builder()
                    builder.add_box_collision(half_size=[length, radius, radius])
                    head_material = sapien.render.RenderMaterial(
                        base_color=sapien_utils.hex2rgba("#EC7357"),
                        roughness=0.5,
                        specular=0.5,
                    )
                    builder.add_box_visual(
                        sapien.Pose([length / 2, 0, 0]),
                        half_size=[length / 2, radius, radius],
                        material=head_material,
                    )
                    tail_material = sapien.render.RenderMaterial(
                        base_color=sapien_utils.hex2rgba("#EDF6F9"),
                        roughness=0.5,
                        specular=0.5,
                    )
                    builder.add_box_visual(
                        sapien.Pose([-length / 2, 0, 0]),
                        half_size=[length / 2, radius, radius],
                        material=tail_material,
                    )
                    builder.initial_pose = sapien.Pose(p=[0, 0, 0.1])
                    builder.set_scene_idxs(scene_idxs)
                    peg = builder.build(f"peg_{index}")
                    self.remove_from_state_dict_registry(peg)

                    builder = build_box_with_hole(
                        self.scene,
                        radius + self.clearance,
                        length,
                        length,
                        center=centers[index],
                    )
                    builder.initial_pose = sapien.Pose(p=[0, 1, 0.1])
                    builder.set_scene_idxs(scene_idxs)
                    box = builder.build_kinematic(f"box_with_hole_{index}")
                    self.remove_from_state_dict_registry(box)
                    pegs.append(peg)
                    boxes.append(box)

                self.peg = Actor.merge(pegs, "peg")
                self.box = Actor.merge(boxes, "box_with_hole")
                self.add_to_state_dict_registry(self.peg)
                self.add_to_state_dict_registry(self.box)

    @register_env(WIDEPEG_ENV_ID, max_episode_steps=100)
    class PegInsertionSideWideClearanceEnv(CenteredPegSceneMixin, PegInsertionSideEnv):
        pass

    @register_env(WIDEPEG_CAMERA_ENV_ID, max_episode_steps=100)
    class PegInsertionSideWideClearanceObserverWideWristEnv(PegInsertionSideWideClearanceEnv):
        SUPPORTED_ROBOTS: ClassVar[list[str]] = ["panda_wristcam", WIDEPEG_ROBOT_UID]

        def __init__(self, *args, robot_uids=WIDEPEG_ROBOT_UID, **kwargs):
            super().__init__(*args, robot_uids=robot_uids, **kwargs)

        @property
        def _default_sensor_configs(self):
            configs = list(super()._default_sensor_configs)
            pose = sapien_utils.look_at([0.5, -0.5, 0.8], [0.05, -0.1, 0.4])
            configs.append(
                CameraConfig(
                    "3rd_view_camera",
                    pose,
                    384,
                    384,
                    1.0,
                    0.01,
                    100,
                )
            )
            return configs

    class OfficialClearanceCenteredPegSceneMixin(CenteredPegSceneMixin):
        clearance = CENTEREDPEG_CLEARANCE

    @register_env(CENTEREDPEG_ENV_ID, max_episode_steps=100)
    class PegInsertionSideCentered3mmEnv(OfficialClearanceCenteredPegSceneMixin, PegInsertionSideEnv):
        pass

    @register_env(CENTEREDPEG_CAMERA_ENV_ID, max_episode_steps=100)
    class PegInsertionSideCentered3mmObserverWideWristEnv(PegInsertionSideCentered3mmEnv):
        SUPPORTED_ROBOTS: ClassVar[list[str]] = ["panda_wristcam", WIDEPEG_ROBOT_UID]

        def __init__(self, *args, robot_uids=WIDEPEG_ROBOT_UID, **kwargs):
            super().__init__(*args, robot_uids=robot_uids, **kwargs)

        @property
        def _default_sensor_configs(self):
            configs = list(super()._default_sensor_configs)
            pose = sapien_utils.look_at([0.5, -0.5, 0.8], [0.05, -0.1, 0.4])
            configs.append(
                CameraConfig(
                    "3rd_view_camera",
                    pose,
                    384,
                    384,
                    1.0,
                    0.01,
                    100,
                )
            )
            return configs
