import os

import numpy as np
import sapien

from mani_skill import PACKAGE_ASSET_DIR
from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils

from .panda import Panda


def _camera_size() -> int:
    return int(os.environ.get("OPENPI_MANISKILL_CAMERA_SIZE", "128"))


def _hand_camera_fov() -> float:
    # Default is the original 90deg (pi/2). Widen this to capture more of the
    # scene (gripper + peg + hole) from roughly the same mount position, without
    # pulling the camera back into the robot's own hand/realsense body.
    return float(os.environ.get("OPENPI_MANISKILL_HAND_CAMERA_FOV", str(np.pi / 2)))


def _env_vec(name: str, default: list[float]) -> list[float]:
    raw = os.environ.get(name)
    if not raw:
        return list(default)
    parts = [p for p in raw.replace(",", " ").split() if p]
    if len(parts) != len(default):
        raise ValueError(f"{name} expects {len(default)} numbers, got {raw!r}")
    return [float(p) for p in parts]


def _hand_camera_pose() -> sapien.Pose:
    """Mount pose of the wrist camera, relative to the robot ``camera_link``.

    SAPIEN cameras look along the ``+x`` axis of their pose
    (``(forward, right, up) = (x, -y, z)``).

    - ``default``: identity rel to ``camera_link`` (original ManiSkill). Its
      optical axis is ``camera_link +x == panda_hand +z`` (the gripper approach
      axis), which in PegInsertionSide points roughly downward and cannot see
      the hole that sits in front of the peg tip.
    - ``forward``: rotate ``-90deg`` about the ``camera_link`` y-axis so the
      optical axis maps to ``camera_link +z == panda_hand +x`` (the peg /
      insertion axis), i.e. the camera looks forward along the peg toward the
      hole, with world-up as image up.

    Both position (``OPENPI_MANISKILL_HAND_CAMERA_POS``, xyz in the
    ``camera_link`` frame) and orientation (``OPENPI_MANISKILL_HAND_CAMERA_QUAT``,
    wxyz) can be overridden to fine-tune the framing without code edits.
    """
    mode = os.environ.get("OPENPI_MANISKILL_HAND_CAMERA", "default").lower()
    if mode == "forward":
        default_p = [0.0, 0.0, 0.0]
        # Ry(-90deg): camera +x -> camera_link +z (== panda_hand +x).
        default_q = [0.70710678, 0.0, -0.70710678, 0.0]
    else:
        default_p = [0.0, 0.0, 0.0]
        default_q = [1.0, 0.0, 0.0, 0.0]
    p = _env_vec("OPENPI_MANISKILL_HAND_CAMERA_POS", default_p)
    q = _env_vec("OPENPI_MANISKILL_HAND_CAMERA_QUAT", default_q)
    return sapien.Pose(p=p, q=q)


@register_agent()
class PandaWristCam(Panda):
    """Panda arm robot with the real sense camera attached to gripper"""

    uid = "panda_wristcam"
    urdf_path = f"{PACKAGE_ASSET_DIR}/robots/panda/panda_v3.urdf"

    @property
    def _sensor_configs(self):
        return [
            CameraConfig(
                uid="hand_camera",
                pose=_hand_camera_pose(),
                width=_camera_size(),
                height=_camera_size(),
                fov=_hand_camera_fov(),
                near=0.01,
                far=100,
                mount=self.robot.links_map["camera_link"],
            )
        ]
