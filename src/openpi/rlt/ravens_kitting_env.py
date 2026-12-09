"""Independent ManiSkill task built from Google Ravens kitting meshes.

This is deliberately registered as ``RavensKitting-v1``.  It does not replace
or monkey-patch ManiSkill's official ``AssemblingKits-v1`` task.
"""

from __future__ import annotations

from itertools import pairwise
import json
from pathlib import Path
from typing import ClassVar

import gymnasium as gym
import numpy as np
from scipy import ndimage

ENV_ID = "RavensKitting-v1"
TASK_PROMPT = "pick up the L-shaped piece and place it completely into the matching slot"
XY_SCALE = 0.003
Z_SCALE = 0.001
BOARD_THICKNESS = 0.005
# Ravens shape 15 is exactly 20 mm thick after the original z=0.001 scale.
# Matching the wall height makes a fully placed piece flush with the slot top.
WALL_HEIGHT = 0.020
POSITION_EPS = 0.006
ROTATION_EPS = 6.0
ROTATION_EPS_RAD = 0.10471975511965978
DEFAULT_SHAPE_ID = 15
DEFAULT_SIZE_SCALE_RANGE = (0.95, 1.05)


def _greedy_rectangles(mask: np.ndarray, cell_size: float, board_size: float) -> list[list[float]]:
    """Cover a boolean grid with non-overlapping axis-aligned rectangles."""
    remaining = mask.copy()
    rectangles: list[list[float]] = []
    rows, cols = remaining.shape
    while remaining.any():
        row, col = np.argwhere(remaining)[0]
        col_end = col
        while col_end + 1 < cols and remaining[row, col_end + 1]:
            col_end += 1
        row_end = row
        while row_end + 1 < rows and remaining[row_end + 1, col : col_end + 1].all():
            row_end += 1
        remaining[row : row_end + 1, col : col_end + 1] = False
        x0 = -board_size / 2 + col * cell_size
        x1 = -board_size / 2 + (col_end + 1) * cell_size
        y0 = -board_size / 2 + row * cell_size
        y1 = -board_size / 2 + (row_end + 1) * cell_size
        rectangles.append([(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2])
    return rectangles


def _minimum_rectangle_clearance(
    object_rectangles: list[list[float]],
    fixture_rectangles: list[list[float]],
) -> float:
    minimum = np.inf
    for object_cx, object_cy, object_hx, object_hy in object_rectangles:
        for wall_cx, wall_cy, wall_hx, wall_hy in fixture_rectangles:
            gap_x = max(abs(object_cx - wall_cx) - object_hx - wall_hx, 0.0)
            gap_y = max(abs(object_cy - wall_cy) - object_hy - wall_hy, 0.0)
            minimum = min(minimum, float(np.hypot(gap_x, gap_y)))
    return minimum


def scaled_slot_geometry(
    fixture: dict,
    *,
    size_scale: float,
    board_size: float,
    clearance: float,
) -> tuple[list[list[float]], list[list[float]], float]:
    """Scale one silhouette while preserving a fixed physical slot gap."""
    cell_size = float(fixture["cell_size_m"])
    grid_size = round(board_size / cell_size)
    cell_size = board_size / grid_size
    coordinates = -board_size / 2 + (np.arange(grid_size) + 0.5) * cell_size
    grid_x, grid_y = np.meshgrid(coordinates, coordinates)
    object_rectangles = [
        [center_x * size_scale, center_y * size_scale, half_x * size_scale, half_y * size_scale]
        for center_x, center_y, half_x, half_y in fixture["object_collision_rectangles"]
    ]
    # The benchmark-default L shape is exactly the union of two boxes. Offset
    # those boxes analytically so its clearance stays exactly 1 mm even when a
    # continuously sampled scale does not align with the fixture raster.
    if len(object_rectangles) <= 4:
        board_half = board_size / 2
        expanded = [
            [
                max(center_x - half_x - clearance, -board_half),
                min(center_x + half_x + clearance, board_half),
                max(center_y - half_y - clearance, -board_half),
                min(center_y + half_y + clearance, board_half),
            ]
            for center_x, center_y, half_x, half_y in object_rectangles
        ]
        x_edges = sorted({-board_half, board_half, *(edge for box in expanded for edge in box[:2])})
        y_edges = sorted({-board_half, board_half, *(edge for box in expanded for edge in box[2:])})
        fixture_rectangles = []
        for y0, y1 in pairwise(y_edges):
            run_start = None
            for x0, x1 in pairwise(x_edges):
                center_x = (x0 + x1) / 2
                center_y = (y0 + y1) / 2
                in_cavity = any(
                    box_x0 <= center_x <= box_x1 and box_y0 <= center_y <= box_y1
                    for box_x0, box_x1, box_y0, box_y1 in expanded
                )
                if not in_cavity and run_start is None:
                    run_start = x0
                if in_cavity and run_start is not None:
                    fixture_rectangles.append(
                        [(run_start + x0) / 2, center_y, (x0 - run_start) / 2, (y1 - y0) / 2]
                    )
                    run_start = None
            if run_start is not None:
                fixture_rectangles.append(
                    [(run_start + x_edges[-1]) / 2, (y0 + y1) / 2, (x_edges[-1] - run_start) / 2, (y1 - y0) / 2]
                )
        actual_clearance = _minimum_rectangle_clearance(object_rectangles, fixture_rectangles)
        return fixture_rectangles, object_rectangles, actual_clearance

    silhouette = np.zeros((grid_size, grid_size), dtype=bool)
    for center_x, center_y, half_x, half_y in object_rectangles:
        silhouette |= (np.abs(grid_x - center_x) <= half_x + 1e-12) & (
            np.abs(grid_y - center_y) <= half_y + 1e-12
        )
    distance_to_silhouette = ndimage.distance_transform_edt(~silhouette) * cell_size
    dilation_cells = max(1, int(np.ceil(clearance / cell_size - 1e-9)))
    while True:
        cavity = distance_to_silhouette <= dilation_cells * cell_size + 1e-12
        fixture_rectangles = _greedy_rectangles(~cavity, cell_size, board_size)
        actual_clearance = _minimum_rectangle_clearance(object_rectangles, fixture_rectangles)
        if actual_clearance + 1e-12 >= clearance:
            return fixture_rectangles, object_rectangles, actual_clearance
        dilation_cells += 1
        if dilation_cells >= grid_size:
            raise ValueError("Scaled object and requested clearance leave no fixture wall.")


def register_ravens_kitting_env() -> None:
    """Lazily register ``RavensKitting-v1`` without affecting other tasks."""
    if ENV_ID in gym.registry:
        return

    from mani_skill import ASSET_DIR
    from mani_skill.agents.robots import PandaWristCam
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.envs.utils import randomization
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils import common
    from mani_skill.utils import sapien_utils
    from mani_skill.utils.geometry import rotation_conversions
    from mani_skill.utils.registration import register_env
    from mani_skill.utils.scene_builder.table import TableSceneBuilder
    from mani_skill.utils.structs import Actor
    from mani_skill.utils.structs import Pose
    from mani_skill.utils.structs.types import GPUMemoryConfig
    from mani_skill.utils.structs.types import SimConfig
    import numpy as np
    import sapien.core as sapien
    import torch
    from transforms3d.euler import euler2quat

    @register_env(ENV_ID, max_episode_steps=300)
    class RavensKittingEnv(BaseEnv):
        """Pick one Ravens shape and lower it into a matching physical cavity."""

        SUPPORTED_REWARD_MODES: ClassVar[list[str]] = ["sparse", "none"]
        SUPPORTED_ROBOTS: ClassVar[list[str]] = ["panda_wristcam"]
        agent: PandaWristCam

        def __init__(
            self,
            asset_root=None,
            robot_uids="panda_wristcam",
            num_envs=1,
        reconfiguration_freq=None,
        shape_ids=None,
        size_scale_range=DEFAULT_SIZE_SCALE_RANGE,
        ravens_clearance=None,
        **kwargs,
    ):
            repository_assets = Path(__file__).resolve().parents[3] / "assets" / "ravens_kitting"
            self.asset_root = Path(
                asset_root
                if asset_root is not None
                else repository_assets
                if repository_assets.exists()
                else Path(ASSET_DIR) / "tasks" / "ravens_kitting"
            )
            manifest_path = self.asset_root / "manifest.json"
            if not manifest_path.exists():
                raise FileNotFoundError(
                    f"Ravens kitting assets are missing at {self.asset_root}. Run "
                    "`python scripts/rlt/prepare_ravens_kitting_assets.py --asset-root <path>`."
                )
            self.asset_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_ids = tuple(int(shape["shape_id"]) for shape in self.asset_manifest["shapes"])
            selected_shape_ids = (DEFAULT_SHAPE_ID,) if shape_ids is None else shape_ids
            self.available_shape_ids = tuple(int(value) for value in selected_shape_ids)
            if not self.available_shape_ids or not set(self.available_shape_ids).issubset(manifest_ids):
                raise ValueError(f"shape_ids must be a non-empty subset of {manifest_ids}.")
            if len(size_scale_range) != 2 or not 0 < size_scale_range[0] <= size_scale_range[1]:
                raise ValueError(f"size_scale_range must be a positive (low, high) pair, got {size_scale_range}.")
            self.size_scale_range = tuple(float(value) for value in size_scale_range)
            self._symmetry_values = np.zeros(max(manifest_ids) + 1, dtype=np.float32)
            for shape in self.asset_manifest["shapes"]:
                self._symmetry_values[int(shape["shape_id"])] = float(shape["symmetry_rad"])
            self.xy_scale = float(self.asset_manifest.get("xy_scale", XY_SCALE))
            self.z_scale = float(self.asset_manifest.get("z_scale", Z_SCALE))
            if ravens_clearance is not None and (
                not np.isfinite(ravens_clearance) or float(ravens_clearance) <= 0
            ):
                raise ValueError(f"ravens_clearance must be a positive finite value, got {ravens_clearance}.")
            self.clearance = float(
                self.asset_manifest["clearance_m"] if ravens_clearance is None else ravens_clearance
            )
            self.board_size = float(self.asset_manifest["board_size_m"])
            self.episode_idx = None
            self.kit_id = None
            if reconfiguration_freq is None:
                reconfiguration_freq = 1 if num_envs == 1 else 0
            super().__init__(
                robot_uids=robot_uids,
                num_envs=num_envs,
                reconfiguration_freq=reconfiguration_freq,
                **kwargs,
            )

        @property
        def _default_sim_config(self):
            return SimConfig(gpu_memory_config=GPUMemoryConfig(max_rigid_contact_count=2**20))

        @property
        def _default_sensor_configs(self):
            pose = sapien_utils.look_at([0.28, -0.28, 0.36], [0.0, 0.0, 0.03])
            return [CameraConfig("base_camera", pose, 384, 384, 1.1, 0.01, 100)]

        @property
        def _default_human_render_camera_configs(self):
            # This task's visual contract is exactly base+wrist. The pilot
            # recorder composes those sensor observations directly.
            return []

        def _load_agent(self, options: dict):
            super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

        def _select_shape_ids(self, options: dict) -> np.ndarray:
            requested = options.get("shape_id")
            if requested is None:
                indices = self._batched_episode_rng.randint(0, len(self.available_shape_ids))
                return np.asarray([self.available_shape_ids[index] for index in indices], dtype=np.int64)
            result = np.asarray(requested, dtype=np.int64).reshape(-1)
            if result.size == 1:
                result = np.repeat(result, self.num_envs)
            if result.size != self.num_envs:
                raise ValueError(f"shape_id must contain 1 or num_envs={self.num_envs} values, got {result.size}.")
            if not set(result.tolist()).issubset(self.available_shape_ids):
                raise ValueError(f"shape_id must be one of {self.available_shape_ids}, got {result.tolist()}.")
            return result

        def _fixture_builder(self, fixture_rectangles: list[list[float]]):
            builder = self.scene.create_actor_builder()
            board_material = sapien.render.RenderMaterial(
                base_color=[0.20, 0.23, 0.27, 1.0], roughness=0.8, specular=0.0
            )
            wall_material = sapien.render.RenderMaterial(
                base_color=[0.42, 0.45, 0.48, 1.0], roughness=0.7, specular=0.0
            )
            board_half = self.board_size / 2
            board_pose = sapien.Pose([0, 0, BOARD_THICKNESS / 2])
            builder.add_box_collision(board_pose, [board_half, board_half, BOARD_THICKNESS / 2])
            builder.add_box_visual(board_pose, [board_half, board_half, BOARD_THICKNESS / 2], material=board_material)
            wall_z = BOARD_THICKNESS + WALL_HEIGHT / 2
            for center_x, center_y, half_x, half_y in fixture_rectangles:
                pose = sapien.Pose([center_x, center_y, wall_z])
                half_size = [half_x, half_y, WALL_HEIGHT / 2]
                builder.add_box_collision(pose, half_size)
                builder.add_box_visual(pose, half_size, material=wall_material)
            return builder

        def _object_builder(
            self,
            shape_id: int,
            color_id: int,
            size_scale: float,
            object_rectangles: list[list[float]],
        ):
            mesh_path = self.asset_root / "meshes" / f"{shape_id:02d}.obj"
            scale = [self.xy_scale * size_scale, self.xy_scale * size_scale, self.z_scale]
            fixture = json.loads((self.asset_root / "fixtures" / f"{shape_id:02d}.json").read_text())
            minimum_z, maximum_z = (float(value) for value in np.asarray(fixture["bounds_m"])[:, 2])
            half_z = (maximum_z - minimum_z) / 2
            colors = (
                [0.90, 0.18, 0.18, 1.0],
                [0.18, 0.45, 0.90, 1.0],
                [0.20, 0.72, 0.35, 1.0],
                [0.93, 0.63, 0.12, 1.0],
            )
            builder = self.scene.create_actor_builder()
            # The raw Ravens OBJ can be concave. A single convex hull would not
            # fit its matching concave slot, so use the precomputed compound
            # raster rectangles for collision while retaining the source mesh
            # exactly for rendering.
            for center_x, center_y, half_x, half_y in object_rectangles:
                builder.add_box_collision(
                    sapien.Pose([center_x, center_y, minimum_z + half_z]),
                    [half_x, half_y, half_z],
                )
            builder.add_visual_from_file(
                str(mesh_path),
                scale=scale,
                material=sapien.render.RenderMaterial(
                    base_color=colors[color_id % len(colors)], roughness=0.35, specular=0.05
                ),
            )
            return builder

        def _load_scene(self, options: dict):
            with torch.device(self.device):
                self.table_scene = TableSceneBuilder(self)
                self.table_scene.build()
                shape_ids = self._select_shape_ids(options)
                goal_yaws = self._batched_episode_rng.uniform(-np.pi, np.pi)
                shape_scales = self._batched_episode_rng.uniform(*self.size_scale_range)
                objects = []
                fixtures = []
                self.goal_pos = np.zeros((self.num_envs, 3), dtype=np.float32)
                self.goal_rot = np.asarray(goal_yaws, dtype=np.float32)
                self.goal_pos[:, 0] = self._batched_episode_rng.uniform(0.055, 0.095)
                self.goal_pos[:, 1] = self._batched_episode_rng.uniform(-0.06, 0.06)
                self.goal_pos[:, 2] = BOARD_THICKNESS
                self.kit_id = []
                for index, shape_id in enumerate(shape_ids):
                    scene_idxs = [index]
                    fixture_spec = json.loads(
                        (self.asset_root / "fixtures" / f"{int(shape_id):02d}.json").read_text(encoding="utf-8")
                    )
                    fixture_rectangles, object_rectangles, _ = scaled_slot_geometry(
                        fixture_spec,
                        size_scale=float(shape_scales[index]),
                        board_size=self.board_size,
                        clearance=self.clearance,
                    )
                    fixture_pose = sapien.Pose(
                        p=[self.goal_pos[index, 0], self.goal_pos[index, 1], 0.0],
                        q=euler2quat(0.0, 0.0, self.goal_rot[index]),
                    )
                    fixture = (
                        self._fixture_builder(fixture_rectangles)
                        .set_scene_idxs(scene_idxs)
                        .set_initial_pose(fixture_pose)
                        .build_static(f"ravens_fixture_{index}")
                    )
                    obj = (
                        self._object_builder(
                            int(shape_id),
                            int(shape_id),
                            float(shape_scales[index]),
                            object_rectangles,
                        )
                        .set_scene_idxs(scene_idxs)
                        .set_initial_pose(sapien.Pose(p=[-0.08, 0, 0.03]))
                        .build(f"ravens_shape_{index}")
                    )
                    fixtures.append(fixture)
                    objects.append(obj)
                    self.kit_id.append(f"ravens_shape_{int(shape_id):02d}")
                self.fixture = Actor.merge(fixtures, "ravens_fixture")
                self.obj = Actor.merge(objects, "ravens_shape")
                self.object_ids = torch.as_tensor(shape_ids, dtype=torch.int64, device=self.device)
                self.episode_idx = self._episode_seed.copy()
                self.symmetry = common.to_tensor(self._symmetry_values)
                self.shape_scales = common.to_tensor(np.asarray(shape_scales, dtype=np.float32))
                self.goal_pos = common.to_tensor(self.goal_pos)
                self.goal_rot = common.to_tensor(self.goal_rot)

        def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
            del options
            with torch.device(self.device):
                batch_size = len(env_idx)
                self.table_scene.initialize(env_idx)
                xyz = torch.zeros((batch_size, 3), device=self.device)
                xyz[:, 0] = torch.rand((batch_size,), device=self.device) * 0.06 - 0.15
                xyz[:, 1] = torch.rand((batch_size,), device=self.device) * 0.22 - 0.11
                # Ravens meshes use an origin at their bottom face. Start only
                # 1 mm above the tabletop so a grasp pose computed immediately
                # after reset does not become stale while the object falls.
                xyz[:, 2] = 0.001
                quaternion = randomization.random_quaternions(batch_size, device=self.device, lock_x=True, lock_y=True)
                self.obj.set_pose(Pose.create_from_pq(p=xyz, q=quaternion))

        def _check_pos_diff(self, pos_eps=POSITION_EPS):
            difference = self.goal_pos[:, :2] - self.obj.pose.p[:, :2]
            norm = torch.linalg.norm(difference, axis=1)
            return difference, norm, norm < pos_eps

        def _check_rot_diff(self, rot_eps=ROTATION_EPS_RAD):
            rotation = rotation_conversions.matrix_to_euler_angles(
                rotation_conversions.quaternion_to_matrix(self.obj.pose.q), "XYZ"
            )[:, -1]
            difference = torch.zeros((self.num_envs,), dtype=torch.float32, device=self.device)
            periods = self.symmetry[self.object_ids]
            has_symmetry = periods > 0
            wrapped = torch.abs(rotation - self.goal_rot) % torch.where(has_symmetry, periods, 1.0)
            wrapped = torch.minimum(wrapped, torch.where(has_symmetry, periods - wrapped, wrapped))
            difference[has_symmetry] = wrapped[has_symmetry]
            return difference, difference < rot_eps

        def evaluate(self) -> dict:
            position_difference, position_norm, position_correct = self._check_pos_diff()
            rotation_difference, rotation_correct = self._check_rot_diff()
            in_slot = self.obj.pose.p[:, 2] < BOARD_THICKNESS + 0.003
            return {
                "pos_diff": position_difference,
                "pos_diff_norm": position_norm,
                "pos_correct": position_correct,
                "rot_diff": rotation_difference,
                "rot_correct": rotation_correct,
                "in_slot": in_slot,
                "success": position_correct & rotation_correct & in_slot,
            }

        def _get_obs_extra(self, info: dict):
            del info
            observation = {"tcp_pose": self.agent.tcp.pose.raw_pose}
            if self.obs_mode_struct.use_state:
                observation.update(
                    obj_pose=self.obj.pose.raw_pose,
                    tcp_to_obj_pos=self.obj.pose.p - self.agent.tcp.pose.p,
                    goal_pos=self.goal_pos,
                    goal_rot=self.goal_rot,
                    obj_to_goal_pos=self.goal_pos - self.obj.pose.p,
                )
            return observation


__all__ = ["ENV_ID", "TASK_PROMPT", "register_ravens_kitting_env", "scaled_slot_geometry"]
