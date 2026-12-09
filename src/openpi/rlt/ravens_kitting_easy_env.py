"""Opt-in bounded Kit layout; old Kit/Peg/Charger defaults are unchanged."""
from dataclasses import dataclass
import json
import gymnasium as gym
import numpy as np
from openpi.rlt import ravens_kitting_env as original

ENV_ID = "RavensKittingEasy-v14"


@dataclass(frozen=True)
class Layout:
    object_center: tuple = (-0.11, 0.0)
    object_half_range: tuple = (0.015, 0.035)
    object_yaw_deg: float = 25.0
    fixture_center: tuple = (0.055, 0.0)
    fixture_half_range: tuple = (0.010, 0.025)
    fixture_yaw_deg: float = 10.0
    robot_noise: float = 0.01
    robot_joint7: float = -3 * np.pi / 4


def sample_layout(seed, layout=Layout()):
    rng = np.random.default_rng(np.random.SeedSequence([14, int(seed)]))
    return {
        "object_xy": (np.asarray(layout.object_center) + rng.uniform(-1, 1, 2) * layout.object_half_range).tolist(),
        "fixture_xy": (np.asarray(layout.fixture_center) + rng.uniform(-1, 1, 2) * layout.fixture_half_range).tolist(),
        "object_yaw": float(np.deg2rad(rng.uniform(-layout.object_yaw_deg, layout.object_yaw_deg))),
        "fixture_yaw": float(np.deg2rad(rng.uniform(-layout.fixture_yaw_deg, layout.fixture_yaw_deg))),
    }


def register_easy_env():
    if ENV_ID in gym.registry:
        return
    original.register_ravens_kitting_env()
    from mani_skill.utils.registration import REGISTERED_ENVS, register_env
    from mani_skill.utils.scene_builder.table import TableSceneBuilder
    from mani_skill.utils.structs import Actor, Pose
    from mani_skill.utils import common
    import sapien
    import torch
    from transforms3d.euler import euler2quat

    @register_env(ENV_ID, max_episode_steps=950)
    class EasyKit(REGISTERED_ENVS[original.ENV_ID].cls):
        def __init__(self, easy_layout=None, **kwargs):
            self.easy_layout = Layout(**(easy_layout or {}))
            for center, spread in ((self.easy_layout.object_center, self.easy_layout.object_half_range),
                                   (self.easy_layout.fixture_center, self.easy_layout.fixture_half_range)):
                if len(center) != 2 or len(spread) != 2 or not np.isfinite([*center, *spread]).all() or min(spread) < 0:
                    raise ValueError("finite XY centers/nonnegative half ranges required")
            if not (0 <= self.easy_layout.object_yaw_deg <= 30 and 0 <= self.easy_layout.fixture_yaw_deg <= 15
                    and 0 <= self.easy_layout.robot_noise <= 0.02 and abs(self.easy_layout.robot_joint7) < 2.8973):
                raise ValueError("yaw/noise/joint7 outside bounded easy-layout limits")
            super().__init__(**kwargs)

        def _load_scene(self, options):
            # Static geometry is built at the bounded pose, also valid on GPU.
            self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.easy_layout.robot_noise)
            self.table_scene.build()
            ids = self._select_shape_ids(options)
            self.layouts = [sample_layout(seed, self.easy_layout) for seed in self._episode_seed]
            scales = self._batched_episode_rng.uniform(*self.size_scale_range)
            self.goal_pos = np.array([[*r["fixture_xy"], original.BOARD_THICKNESS] for r in self.layouts], dtype=np.float32)
            self.goal_rot = np.array([r["fixture_yaw"] for r in self.layouts], dtype=np.float32)
            fixtures, objects, self.kit_id = [], [], []
            for i, shape_id in enumerate(ids):
                spec = json.loads((self.asset_root / "fixtures" / f"{int(shape_id):02d}.json").read_text())
                walls, boxes, _ = original.scaled_slot_geometry(spec, size_scale=float(scales[i]),
                                                               board_size=self.board_size, clearance=self.clearance)
                pose = sapien.Pose(p=[*self.layouts[i]["fixture_xy"], 0], q=euler2quat(0, 0, self.goal_rot[i]))
                fixtures.append(self._fixture_builder(walls).set_scene_idxs([i]).set_initial_pose(pose).build_static(f"easy_fixture_{i}"))
                objects.append(self._object_builder(int(shape_id), int(shape_id), float(scales[i]), boxes)
                               .set_scene_idxs([i]).set_initial_pose(sapien.Pose(p=[-0.11, 0, 0.001])).build(f"easy_shape_{i}"))
                self.kit_id.append(f"ravens_shape_{int(shape_id):02d}")
            self.fixture, self.obj = Actor.merge(fixtures, "ravens_fixture"), Actor.merge(objects, "ravens_shape")
            self.object_ids = torch.as_tensor(ids, dtype=torch.int64, device=self.device)
            self.episode_idx = self._episode_seed.copy()
            self.symmetry = common.to_tensor(self._symmetry_values, device=self.device)
            self.shape_scales = common.to_tensor(np.asarray(scales, dtype=np.float32), device=self.device)
            self.goal_pos, self.goal_rot = common.to_tensor(self.goal_pos, device=self.device), common.to_tensor(self.goal_rot, device=self.device)

        def _initialize_episode(self, env_idx, options):
            del options
            self.table_scene.initialize(env_idx)
            rows = [self.layouts[int(i)] for i in env_idx.cpu().numpy()]
            xyz = torch.tensor([[*r["object_xy"], 0.001] for r in rows], dtype=torch.float32, device=self.device)
            quat = torch.tensor(np.array([euler2quat(0, 0, r["object_yaw"]) for r in rows]), dtype=torch.float32, device=self.device)
            self.obj.set_pose(Pose.create_from_pq(p=xyz, q=quat))
            qpos = self.agent.robot.get_qpos()[env_idx].clone()
            qpos[:, 6] = self.easy_layout.robot_joint7
            self.agent.reset(qpos)
