"""ManiSkill3 environment helper used by the RLT pipeline.

This wrapper is deliberately narrow for C0: it targets ManiSkill3 insertion
tasks with the Panda wrist camera robot and exposes the same minimal contract as
`LiberoEnv`:

    reset() -> obs_dict
    step(action) -> obs_dict, reward, done_success, info
    timeout()
    close()

The returned `obs_dict` matches the existing pi05_libero/RLT adapter shape:
`observation/image`, `observation/wrist_image`, `observation/state`, `prompt`.
The ee state layout is 8D: TCP position, TCP axis-angle, and two gripper qpos values.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import logging
import math
import os
import pathlib
import pickle
import time
from typing import Any

import gymnasium as gym
import imageio
import numpy as np
from openpi_client import image_tools

from openpi.rlt import lift_stable_handoff

logger = logging.getLogger("openpi.rlt.maniskill_env")

DEFAULT_ENV_ID = "PegInsertionSide-v1"
DEFAULT_OBS_MODE = "rgb"
DEFAULT_CONTROL_MODE = "pd_ee_delta_pose"
DEFAULT_RENDER_MODE = "rgb_array"
# Proprio layout fed into `observation/state`:
#   "ee"    (default, C0-C4): tcp_pos(3) + tcp_axisangle(3) + gripper_qpos(2) = 8D
#   "joint" (C5, pd_joint_delta_pos): arm_qpos(7) + gripper_qpos(2) = 9D
DEFAULT_STATE_MODE = "ee"
# The official insertion envs register max_episode_steps=100, which is too short
# for insertion (motion-planning demos run 100-400+ steps). Use a sensible default
# horizon unless the caller overrides it.
DEFAULT_MAX_STEPS = 300
PEG_PRIVILEGED_POSE_DIM = 26
CHARGER_PRIVILEGED_POSE_DIM = 24
LIFT_PRIVILEGED_STATE_DIM = 31
LIFT_PRIVILEGED_POSE_DIM = 24

TASK_PROMPTS = {
    "AssemblingKits-v1": "pick up the misplaced shape and insert it into the matching slot",
    "RavensKitting-v1": "pick up the colored shape and place it completely into the matching slot",
    "PegInsertionSide-v1": "insert the orange end of the peg into the box hole",
    "PegInsertionSideWideClearance-v1": "insert the peg in the hole",
    "PegInsertionSideCentered3mm-v1": "insert the peg in the hole",
    "LiftPegUpright-v1": "pick up the peg and place it upright",
    "LiftPegUprightStable-v1": "pick up the peg, stand it upright in the small target circle, and release it",
    "LiftPegUprightStable-v2": "pick up the peg, stand it upright in the small target circle, and release it",
    "LiftPegUprightStable-v3": "pick up the peg, stand it upright in the small target circle, and release it",
    "LiftPegUprightStable-v4": "pick up the peg, stand it upright in the small target circle, and release it",
    "LiftPegUprightStable-v5": "pick up the peg, stand it upright in the small target circle, and release it",
    "LiftPegUprightStable-v6": "pick up the peg, stand it upright on the square pedestal, and release it",
    "LiftPegUprightStable-v7": "pick up the peg, stand it upright on the square pedestal, and release it",
    "LiftPegUprightStable-v8": "pick up the peg, stand it upright on the square pedestal, and release it",
    "PlugCharger-v1": "insert the charger into the receptacle",
    "StackCube-v1": "pick up the red cube and stack it on top of the green cube",
}

# Envs that only register none/sparse rewards (no dense reward).
# For these we transparently downgrade a requested dense reward to sparse.
_KITTING_ENVS = frozenset({"AssemblingKits-v1", "RavensKitting-v1"})
_LIFT_STABLE_ENVS = frozenset({
    "LiftPegUprightStable-v1", "LiftPegUprightStable-v2", "LiftPegUprightStable-v3", "LiftPegUprightStable-v4",
    "LiftPegUprightStable-v5", "LiftPegUprightStable-v6", "LiftPegUprightStable-v7", "LiftPegUprightStable-v8"
})
_SPARSE_ONLY_ENVS = frozenset({*_KITTING_ENVS, "PlugCharger-v1", "PlugChargerKitMatched-v1", "PlugChargerWidePos-v1", *_LIFT_STABLE_ENVS})

_CHARGER_RECOVERY_CONFIG_PREFIX = "pi05_maniskill_full_charger_joint_recovery100x4"
_CHARGER_V7_CONFIG = f"{_CHARGER_RECOVERY_CONFIG_PREFIX}_slowalign_v7_sidecam"
CHARGER_V8_CONFIG = f"{_CHARGER_RECOVERY_CONFIG_PREFIX}_slowalign_v8_sidecam_blackpins"
CHARGER_V9_CONFIG = f"{_CHARGER_RECOVERY_CONFIG_PREFIX}_slowalign_v9"
CHARGER_V9_CLEARANCE1MM_CONFIG = f"{CHARGER_V9_CONFIG}_clearance1mm"
CHARGER_RENDERWRIST_V1_CONFIG = f"{CHARGER_V9_CLEARANCE1MM_CONFIG}_renderwrist_v1"
CHARGER_SIDEZOOM_V1_CONFIG = f"{CHARGER_V9_CLEARANCE1MM_CONFIG}_sidezoom_fov045_v1"
CHARGER_KITMATCHED_V1_CONFIG = f"{CHARGER_V9_CLEARANCE1MM_CONFIG}_sidezoom_fov045_kitmatched_v1"
CHARGER_FARVIEW_V1_CONFIG = f"{CHARGER_V9_CLEARANCE1MM_CONFIG}_farview_fov045_kitmatched_v1"
CHARGER_WIDEPOS_V1_CONFIG = f"{CHARGER_V9_CLEARANCE1MM_CONFIG}_sidezoom_fov045_widepos_v1"
PEG_KITMATCHED_V1_CONFIG = "pi05_maniskill_full_centeredpeg_joint_recovery100x4_kitmatched_v1"
RAVENS_KITTING_CONFIG_PREFIX = "pi05_maniskill_full_ravens_kitting_lshape_joint_"
RAVENS_KITTING_CONFIG = f"{RAVENS_KITTING_CONFIG_PREFIX}100"




_CHARGER_RECOVERY_CAMERA_ENV = {
    "OPENPI_MANISKILL_CAMERA_SIZE": "384",
    "OPENPI_MANISKILL_BASE_CAMERA_EYE": "-0.28 -0.33 0.26",
    "OPENPI_MANISKILL_BASE_CAMERA_TARGET": "-0.02 0 0.075",
    "OPENPI_MANISKILL_BASE_CAMERA_FOV": "1.20",
    "OPENPI_MANISKILL_HAND_CAMERA": "default",
    "OPENPI_MANISKILL_HAND_CAMERA_POS": "0 0 0",
    "OPENPI_MANISKILL_HAND_CAMERA_QUAT": "1 0 0 0",
    "OPENPI_MANISKILL_HAND_CAMERA_FOV": str(math.pi / 2),
}
_CHARGER_SIDE_CAMERA_ENV = {
    "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_EYE": "0.060 -0.120 -0.030",
    "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_TARGET": "0 0 0.005",
    "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_FOV": "1.0",
}


def configure_policy_visual_contract(policy_config_name: str | None, env_id: str) -> dict[str, str]:
    """Apply the deterministic runtime visuals associated with a Charger policy.

    This makes Base evaluation and TD3 train/evaluation depend on the recorded
    policy config rather than ambient shell exports. It also clears a stale
    black-pin override when an older recovery policy is selected.
    """
    if not policy_config_name or not policy_config_name.startswith(_CHARGER_RECOVERY_CONFIG_PREFIX):
        return {}
    if env_id != "PlugCharger-v1" and (policy_config_name, env_id) not in {
        (CHARGER_KITMATCHED_V1_CONFIG, "PlugChargerKitMatched-v1"),
        (CHARGER_FARVIEW_V1_CONFIG, "PlugChargerKitMatched-v1"),
        (CHARGER_WIDEPOS_V1_CONFIG, "PlugChargerWidePos-v1"),
    }:
        raise ValueError(f"Charger policy config {policy_config_name!r} requires env_id='PlugCharger-v1'.")

    contract = dict(_CHARGER_RECOVERY_CAMERA_ENV)
    if policy_config_name in {
        _CHARGER_V7_CONFIG,
        CHARGER_V8_CONFIG,
        CHARGER_V9_CONFIG,
        CHARGER_V9_CLEARANCE1MM_CONFIG,
        CHARGER_RENDERWRIST_V1_CONFIG,
        CHARGER_SIDEZOOM_V1_CONFIG,
        CHARGER_KITMATCHED_V1_CONFIG,
        CHARGER_FARVIEW_V1_CONFIG,
        CHARGER_WIDEPOS_V1_CONFIG,
    }:
        contract.update(_CHARGER_SIDE_CAMERA_ENV)
        contract["OPENPI_MANISKILL_SIDE_CAMERA"] = "1"
        if policy_config_name in {
            CHARGER_SIDEZOOM_V1_CONFIG,
            CHARGER_KITMATCHED_V1_CONFIG,
            CHARGER_FARVIEW_V1_CONFIG,
            CHARGER_WIDEPOS_V1_CONFIG,
        }:
            contract["OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_FOV"] = "0.45"
    else:
        contract["OPENPI_MANISKILL_SIDE_CAMERA"] = "0"
    if policy_config_name in {
        CHARGER_V8_CONFIG,
        CHARGER_V9_CONFIG,
        CHARGER_V9_CLEARANCE1MM_CONFIG,
        CHARGER_RENDERWRIST_V1_CONFIG,
        CHARGER_SIDEZOOM_V1_CONFIG,
        CHARGER_KITMATCHED_V1_CONFIG,
        CHARGER_FARVIEW_V1_CONFIG,
        CHARGER_WIDEPOS_V1_CONFIG,
    }:
        contract["OPENPI_MANISKILL_CHARGER_PEG_COLOR"] = "0.02 0.02 0.02 1.0"
    else:
        os.environ.pop("OPENPI_MANISKILL_CHARGER_PEG_COLOR", None)
    if policy_config_name == CHARGER_FARVIEW_V1_CONFIG:
        contract.update(
            {
                "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_EYE": "0.12302438782615419 -0.24604877565230837 -0.03",
                "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_TARGET": "0 0 0.03",
            }
        )
    os.environ.update(contract)
    logger.info("Applied policy visual contract for %s: %s", policy_config_name, contract)
    return contract


def _policy_sensor_contract(policy_config_name: str | None) -> dict[str, Any]:
    """Return renderer settings that must match a policy's SFT dataset."""
    if policy_config_name and policy_config_name.startswith(_CHARGER_RECOVERY_CONFIG_PREFIX):
        # Charger recovery SFT data is rendered with ManiSkill's ``default``
        # shader.  Its fallback ``minimal`` shader uses a pure-black empty
        # background, which creates a large train/eval domain shift—especially
        # in the receptacle-mounted side view.
        return {"shader_pack": "default"}
    if policy_config_name and policy_config_name.startswith(RAVENS_KITTING_CONFIG_PREFIX):
        # Kit demonstrations were recorded from both sensors at 384x384 with
        # ManiSkill's default shader. Keep this exact branch isolated from all
        # existing task/config contracts.
        return {"shader_pack": "default", "width": 384, "height": 384}
    return {}





def preprocess_maniskill_image(raw_image: Any, resize_size: int) -> np.ndarray:
    image = _to_numpy(raw_image)
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim != 3 or image.shape[-1] not in (3, 4):
        raise ValueError(f"Expected HWC RGB/RGBA image, got shape={image.shape}.")
    if image.shape[-1] == 4:
        image = image[..., :3]
    if np.issubdtype(image.dtype, np.floating):
        image = (image * 255.0).clip(0, 255).astype(np.uint8)
    else:
        image = image.clip(0, 255).astype(np.uint8)
    resized = image_tools.resize_with_pad(image, resize_size, resize_size)
    return image_tools.convert_to_uint8(resized)


def _select_rgb_sensor(
    sensor_data: dict[str, Any],
    candidates: tuple[str, ...],
    role: str,
) -> dict[str, Any]:
    for name in candidates:
        sensor = sensor_data.get(name)
        if isinstance(sensor, dict) and "rgb" in sensor:
            return sensor
    available = sorted(name for name, sensor in sensor_data.items() if isinstance(sensor, dict) and "rgb" in sensor)
    raise KeyError(f"No {role} RGB camera found; tried {candidates}, available={available}")


def build_obs_dict(
    raw_obs: dict[str, Any],
    task_description: str,
    *,
    resize_size: int,
    state_mode: str = DEFAULT_STATE_MODE,
    main_image: Any | None = None,
) -> dict[str, Any]:
    raw_obs = _to_numpy_tree(raw_obs)
    sensor_data = raw_obs["sensor_data"]
    # WidePeg uses RLinf's dedicated observer/wide-wrist pair.  Standard tasks
    # retain the existing base/hand cameras.  Prefer the WidePeg names when both
    # are present so train-time official data and runtime observations match.
    wrist_sensor = _select_rgb_sensor(sensor_data, ("wide_hand_camera", "hand_camera"), "wrist")
    if main_image is None:
        base_sensor = _select_rgb_sensor(sensor_data, ("3rd_view_camera", "base_camera"), "main")
        main_image = base_sensor["rgb"]
    base_img = preprocess_maniskill_image(main_image, resize_size)
    wrist_img = preprocess_maniskill_image(wrist_sensor["rgb"], resize_size)
    state = _build_joint_state(raw_obs) if state_mode == "joint" else _build_libero_style_state(raw_obs)
    obs = {
        "observation/image": base_img,
        "observation/wrist_image": wrist_img,
        "observation/state": state,
        "prompt": str(task_description),
    }
    # Include the optional dedicated side camera (C3) when the env exposes it, so
    # train-time and eval-time observations stay identical.
    if "side_camera" in sensor_data:
        obs["observation/side_image"] = preprocess_maniskill_image(sensor_data["side_camera"]["rgb"], resize_size)
    return obs


class ManiSkillEnv:
    """Thin wrapper around a single ManiSkill3 Gymnasium env."""

    def __init__(
        self,
        env_id: str = DEFAULT_ENV_ID,
        *,
        obs_mode: str = DEFAULT_OBS_MODE,
        control_mode: str = DEFAULT_CONTROL_MODE,
        render_mode: str = DEFAULT_RENDER_MODE,
        reward_mode: str = "normalized_dense",
        task_description: str | None = None,
        resize_size: int = 224,
        seed: int = 7,
        max_steps: int | None = None,
        critical_state_dir: str | pathlib.Path | None = None,
        state_mode: str = DEFAULT_STATE_MODE,
        gym_kwargs: dict[str, Any] | None = None,
        policy_config_name: str | None = None,
    ):
        configure_policy_visual_contract(policy_config_name, env_id)
        import mani_skill.envs  # noqa: F401

        if state_mode not in ("ee", "joint"):
            raise ValueError(f"state_mode must be 'ee' or 'joint', got {state_mode!r}.")
        requested_env_id = env_id
        if policy_config_name == PEG_KITMATCHED_V1_CONFIG:
            from openpi.rlt import peg_kitmatched_env
            from openpi.rlt import widepeg_env

            if env_id not in {widepeg_env.CENTEREDPEG_ENV_ID, widepeg_env.CENTEREDPEG_CAMERA_ENV_ID, peg_kitmatched_env.ENV_ID}:
                raise ValueError("Peg KIT-range policy requires the CenteredPeg3mm environment")
            peg_kitmatched_env.register_env()
            env_id = peg_kitmatched_env.ENV_ID
            peg_kwargs = {
                "robot_uids": widepeg_env.WIDEPEG_ROBOT_UID,
                "sim_backend": "physx_cpu",
                "sim_config": {"sim_freq": 100, "control_freq": 10},
                "sensor_configs": {"width": 384, "height": 384, "shader_pack": "default"},
            }
            for key, value in peg_kwargs.items():
                if key in (gym_kwargs or {}) and gym_kwargs[key] != value:
                    raise ValueError(f"Peg KIT-range policy requires {key}={value!r}")
            gym_kwargs = {**(gym_kwargs or {}), **peg_kwargs}
        if policy_config_name in {CHARGER_KITMATCHED_V1_CONFIG, CHARGER_FARVIEW_V1_CONFIG}:
            from openpi.rlt import charger_kitmatched_env

            charger_kitmatched_env.register_env()
            env_id = charger_kitmatched_env.ENV_ID
        if policy_config_name == CHARGER_WIDEPOS_V1_CONFIG:
            from openpi.rlt import charger_widepos_env

            charger_widepos_env.register_env()
            env_id = charger_widepos_env.ENV_ID

        charger_renderwrist = policy_config_name == CHARGER_RENDERWRIST_V1_CONFIG
        charger_sidezoom = policy_config_name in {
            CHARGER_SIDEZOOM_V1_CONFIG,
            CHARGER_KITMATCHED_V1_CONFIG,
            CHARGER_FARVIEW_V1_CONFIG,
            CHARGER_WIDEPOS_V1_CONFIG,
        }
        if charger_renderwrist or charger_sidezoom:
            # Match the actual re-rendered demonstrations, including the unused
            # sensors inside the scene. Only render+wrist reach the policy.
            renderwrist_kwargs = {
                "robot_uids": "panda_wristcam",
                "sim_backend": "physx_cpu",
                "sim_config": {"sim_freq": 100, "control_freq": 10},
                "charger_clearance": 0.001,
                "sensor_configs": {"width": 384, "height": 384, "shader_pack": "default"},
                "human_render_camera_configs": {
                    "render_camera": {"width": 384, "height": 384, "shader_pack": "default"}
                },
            }
            if charger_sidezoom:
                # Three-view control keeps sensor base_camera as the main
                # image; only side FOV changes, with no human-render input.
                renderwrist_kwargs.pop("human_render_camera_configs")
            for key, value in renderwrist_kwargs.items():
                if key in (gym_kwargs or {}) and gym_kwargs[key] != value:
                    raise ValueError(f"Charger camera profile requires {key}={value!r} to match its SFT data")
            gym_kwargs = {**(gym_kwargs or {}), **renderwrist_kwargs}

        if env_id == "RavensKitting-v1":
            from openpi.rlt import ravens_kitting_env

            ravens_kitting_env.register_ravens_kitting_env()
        if env_id in _LIFT_STABLE_ENVS:
            from openpi.rlt import lift_peg_upright_stable_env

            lift_peg_upright_stable_env.register_lift_peg_upright_stable_env()
            if env_id == "LiftPegUprightStable-v6":
                from openpi.rlt.lift_peg_upright_pedestal_env import register_lift_peg_upright_pedestal_env

                register_lift_peg_upright_pedestal_env()
            if env_id == "LiftPegUprightStable-v7":
                from openpi.rlt.lift_peg_upright_pedestal_v7_env import register_lift_peg_upright_pedestal_v7_env

                register_lift_peg_upright_pedestal_v7_env()
            if env_id == "LiftPegUprightStable-v8":
                from openpi.rlt.lift_peg_upright_pedestal_v8_env import register_lift_peg_upright_pedestal_v8_env

                register_lift_peg_upright_pedestal_v8_env()
            if env_id in (lift_peg_upright_stable_env.V5_ENV_ID, "LiftPegUprightStable-v6", "LiftPegUprightStable-v7", "LiftPegUprightStable-v8"):
                lift_kwargs = {
                    "robot_uids": "panda_wristcam",
                    "sim_backend": "physx_cpu",
                    "sim_config": {"sim_freq": 100, "control_freq": 10},
                    "sensor_configs": {"width": 384, "height": 384},
                }
                if env_id == "LiftPegUprightStable-v8":
                    lift_kwargs["sensor_configs"]["shader_pack"] = "default"
                gym_kwargs = {**lift_kwargs, **(gym_kwargs or {})}
                if gym_kwargs["sim_config"] != lift_kwargs["sim_config"]:
                    raise ValueError(f"{env_id} requires sim100/control10 Hz to match its training data")
        if env_id in {
            "PegInsertionSideWideClearance-v1",
            "PegInsertionSideCentered3mm-v1",
        }:
            from openpi.rlt import widepeg_env

            widepeg_env.register_widepeg_envs()
            env_id = (
                widepeg_env.WIDEPEG_CAMERA_ENV_ID
                if env_id == widepeg_env.WIDEPEG_ENV_ID
                else widepeg_env.CENTEREDPEG_CAMERA_ENV_ID
            )
            widepeg_kwargs = {
                "robot_uids": widepeg_env.WIDEPEG_ROBOT_UID,
                "sim_config": {"sim_freq": 100, "control_freq": 10},
                "sensor_configs": {"width": 384, "height": 384},
            }
            gym_kwargs = {**widepeg_kwargs, **(gym_kwargs or {})}

        self._env_id = requested_env_id
        self._gym_env_id = env_id
        self._obs_mode = obs_mode
        self._control_mode = control_mode
        self._render_mode = render_mode
        self._reward_mode = reward_mode
        self._state_mode = state_mode
        self._task_description = task_description or TASK_PROMPTS.get(requested_env_id, requested_env_id)
        self._resize_size = resize_size
        self._use_human_render_main = charger_renderwrist
        self._mask_side_image = charger_renderwrist
        self._seed = seed
        self._critical_state_paths = _list_state_paths(critical_state_dir)

        # Some envs (e.g. PlugCharger-v1) only support none/sparse rewards. Fall
        # back to sparse when the requested dense mode is unsupported, since eval
        # only needs the success signal anyway.
        if reward_mode in ("dense", "normalized_dense") and env_id in _SPARSE_ONLY_ENVS:
            reward_mode = "sparse"
            self._reward_mode = reward_mode

        kwargs = {
            "obs_mode": obs_mode,
            "control_mode": control_mode,
            "render_mode": render_mode,
            "reward_mode": reward_mode,
        }
        # Pass the requested episode limit to the ManiSkill TimeLimitWrapper.
        default_max_steps = 500 if env_id in _LIFT_STABLE_ENVS else DEFAULT_MAX_STEPS
        desired_max_steps = int(max_steps) if max_steps else default_max_steps
        kwargs["max_episode_steps"] = desired_max_steps
        if gym_kwargs:
            kwargs.update(gym_kwargs)
        sensor_contract = _policy_sensor_contract(policy_config_name)
        if sensor_contract:
            kwargs["sensor_configs"] = {**kwargs.get("sensor_configs", {}), **sensor_contract}
        self._env = gym.make(env_id, **kwargs)
        self._max_steps = desired_max_steps

        self._reset_count = 0
        self._control_steps = 0
        self._env_steps = 0
        self._done = False
        self._truncated = False
        self._last_raw_obs: dict[str, Any] | None = None
        self._last_info: dict[str, Any] = {}
        self._last_frame: np.ndarray | None = None
        self._rlinf_grasp_steps = 0
        self._lift_stable_gate_trackers = {}
        self._initial_cube_a_height: float | None = None

        # mplib motion-planning intervention state (lazy).
        self._mp_planner: Any = None
        self._mp_planner_base_vel: np.ndarray | None = None
        self._mp_planner_base_acc: np.ndarray | None = None
        self._cpu_env: Any = None
        self._mp_queue: collections.deque = collections.deque()
        self._mp_segments: list[str] = []
        self._mp_seg_idx: int = 0
        self._mp_done: bool = False
        self._mp_goal_mat: np.ndarray | None = None
        self._mp_offset_mat: np.ndarray | None = None
        self._mp_grasp_mat: np.ndarray | None = None
        self._mp_pre_insert_mat: np.ndarray | None = None
        self._mp_insert_shift: float = 0.0
        self._mp_insert_target_mat: np.ndarray | None = None
        self._mp_insert_push: float = 0.0
        self._mp_vel_limit: float = 0.75
        self._mp_acc_limit: float = 0.75

    @property
    def task_suite_name(self) -> str:
        return "maniskill"

    @property
    def task_id(self) -> str:
        return self._env_id

    @property
    def env_id(self) -> str:
        return self._env_id

    @property
    def task_description(self) -> str:
        return self._task_description

    @property
    def num_initial_states(self) -> int:
        return max(1, len(self._critical_state_paths))

    @property
    def control_steps(self) -> int:
        return self._control_steps

    @property
    def env_steps(self) -> int:
        return self._env_steps

    @property
    def done(self) -> bool:
        return self._done

    @property
    def last_frame(self) -> np.ndarray | None:
        return self._last_frame

    @property
    def raw_obs(self) -> dict[str, Any] | None:
        return self._last_raw_obs

    @property
    def action_space(self):
        return self._env.action_space

    @property
    def observation_space(self):
        return self._env.observation_space

    def peg_hole_distance(self) -> float | None:
        """Object->goal distance used for critical-phase switching.

        AssemblingKits-v1 : misplaced shape origin -> matching slot target.
        PegInsertionSide-v1: peg head -> box hole.
        PlugCharger-v1     : charger pose -> goal pose (same metric the env's
                             evaluate() thresholds at 5mm for success).
        """
        env = self._env.unwrapped
        if self._env_id in _KITTING_ENVS:
            from openpi.rlt import assembling_kits

            return assembling_kits.goal_distance(env)
        if hasattr(env, "charger") and hasattr(env, "goal_pose"):
            charger_pos = np.asarray(_to_numpy(env.charger.pose.p), dtype=np.float32).reshape(-1, 3)[0]
            goal_pos = np.asarray(_to_numpy(env.goal_pose.p), dtype=np.float32).reshape(-1, 3)[0]
            return float(np.linalg.norm(charger_pos - goal_pos))
        if self._env_id in lift_stable_handoff.ENV_IDS:
            pos = np.asarray(_to_numpy(env.peg.pose.p), dtype=np.float32).reshape(-1, 3)[0]
            goal = np.asarray(_to_numpy(env.goal_region.pose.p), dtype=np.float32).reshape(-1, 3)[0].copy()
            goal[2] += float(env.pedestal_height / 2 + env.peg_half_length)
            return float(np.linalg.norm(pos - goal))
        if hasattr(env, "cube") and hasattr(env, "goal_site"):
            cube_pos = np.asarray(_to_numpy(env.cube.pose.p), dtype=np.float32).reshape(-1, 3)[0]
            goal_pos = np.asarray(_to_numpy(env.goal_site.pose.p), dtype=np.float32).reshape(-1, 3)[0]
            return float(np.linalg.norm(cube_pos - goal_pos))
        if hasattr(env, "cubeA") and hasattr(env, "cubeB"):
            cube_a_pos = np.asarray(_to_numpy(env.cubeA.pose.p), dtype=np.float32).reshape(-1, 3)[0]
            cube_b_pos = np.asarray(_to_numpy(env.cubeB.pose.p), dtype=np.float32).reshape(-1, 3)[0]
            half_size = np.asarray(_to_numpy(env.cube_half_size), dtype=np.float32).reshape(-1)
            target_pos = cube_b_pos.copy()
            target_pos[2] += float(2 * half_size[2])
            return float(np.linalg.norm(cube_a_pos - target_pos))
        geometry = self.peg_hole_geometry()
        if geometry is None:
            return None
        return float(np.linalg.norm(geometry["peg_head_pos"] - geometry["hole_pos"]))

    def object_grasped(self, *, max_angle: float | None = None) -> bool | None:
        """Whether the task object is currently grasped, if the task exposes it."""
        env = self._env.unwrapped
        obj = getattr(env, "charger", None)
        if obj is None:
            obj = getattr(env, "peg", None)
        if obj is None:
            obj = getattr(env, "cube", None)
        if obj is None:
            obj = getattr(env, "cubeA", None)
        if obj is None and self._env_id in _KITTING_ENVS:
            obj = getattr(env, "obj", None)
        if obj is None or not hasattr(env.agent, "is_grasping"):
            return None
        try:
            if max_angle is None:
                value = env.agent.is_grasping(obj)
            else:
                value = env.agent.is_grasping(obj, max_angle=float(max_angle))
            return bool(_scalar(_to_numpy(value)))
        except Exception:  # noqa: BLE001
            return None

    def object_lift_height(self) -> float | None:
        """Return cubeA's vertical displacement from this episode's reset pose."""
        obj = getattr(self._env.unwrapped, "cubeA", None)
        if obj is None or self._initial_cube_a_height is None:
            return None
        pos = np.asarray(_to_numpy(obj.pose.p), dtype=np.float32).reshape(-1, 3)[0]
        return float(pos[2] - self._initial_cube_a_height)

    def lift_stable_metrics(self) -> dict[str, Any] | None:
        """Geometry/contact snapshot for the V7/V8 upright handoff (no success update)."""
        if self._env_id not in lift_stable_handoff.ENV_IDS:
            return None
        env = self._env.unwrapped
        metrics = env._placement_metrics()  # noqa: SLF001 -- no task stable-streak update

        def scalar(key):
            return float(_scalar(_to_numpy(metrics[key])))

        pos = np.asarray(_to_numpy(env.peg.pose.p)).reshape(-1, 3)[0]
        goal = np.asarray(_to_numpy(env.goal_region.pose.p)).reshape(-1, 3)[0]
        return {
            "angle_deg": math.degrees(scalar("upright_angle")),
            "bottom_clearance": scalar("bottom_min_z") - scalar("pedestal_top_z"),
            "bottom_min_z": scalar("bottom_min_z"),
            "goal_xy_distance": float(np.linalg.norm(pos[:2] - goal[:2])),
            "grasped": self.object_grasped(),
        }

    def _build_policy_obs(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        """Map a raw observation to the exact visual contract used by its SFT data."""
        main_image = self._env.render() if self._use_human_render_main else None
        obs = build_obs_dict(
            raw_obs,
            self.task_description,
            resize_size=self._resize_size,
            state_mode=self._state_mode,
            main_image=main_image,
        )
        if self._mask_side_image:
            obs.pop("observation/side_image", None)
        return obs

    def assembling_kits_geometry(self) -> dict[str, Any] | None:
        """Return the shared geometry contract for either kitting task."""
        if self._env_id not in _KITTING_ENVS:
            return None
        from openpi.rlt import assembling_kits

        return assembling_kits.geometry(self._env.unwrapped)

    def assembling_kits_metrics(self) -> dict[str, Any] | None:
        """Return official success checks plus task-relative scalar errors."""
        if self._env_id not in _KITTING_ENVS:
            return None
        from openpi.rlt import assembling_kits

        return assembling_kits.metrics(self._env.unwrapped)

    def task_metadata(self) -> dict[str, Any]:
        """Return task-specific episode identifiers when the task exposes them."""
        if self._env_id not in _KITTING_ENVS:
            return {}
        from openpi.rlt import assembling_kits

        return assembling_kits.metadata(self._env.unwrapped)

    def rlinf_consecutive_grasped(self, *, min_steps: int = 5) -> bool:
        """RLinf gate: max-angle 20 degree grasp sustained for control steps."""

        return self._rlinf_grasp_steps >= int(min_steps)

    def _update_rlinf_grasp_counter(self) -> None:
        if self.object_grasped(max_angle=20.0) is True:
            self._rlinf_grasp_steps += 1
        else:
            self._rlinf_grasp_steps = 0

    def plug_charger_geometry(self) -> dict[str, np.ndarray] | None:
        """World-space charger/goal/TCP transforms for PlugCharger-v1 intervention."""
        env = self._env.unwrapped
        if not hasattr(env, "charger") or not hasattr(env, "goal_pose"):
            return None
        charger_mat = np.asarray(_to_numpy(env.charger.pose.to_transformation_matrix()), dtype=np.float32).reshape(
            -1, 4, 4
        )[0]
        goal_mat = np.asarray(_to_numpy(env.goal_pose.to_transformation_matrix()), dtype=np.float32).reshape(-1, 4, 4)[
            0
        ]
        tcp_mat = np.asarray(_to_numpy(env.agent.tcp.pose.to_transformation_matrix()), dtype=np.float32).reshape(
            -1, 4, 4
        )[0]
        base_mat = np.asarray(_to_numpy(env.agent.robot.pose.to_transformation_matrix()), dtype=np.float32).reshape(
            -1, 4, 4
        )[0]
        peg_half_size = np.asarray(env._peg_size, dtype=np.float32)  # noqa: SLF001
        return {
            "charger_mat": charger_mat,
            "goal_mat": goal_mat,
            "tcp_mat": tcp_mat,
            "base_mat": base_mat,
            # The prongs start at the charger origin and extend by twice their
            # half-length.
            "prong_length": np.asarray(2.0 * peg_half_size[0], dtype=np.float32),
        }

    def charger_alignment_metrics(self) -> dict[str, float] | None:
        """Return Charger pose errors in the receptacle goal frame.

        ``depth`` is signed goal-axis displacement. ``axial_error`` is its
        absolute distance to the target pose and is therefore independent of
        which side of the goal the object currently occupies. ``tip_lateral``
        evaluates both prong tips rather than only the charger origin.
        """
        geometry = self.plug_charger_geometry()
        if geometry is None:
            return None
        metrics = self._mp_alignment_metrics_from(
            np.asarray(geometry["goal_mat"], dtype=np.float64),
            np.asarray(geometry["charger_mat"], dtype=np.float64),
        )
        return {
            **metrics,
            "axial_error": abs(float(metrics["depth"])),
        }

    def lift_privileged_state_representation(self) -> np.ndarray:
        """Current V7 geometry/dynamics replace TD3's visual feature block."""
        from openpi.rlt import lift_state_oracle

        if self._env_id != "LiftPegUprightStable-v7":
            raise ValueError("lift_privileged_state requires LiftPegUprightStable-v7")
        env = self._env.unwrapped

        def matrix(pose):
            return np.asarray(_to_numpy(pose.to_transformation_matrix()), dtype=np.float64).reshape(-1, 4, 4)[0]

        goal = matrix(env.goal_region.pose).copy()
        # The pedestal pose is its box center. Target COM is above its top face.
        goal[:3, 3] += goal[:3, 2] * (float(env.pedestal_height) / 2 + float(env.peg_half_length))
        return lift_state_oracle.encode(
            goal_mat=goal, peg_mat=matrix(env.peg.pose), tcp_mat=matrix(env.agent.tcp.pose),
            base_mat=matrix(env.agent.robot.pose),
            linear_velocity=np.asarray(_to_numpy(env.peg.linear_velocity)).reshape(-1, 3)[0],
            angular_velocity=np.asarray(_to_numpy(env.peg.angular_velocity)).reshape(-1, 3)[0],
            grasped=bool(np.asarray(_to_numpy(env.agent.is_grasping(env.peg))).reshape(-1)[0]),
        )

    def lift_privileged_pose_representation(self) -> np.ndarray:
        """Current V7/V8 poses replace TD3's visual feature block."""
        from openpi.rlt import lift_state_oracle

        lift_state_oracle.validate_source_env(lift_state_oracle.POSE_SOURCE, self._env_id)
        env = self._env.unwrapped

        def matrix(pose):
            return np.asarray(_to_numpy(pose.to_transformation_matrix()), dtype=np.float64).reshape(-1, 4, 4)[0]

        goal = matrix(env.goal_region.pose).copy()
        # The pedestal pose is its box center. Target COM is above its top face.
        goal[:3, 3] += goal[:3, 2] * (float(env.pedestal_height) / 2 + float(env.peg_half_length))
        return lift_state_oracle.encode_pose(
            goal_mat=goal,
            peg_mat=matrix(env.peg.pose),
            tcp_mat=matrix(env.agent.tcp.pose),
            base_mat=matrix(env.agent.robot.pose),
        )

    def charger_privileged_pose_representation(self) -> np.ndarray:
        """Task-aligned 24-D relative-pose oracle for PlugCharger.

        This mirrors the Peg pose-oracle contract without randomized geometry:
        charger and TCP poses are expressed in the receptacle goal frame, and
        the goal orientation is expressed in the robot-base frame.  The frozen
        VLA still supplies the reference action and joint proprio is appended by
        the RLT adapter, so this replaces only the visual representation block.
        """
        geometry = self.plug_charger_geometry()
        if geometry is None:
            raise RuntimeError("Charger privileged pose requested without charger/goal geometry.")

        goal_mat = np.asarray(geometry["goal_mat"], dtype=np.float64)
        charger_mat = np.asarray(geometry["charger_mat"], dtype=np.float64)
        tcp_mat = np.asarray(geometry["tcp_mat"], dtype=np.float64)
        base_mat = np.asarray(geometry["base_mat"], dtype=np.float64)
        charger_in_goal = np.linalg.inv(goal_mat) @ charger_mat
        tcp_in_goal = np.linalg.inv(goal_mat) @ tcp_mat
        goal_in_base = np.linalg.inv(base_mat) @ goal_mat

        def rotation_6d(transform: np.ndarray) -> np.ndarray:
            rotation = transform[:3, :3]
            return np.concatenate([rotation[:, 0], rotation[:, 1]], axis=0)

        # Match the established Peg oracle scales: 20 cm along the insertion
        # axis, 5 cm laterally, and 30 cm for the TCP location.
        charger_translation = charger_in_goal[:3, 3] / np.asarray([0.20, 0.05, 0.05])
        tcp_translation = tcp_in_goal[:3, 3] / np.asarray([0.30, 0.30, 0.30])
        representation = np.concatenate(
            [
                charger_translation,
                rotation_6d(charger_in_goal),
                tcp_translation,
                rotation_6d(tcp_in_goal),
                rotation_6d(goal_in_base),
            ],
            axis=0,
        ).astype(np.float32)
        if representation.shape != (CHARGER_PRIVILEGED_POSE_DIM,) or not np.all(np.isfinite(representation)):
            raise RuntimeError(f"Invalid Charger privileged pose representation: {representation}")
        return np.clip(representation, -10.0, 10.0).astype(np.float32)

    def peg_hole_geometry(self) -> dict[str, np.ndarray] | None:
        """Return world-space peg/hole/TCP positions for intervention logic."""
        env = self._env.unwrapped
        if not hasattr(env, "peg_head_pose") or not hasattr(env, "box_hole_pose"):
            return None
        peg_pos = np.asarray(_to_numpy(env.peg_head_pose.p), dtype=np.float32).reshape(-1, 3)[0]
        hole_pos = np.asarray(_to_numpy(env.box_hole_pose.p), dtype=np.float32).reshape(-1, 3)[0]
        tcp_pos = np.asarray(_to_numpy(env.agent.tcp.pose.p), dtype=np.float32).reshape(-1, 3)[0]
        peg_mat = np.asarray(_to_numpy(env.peg.pose.to_transformation_matrix()), dtype=np.float32).reshape(-1, 4, 4)[0]
        peg_head_mat = np.asarray(_to_numpy(env.peg_head_pose.to_transformation_matrix()), dtype=np.float32).reshape(
            -1, 4, 4
        )[0]
        hole_mat = np.asarray(_to_numpy(env.box_hole_pose.to_transformation_matrix()), dtype=np.float32).reshape(
            -1, 4, 4
        )[0]
        goal_mat = np.asarray(_to_numpy(env.goal_pose.to_transformation_matrix()), dtype=np.float32).reshape(-1, 4, 4)[
            0
        ]
        peg_half_length = np.asarray(_to_numpy(env.peg_half_sizes), dtype=np.float32).reshape(-1, 3)[0, 0]
        hole_radius = np.asarray(_to_numpy(env.box_hole_radii), dtype=np.float32).reshape(-1)[0]
        # Robot base (root link) pose in world. The pd_ee_delta_pose controller
        # operates in this frame, so intervention deltas MUST be expressed here.
        base_mat = np.asarray(_to_numpy(env.agent.robot.pose.to_transformation_matrix()), dtype=np.float32).reshape(
            -1, 4, 4
        )[0]
        return {
            "peg_head_pos": peg_pos,
            "hole_pos": hole_pos,
            "peg_mat": peg_mat,
            "peg_head_mat": peg_head_mat,
            "hole_mat": hole_mat,
            "goal_mat": goal_mat,
            "base_mat": base_mat,
            "peg_half_length": np.asarray(peg_half_length, dtype=np.float32),
            "hole_radius": np.asarray(hole_radius, dtype=np.float32),
            "peg_axis": peg_head_mat[:3, 0],
            "hole_axis": hole_mat[:3, 0],
            "tcp_pos": tcp_pos,
            "tcp_mat": np.asarray(_to_numpy(env.agent.tcp.pose.to_transformation_matrix()), dtype=np.float32).reshape(
                -1, 4, 4
            )[0],
        }

    def peg_privileged_pose_representation(self) -> np.ndarray:
        """Task-aligned 26-D pose oracle for PegInsertionSide.

        The representation deliberately avoids three redundant world-frame
        poses.  It expresses peg-head and TCP poses in the hole frame, adds the
        hole orientation in the robot-base frame so joint-space corrections
        have an explicit action-frame reference, and appends the two randomized
        peg geometry parameters.  Translations and sizes use fixed task scales;
        rotations use the continuous first-two-columns 6-D representation.
        """
        geometry = self.peg_hole_geometry()
        if geometry is None:
            raise RuntimeError("Peg privileged pose requested for an environment without peg/hole geometry.")

        hole_mat = np.asarray(geometry["hole_mat"], dtype=np.float64)
        peg_head_mat = np.asarray(geometry["peg_head_mat"], dtype=np.float64)
        tcp_mat = np.asarray(geometry["tcp_mat"], dtype=np.float64)
        base_mat = np.asarray(geometry["base_mat"], dtype=np.float64)
        peg_in_hole = np.linalg.inv(hole_mat) @ peg_head_mat
        tcp_in_hole = np.linalg.inv(hole_mat) @ tcp_mat
        hole_in_base = np.linalg.inv(base_mat) @ hole_mat

        def rotation_6d(transform: np.ndarray) -> np.ndarray:
            rotation = transform[:3, :3]
            return np.concatenate([rotation[:, 0], rotation[:, 1]], axis=0)

        # Fixed, episode-independent scales keep all inputs O(1) without
        # leaking evaluation statistics.  The lateral scale covers the 1.5x
        # mouth-gate radius; the axial scale covers the randomized peg length.
        peg_translation = peg_in_hole[:3, 3] / np.asarray([0.20, 0.05, 0.05])
        tcp_translation = tcp_in_hole[:3, 3] / np.asarray([0.30, 0.30, 0.30])
        peg_half_length = float(np.asarray(geometry["peg_half_length"]))
        hole_radius = float(np.asarray(geometry["hole_radius"]))
        # CenteredPeg fixes one-sided clearance at 3 mm, so peg radius is fully
        # determined by hole_radius and storing both would be redundant.
        peg_radius = hole_radius - 0.003
        scaled_geometry = np.asarray(
            [
                (peg_half_length - 0.105) / 0.020,
                (peg_radius - 0.020) / 0.005,
            ],
            dtype=np.float64,
        )
        representation = np.concatenate(
            [
                peg_translation,
                rotation_6d(peg_in_hole),
                tcp_translation,
                rotation_6d(tcp_in_hole),
                rotation_6d(hole_in_base),
                scaled_geometry,
            ],
            axis=0,
        ).astype(np.float32)
        if representation.shape != (PEG_PRIVILEGED_POSE_DIM,) or not np.all(np.isfinite(representation)):
            raise RuntimeError(f"Invalid Peg privileged pose representation: {representation}")
        return np.clip(representation, -10.0, 10.0).astype(np.float32)

    def reset(self, episode_idx: int | None = None, *, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Reset a rollout, optionally forwarding task-specific Gym options.

        For ``AssemblingKits-v1``, ``options={"episode_idx": N}`` selects an
        exact entry from the upstream episode catalog.  Omitting ``options``
        preserves every existing task's reset behavior.
        """
        episode_idx = self._reset_count if episode_idx is None else int(episode_idx)
        # If a previous episode left the agent in joint-space (mplib) control,
        # restore the policy's end-effector controller BEFORE resetting so the
        # initial pose / drive properties are configured for pd_ee_delta_pose.
        self._restore_default_control()
        if options is None:
            raw_obs, info = self._env.reset(seed=self._seed + episode_idx)
        else:
            raw_obs, info = self._env.reset(seed=self._seed + episode_idx, options=options)

        if self._critical_state_paths:
            state_path = self._critical_state_paths[episode_idx % len(self._critical_state_paths)]
            self._env.unwrapped.set_state_dict(_load_state_dict(state_path))
            raw_obs = self._env.unwrapped.get_obs()
            info = {**_to_numpy_tree(info), "critical_state_path": str(state_path)}

        self._reset_count += 1
        self._control_steps = 0
        self._env_steps = 0
        self._done = False
        self._truncated = False
        self._rlinf_grasp_steps = 0
        self._lift_stable_gate_trackers = {}
        self._last_raw_obs = _to_numpy_tree(raw_obs)
        self._last_info = _to_numpy_tree(info)
        cube_a = getattr(self._env.unwrapped, "cubeA", None)
        if cube_a is None:
            self._initial_cube_a_height = None
        else:
            cube_a_pos = np.asarray(_to_numpy(cube_a.pose.p), dtype=np.float32).reshape(-1, 3)[0]
            self._initial_cube_a_height = float(cube_a_pos[2])

        obs_dict = self._build_policy_obs(self._last_raw_obs)
        self._last_frame = obs_dict["observation/image"]
        return obs_dict

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        raw_obs, reward, terminated, truncated, info = self._env.step(np.asarray(action, dtype=np.float32))
        info = _to_numpy_tree(info)
        if self._use_human_render_main and "success" not in info:
            raise RuntimeError(f"Environment {self._env_id!r} did not expose native info['success'].")
        success = _success_from_info(info, fallback=terminated)

        self._control_steps += 1
        self._env_steps += 1
        self._done = success
        self._truncated = bool(_scalar(truncated))
        self._update_rlinf_grasp_counter()
        self._last_raw_obs = _to_numpy_tree(raw_obs)
        self._last_info = {
            **info,
            "success": success,
            "terminated": bool(_scalar(terminated)),
            "truncated": self._truncated,
        }

        obs_dict = self._build_policy_obs(self._last_raw_obs)
        self._last_frame = obs_dict["observation/image"]
        return obs_dict, float(_scalar(reward)), self._done, dict(self._last_info)

    # Motion-planning intervention uses joint-space mplib control:
    # plan to a pre-insert pose, refine alignment, then insert along the hole axis.

    def _get_cpu_env(self):
        """Return the CPUGymWrapper level (bypasses action-space env checkers).

        Stepping here keeps the numpy/unbatched obs format identical to
        :meth:`step` while letting us submit a joint-space action whose
        dimensionality differs from the cached ee-delta ``action_space``.
        """
        if self._cpu_env is not None:
            return self._cpu_env
        try:
            from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper
        except Exception:  # noqa: BLE001
            self._cpu_env = self._env
            return self._cpu_env
        node = self._env
        while node is not None and not isinstance(node, CPUGymWrapper):
            node = getattr(node, "env", None)
        self._cpu_env = node if node is not None else self._env
        return self._cpu_env

    def _agent(self):
        return self._env.unwrapped.agent

    def _enter_joint_control(self) -> None:
        agent = self._agent()
        if agent.control_mode != "pd_joint_pos":
            agent.set_control_mode("pd_joint_pos")
            # set_control_mode does not reset the controller, leaving its
            # _target_qpos uninitialized (None); reset() seeds it from the
            # current qpos so the first joint action can be applied.
            try:
                agent.controller.reset()
            except Exception:  # noqa: BLE001
                pass

    # Keep the Panda default grip during intervention.
    _MP_GRIP_STIFFNESS = 1e3
    _MP_GRIP_DAMPING = 1e2
    _MP_GRIP_FORCE_LIMIT = 100.0
    # _MP_GRIP_STIFFNESS = 2.5e3
    # _MP_GRIP_DAMPING = 1e2
    # _MP_GRIP_FORCE_LIMIT = 100.0

    def _boost_grip(self) -> None:
        robot = self._agent().robot
        for joint in robot.get_active_joints():
            if "finger_joint" in joint.get_name():
                try:
                    joint.set_drive_properties(
                        self._MP_GRIP_STIFFNESS,
                        self._MP_GRIP_DAMPING,
                        force_limit=self._MP_GRIP_FORCE_LIMIT,
                    )
                except Exception:  # noqa: BLE001
                    logger.warning("failed to boost gripper drive", exc_info=True)

    def _restore_default_control(self) -> None:
        agent = self._agent()
        if agent.control_mode != self._control_mode:
            agent.set_control_mode(self._control_mode)
            # set_control_mode only (re)applies drive properties when a controller
            # is first built; switching back to a cached controller leaves the
            # joints with pd_joint_pos stiffness, so restore them explicitly.
            try:
                agent.controller.set_drive_property()
            except Exception:  # noqa: BLE001
                pass
        self._mp_queue = collections.deque()
        self._mp_segments = []
        self._mp_seg_idx = 0
        self._mp_done = False

    def _ensure_mp_planner(self, vel_limit: float = 0.75, acc_limit: float = 0.75):
        if self._mp_planner is None:
            import mplib

            env = self._env.unwrapped
            robot = env.agent.robot
            link_names = [link.get_name() for link in robot.get_links()]
            joint_names = [joint.get_name() for joint in robot.get_active_joints()]
            urdf_path = str(env.agent.urdf_path)
            srdf_path = urdf_path.replace(".urdf", ".srdf")
            planner = mplib.Planner(
                urdf=urdf_path,
                srdf=srdf_path,
                user_link_names=link_names,
                user_joint_names=joint_names,
                move_group="panda_hand_tcp",
            )
            base = np.asarray(_to_numpy(env.agent.robot.pose.raw_pose), dtype=np.float64).reshape(-1)[:7]
            planner.set_base_pose(np.hstack([base[:3], base[3:7]]))
            self._mp_planner = planner
            self._mp_planner_base_vel = np.asarray(planner.joint_vel_limits, dtype=np.float64).copy()
            self._mp_planner_base_acc = np.asarray(planner.joint_acc_limits, dtype=np.float64).copy()
        self._mp_planner.joint_vel_limits = self._mp_planner_base_vel * float(vel_limit)
        self._mp_planner.joint_acc_limits = self._mp_planner_base_acc * float(acc_limit)
        return self._mp_planner

    def _arm_dof(self) -> int:
        return int(len(self._mp_planner.joint_vel_limits))

    def _current_qpos(self) -> np.ndarray:
        robot = self._env.unwrapped.agent.robot
        return np.asarray(_to_numpy(robot.get_qpos()), dtype=np.float64).reshape(-1)

    def _mp_object_geometry(self) -> dict[str, np.ndarray] | None:
        """Grasped-object/goal/TCP transforms used by the mplib intervention.

        Dispatches on the task: PlugCharger-v1 uses the charger pose vs the env's
        goal_pose (mirroring the official MP solution's
        ``goal_pose * charger.pose.inv() * tcp.pose``); PegInsertionSide-v1 keeps
        the original peg/hole geometry. ``half`` is the extra x-offset added to
        the pre-insert gap (peg half length for the peg task, 0 for the charger,
        whose MP solution bakes the full -0.05 offset into the gap itself).
        """
        env = self._env.unwrapped
        if hasattr(env, "charger"):
            geo = self.plug_charger_geometry()
            if geo is None:
                return None
            return {
                "obj_mat": np.asarray(geo["charger_mat"], dtype=np.float64),
                "tcp_mat": np.asarray(geo["tcp_mat"], dtype=np.float64),
                "goal_mat": np.asarray(geo["goal_mat"], dtype=np.float64),
                "half": 0.0,
            }
        geometry = self.peg_hole_geometry()
        if geometry is None:
            return None
        return {
            "obj_mat": np.asarray(geometry["peg_mat"], dtype=np.float64),
            "tcp_mat": np.asarray(geometry["tcp_mat"], dtype=np.float64),
            "goal_mat": np.asarray(geometry["goal_mat"], dtype=np.float64),
            "half": float(np.asarray(geometry["peg_half_length"], dtype=np.float64)),
        }

    def mp_begin_intervention(
        self,
        *,
        pre_insert_gap: float = 0.01,
        insert_push: float = 0.05,
        refine_iters: int = 3,
        vel_limit: float = 0.75,
        acc_limit: float = 0.75,
        stop_before_insert: bool = False,
    ) -> bool:
        """Plan the align(+insert) sequence from the current (grasped) state.

        ``stop_before_insert=True`` plans only the approach/refine stages and
        stops at the pre-insert pose (used as an "approach rescue" that carries
        the object into the critical region and then hands back to the policy).
        Returns False if required geometry is unavailable.
        """
        geo = self._mp_object_geometry()
        if geo is None:
            return False
        self._enter_joint_control()
        self._boost_grip()
        self._mp_vel_limit = float(vel_limit)
        self._mp_acc_limit = float(acc_limit)
        self._ensure_mp_planner(vel_limit=vel_limit, acc_limit=acc_limit)

        obj_mat = geo["obj_mat"]
        tcp_mat = geo["tcp_mat"]
        goal_mat = geo["goal_mat"]
        half = float(geo["half"])

        # Mirror the official peg_insertion_side refine loop:
        # compose the measured object-to-goal residual onto the previous target,
        # then translate the refined target along the hole axis for insertion.
        obj_to_tcp = np.linalg.inv(obj_mat) @ tcp_mat
        offset_mat = _translation_matrix4(np.array([-(pre_insert_gap + half), 0.0, 0.0]))

        self._mp_goal_mat = goal_mat
        self._mp_offset_mat = offset_mat
        self._mp_grasp_mat = obj_to_tcp
        self._mp_pre_insert_mat = goal_mat @ offset_mat @ obj_to_tcp
        self._mp_insert_shift = float(pre_insert_gap + half + insert_push)
        self._mp_insert_push = float(insert_push)
        self._mp_insert_target_mat = None
        self._mp_segments = ["pose"] + ["refine"] * int(refine_iters)
        if not stop_before_insert:
            self._mp_segments.append("insert")
        self._mp_seg_idx = 0
        self._mp_queue = collections.deque()
        self._mp_done = False
        return True

    def mp_end_intervention(self) -> None:
        """Hand control back to the policy's default controller mid-episode."""
        self._restore_default_control()

    def _mp_plan_screw_to(self, target_mat: np.ndarray) -> list[np.ndarray] | None:
        import transforms3d

        planner = self._mp_planner
        p = np.asarray(target_mat[:3, 3], dtype=np.float64)
        q = transforms3d.quaternions.mat2quat(np.asarray(target_mat[:3, :3], dtype=np.float64))  # wxyz
        qpos = self._current_qpos()
        control_ts = float(self._env.unwrapped.control_timestep)
        result = None
        for _ in range(2):
            result = planner.plan_screw(
                np.concatenate([p, q]),
                qpos,
                time_step=control_ts,
                use_point_cloud=False,
            )
            if result.get("status") == "Success":
                break
        if result is None or result.get("status") != "Success":
            logger.warning("mplib plan_screw failed: %s", None if result is None else result.get("status"))
            return None
        positions = np.asarray(result["position"], dtype=np.float32)
        return [positions[i] for i in range(positions.shape[0])]

    # Hold the last waypoint a few steps after each screw segment so the
    # PD-tracked arm settles before the residual is measured for the next
    # refine (same purpose as the official solver's refine_steps=5).
    _MP_HOLD_STEPS = 5
    # Preserve the WidePeg/Charger-tested fine-motion speed for refine+insert.
    _MP_FINE_LIMIT_SCALE = 0.4
    _MP_PIN_TIP_LATERAL_TOL = 0.00035
    _MP_FULL_ANGLE_TOL_DEG = 0.75

    def _mp_alignment_metrics_from(self, goal_mat: np.ndarray, obj_mat: np.ndarray) -> dict[str, float]:
        """Object alignment in the goal frame.

        Origin lateral can look good while the prong tips are still out of the
        0.5mm clearance: 0.4deg over the charger's 16mm pin length is already
        another ~0.11mm of tip error. Use pin-tip lateral for the insertion gate.
        """
        obj_in_goal = np.linalg.inv(goal_mat) @ obj_mat
        abs_y = abs(float(obj_in_goal[1, 3]))
        abs_z = abs(float(obj_in_goal[2, 3]))
        origin_lateral = float(np.linalg.norm(obj_in_goal[1:3, 3]))
        axis_ang = float(math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(obj_mat[:3, 0], goal_mat[:3, 0])))))))
        cos_ang = (float(np.trace(obj_in_goal[:3, :3])) - 1.0) / 2.0
        full_ang = float(math.degrees(math.acos(max(-1.0, min(1.0, cos_ang)))))
        tip_lateral = origin_lateral
        env = self._env.unwrapped
        if hasattr(env, "charger") and hasattr(env, "_peg_size") and hasattr(env, "_peg_gap"):
            peg_size = np.asarray(env._peg_size, dtype=np.float64)
            gap = float(env._peg_gap)
            # Front-center points of the two charger prongs in charger frame.
            pts = np.asarray(
                [[2.0 * peg_size[0], gap, 0.0, 1.0], [2.0 * peg_size[0], -gap, 0.0, 1.0]],
                dtype=np.float64,
            )
            actual = (obj_in_goal @ pts.T).T[:, :3]
            ideal = pts[:, :3]
            tip_lateral = float(np.max(np.linalg.norm(actual[:, 1:3] - ideal[:, 1:3], axis=1)))
        return {
            "depth": float(obj_in_goal[0, 3]),
            "abs_y": abs_y,
            "abs_z": abs_z,
            "lateral": origin_lateral,
            "tip_lateral": tip_lateral,
            "axis_ang": axis_ang,
            "full_ang": full_ang,
        }

    def _mp_alignment_error(self) -> tuple[float, float, float] | None:
        """(origin_lateral_m, tip_lateral_m, full_angle_deg)."""
        geo = self._mp_object_geometry()
        if geo is None:
            return None
        metrics = self._mp_alignment_metrics_from(
            np.asarray(self._mp_goal_mat, dtype=np.float64),
            np.asarray(geo["obj_mat"], dtype=np.float64),
        )
        return metrics["lateral"], metrics["tip_lateral"], metrics["full_ang"]

    def _mp_fill_queue(self) -> None:
        while not self._mp_queue and not self._mp_done:
            if self._mp_seg_idx >= len(self._mp_segments):
                self._mp_done = True
                return
            kind = self._mp_segments[self._mp_seg_idx]
            err = self._mp_alignment_error()
            if err is not None:
                logger.info(
                    "mplib %s: lateral=%.4f tip_lateral=%.4f angle=%.1fdeg",
                    kind,
                    err[0],
                    err[1],
                    err[2],
                )
            scale = 1.0 if kind == "pose" else self._MP_FINE_LIMIT_SCALE
            self._ensure_mp_planner(vel_limit=self._mp_vel_limit * scale, acc_limit=self._mp_acc_limit * scale)
            if kind == "insert":
                # Straight push: take the REFINED pre_insert target and slide it
                # along the hole axis (goal x, world frame) by gap+push. A pure
                # translation keeps the alignment the refines achieved.
                if self._mp_insert_target_mat is not None:
                    target = np.asarray(self._mp_insert_target_mat, dtype=np.float64)
                else:
                    axis = np.asarray(self._mp_goal_mat[:3, 0], dtype=np.float64)
                    target = np.asarray(self._mp_pre_insert_mat, dtype=np.float64).copy()
                    target[:3, 3] = target[:3, 3] + axis * self._mp_insert_shift
            else:
                if kind == "refine":
                    # Official peg-style integral refine: compose the world
                    # residual of the object pose onto the target so the next
                    # command overshoots by exactly the steady-state error.
                    geo = self._mp_object_geometry()
                    if geo is not None:
                        delta = (
                            self._mp_goal_mat
                            @ self._mp_offset_mat
                            @ np.linalg.inv(np.asarray(geo["obj_mat"], dtype=np.float64))
                        )
                        self._mp_pre_insert_mat = delta @ self._mp_pre_insert_mat
                target = self._mp_pre_insert_mat
            rows = self._mp_plan_screw_to(target)
            self._mp_seg_idx += 1
            if not rows:  # planning failed, or already at target (empty plan)
                continue
            self._mp_queue.extend(rows)
            self._mp_queue.extend([rows[-1]] * self._MP_HOLD_STEPS)

    def _apply_joint_action(self, qpos_arm: np.ndarray, gripper_close: bool):
        gripper = -1.0 if gripper_close else 1.0
        action = np.concatenate(
            [np.asarray(qpos_arm, dtype=np.float32).reshape(-1), np.array([gripper], dtype=np.float32)]
        ).astype(np.float32)
        # The env caches its single-action-space shape at the (ee-delta) control
        # mode it was created with, so a switched-mode joint action is NOT
        # auto-batched for num_envs==1. Submit it pre-batched as (1, dof) so the
        # joint controller receives the (1, 8) shape it expects.
        action = action.reshape(1, -1)
        cpu_env = self._get_cpu_env()
        raw_obs, reward, terminated, truncated, info = cpu_env.step(action)
        info = _to_numpy_tree(info)
        success = _success_from_info(info, fallback=terminated)
        self._control_steps += 1
        self._env_steps += 1
        self._done = success
        self._truncated = bool(_scalar(truncated))
        self._last_raw_obs = _to_numpy_tree(raw_obs)
        self._last_info = {
            **info,
            "success": success,
            "terminated": bool(_scalar(terminated)),
            "truncated": self._truncated,
        }
        obs_dict = self._build_policy_obs(self._last_raw_obs)
        self._last_frame = obs_dict["observation/image"]
        return obs_dict, float(_scalar(reward)), self._done, dict(self._last_info)

    def mp_step(self, *, gripper_close: bool = True, debug_tag: str | None = None) -> dict[str, Any]:
        """Advance the mplib intervention by one control step.

        Returns a dict with ``obs/reward/done/info`` plus the pre/post TCP /
        robot-base world transforms and the pre/post arm qpos (so the caller can
        label the executed motion as a pd_ee_delta_pose OR pd_joint_delta_pos
        action for the replay buffer) and ``mp_done``.
        """
        self._enter_joint_control()
        self._mp_fill_queue()
        if self._mp_queue:
            qpos_arm = self._mp_queue.popleft()
        else:
            # Sequence exhausted: hold the current arm pose (keeps the peg seated
            # while the episode runs out its remaining budget / registers success).
            qpos_arm = self._current_qpos()[: self._arm_dof()]
            self._mp_done = True

        mp_geo_before = self._mp_object_geometry()
        qpos_before = self._current_qpos()
        obs_dict, reward, done, info = self._apply_joint_action(qpos_arm, gripper_close)
        qpos_after = self._current_qpos()
        mp_geo_after = self._mp_object_geometry()
        base_mat = np.asarray(
            _to_numpy(self._env.unwrapped.agent.robot.pose.to_transformation_matrix()), dtype=np.float64
        ).reshape(-1, 4, 4)[0]
        seg = self._mp_segments[self._mp_seg_idx - 1] if 0 < self._mp_seg_idx <= len(self._mp_segments) else "done"

        if (
            seg == "refine"
            and mp_geo_after is not None
            and self._mp_goal_mat is not None
            and self._mp_seg_idx < len(self._mp_segments)
        ):
            goal_mat = np.asarray(mp_geo_after["goal_mat"], dtype=np.float64)
            obj_mat = np.asarray(mp_geo_after["obj_mat"], dtype=np.float64)
            metrics = self._mp_alignment_metrics_from(goal_mat, obj_mat)
            if (
                metrics["tip_lateral"] <= self._MP_PIN_TIP_LATERAL_TOL
                and metrics["full_ang"] <= self._MP_FULL_ANGLE_TOL_DEG
            ):
                # Once aligned, replace the remaining refine waypoints with an insertion
                # trajectory from the current TCP pose along the hole axis.
                axis = np.asarray(goal_mat[:3, 0], dtype=np.float64)
                target = np.asarray(mp_geo_after["tcp_mat"], dtype=np.float64).copy()
                target[:3, 3] = target[:3, 3] + axis * (-metrics["depth"] + self._mp_insert_push)
                self._mp_insert_target_mat = target
                self._mp_queue.clear()
                self._mp_seg_idx = len(self._mp_segments) - 1
                logger.info(
                    "mplib latch insert: depth=%.4f lateral=%.4f tip_lateral=%.4f angle=%.1fdeg",
                    metrics["depth"],
                    metrics["lateral"],
                    metrics["tip_lateral"],
                    metrics["full_ang"],
                )

        if debug_tag is not None and mp_geo_after is not None:
            goal_mat = np.asarray(mp_geo_after["goal_mat"], dtype=np.float64)
            obj_mat = np.asarray(mp_geo_after["obj_mat"], dtype=np.float64)
            metrics = self._mp_alignment_metrics_from(goal_mat, obj_mat)
            logger.info(
                "[interv %s] mplib stage=%s seg=%d/%d queue=%d | depth=%.4f lateral=%.4f tip_lateral=%.4f axis_ang=%.1fdeg full_ang=%.1fdeg",
                debug_tag,
                seg,
                self._mp_seg_idx,
                len(self._mp_segments),
                len(self._mp_queue),
                metrics["depth"],
                metrics["lateral"],
                metrics["tip_lateral"],
                metrics["axis_ang"],
                metrics["full_ang"],
            )

        return {
            "obs": obs_dict,
            "reward": reward,
            "done": done,
            "info": info,
            "tcp_before": None if mp_geo_before is None else np.asarray(mp_geo_before["tcp_mat"], dtype=np.float64),
            "tcp_after": None if mp_geo_after is None else np.asarray(mp_geo_after["tcp_mat"], dtype=np.float64),
            "base": base_mat,
            "qpos_before": qpos_before,
            "qpos_after": qpos_after,
            "mp_done": bool(self._mp_done),
        }

    def timeout(self) -> bool:
        return bool(self._truncated or self._control_steps >= self._max_steps)

    def get_state_dict(self) -> dict[str, Any]:
        return _to_numpy_tree(self._env.unwrapped.get_state_dict())

    def set_state_dict(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        self._env.unwrapped.set_state_dict(state_dict)
        raw_obs = self._env.unwrapped.get_obs()
        self._last_raw_obs = _to_numpy_tree(raw_obs)
        obs_dict = self._build_policy_obs(self._last_raw_obs)
        self._last_frame = obs_dict["observation/image"]
        return obs_dict

    def save_current_state(self, path: str | pathlib.Path) -> pathlib.Path:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self.get_state_dict(), f)
        return path

    def close(self) -> None:
        self._env.close()


@dataclasses.dataclass
class EpisodeRecord:
    env_id: str
    task_description: str
    episode_idx: int
    success: bool
    wall_time_sec: float
    env_steps: int
    control_steps: int
    video_path: str | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def save_episode_video(
    frames: list[np.ndarray], out_dir: pathlib.Path, stem: str, *, fps: int = 10
) -> pathlib.Path | None:
    if not frames:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{stem}.mp4"
    imageio.mimwrite(path, [np.asarray(f) for f in frames], fps=fps)
    return path


def write_summary_json(
    path: pathlib.Path, records: list[EpisodeRecord] | list[dict], extra: dict[str, Any] | None = None
) -> None:
    rows = [r.to_dict() if isinstance(r, EpisodeRecord) else r for r in records]
    successes = sum(1 for r in rows if r["success"])
    summary = {
        "episodes": len(rows),
        "successes": successes,
        "success_rate": float(successes / len(rows)) if rows else 0.0,
        "records": rows,
    }
    if extra:
        summary.update(extra)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _build_libero_style_state(raw_obs: dict[str, Any]) -> np.ndarray:
    tcp_pose = np.asarray(raw_obs["extra"]["tcp_pose"], dtype=np.float32)
    qpos = np.asarray(raw_obs["agent"]["qpos"], dtype=np.float32)
    if tcp_pose.ndim == 2 and tcp_pose.shape[0] == 1:
        tcp_pose = tcp_pose[0]
    if qpos.ndim == 2 and qpos.shape[0] == 1:
        qpos = qpos[0]
    pos = tcp_pose[:3]
    axisangle = _quat_wxyz_to_axisangle(tcp_pose[3:7])
    gripper_qpos = qpos[-2:]
    return np.concatenate([pos, axisangle, gripper_qpos], axis=0).astype(np.float32)


def _build_joint_state(raw_obs: dict[str, Any]) -> np.ndarray:
    """Joint-space proprio for pd_joint_delta_pos: 7 Panda arm joints + 2 gripper.

    Must match the layout written by the C5 converter
    (`examples/maniskill/convert_maniskill_data_to_lerobot.py` with
    --state-mode joint) so train-time and eval-time observations are identical.
    """
    qpos = np.asarray(raw_obs["agent"]["qpos"], dtype=np.float32)
    if qpos.ndim == 2 and qpos.shape[0] == 1:
        qpos = qpos[0]
    arm_qpos = qpos[:7]
    gripper_qpos = qpos[-2:]
    return np.concatenate([arm_qpos, gripper_qpos], axis=0).astype(np.float32)


def _quat_wxyz_to_axisangle(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64).reshape(4)
    w = float(quat[0])
    xyz = quat[1:]
    norm = math.sqrt(w * w + float(np.dot(xyz, xyz)))
    if norm > 0:
        w /= norm
        xyz /= norm
    w = max(min(w, 1.0), -1.0)
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return (xyz * (2.0 * math.acos(w) / den)).astype(np.float32)


def _translation_matrix4(offset: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3] = np.asarray(offset, dtype=np.float64).reshape(3)
    return mat


def _list_state_paths(directory: str | pathlib.Path | None) -> list[pathlib.Path]:
    if not directory:
        return []
    root = pathlib.Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"critical_state_dir does not exist: {root}")
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix in {".pkl", ".pickle"})


def _load_state_dict(path: pathlib.Path) -> dict[str, Any]:
    with path.open("rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a state-dict payload in {path}, got {type(payload).__name__}.")
    return payload


def _success_from_info(info: dict[str, Any], *, fallback: Any) -> bool:
    if "success" in info:
        return bool(_scalar(info["success"]))
    if "is_success" in info:
        return bool(_scalar(info["is_success"]))
    return bool(_scalar(fallback))


def _scalar(value: Any) -> float:
    arr = np.asarray(_to_numpy(value)).reshape(-1)
    if arr.size == 0:
        return 0.0
    return float(arr[0])


def _to_numpy(value: Any) -> Any:
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except Exception:
        pass
    return value


def _to_numpy_tree(value: Any) -> Any:
    value = _to_numpy(value)
    if isinstance(value, dict):
        return {k: _to_numpy_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_numpy_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_numpy_tree(v) for v in value)
    return value


def make_env(env_id: str = DEFAULT_ENV_ID, **kwargs: Any) -> ManiSkillEnv:
    """Create the task wrapper used by both online training and evaluation."""
    if env_id == "RavensKittingYaw30Goal20Noise02-v16":
        from openpi.rlt.ravens_kitting_v16_td3 import RavensKittingV16TD3Env

        return RavensKittingV16TD3Env(env_id, **kwargs)
    return ManiSkillEnv(env_id, **kwargs)


def make_run_dir(out_dir: str) -> pathlib.Path:
    base = pathlib.Path(out_dir)
    suffix = time.strftime("%Y%m%d_%H%M%S")
    run_dir = base / suffix if not str(base).endswith(suffix) else base
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


__all__ = [
    "DEFAULT_CONTROL_MODE",
    "DEFAULT_ENV_ID",
    "DEFAULT_OBS_MODE",
    "DEFAULT_RENDER_MODE",
    "EpisodeRecord",
    "ManiSkillEnv",
    "make_env",
    "build_obs_dict",
    "make_run_dir",
    "preprocess_maniskill_image",
    "save_episode_video",
    "write_summary_json",
]
