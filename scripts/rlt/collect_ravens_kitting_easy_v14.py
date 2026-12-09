"""Separate v14 entry; reuse the verified v13 full-episode collector locally."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.rlt import collect_ravens_kitting_nearalign_v13_lerobot_joint as writer
from scripts.rlt import ravens_kitting_nearalign_v13 as parent
from openpi.rlt import ravens_kitting_easy_env as easy

PROFILE = "easy_v14_nearalign_100x4_deviceconfigfix1"
REPO = "maniskill_ravens_kitting_lshape_c1p5mm_depth20_easy_v14_nearalign_100x4_deviceconfigfix1"
original_spec = parent.variant_spec
LAYOUT_OVERRIDES = {}


def variant_spec(seed, variant, approach_attempt=0):
    import numpy as np
    spec = original_spec(seed, variant, approach_attempt)
    if variant in (2, 3):
        low, high = (10, 20) if variant == 2 else (8, 15)
        old_low, old_high = (20, 45) if variant == 2 else (15, 30)
        sign = 1 if spec["yaw_error_deg"] >= 0 else -1
        magnitude = low + (abs(spec["yaw_error_deg"]) - old_low) / (old_high - old_low) * (high - low)
        spec["yaw_error_deg"], spec["yaw_error_rad"] = sign * magnitude, float(np.deg2rad(sign * magnitude))
    return spec


def build_env(args, *, control_mode):
    import gymnasium as gym
    easy.register_easy_env()
    return gym.make(easy.ENV_ID, obs_mode="rgb", control_mode=control_mode, reward_mode=args.reward_mode,
                    render_mode=None, sim_backend=args.sim_backend,
                    sim_config={"sim_freq": args.sim_freq, "control_freq": args.control_freq},
                    sensor_configs={"shader_pack": args.shader_pack, "width": 384, "height": 384},
                    max_episode_steps=args.max_episode_steps, robot_uids="panda_wristcam",
                    asset_root=str(args.asset_root), shape_ids=[15], ravens_clearance=.0015,
                    easy_layout=LAYOUT_OVERRIDES)


def main():
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--object-yaw-deg", type=float, default=25)
    parser.add_argument("--fixture-yaw-deg", type=float, default=10)
    parser.add_argument("--robot-init-noise", type=float, default=.01)
    custom, remaining = parser.parse_known_args()
    saved_argv = sys.argv[:]
    sys.argv = [sys.argv[0], *remaining]
    LAYOUT_OVERRIDES.update(object_yaw_deg=custom.object_yaw_deg,
                            fixture_yaw_deg=custom.fixture_yaw_deg, robot_noise=custom.robot_init_noise)
    # Hooks are confined to this standalone process and restored on failure.
    saved = parent.PROFILE, parent.variant_spec, writer.REPO, writer.replay_helpers._build_env, writer.contract
    contract = writer.contract

    def easy_contract(args):
        import hashlib, json
        from dataclasses import asdict
        result = contract(args)
        result.update(env_id=easy.ENV_ID, easy_layout=json.loads(json.dumps(asdict(easy.Layout(**LAYOUT_OVERRIDES)))),
                      local_yaw_degrees={"yaw": [10, 20], "combined": [8, 15]})
        for path in (Path(__file__), Path(easy.__file__)):
            result["source_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return result

    try:
        parent.PROFILE, parent.variant_spec = PROFILE, variant_spec
        writer.REPO, writer.replay_helpers._build_env, writer.contract = REPO, build_env, easy_contract
        writer.main()
    finally:
        parent.PROFILE, parent.variant_spec, writer.REPO, writer.replay_helpers._build_env, writer.contract = saved
        sys.argv = saved_argv
        LAYOUT_OVERRIDES.clear()


if __name__ == "__main__":
    main()
