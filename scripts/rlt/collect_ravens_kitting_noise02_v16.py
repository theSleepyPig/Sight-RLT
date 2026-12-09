"""Independent v16 collection; inherit v15 without changing old drivers."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.rlt import collect_ravens_kitting_yaw30_v15 as v15
from openpi.rlt import ravens_kitting_noise02_env as env

PROFILE = "easy_v16_yaw30_goal20_noise02_nearalign_100x4"
REPO = "maniskill_ravens_kitting_lshape_c1p5mm_depth20_easy_v16_yaw30_goal20_noise02_nearalign_100x4"


def main():
    saved = v15.env, v15.PROFILE, v15.REPO, v15.v14.writer.contract
    argv = sys.argv[:]
    if not any(a == "--robot-init-noise" or a.startswith("--robot-init-noise=") for a in sys.argv):
        sys.argv.extend(["--robot-init-noise", "0.02"])
    original_contract = v15.v14.writer.contract

    def source_contract(args):
        import hashlib
        result = original_contract(args)
        for path in (Path(__file__), Path(env.v15.__file__)):
            result["source_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        layout = env.Layout(**v15.v14.LAYOUT_OVERRIDES)
        result["robot_reset_noise"] = {"distribution": "normal", "joint1_to_6_std_rad": layout.robot_noise,
                                       "joint7_std_rad": layout.robot_joint7_noise,
                                       "joint7_rng_entropy": [16, "env_seed", 7]}
        return result

    try:
        v15.env, v15.PROFILE, v15.REPO = env, PROFILE, REPO
        v15.v14.writer.contract = source_contract
        v15.main()
    finally:
        v15.env, v15.PROFILE, v15.REPO, v15.v14.writer.contract = saved
        sys.argv = argv


if __name__ == "__main__":
    main()
