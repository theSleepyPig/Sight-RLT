"""Independent 30/20-degree Kit dataset; old collectors remain unchanged."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.rlt import collect_ravens_kitting_easy_v14 as v14
from openpi.rlt import ravens_kitting_yaw30_env as env

PROFILE = "easy_v15_yaw30_goal20_nearalign_100x4"
REPO = "maniskill_ravens_kitting_lshape_c1p5mm_depth20_easy_v15_yaw30_goal20_nearalign_100x4"


def main():
    saved = v14.easy, v14.PROFILE, v14.REPO, v14.writer.contract
    saved_argv = sys.argv[:]
    for name, value in (("--object-yaw-deg", "30"), ("--fixture-yaw-deg", "20")):
        if not any(arg == name or arg.startswith(name + "=") for arg in sys.argv):
            sys.argv.extend([name, value])
    contract = v14.writer.contract

    def source_contract(args):
        import hashlib
        result = contract(args)
        for path in (Path(__file__), Path(env.v14.__file__)):
            result["source_sha256"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return result

    try:
        v14.easy, v14.PROFILE, v14.REPO = env, PROFILE, REPO
        v14.writer.contract = source_contract
        v14.main()
    finally:
        v14.easy, v14.PROFILE, v14.REPO, v14.writer.contract = saved
        sys.argv = saved_argv


if __name__ == "__main__":
    main()
