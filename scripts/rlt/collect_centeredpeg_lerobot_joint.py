#!/usr/bin/env python3
"""Run RLinf's replay-verified joint collector on CenteredPeg-3mm.

The upstream collector already implements the important data contract:
motion-planner joint-position actions are converted to normalized joint-delta
actions, replayed in a fresh environment, and saved only when that replay
succeeds.  This entry point only swaps its target environment registration;
it deliberately does not fork the collector implementation.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys


def _prepare_paths() -> Path:
    workspace_root = Path(__file__).resolve().parents[2]
    openpi_root = Path(os.environ.get("RLT_ROOT", workspace_root)).resolve()
    rlinf_root = Path(os.environ.get("RLINF_ROOT", workspace_root / "third_party" / "rlinf_collection")).resolve()
    collector_path = rlinf_root / "toolkits" / "lerobot" / "collect_maniskill_peg_lerobot_joint.py"
    if not collector_path.is_file():
        raise FileNotFoundError(
            f"RLinf joint collector not found: {collector_path}. Set RLINF_ROOT to the RLinf checkout."
        )

    preferred_paths = [str(openpi_root / "src"), str(openpi_root), str(rlinf_root)]
    sys.path[:] = preferred_paths + [path for path in sys.path if path not in preferred_paths]
    return collector_path


def _load_rlinf_collector(collector_path: Path):
    spec = importlib.util.spec_from_file_location("_rlinf_centeredpeg_collector", collector_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load collector module from {collector_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    collector_path = _prepare_paths()

    from openpi.rlt import widepeg_env

    collector = _load_rlinf_collector(collector_path)

    def register_centeredpeg_collection_env() -> None:
        import mani_skill.envs  # noqa: F401

        widepeg_env.register_widepeg_envs()

    collector.ENV_ID = widepeg_env.CENTEREDPEG_ENV_ID
    collector.CAMERA_ENV_ID = widepeg_env.CENTEREDPEG_CAMERA_ENV_ID
    collector.CAMERA_ROBOT_UID = widepeg_env.WIDEPEG_ROBOT_UID
    collector._register_camera_collection_env = (  # noqa: SLF001
        register_centeredpeg_collection_env
    )
    collector.main()


if __name__ == "__main__":
    main()
