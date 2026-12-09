"""Independent KIT-range Charger collection, V9 expert and V344 cameras."""

# ruff: noqa: SLF001 -- reuse the replay-validated V9 collector hook

import argparse
import hashlib
import json
import os
from pathlib import Path

from openpi.rlt import charger_kitmatched_env as task
from scripts.rlt import collect_charger_slowalign_v9_lerobot_joint as parent
from scripts.rlt.audit_charger_kitmatched_v1 import audit

REPO_PREFIX = "maniskill_plugcharger_kitmatched_sidezoom_v1"


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--charger-clearance", type=float, required=True)
    args, _ = parser.parse_known_args()
    if not args.repo_id.startswith(REPO_PREFIX) or "/" in args.repo_id:
        raise ValueError(f"Use an independent repo beginning with {REPO_PREFIX}")
    if args.charger_clearance != 0.001:
        raise ValueError("KIT-range V1 preserves Charger clearance1mm")
    configure_parent = parent._configure_charger_v9

    def configure(upstream, widepeg):
        configure_parent(upstream, widepeg)
        task.register_env()
        upstream.ENV_ID = upstream.CAMERA_ENV_ID = task.ENV_ID

    parent._configure_charger_v9 = configure
    parent.V8_CAMERA_ENV = {**parent.V8_CAMERA_ENV, "OPENPI_MANISKILL_CHARGER_SIDE_CAMERA_FOV": "0.45"}
    parent.main()
    output = Path(os.environ["HF_LEROBOT_HOME"]) / args.repo_id
    audit(output)
    contract = {
        "env_id": task.ENV_ID,
        "layout": task.LAYOUT,
        "parent": "V9 slowalign full-insert expert / V344 sidezoom FOV0.45 visual contract",
        "clearance_m": 0.001,
        "camera_env": parent.V8_CAMERA_ENV,
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), Path(task.__file__), Path(parent.__file__)]
        },
        "scope": "Expert demonstrations; no Base/AE/TD3 training or policy evaluation",
    }
    (output / "meta" / "kitmatched_contract.json").write_text(json.dumps(contract, indent=2) + "\n")


if __name__ == "__main__":
    main()
