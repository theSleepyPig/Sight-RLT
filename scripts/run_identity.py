"""Read and reconcile run identities without loading model checkpoints."""
import json
from pathlib import Path
import re

TASKS = ("peg", "kit", "lift", "charger")
METHODS = ("rlt", "sight", "pd", "pld")
FIELDS = ("task", "method", "train_seed")


def merge_identity(*sources):
    result = {}
    for label, values in sources:
        if not isinstance(values, dict):
            raise ValueError(f"Expected identity object: {label}")
        for key in FIELDS:
            value = values.get(key)
            if value is None:
                continue
            if key == "train_seed":
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"Invalid train_seed in {label}: {value}")
            elif value not in (TASKS if key == "task" else METHODS):
                raise ValueError(f"Invalid {key} in {label}: {value}")
            if key in result and result[key] != value:
                raise ValueError(f"Conflicting {key}: {result[key]!r} vs {value!r} in {label}")
            result[key] = value
    return result


def read_identity(path):
    return merge_identity((str(path), json.loads(path.read_text())))


def training_identity(run):
    run = Path(run)
    sources = []
    if (run / "run.json").is_file():
        sources.append((str(run / "run.json"), read_identity(run / "run.json")))
    # seed_torch is the training seed; args.seed is an environment reset seed.
    if (run / "args.json").is_file():
        args = json.loads((run / "args.json").read_text())
        sources.append((str(run / "args.json"), {"train_seed": args.get("seed_torch")}))
    if (run / "resolved_config.json").is_file():
        config = json.loads((run / "resolved_config.json").read_text())
        sources.append((str(run / "resolved_config.json"), {"train_seed": config.get("pipeline", {}).get("seed")}))
    return merge_identity(*sources)


def checkpoint_identity(checkpoint):
    checkpoint = Path(checkpoint)
    parent = checkpoint.parent
    run = parent.parent if parent.name == "checkpoints" else parent
    sources = [(str(run), training_identity(run))]
    # Published checkpoints use <task>/<method>/seedN/<checkpoint>.
    match = re.fullmatch(r"seed(\d+)", parent.name)
    if match:
        layout = {"train_seed": int(match[1])}
        if parent.parent.name in METHODS and parent.parent.parent.name in TASKS:
            layout.update(method=parent.parent.name, task=parent.parent.parent.name)
        sources.append((str(parent), layout))
    return merge_identity(*sources)


def evaluation_identity(directory):
    sources = []
    found = set()
    directory = Path(directory).resolve()
    for parent in (directory, *directory.parents):
        for name in ("evaluation.json", "run.json"):
            path = parent / name
            if name not in found and path.is_file():
                sources.append((str(path), read_identity(path)))
                found.add(name)
    return merge_identity(*sources)
