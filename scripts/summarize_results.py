"""Summarize the published evaluation grid without loading models or checkpoints."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_identity import evaluation_identity, merge_identity
TASKS = ("peg", "kit", "lift", "charger")
METHODS = ("rlt", "sight", "pd", "pld")


def read_json(path):
    return json.loads(Path(path).read_text())


def integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def collect(entries, protocol):
    cells = {}
    groups = set()
    for entry in entries:
        root = Path(entry["root"]).expanduser().resolve()
        files = sorted(root.rglob("summary.json"))
        if not files:
            raise ValueError(f"No summary.json files in {root}")
        identity = merge_identity(("input", entry), (str(root), evaluation_identity(root)))
        for path in files:
            identity = merge_identity(("input/batch", identity), (str(path), evaluation_identity(path.parent)))
        if any(key not in identity for key in ("task", "method", "train_seed")):
            raise ValueError("Missing recorded identity; supply task, method and train_seed for these results")
        task, method, seed = identity["task"], identity["method"], identity["train_seed"]
        groups.add((task, method, seed))
        for path in files:
            data = read_json(path)
            residual = method in ("pd", "pld")
            stats = data["residual"] if residual else data
            reset = data["environment_seed"] if residual else data["seed_start"]
            splits = [s for s, start in protocol["reset_seeds"].items() if reset == start]
            if len(splits) != 1:
                raise ValueError(f"Unknown reset seed {reset}: {path}")
            split = splits[0]
            flow = integer(data["flow_seed"] if residual else data["seed_torch"], "flow seed")
            if flow not in protocol["flow_seeds"]:
                raise ValueError(f"Unexpected flow seed: {path}")
            if residual:
                if data.get("flow_seed_mode") != "benchmark_v1":
                    raise ValueError(f"Expected benchmark_v1 flow sampling: {path}")
            elif data.get("episode_keyed_torch_seed") is not True:
                raise ValueError(f"Expected episode-keyed flow sampling: {path}")

            # Read checkpoint identity from the output layout or saved metadata.
            parts = path.relative_to(root).parts[:-1]
            checkpoints = {int(m[1]) for part in parts if (m := re.fullmatch(r"ep(\d+)", part))}
            checkpoint = data.get("td3_checkpoint") or data.get("checkpoint", "")
            match = re.search(r"(?:td3|residual|rl)_ep(\d+)\.pt$", checkpoint)
            if match:
                checkpoints.add(int(match[1]))
            if entry.get("checkpoint_episode") is not None:
                checkpoints.add(integer(entry["checkpoint_episode"], "checkpoint_episode"))
            if len(checkpoints) != 1:
                raise ValueError(f"Missing or conflicting checkpoint episode: {path}; supply checkpoint_episode for a single checkpoint")
            episode = checkpoints.pop()
            if episode not in protocol["checkpoints"]:
                raise ValueError(f"Checkpoint {episode} is outside the evaluation grid: {path}")
            for part in parts:
                if part in protocol["reset_seeds"] and part != split:
                    raise ValueError(f"Split directory disagrees with reset seed: {path}")
                match = re.fullmatch(r"flow(\d+)", part)
                if match and int(match[1]) != flow:
                    raise ValueError(f"Flow directory disagrees with summary: {path}")

            records = stats["records"]
            count = stats.get("episodes", stats.get("num_episodes"))
            if count != protocol["episodes"] or len(records) != count:
                raise ValueError(f"Expected {protocol['episodes']} completed episodes: {path}")
            seeds = [r.get("reset_seed") if residual else r.get("seed") for r in records]
            if sorted(seeds) != list(range(reset, reset + count)):
                raise ValueError(f"Episode reset seeds do not match the split: {path}")
            if data.get("errors", 0) or any(r.get("error") is not None for r in records):
                raise ValueError(f"Evaluation contains errors: {path}")
            if any(r["success"] not in (True, False, 0, 1) for r in records):
                raise ValueError(f"Invalid success value: {path}")
            successes = sum(bool(r["success"]) for r in records)
            if not math.isclose(float(stats["success_rate"]), successes / count, abs_tol=1e-8):
                raise ValueError(f"Success rate disagrees with episode records: {path}")
            if "successes" in stats and stats["successes"] != successes:
                raise ValueError(f"Success count disagrees with episode records: {path}")
            key = (task, method, seed, split, episode, flow)
            if key in cells:
                raise ValueError(f"Duplicate evaluation cell {key}: {path} and {cells[key]['source']}")
            cells[key] = dict(task=task, method=method, train_seed=seed, split=split,
                              checkpoint_episode=episode, flow_seed=flow, episodes=count,
                              successes=successes, success_percent=100 * successes / count, source=str(path))
    return [cells[k] for k in sorted(cells)], groups


def aggregate(cells, groups, protocol):
    indexed = defaultdict(dict)
    for cell in cells:
        indexed[cell["task"], cell["method"], cell["train_seed"], cell["split"]][
            cell["checkpoint_episode"], cell["flow_seed"]] = cell["success_percent"]
    grid = set(itertools.product(protocol["checkpoints"], protocol["flow_seeds"]))
    seeds = []
    pooled = defaultdict(list)
    incomplete = defaultdict(list)
    for task, method, seed in sorted(groups):
        for split in protocol["reset_seeds"]:
            values = indexed[task, method, seed, split]
            missing = sorted(grid - values.keys())
            score = statistics.mean(values.values()) if not missing else None
            seeds.append(dict(task=task, method=method, train_seed=seed, split=split,
                              cells=len(values), expected_cells=len(grid), success_percent=score,
                              missing=";".join(f"ep{ep}/flow{flow}" for ep, flow in missing)))
            key = task, method, split
            if missing:
                incomplete[key].append(seed)
            else:
                pooled[key].append((seed, score))
    summary = []
    for task, method, split in sorted(pooled.keys() | incomplete.keys()):
        items = pooled[task, method, split]
        scores = [score for _, score in items]
        summary.append(dict(task=task, method=method, split=split, complete_seeds=len(scores),
                            train_seeds=",".join(str(seed) for seed, _ in items),
                            mean_percent=statistics.mean(scores) if scores else None,
                            sample_sd_percent=statistics.stdev(scores) if len(scores) > 1 else None,
                            incomplete_seeds=",".join(map(str, incomplete[task, method, split]))))
    return seeds, summary


def write_outputs(output, cells, seeds, summary):
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("cells", cells), ("seeds", seeds), ("summary", summary)):
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Evaluation results", "",
             "Success rates (%): average the four checkpoints × three flows within each training seed, "
             "then report the mean and sample SD across complete training seeds. "
             "A single seed has no SD. Incomplete seeds are listed and excluded; see `seeds.csv` for missing cells.", "",
             "| Task | Method | Split | Complete seeds | Mean ± SD (%) | Incomplete seeds |",
             "| --- | --- | --- | ---: | ---: | --- |"]
    for row in summary:
        mean, sd = row["mean_percent"], row["sample_sd_percent"]
        value = "—" if mean is None else f"{mean:.2f}" + (f" ± {sd:.2f}" if sd is not None else "")
        lines.append(f"| {row['task']} | {row['method']} | {row['split']} | {row['complete_seeds']} | {value} | {row['incomplete_seeds'] or '—'} |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="Evaluation directory for one task/method/training seed")
    source.add_argument("--manifest", type=Path, help="JSON list of root/task/method/train_seed entries")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--train-seed", type=int)
    parser.add_argument("--checkpoint-episode", type=int, help="Episode for a single-checkpoint evaluation")
    parser.add_argument("--output", type=Path, required=True, help="New directory for CSV and Markdown tables")
    args = parser.parse_args()
    if args.input:
        entries = [dict(root=str(args.input), task=args.task, method=args.method,
                        train_seed=args.train_seed, checkpoint_episode=args.checkpoint_episode)]
    else:
        if any(v is not None for v in (args.task, args.method, args.train_seed, args.checkpoint_episode)):
            parser.error("With --manifest, put task/method/train_seed/checkpoint_episode in the manifest")
        entries = read_json(args.manifest)
        if not isinstance(entries, list) or not entries:
            parser.error("Manifest must be a nonempty JSON list")
        for entry in entries:
            path = Path(entry["root"]).expanduser()
            entry["root"] = str(path if path.is_absolute() else args.manifest.resolve().parent / path)
    try:
        protocol = read_json(ROOT / "configs/evaluation.json")
        cells, groups = collect(entries, protocol)
        seeds, summary = aggregate(cells, groups, protocol)
        write_outputs(args.output, cells, seeds, summary)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(1, f"Cannot summarize: {exc}\n")
    print(f"Wrote {len(cells)} evaluation cells to {args.output}")
    if any(row["incomplete_seeds"] for row in summary):
        print("Some training seeds are incomplete; see seeds.csv before comparing main-table averages.")


if __name__ == "__main__":
    main()
