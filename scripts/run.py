"""Run a published ManiSkill-Fine recipe with explicitly located resources."""
from __future__ import annotations

import argparse
import dataclasses
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_identity import checkpoint_identity, merge_identity, training_identity


def read(path):
    return json.loads(Path(path).read_text())


def read_recipe(group, task, method):
    values = read(ROOT / f"configs/{group}/{task}_{method}.json")
    if group in ("rl", "eval"):
        defaults = read(ROOT / f"configs/tasks/{task}.json").get("online_defaults", {})
        values = {**defaults, **values}
    return values


def resolve(value):
    if isinstance(value, dict):
        return {key: resolve(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve(item) for item in value]
    if isinstance(value, str):
        for name in re.findall(r"\$\{([A-Z_0-9]+)\}", value):
            if not os.environ.get(name):
                raise ValueError(f"Set {name} to the required local resource path")
            value = value.replace("${" + name + "}", os.environ[name])
    return value


def runtime_env():
    env = os.environ.copy()
    # Source directories belong to this checkout; no inherited project PYTHONPATH.
    env["PYTHONPATH"] = os.pathsep.join(str(ROOT / p) for p in (
        "src", "packages/openpi-client/src", "third_party/ManiSkill", "scripts/rlt", "."
    ))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("JAX_PLATFORMS", "cpu")
    return env


def typed_arguments(values):
    result = []
    for key, value in values.items():
        if value is None:
            continue
        flag = key.replace("_", "-")
        if isinstance(value, bool):
            result.append("--args." + ("" if value else "no-") + flag)
        elif isinstance(value, (list, tuple)):
            result.append("--args." + flag)
            result.extend(map(str, value))
        else:
            result.extend(["--args." + flag, str(value)])
    return result


def module_command(module, values, distributed=0):
    prefix = [sys.executable, "-B", "-m"]
    command = prefix + [module] + typed_arguments(values)
    if distributed:
        command = prefix + ["torch.distributed.run", "--standalone", "--nproc_per_node", str(distributed), "--module", module] + typed_arguments(values)
    return command


def execute(module, values, dry_run=False, distributed=0):
    command = module_command(module, values, distributed)
    if dry_run:
        print(json.dumps({"module": module, "arguments": values, "command": command}, indent=2))
        return
    subprocess.run(command, cwd=ROOT, env=runtime_env(), check=True)


def summary_versions(dest):
    return {path: (path.stat().st_mtime_ns, path.stat().st_size)
            for path in dest.rglob("summary.json")}


def read_evaluation_result(dest, previous):
    current = summary_versions(dest)
    paths = [path for path, version in current.items() if previous.get(path) != version]
    if len(paths) != 1:
        raise ValueError(f"Expected one new summary.json, found {len(paths)}")
    summary = read(paths[0])
    stats = summary.get("residual", summary)
    episodes = stats.get("episodes", stats.get("num_episodes"))
    successes = stats.get("successes")
    if successes is None:
        successes = sum(bool(row["success"]) for row in stats["records"])
    rate = float(stats["success_rate"])
    if not isinstance(episodes, int) or episodes <= 0 or not 0 <= successes <= episodes:
        raise ValueError("Invalid episode or success count")
    if not math.isfinite(rate) or not math.isclose(rate, successes / episodes, abs_tol=1e-8):
        raise ValueError("Success rate disagrees with success count")
    return paths[0], successes, episodes, rate


def run_evaluation_jobs(jobs, workers, dry_run=False, on_result=None):
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError("Evaluation workers must be a positive integer")
    print(f"Evaluation: {len(jobs)} jobs, up to {workers} concurrent processes", flush=True)
    if dry_run:
        for command, dest in jobs:
            print(json.dumps({"command": command, "log": str(dest / "worker.log")}, indent=2))
        return
    pending = iter(jobs)
    active = []
    previous_summaries = {}
    exhausted = False
    try:
        while active or not exhausted:
            while not exhausted and len(active) < workers:
                job = next(pending, None)
                if job is None:
                    exhausted = True
                    break
                command, dest = job
                dest.mkdir(parents=True, exist_ok=True)
                previous_summaries[dest] = summary_versions(dest)
                log = (dest / "worker.log").open("w")
                try:
                    process = subprocess.Popen(command, cwd=ROOT, env=runtime_env(), stdout=log, stderr=subprocess.STDOUT)
                except BaseException:
                    log.close()
                    raise
                active.append((process, log, dest, command))
                print(f"Started evaluation: {dest} (log: worker.log)", flush=True)
            for entry in list(active):
                process, log, dest, command = entry
                code = process.poll()
                if code is None:
                    continue
                log.close()
                active.remove(entry)
                if code:
                    print(f"Evaluation failed: {dest / 'worker.log'}", file=sys.stderr, flush=True)
                    raise subprocess.CalledProcessError(code, command)
                if on_result is None:
                    print(f"Finished evaluation: {dest}", flush=True)
                else:
                    try:
                        result = read_evaluation_result(dest, previous_summaries[dest])
                        on_result(dest, result)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        print(f"Finished evaluation: {dest}; result display unavailable: {exc}. "
                              f"See {dest / 'worker.log'}", file=sys.stderr, flush=True)
            if active:
                time.sleep(0.1)
    finally:
        for process, _, _, _ in active:
            if process.poll() is None:
                process.terminate()
        for process, log, _, _ in active:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            finally:
                log.close()


def local_path(name, default=None):
    value = os.environ.get(name, default)
    if not value:
        raise ValueError(f"Set {name}")
    return str(Path(value).expanduser().resolve())


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def new_run_path(o):
    return Path(local_path("SIGHT_RLT_OUTPUT_DIR")) / o.task / o.method / f"seed{getattr(o, 'seed', 0)}" / timestamp()


def record_run(output, o, stage, checkpoint=None):
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(task=o.task, method=o.method, train_seed=getattr(o, "seed", 0), stage=stage)
    if checkpoint is not None:
        identity["checkpoint"] = str(checkpoint)
    (output / "run.json").write_text(json.dumps(identity, indent=2) + "\n")


def find_training_run(o):
    if o.run_dir is not None:
        run = o.run_dir.expanduser().resolve()
        if not run.is_dir():
            raise ValueError(f"Training run directory does not exist: {run}")
        return run
    if o.seed is None:
        raise ValueError("Specify --seed to find a training run, or provide --run-dir")
    directory = Path(local_path("SIGHT_RLT_OUTPUT_DIR")) / o.task / o.method / f"seed{o.seed}"
    candidates = []
    for run in sorted(directory.glob("*")):
        if not (run / "checkpoints").is_dir():
            continue
        if not any((run / name).is_file() for name in ("run.json", "args.json", "resolved_config.json")):
            continue
        if (run / "run.json").is_file() and read(run / "run.json").get("stage", "train") != "train":
            continue
        merge_identity((str(run), training_identity(run)), ("requested run", dict(
            task=o.task, method=o.method, train_seed=o.seed)))
        candidates.append(run)
    if not candidates:
        raise ValueError(f"No training runs found in {directory}. Use --run-dir for a run stored elsewhere.")
    if len(candidates) > 1:
        choices = "\n".join(f"  {run}" for run in candidates)
        raise ValueError(f"Multiple training runs found. Select one with --run-dir:\n{choices}")
    return candidates[0]


def evaluate(o, run=None):
    method = o.method
    protocol = read(ROOT / "configs/evaluation.json")
    workers = getattr(o, "eval_workers", None)
    if workers is None:
        workers = protocol.get("workers", 1)
    template = read_recipe("eval", o.task, method) if method in ("rlt", "sight") else None
    saved = training_identity(run) if run is not None else checkpoint_identity(Path(local_path("SIGHT_RLT_RL_CHECKPOINT")))
    identity = merge_identity(("saved run/checkpoint", saved), ("command line", dict(
        task=o.task, method=method, train_seed=getattr(o, "seed", None))))
    train_seed = identity.get("train_seed")
    if run is None:
        if train_seed is None:
            raise ValueError("Checkpoint has no recorded training seed; specify --seed explicitly")
        o = argparse.Namespace(**vars(o))
        o.seed = train_seed
    output = run if run is not None else new_run_path(o)
    evaluation = output / "evaluation" / timestamp()
    splits = ["seen", "unseen"] if o.split == "both" else [o.split]
    episodes = protocol["checkpoints"] if run else [None]
    jobs = []
    checkpoints = []
    job_labels = {}
    for ep in episodes:
        checkpoint = (run / "checkpoints" / f"td3_ep{ep:05d}.pt") if run and template else None
        if run and not template:
            checkpoint = run / "checkpoints" / f"residual_ep{ep:05d}.pt"
        if not run:
            checkpoint = Path(local_path("SIGHT_RLT_RL_CHECKPOINT"))
        if not o.dry_run and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        checkpoints.append(str(checkpoint))
        for split in splits:
            for flow in protocol["flow_seeds"]:
                dest = evaluation / (f"ep{ep}" if ep else "checkpoint") / split / f"flow{flow}"
                if template is not None:
                    raw = dict(template, checkpoint=str(checkpoint), out_dir=str(dest))
                    values = resolve(raw)
                    if run:
                        trained = read(run / "args.json")
                        # Restore shared train/eval settings from the actual saved run.
                        for key in values.keys() & trained.keys():
                            if key not in {"out_dir", "seed", "seed_torch", "num_episodes", "save_video_every_n_episodes", "save_success_videos", "save_failure_videos", "save_step_metrics", "policy_noise_seed"}:
                                values[key] = trained[key]
                        mapping = {"td3_activation_mode": "handoff_mode", "max_td3_steps_after_handoff": "max_rl_steps_after_handoff"}
                        for key in values:
                            if key.startswith("td3_"):
                                source = "handoff_" + key[4:]
                                if source in trained:
                                    mapping[key] = source
                        mapping["td3_handoff_distance_threshold"] = "handoff_distance_threshold"
                        for key, source in mapping.items():
                            if source in trained:
                                values[key] = trained[source]
                        if not trained.get("handoff_enabled", True):
                            values["td3_activation_mode"] = "immediate"
                    values.update(seed=protocol["reset_seeds"][split], seed_torch=flow, num_episodes=protocol["episodes"], episode_keyed_torch_seed=True)
                    command = module_command("scripts.rlt.eval_td3_maniskill", values)
                else:
                    command = [sys.executable, "-B", "-m", "scripts.evaluate_baseline", "--method", method, "--checkpoint", str(checkpoint), "--output", str(dest), "--episodes", str(protocol["episodes"]), "--seed", str(protocol["reset_seeds"][split]), "--flow", str(flow), "--base", local_path("SIGHT_RLT_BASE_DIR")]
                jobs.append((command, dest))
                match = re.search(r"(?:td3|residual|rl)_ep(\d+)\.pt$", checkpoint.name)
                checkpoint_label = f"ep{ep}" if ep is not None else (f"ep{int(match[1])}" if match else checkpoint.stem)
                job_labels[dest] = (checkpoint_label, split, flow)

    scores = {}
    video_dirs = set()
    method_name = {"sight": "Sight-RLT", "rlt": "RLT", "pd": "PD", "pld": "PLD"}[method]
    label = f"{o.task.capitalize()} / {method_name}"
    expected_flows = set(protocol["flow_seeds"])

    def show_result(dest, result):
        path, successes, count, rate = result
        checkpoint_label, split, flow = job_labels[dest]
        print(f"{label} / {checkpoint_label} / {split} / flow {flow}: "
              f"{successes}/{count}, success rate {100 * rate:.2f}%", flush=True)
        print(f"  Results: {path.parent}", flush=True)
        video_dirs.update(p for p in path.parent.rglob("videos") if p.is_dir())
        group = scores.setdefault((checkpoint_label, split), {})
        group[flow] = rate
        if group.keys() == expected_flows:
            flows = ", ".join(map(str, protocol["flow_seeds"]))
            print(f"{label} / {checkpoint_label} / {split}: "
                  f"mean over flows {flows} = {100 * statistics.mean(group.values()):.2f}%", flush=True)

    if not o.dry_run:
        evaluation.mkdir(parents=True, exist_ok=False)
        if run is None:
            record_run(output, o, "eval", checkpoint)
        (evaluation / "evaluation.json").write_text(json.dumps(dict(
            task=o.task, method=o.method, train_seed=train_seed,
            training_run=str(run) if run is not None else None, checkpoints=checkpoints,
            splits=splits, protocol=protocol,
        ), indent=2) + "\n")
    print(f"Run directory: {output}", flush=True)
    run_evaluation_jobs(jobs, workers, o.dry_run, on_result=show_result)
    if not o.dry_run:
        if run is not None:
            for split in splits:
                groups = [scores.get((f"ep{ep}", split), {}) for ep in episodes]
                if all(group.keys() == expected_flows for group in groups):
                    mean = statistics.mean(statistics.mean(group.values()) for group in groups)
                    print(f"{label} / {split}: single-training-seed mean "
                          f"({len(episodes)} checkpoints × {len(expected_flows)} flows) = {100 * mean:.2f}%", flush=True)
        print(f"Evaluation finished. Results: {evaluation}", flush=True)
        if video_dirs:
            print("Saved video directories:", flush=True)
            for directory in sorted(video_dirs):
                print(f"  {directory}", flush=True)
        else:
            print("No saved video directories found in this evaluation's results.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["train", "eval", "eval-run", "extract", "train-readout", "train-sft", "collect", "config"])
    p.add_argument("--task", choices=["peg", "kit", "lift", "charger"], required=True)
    p.add_argument("--method", choices=["rlt", "sight", "pd", "pld"], default="sight")
    p.add_argument("--seed", type=int, help="Training seed (training default: 0); evaluation reads recorded identity when available")
    p.add_argument("--split", choices=["seen", "unseen", "both"], default="both")
    p.add_argument("--run-dir", type=Path, help="Explicit training run for eval-run; otherwise find it by task/method/seed")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--eval-workers", type=int, help="Concurrent evaluation processes (default: configs/evaluation.json)")
    p.add_argument("--dry-run", action="store_true")
    o = p.parse_args()
    if o.seed is None and o.stage not in ("eval", "eval-run"):
        o.seed = 0
    if o.seed is not None and o.seed < 0:
        p.error("--seed must be nonnegative")
    if o.gpus < 1:
        p.error("--gpus must be positive")
    if o.eval_workers is not None and o.eval_workers < 1:
        p.error("--eval-workers must be positive")
    if o.stage == "config":
        group = "rl" if o.method in ("rlt", "sight") else "baselines"
        print(json.dumps(read_recipe(group, o.task, o.method), indent=2))
        return
    if o.stage in ("eval", "eval-run"):
        if o.stage == "eval" and o.run_dir is not None:
            p.error("Use eval-run with --run-dir")
        run = None
        if o.stage == "eval-run":
            try:
                run = find_training_run(o)
            except (OSError, ValueError, TypeError) as exc:
                p.error(str(exc))
            print(f"Selected training run: {run}", flush=True)
        evaluate(o, run)
        return
    output = Path(local_path("SIGHT_RLT_OUTPUT_DIR"))
    if o.stage == "train":
        output = new_run_path(o)
        if output.exists():
            raise FileExistsError(f"Run directory already exists: {output}")
        print(f"Run directory: {output}", flush=True)
        if o.method in ("rlt", "sight"):
            values = resolve(read_recipe("rl", o.task, o.method))
            values["seed_torch"] = o.seed
            values["out_dir"] = str(output)
            values["exact_run_dir"] = True
            execute("scripts.rlt.train_online_td3_maniskill", values, o.dry_run)
            if not o.dry_run:
                record_run(output, o, "train")
                evaluate(o, output)
        else:
            package = "policy_decorator" if o.method == "pd" else "pld"
            scope = "global" if o.task == "peg" or (o.task == "lift" and o.method == "pld") else "common_gate"
            command = [sys.executable, "-B", "-m", f"baselines.{package}.run", "train", "--task-config", str(ROOT / f"configs/baselines/{o.task}_{o.method}_task.json"), "--method-config", str(ROOT / f"configs/baselines/{o.task}_{o.method}.json"), "--base-policy-dir", local_path("SIGHT_RLT_BASE_DIR"), "--scope", scope, "--seed", str(o.seed), "--output-dir", str(output)]
            if o.dry_run:
                print(json.dumps({"command": command}, indent=2))
            else:
                subprocess.run(command, cwd=ROOT, env=runtime_env(), check=True)
                record_run(output, o, "train")
                evaluate(o, output)
        return
    if o.stage == "train-readout":
        if o.method not in ("rlt", "sight"):
            p.error("train-readout uses --method rlt or sight")
        values = resolve(read(ROOT / f"configs/readout/{o.task}_{o.method}.json"))
        # The published readout recipes use global batch 256 on 16 ranks.
        if 256 % (o.gpus * values["micro_batch_size"]):
            p.error("GPU count and micro batch must divide global batch 256")
        values["gradient_accumulation_steps"] = 256 // (o.gpus * values["micro_batch_size"])
        values["seed"] = o.seed
        execute("scripts.rlt.train_rlt_token_distributed", values, o.dry_run, o.gpus)
        return
    if o.stage == "extract":
        task = read(ROOT / f"configs/tasks/{o.task}.json")
        data = Path(local_path("SIGHT_RLT_DATASET_DIR"))
        manifest_name = "ravens_collection_manifest.jsonl" if o.task == "kit" else "recovery_manifest.jsonl"
        manifest = data / "meta" / manifest_name
        if not manifest.is_file():
            manifest = output / "extraction_groups.jsonl"
            if not o.dry_run:
                rows = [json.loads(line) for line in (data / "meta/episodes.jsonl").read_text().splitlines()]
                if o.task != "lift" or len(rows) != 100:
                    raise ValueError(f"{manifest_name} with env_seed groups is required")
                output.mkdir(parents=True, exist_ok=True)
                manifest.write_text("".join(json.dumps({"episode_index": row["episode_index"], "env_seed": 7 + row["episode_index"]}) + "\n" for row in rows))
        values = dict(base_policy_config=task["base_config"], base_policy_dir=local_path("SIGHT_RLT_BASE_DIR"), source="demo", lerobot_root=str(data), lerobot_repo_id=task["dataset"], demo_group_manifest=str(manifest), max_demo_episodes=400 if o.task != "lift" else 100, demo_samples_per_episode=0, max_total_samples=0, drop_language=False, feature_source="hidden", state_mode="joint", task_description=task["prompt"], env_id=task["env_id"], seed_torch=o.seed, out_dir=str(output / "hidden"))
        execute("scripts.rlt.extract_fullprefix_dataset_maniskill", values, o.dry_run)
        execute("scripts.rlt.build_action_chunk_sidecar", dict(feature_data_dir=str(output / "hidden"), lerobot_data_dir=str(data), out_dir=str(output / "actions"), horizon=10, action_dim=8), o.dry_run)
        return
    if o.stage in ("collect", "train-sft"):
        command = [sys.executable, "-B", "-m", "scripts.sft", o.stage, "--task", o.task, "--gpus", str(o.gpus)]
        if o.dry_run:
            command.append("--dry-run")
        subprocess.run(command, cwd=ROOT, env=runtime_env(), check=True)


if __name__ == "__main__":
    main()
