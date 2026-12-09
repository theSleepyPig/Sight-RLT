"""Independent PD Peg entry. Run preflight, then smoke, then the learning preset."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import json
from pathlib import Path

from baselines.policy_decorator.experiment import resolve_plan
from baselines.policy_decorator.experiment import run_experiment
from baselines.policy_decorator.task import inspect_task
from baselines.policy_decorator.task import load_task_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "smoke", "train", "eval"), nargs="?", default="preflight")
    parser.add_argument("--task-config", type=Path)
    parser.add_argument("--method-config", type=Path)
    parser.add_argument("--base-policy-dir", type=Path, help="Explicit relocation of the same frozen Base checkpoint")
    parser.add_argument("--scope", choices=("common_gate", "global"), default="common_gate")
    parser.add_argument(
        "--seed", type=int, default=None, help="Learner/Base-flow seed, not the frozen environment-reset sequence"
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--eval-seed", type=int, default=1007)
    parser.add_argument("--eval-flow-seed", type=int, default=0)
    options = parser.parse_args(argv)
    if options.mode == "eval":
        if options.checkpoint is None:
            parser.error("eval requires --checkpoint")
        from baselines.policy_decorator.evaluation import evaluate_checkpoint
        from baselines.policy_decorator.evaluation import read_checkpoint

        if options.dry_run:
            print(json.dumps(read_checkpoint(options.checkpoint)[3], indent=2))
            return
        if options.output_dir is None:
            parser.error("eval requires a new --output-dir")
        result = evaluate_checkpoint(
            options.checkpoint,
            output_dir=options.output_dir,
            episodes=10 if options.eval_episodes is None else options.eval_episodes,
            seed=options.eval_seed,
            flow_seed=options.eval_flow_seed,
            device=options.device,
            base_policy_dir=options.base_policy_dir,
        )
        print(json.dumps(result, indent=2))
        return
    if options.checkpoint is not None:
        parser.error("--checkpoint is only valid for eval; exact training resumption is not implemented")
    if options.task_config is None or options.method_config is None:
        parser.error("Specify --task-config and --method-config from configs/baselines, or use scripts/run.py")
    spec = load_task_config(options.task_config, base_policy_dir=options.base_policy_dir, rollout_scope=options.scope)
    # Real files/config/env registration are checked before expensive inference.
    assets = inspect_task(spec, check_runtime=True)
    task_id = assets["task_id"]
    preset = options.method_config
    plan = json.loads(preset.expanduser().read_text())
    if options.seed is not None:
        plan.setdefault("pipeline", {})["seed"] = options.seed
    if options.eval_episodes is not None:
        plan.setdefault("pipeline", {})["eval_episodes"] = options.eval_episodes
    plan.setdefault("pipeline", {}).update(eval_seed=options.eval_seed, eval_flow_seed=options.eval_flow_seed)
    preview = resolve_plan(spec, plan, state_dim=1)
    preview["learner"]["state_dim"] = "inferred from frozen visual adapter; no model loaded during preflight"
    if options.mode == "preflight" or options.dry_run:
        print(json.dumps({"task_preflight": assets, "resolved_plan": preview}, indent=2))
        return
    output = options.output_dir
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        output = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "baselines"
            / "policy_decorator"
            / (
                f"{task_id.removesuffix('_v1')}_visual_v1_{options.mode}_{options.scope}"
                f"_seed{plan['pipeline']['seed']}_{stamp}"
            )
        )
    output = output.expanduser().resolve()
    summary = run_experiment(spec, plan, output_dir=output, device=options.device, asset_preflight=assets)
    print(
        json.dumps(
            {
                "output_dir": str(output.resolve()),
                **{k: v for k, v in summary.items() if k not in ("records", "smoke_evaluation")},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
