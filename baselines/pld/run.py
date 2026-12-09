"""Isolated PLD specialist: Peg preflight, stage smoke, training and paired evaluation."""

from __future__ import annotations

import argparse
from datetime import UTC
from datetime import datetime
import json
from pathlib import Path

from baselines.pld.experiment import resolve_plan
from baselines.pld.experiment import run_experiment
from baselines.pld.visual_adapter import inspect_encoder
from baselines.policy_decorator.task import inspect_task
from baselines.policy_decorator.task import load_task_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "smoke", "train", "eval"), nargs="?", default="preflight")
    parser.add_argument("--task-config", type=Path)
    parser.add_argument("--method-config", type=Path)
    parser.add_argument("--base-policy-dir", type=Path, help="Relocate the same frozen Base weights")
    parser.add_argument("--encoder-checkpoint", type=Path, help="Relocate the same frozen ResNet10 weights")
    parser.add_argument("--scope", choices=("common_gate", "global"), default="common_gate")
    parser.add_argument("--seed", type=int, default=None, help="Learner/Base-flow seed; task reset seeds stay fixed")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--eval-seed", type=int, default=None)
    parser.add_argument("--eval-flow-seed", type=int, default=None)
    parser.add_argument("--flow-seed-mode", choices=("sequential_v1", "benchmark_v1"), default="sequential_v1")
    options = parser.parse_args(argv)
    if options.mode == "eval":
        from baselines.pld.evaluation import evaluate_checkpoint
        from baselines.pld.evaluation import read_checkpoint

        if options.checkpoint is None:
            parser.error("eval requires --checkpoint")
        if options.dry_run:
            print(json.dumps(read_checkpoint(options.checkpoint)[3], indent=2))
            return
        if options.output_dir is None:
            parser.error("eval requires a new --output-dir")
        result = evaluate_checkpoint(
            options.checkpoint,
            output_dir=options.output_dir,
            episodes=10 if options.eval_episodes is None else options.eval_episodes,
            seed=1007 if options.eval_seed is None else options.eval_seed,
            flow_seed=0 if options.eval_flow_seed is None else options.eval_flow_seed,
            flow_seed_mode=options.flow_seed_mode,
            device=options.device,
            base_policy_dir=options.base_policy_dir,
            encoder_checkpoint=options.encoder_checkpoint,
        )
        print(json.dumps(result, indent=2))
        return
    if options.checkpoint is not None:
        parser.error("--checkpoint is only valid for eval; exact training resumption is unsupported")
    if options.flow_seed_mode != "sequential_v1":
        parser.error("--flow-seed-mode is only valid for standalone eval")
    if options.task_config is None or options.method_config is None:
        parser.error("Specify --task-config and --method-config from configs/baselines, or use scripts/run.py")
    preset = options.method_config
    plan = json.loads(preset.expanduser().read_text())
    if options.encoder_checkpoint is not None:
        plan.setdefault("representation", {})["encoder_checkpoint"] = str(
            options.encoder_checkpoint.expanduser().resolve()
        )
    if options.seed is not None:
        plan.setdefault("pipeline", {})["seed"] = options.seed
    if options.eval_episodes is not None:
        plan.setdefault("pipeline", {})["eval_episodes"] = options.eval_episodes
    if options.eval_seed is not None:
        plan.setdefault("pipeline", {})["eval_seed"] = options.eval_seed
    if options.eval_flow_seed is not None:
        plan.setdefault("pipeline", {})["eval_flow_seed"] = options.eval_flow_seed
    spec = load_task_config(options.task_config, base_policy_dir=options.base_policy_dir, rollout_scope=options.scope)
    preview = resolve_plan(spec, plan, state_dim=1)
    assets = inspect_task(spec, check_runtime=True)
    assets["pld_encoder"] = inspect_encoder(preview["representation"])
    preview["learner"]["state_dim"] = "inferred from frozen ResNet10 plus proprio at model probe"
    if options.mode == "preflight" or options.dry_run:
        print(json.dumps({"task_preflight": assets, "resolved_plan": preview}, indent=2))
        return
    if options.mode == "smoke" and preview["pipeline"]["eval_episodes"] <= 0:
        parser.error("smoke requires paired evaluation; --eval-episodes must be positive")
    output = options.output_dir
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
        family = "centeredpeg" if spec.values["env_id"] == "PegInsertionSideCentered3mm-v1" else assets["task_id"]
        output = (
            Path(__file__).resolve().parents[2]
            / "data"
            / "baselines"
            / "pld"
            / (f"{family}_pld_v1_{options.mode}_{options.scope}_seed{preview['pipeline']['seed']}_{stamp}")
        )
    output = output.expanduser().resolve()
    summary = run_experiment(spec, plan, output_dir=output, device=options.device, asset_preflight=assets)
    print(
        json.dumps(
            {
                "output_dir": str(output),
                **{k: v for k, v in summary.items() if k not in ("records", "smoke_evaluation")},
            },
            indent=2,
        )
    )
    # An incomplete successful-collection/warmup run is useful evidence, but
    # cannot be mistaken for an end-to-end specialist smoke just because exit=0.
    if summary.get("status") != "trained":
        raise SystemExit(2)
    if options.mode == "smoke":
        evaluation = summary.get("smoke_evaluation", {})
        if not evaluation.get("paired") or evaluation.get("skipped"):
            raise SystemExit(2)


if __name__ == "__main__":
    main()
