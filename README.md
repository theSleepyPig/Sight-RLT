# Sight-RLT: Control-Oriented RL Tokens from Vision-Language-Action Models

[![Project Page & Demos](https://img.shields.io/badge/Project_Page_%26_Demos-2563EB?style=for-the-badge)](https://thesleepypig.github.io/Sight-RLT-web/)
[![Paper](https://img.shields.io/badge/arXiv-2612.07033-B31B1B?style=for-the-badge)](https://arxiv.org/abs/2612.07033)

> 👀 **Sight into Control. Sight into the Pipeline. Sight into Comparisons.**
>
> **An end-to-end open-source RLT pipeline for training, evaluation, and controlled comparisons across multiple fine-manipulation tasks in simulation.** We provide datasets, pretrained checkpoints, and training recipes to help you reproduce the results and try your own ideas.

Sight-RLT turns frozen VLA features into compact readouts for lightweight online reinforcement learning. It combines hidden pooling and action-supervised attention (Action-Q), then brings these readouts together through context-conditioned late fusion in the actor and critics. We evaluate Sight-RLT on fine manipulation tasks in simulation and on real robots.

<p align="center">
  <a href="https://thesleepypig.github.io/Sight-RLT-web/">
    <img src="docs/media/architecture.webp" alt="Sight-RLT architecture: frozen VLA features feed hidden pooling and Action-Q readouts, followed by context-conditioned fusion in the actor and twin critics." width="100%">
  </a>
  <br>
  <em>Sight-RLT combines hidden pooling and Action-Q readouts for online control. Click the figure for demos.</em>
</p>

**ManiSkill-Fine** includes four tasks—**Peg, Kit, Lift, and Charger**—with implementations of **RLT, Sight-RLT, Policy Decorator, and the PLD residual specialist**. Methods share the same Base for each task, online task settings, and evaluation protocol, giving you a controlled setting to test and compare new ideas in simulation before adapting them to real robots.

[Main results & task previews](docs/results/README.md)

## 📰 News

- **2026-12-09:** Our [code](https://github.com/theSleepyPig/Sight-RLT), [pretrained checkpoints](https://huggingface.co/xuanzhu07/Sight-RLT), and [demonstration datasets](https://huggingface.co/datasets/xuanzhu07/ManiSkill-Fine) are now available!
- **2026-12-07:** Our [paper](https://arxiv.org/abs/2612.07033) is available on arXiv!
- **2026-12-03:** Our [project page](https://thesleepypig.github.io/Sight-RLT-web/) is live—check out the demos!

[Installation](#installation) · [Quick Start](#quick-start) · [Training](#online-rl-training) · [Evaluation](#evaluation)

<a id="installation"></a>

## 1️⃣ Installation

Follow the [RTX 5090 environment guide](environments/rtx5090/README.md) for **online RL and evaluation**, or the [PPU guide](environments/ppu/README.md) for **Base SFT and AE/readout training**. See [Environments](environments/README.md) for the hardware roadmap.

PPU training uses a PPU-adapted build of PyTorch. Without PPU hardware, you can use our PPU-trained checkpoints directly for online RL and evaluation on NVIDIA GPUs, or ask an AI coding assistant to help adapt the training environment to your hardware—we have successfully used this approach ourselves.

<a id="quick-start"></a>

## 2️⃣ Quick Start

Use the pretrained checkpoints to run your first **Peg + Sight-RLT** evaluation.

🤗 **[Download checkpoints](https://huggingface.co/xuanzhu07/Sight-RLT)** — task Bases, AE/readouts, and trained RL policies for [Peg](https://huggingface.co/xuanzhu07/Sight-RLT/tree/main/peg), [Kit](https://huggingface.co/xuanzhu07/Sight-RLT/tree/main/kit), [Lift](https://huggingface.co/xuanzhu07/Sight-RLT/tree/main/lift), and [Charger](https://huggingface.co/xuanzhu07/Sight-RLT/tree/main/charger).

Choose a local checkpoint directory, then download **Peg + Sight-RLT**, including one RL checkpoint for evaluation:

```bash
export SIGHT_RLT_CHECKPOINT_DIR="/path/to/checkpoints"
python scripts/download_resources.py --repo xuanzhu07/Sight-RLT \
  --revision fc99a1080912fc0f73b604a68a8fecfb2e15343d \
  --destination "$SIGHT_RLT_CHECKPOINT_DIR" \
  --include "README.md" "LICENSE*" "NOTICE.txt" "peg/base/*" \
    "peg/sight/readout.pt" "peg/sight/seed0/rl_ep00500.pt"
```

Set the downloaded paths and an output root in the same shell:

```bash
export SIGHT_RLT_BASE_DIR="$SIGHT_RLT_CHECKPOINT_DIR/peg/base"
export SIGHT_RLT_READOUT="$SIGHT_RLT_CHECKPOINT_DIR/peg/sight/readout.pt"
export SIGHT_RLT_RL_CHECKPOINT="$SIGHT_RLT_CHECKPOINT_DIR/peg/sight/seed0/rl_ep00500.pt"
export SIGHT_RLT_OUTPUT_DIR="/path/to/runs"
python scripts/run.py eval --task peg --method sight --seed 0 --split both --eval-workers 2
```

Choose `--split seen|unseen|both`. The terminal shows each flow's success rate and their mean for each checkpoint, separately for seen and unseen splits. Results and saved video directories are listed when evaluation finishes. Outputs are grouped under `$SIGHT_RLT_OUTPUT_DIR/peg/sight/seed0/<timestamp>/`. Standalone `eval` reads the training seed from local run records or the published `seedN/` checkpoint path. Use `--seed` for checkpoints without a recorded seed; conflicting labels are rejected. Evaluation flow seeds follow the configured protocol.

This example evaluates **training seed 0, checkpoint 500**. Its results are under `evaluation/<eval-timestamp>/checkpoint/` inside the run directory. For the full paper-table protocol, see [Paper Results](#paper-results).

<details>
<summary>Export evaluation results</summary>

Use the evaluation directory printed at completion:

```bash
export SIGHT_RLT_EVAL_DIR="/path/to/runs/peg/sight/seed0/<run-timestamp>/evaluation/<eval-timestamp>"
python scripts/summarize_results.py \
  --input "$SIGHT_RLT_EVAL_DIR" \
  --task peg --method sight --train-seed 0 --checkpoint-episode 500 \
  --output "$SIGHT_RLT_EVAL_DIR/result-tables"
```

For this single-checkpoint evaluation, the per-flow scores are in `cells.csv`. Paper-table averages require all four checkpoints; see [Summarize results](docs/results/README.md#summarize-results).

</details>

🤗 **[Demonstration datasets](https://huggingface.co/datasets/xuanzhu07/ManiSkill-Fine)** — 1,300 episodes across four tasks (about 65.5 GiB). For AE/readout training or Base fine-tuning, download the matching task below.

<details>
<summary>Download demonstrations</summary>

```bash
export SIGHT_RLT_DATASET_ROOT="/path/to/datasets"
export SIGHT_RLT_DATASET_DIR="$SIGHT_RLT_DATASET_ROOT/peg/maniskill_peginsertionside_centered3mm_joint_recovery100x4"
python scripts/download_resources.py --repo xuanzhu07/ManiSkill-Fine --repo-type dataset \
  --revision 3fa849f4495105a8d93934ec4427621ac0a09f7a \
  --destination "$SIGHT_RLT_DATASET_ROOT" \
  --include "README.md" "LICENSE*" "NOTICE*" "peg/*"
```

Replace `peg/*` with `kit/*`, `lift/*`, or `charger/*` for another task; omit `--include` to download all four. Point `SIGHT_RLT_DATASET_DIR` to the task's LeRobot directory containing `data/` and `meta/`.

</details>

<details>
<summary>Other tasks and methods</summary>

Choose `peg`, `kit`, `lift`, or `charger`. Online training uses the following resources:

| Method | Argument | Resources |
| --- | --- | --- |
| Sight-RLT | `sight` | Task Base + Action-Q readout |
| RLT | `rlt` | Task Base + reconstruction AE |
| Policy Decorator | `pd` | Task Base |
| PLD residual specialist | `pld` | Task Base |

Each Base contains `model.safetensors`, `metadata.pt`, and `assets/<dataset>/norm_stats.json`. For evaluation, also download the matching RL checkpoint.

Change the task/method paths in `--include` to download other checkpoints; omit `--include` for all weights.

</details>

<details>
<summary>Configuration and paths</summary>

| Configuration | Location |
| --- | --- |
| Task information, online defaults, and Base normalization hashes | [`configs/tasks`](configs/tasks) |
| RLT / Sight-RLT online training | [`configs/rl`](configs/rl) |
| PD / PLD online training | [`configs/baselines`](configs/baselines) |
| Evaluation recipes and protocol | [`configs/eval`](configs/eval), [`configs/evaluation.json`](configs/evaluation.json) |
| AE/readout training | [`configs/readout`](configs/readout) |
| Base fine-tuning | [`configs/sft`](configs/sft) |
| Model resource identities | [`configs/resources.json`](configs/resources.json) |

| Environment variable | Resource |
| --- | --- |
| `SIGHT_RLT_CHECKPOINT_DIR` / `SIGHT_RLT_DATASET_ROOT` | Download directories used in the examples |
| `SIGHT_RLT_BASE_DIR` | Task-specific VLA Base directory |
| `SIGHT_RLT_READOUT` | Task- and method-specific AE/readout checkpoint |
| `SIGHT_RLT_RL_CHECKPOINT` | Online RL checkpoint for evaluation |
| `SIGHT_RLT_OUTPUT_DIR` | Root for online RL/evaluation runs; output directory for other stages |
| `SIGHT_RLT_DATASET_DIR` | LeRobot dataset directory |
| `SIGHT_RLT_FEATURE_DIR` | Extracted hidden features |
| `SIGHT_RLT_ACTION_DIR` | Aligned action chunks |
| `SIGHT_RLT_INIT_DIR` | Initial pi0.5 PyTorch model for Base fine-tuning |

</details>

<a id="online-rl-training"></a>

## 3️⃣ Online Reinforcement Learning

In your terminal, replace the paths below with your downloaded Base and readout, and choose an output root shared by your runs. Run these exports and the training command in the same shell:

```bash
export SIGHT_RLT_BASE_DIR="/path/to/checkpoints/peg/base"
export SIGHT_RLT_READOUT="/path/to/checkpoints/peg/sight/readout.pt"
export SIGHT_RLT_OUTPUT_DIR="/path/to/runs"
```

Local paths are set through these environment variables. Training parameters are in [`configs/rl/peg_sight.json`](configs/rl/peg_sight.json); its `${SIGHT_RLT_...}` placeholders are filled by the launcher.

Check the config and preview the command:

```bash
python scripts/run.py config --task peg --method sight
python scripts/run.py train --task peg --method sight --seed 0 --eval-workers 2 --dry-run
```

Train:

```bash
python scripts/run.py train --task peg --method sight --seed 0 --eval-workers 2
```

Training saves the four evaluation checkpoints (episodes **440 / 460 / 480 / 500**), then runs evaluation automatically.

Evaluation uses two workers by default; adjust with `--eval-workers`. Each job writes a `worker.log` in its evaluation output directory.

<details>
<summary>Output structure</summary>

All four methods use this layout:

```text
$SIGHT_RLT_OUTPUT_DIR/<task>/<method>/seed<N>/<run-timestamp>/
├── run.json
├── checkpoints/
├── ... training logs and metrics
└── evaluation/<eval-timestamp>/
    ├── evaluation.json
    ├── ep440/<seen|unseen>/flow<0|1|2>/
    ├── ep460/...
    ├── ep480/...
    └── ep500/...
```

The launcher prints the run directory. Each evaluation batch records its checkpoint paths and training-run identity in `evaluation.json`; repeat evaluations get separate timestamps.

</details>

<details>
<summary>RLT, Policy Decorator, and PLD</summary>

RLT uses its own readout:

```bash
export SIGHT_RLT_BASE_DIR="/path/to/checkpoints/peg/base"
export SIGHT_RLT_READOUT="/path/to/checkpoints/peg/rlt/readout.pt"
export SIGHT_RLT_OUTPUT_DIR="/path/to/runs"
python scripts/run.py train --task peg --method rlt --seed 0 --eval-workers 2
```

PD and PLD use the same task Base:

```bash
export SIGHT_RLT_BASE_DIR="/path/to/checkpoints/peg/base"
export SIGHT_RLT_OUTPUT_DIR="/path/to/runs"
python scripts/run.py train --task peg --method pd --seed 0 --eval-workers 2

export SIGHT_RLT_OUTPUT_DIR="/path/to/runs"
python scripts/run.py train --task peg --method pld --seed 0 --eval-workers 2
```

</details>

<a id="evaluation"></a>

## 4️⃣ Evaluation

Training runs evaluation automatically. To evaluate a completed run separately, use the same `SIGHT_RLT_OUTPUT_DIR` as training:

```bash
python scripts/run.py eval-run --task peg --method sight --seed 0 --eval-workers 2
```

The launcher finds the matching training run and prints its path. If multiple runs match, it lists them and asks you to choose one with `--run-dir`; this option also accepts runs stored elsewhere. Evaluation is saved inside the selected run.

<a id="paper-results"></a>

### Paper Results

Repeat for training seeds 0–4, then [combine the results](docs/results/README.md#summarize-results). Results are averaged across checkpoints and flow seeds within each training seed, then across five training seeds. See the [full evaluation protocol](docs/results/README.md#evaluation-protocol) for settings and aggregation details.

<a id="readout-training"></a>

## 5️⃣ AE / Readout Training

Extract features and actions from the task's Base and demonstrations:

```bash
export SIGHT_RLT_BASE_DIR="/path/to/checkpoints/peg/base"
export SIGHT_RLT_DATASET_DIR="/path/to/datasets/peg/maniskill_peginsertionside_centered3mm_joint_recovery100x4"
export SIGHT_RLT_OUTPUT_DIR="/path/to/new/features"
python scripts/run.py extract --task peg
```

Train on [16 PPUs](environments/ppu/README.md#training-layout):

```bash
export SIGHT_RLT_FEATURE_DIR="/path/to/new/features/hidden"
export SIGHT_RLT_ACTION_DIR="/path/to/new/features/actions"
export SIGHT_RLT_OUTPUT_DIR="/path/to/new/readout"
python scripts/run.py train-readout --task peg --method sight --gpus 16
```

Use `--method rlt` for the AE or `sight` for Action-Q. Use the trained checkpoint as `SIGHT_RLT_READOUT` for online RL.

<a id="base-training"></a>

## 6️⃣ Demonstration Collection & Base Fine-Tuning

Use the [demonstrations above](#quick-start) or collect your own on NVIDIA, then fine-tune on [PPU](environments/ppu/README.md#training-layout). The dataset folder name must match [`configs/tasks/<task>.json`](configs/tasks).

<details>
<summary>Download the initialization and fine-tune a Base</summary>

Download the shared π₀.₅ initialization:

```bash
export SIGHT_RLT_CHECKPOINT_DIR="/path/to/checkpoints"
python scripts/download_resources.py --repo xuanzhu07/Sight-RLT \
  --revision fc99a1080912fc0f73b604a68a8fecfb2e15343d \
  --destination "$SIGHT_RLT_CHECKPOINT_DIR" \
  --include "README.md" "LICENSE*" "NOTICE.txt" "shared/pi05_base/*"
```

In the PPU environment, set the paths to the downloaded resources and fine-tune:

```bash
export SIGHT_RLT_CHECKPOINT_DIR="/path/to/checkpoints"
export SIGHT_RLT_INIT_DIR="$SIGHT_RLT_CHECKPOINT_DIR/shared/pi05_base"
export SIGHT_RLT_DATASET_DIR="/path/to/datasets/peg/maniskill_peginsertionside_centered3mm_joint_recovery100x4"
export SIGHT_RLT_OUTPUT_DIR="/path/to/new/base-run"
python scripts/run.py train-sft --task peg --gpus 16
```

</details>

<details>
<summary>Collect your own demonstrations</summary>

Choose a new dataset directory:

```bash
export SIGHT_RLT_DATASET_DIR="/path/to/new/datasets/maniskill_peginsertionside_centered3mm_joint_recovery100x4"
export SIGHT_RLT_OUTPUT_DIR="/path/to/new/collection"
python scripts/run.py collect --task peg
```

</details>

## 7️⃣ Citation

If you find this work helpful, please consider citing us:

```bibtex
@misc{huang2026sightrltcontrolorientedrltokens,
  title={Sight-RLT: Control-Oriented RL Tokens from Vision-Language-Action Models},
  author={Zixuan Huang and Yanxiang Ma and Jianyuan Guo and Jiaqi Liu and Leyang Wang and Jiahang Bai and Ze Chen and Kaixin Liu and Erjin Zhou and Chang Xu},
  year={2026},
  eprint={2612.07033},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.07033},
}
```

## 8️⃣ Acknowledgements

We learned a lot from the open-source robotics community while building this project. In particular, we would like to thank:

- [OpenPI](https://github.com/Physical-Intelligence/openpi) for sharing the VLA models and training code that this repository builds on.
- [RLinf](https://github.com/RLinf/RLinf) and [openpi-RLT](https://github.com/Yyshadow/openpi-RLT) for their open implementations, which gave us useful references and inspiration for our RLT reproduction and online RL pipeline.
- [ManiSkill](https://github.com/haosulab/ManiSkill) for the simulation tools and task infrastructure behind ManiSkill-Fine.

Building on these projects, we compared and adapted parts of their implementations to put together our own training and evaluation code. We appreciate the authors' work and hope this release helps others build on it in turn.

See [Third-party notices](THIRD_PARTY_NOTICES.md) for source attribution and licenses.

> Try it, build on it, and share what you learn. Reproduction results, questions, bug reports, and pull requests are welcome! If you find the project useful, give it a star ⭐.
