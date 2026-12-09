# Results & task previews

[Back to the main README](../../README.md) · [Paper](https://arxiv.org/abs/2612.07033) · [Interactive demos](https://thesleepypig.github.io/Sight-RLT-web/#simulation) · [Findings](findings.md)

## Task previews

<table>
  <tr>
    <td align="center" width="25%"><a href="https://thesleepypig.github.io/Sight-RLT-web/#simulation"><img src="media/peg.webp" width="200" alt="Sight-RLT peg insertion preview"></a><br><b>Peg</b><br>Horizontal peg insertion</td>
    <td align="center" width="25%"><a href="https://thesleepypig.github.io/Sight-RLT-web/#simulation"><img src="media/kit.webp" width="200" alt="Sight-RLT shape insertion preview"></a><br><b>Kit</b><br>Shape insertion</td>
    <td align="center" width="25%"><a href="https://thesleepypig.github.io/Sight-RLT-web/#simulation"><img src="media/lift.webp" width="200" alt="Sight-RLT stable placement preview"></a><br><b>Lift</b><br>Stable placement</td>
    <td align="center" width="25%"><a href="https://thesleepypig.github.io/Sight-RLT-web/#simulation"><img src="media/charger.webp" width="200" alt="Sight-RLT charger insertion preview"></a><br><b>Charger</b><br>Two-pin plug insertion</td>
  </tr>
</table>

Click a preview to watch the rollouts on our project page.

## Paper results

Success rates (%) from Table 12. Online RL results are mean ± standard deviation across five training seeds. Bold marks the highest mean in each column.

### Seen initializations

| Method | Peg | Kit | Lift | Charger | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| π₀.₅ | 29.00 | 40.00 | 64.67 | 31.67 | 41.33 |
| PD | 34.52 ± 0.93 | 39.42 ± 2.50 | 64.83 ± 3.65 | 33.17 ± 1.60 | 42.98 ± 1.13 |
| PLD | 35.60 ± 3.08 | 39.83 ± 3.17 | **70.35 ± 3.54** | 37.15 ± 1.83 | 45.73 ± 1.26 |
| RLT | 33.62 ± 3.30 | 37.72 ± 6.97 | 63.30 ± 1.12 | 67.63 ± 8.45 | 50.57 ± 3.94 |
| Sight-RLT | **50.90 ± 4.20** | **53.95 ± 3.34** | 68.20 ± 5.24 | **74.30 ± 2.68** | **61.84 ± 2.59** |

### Unseen initializations

| Method | Peg | Kit | Lift | Charger | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| π₀.₅ | 6.00 | 29.33 | 32.67 | 21.33 | 22.33 |
| PD | 7.55 ± 0.35 | 28.60 ± 1.32 | 38.08 ± 0.81 | 20.70 ± 1.16 | 23.73 ± 0.71 |
| PLD | 7.72 ± 0.97 | 29.28 ± 2.55 | 41.58 ± 2.04 | 22.82 ± 1.50 | 25.35 ± 0.62 |
| RLT | 8.87 ± 0.78 | 28.40 ± 5.30 | 40.43 ± 2.06 | 50.20 ± 6.96 | 31.98 ± 2.62 |
| Sight-RLT | **13.43 ± 1.38** | **40.22 ± 2.60** | **52.40 ± 3.24** | **56.02 ± 1.56** | **40.52 ± 1.43** |

Table values are stored in [paper_results.json](paper_results.json). Means match [the project page data](https://thesleepypig.github.io/Sight-RLT-web/data/results.json); standard deviations follow the paper table. Preview images reuse the project's simulation video posters.

Following [openpi-RLT](https://github.com/Yyshadow/openpi-RLT), Sight-RLT uses an action-increment matching regularizer. In matched comparisons, enabling the same regularizer in RLT reduced average seen-task success from 50.57% to 43.03%, so we keep this term disabled for RLT.

## Evaluation protocol

For each task and learned method (RLT, Sight-RLT, PD, and PLD), we evaluate the full grid below, separately for seen and unseen initializations:

| Setting | Values |
| --- | --- |
| Training seeds | **0, 1, 2, 3, 4** |
| Checkpoint episodes | **440, 460, 480, 500** |
| Evaluation flow seeds | **0, 1, 2** |
| Episodes per checkpoint and flow seed | **100 per split** |
| Environment reset seeds | Seen: **7–106**; unseen: **1007–1106** |

Average the **12 success rates** (4 checkpoints × 3 flow seeds) within each training seed, then average the **five training-seed scores**. This gives **6,000 evaluation episodes per task, method, and split**. Overall is the mean of the four task scores. The frozen Base uses the three flow seeds without RL training seeds or checkpoints.

Evaluation settings are in [`configs/evaluation.json`](../../configs/evaluation.json). After all four checkpoints finish, the terminal shows the single-training-seed mean for each split.

## Summarize results

Use the evaluation-batch directory printed at completion (one timestamped batch per training run):

```bash
python scripts/summarize_results.py \
  --input "/path/to/runs/peg/sight/seed0/<run-timestamp>/evaluation/<eval-timestamp>" \
  --task peg --method sight --train-seed 0 \
  --output /path/to/new/result-tables
```

Task, method, and training seed are read from `evaluation.json` / `run.json` when available; the corresponding command-line arguments can be omitted. Explicit values must agree with the records. For older results without identity records, supply `--task`, `--method`, and `--train-seed`. Evaluation flow seeds and reset seeds are read from the saved summaries. The script supports RLT, Sight-RLT, PD, and PLD outputs from the release evaluation commands.

| Output | Contents |
| --- | --- |
| `cells.csv` | Success counts and rates for each checkpoint, flow, and split, with source paths |
| `seeds.csv` | Four-checkpoint × three-flow averages for each training seed; missing cells listed |
| `summary.csv` / `summary.md` | Mean and sample SD across complete training seeds, grouped by task, method, and split |

Incomplete seeds remain in the detailed files and are excluded from aggregate scores. A single complete training seed has a mean but no SD. For direct single-checkpoint evaluation, add `--checkpoint-episode 500` (or the corresponding episode); its cell scores are exported without a four-checkpoint average.

<details>
<summary>Combine multiple training seeds or methods</summary>

Create an `evaluations.json` manifest, with one entry per evaluated training run:

```json
[
  {"root": "/path/to/runs/peg/sight/seed0/<run-timestamp>/evaluation/<eval-timestamp>", "task": "peg", "method": "sight", "train_seed": 0},
  {"root": "/path/to/runs/peg/sight/seed1/<run-timestamp>/evaluation/<eval-timestamp>", "task": "peg", "method": "sight", "train_seed": 1},
  {"root": "/path/to/runs/peg/sight/seed2/<run-timestamp>/evaluation/<eval-timestamp>", "task": "peg", "method": "sight", "train_seed": 2},
  {"root": "/path/to/runs/peg/sight/seed3/<run-timestamp>/evaluation/<eval-timestamp>", "task": "peg", "method": "sight", "train_seed": 3},
  {"root": "/path/to/runs/peg/sight/seed4/<run-timestamp>/evaluation/<eval-timestamp>", "task": "peg", "method": "sight", "train_seed": 4}
]
```

```bash
python scripts/summarize_results.py --manifest evaluations.json \
  --output /path/to/new/combined-tables
```

Relative roots are resolved against the manifest directory. List the runs you intend to compare; duplicate checkpoint/flow cells are rejected. To match the paper table, include all five training seeds for each method and task.

Check that each task/method/split has five complete training seeds, each with all 12 checkpoint/flow cells. The summary script can also aggregate fewer complete seeds for intermediate checks; those summaries cover only part of the paper-table protocol.

</details>
