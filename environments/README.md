# Environments

## Hardware recipes

- [x] [RTX 5090](rtx5090/README.md): online RL and evaluation.
- [x] [RTX 4090](rtx4090/README.md): online RL and evaluation.
- [x] [PPU](ppu/README.md): Base SFT and AE/readout training on 16 devices.
- [ ] RTX PRO 6000: Base SFT and AE/readout training.

Checked items link to the available environment guides. We'll add the remaining recipes as they are ready.

## Configuration index

| Stage | Hardware | Configuration |
| --- | --- | --- |
| Base SFT | 16 × PPU | [`configs/sft`](../configs/sft) and matching entries in [`src/openpi/training/config.py`](../src/openpi/training/config.py) |
| AE / readout | 16 × PPU | [`configs/readout`](../configs/readout) |
| Online RL | RTX 5090 / RTX 4090 | [`configs/rl`](../configs/rl), [`configs/baselines`](../configs/baselines) |
| Evaluation | RTX 5090 / RTX 4090 | [`configs/eval`](../configs/eval), [`configs/evaluation.json`](../configs/evaluation.json) |

After installation, follow the [Quick Start](../README.md#quick-start) or [training instructions](../README.md#online-rl-training).
