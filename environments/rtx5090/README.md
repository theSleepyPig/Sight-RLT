# RTX 5090 environment

[All environments](../README.md)

This environment runs online RL, evaluation, simulation data collection, and feature extraction on RTX 5090. Use the task Bases and AE/readouts from [Hugging Face](https://huggingface.co/xuanzhu07/Sight-RLT).

| Component | Version |
| --- | --- |
| Python | 3.11 (recorded: 3.11.15) |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| Transformers | 4.53.2 |
| JAX / JAXlib / Flax | 0.5.3 / 0.5.3 / 0.10.2 |
| NumPy | 1.26.4 |
| Gymnasium | 0.29.1 |
| SAPIEN | 3.0.3 |
| ManiSkill | Source included in `third_party/ManiSkill` |

Use an NVIDIA driver compatible with CUDA 12.8 and Vulkan rendering support for SAPIEN. Run these commands from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python scripts/apply_transformers_patch.py
```

Dependencies are shared with the root [`requirements.txt`](../../requirements.txt) and [`pyproject.toml`](../../pyproject.toml). The installed framework versions are recorded in [`recorded-versions.json`](recorded-versions.json).

Select one GPU per run and start with two evaluation workers:

```bash
export CUDA_VISIBLE_DEVICES=0
```

Follow [Quick Start](../../README.md#quick-start) to evaluate a downloaded checkpoint, or [Online Reinforcement Learning](../../README.md#online-rl-training) to train. Evaluation defaults to two workers (`--eval-workers 2`); the launcher groups runs by task, method, seed, and timestamp under `SIGHT_RLT_OUTPUT_DIR`. Training runs evaluation automatically.
