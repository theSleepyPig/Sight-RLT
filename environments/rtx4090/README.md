# RTX 4090 environment

[All environments](../README.md)

We used the RTX 5090 for the online RL and evaluation results reported in the paper. We also support the RTX 4090 with the same [training configurations](../../configs/rl) and [evaluation protocol](../../configs/evaluation.json). Exact scores may vary.

## Installation

Use an NVIDIA driver compatible with CUDA 12.8. SAPIEN requires Vulkan and EGL support, including inside containers.

| Component | Version |
| --- | --- |
| Python | 3.11.15 |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| Transformers | 4.53.2 with the repository patch |
| JAX / JAXlib / Flax | 0.5.3 / 0.5.3 / 0.10.2 |
| NumPy / Gymnasium | 1.26.4 / 0.29.1 |
| SAPIEN | 3.0.3 |
| ManiSkill | 3.0.1 from [the bundled source](../../third_party/ManiSkill) |

From the repository root, use Python 3.11 and Git to install the [shared dependencies](../../requirements.txt). The [project metadata](../../pyproject.toml) pins LeRobot to a Git commit. See [recorded-versions.json](recorded-versions.json) for the installed versions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python scripts/apply_transformers_patch.py
```

## Runtime settings

In each new shell, select one GPU and configure headless rendering. PyTorch uses the GPU while JAX runs on the CPU.

```bash
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

Follow [Quick Start](../../README.md#quick-start) to evaluate a downloaded checkpoint or [Online Reinforcement Learning](../../README.md#online-rl-training) to train. If GPU memory is limited, lower `--eval-workers` in either command.

## Headless containers

- If PyTorch sees the GPU but SAPIEN reports `failed to find a rendering device`, check the NVIDIA graphics libraries and Vulkan driver manifest inside the container. On Ubuntu, install `libegl1`, `libgl1`, and `libopengl0` if missing. If the manifest is only in `/etc/vulkan/icd.d/`, set `export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json` before starting Python.
- For offline runs, persist the tokenizer at `$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model` and point `MS_ASSET_DIR` to the cached ManiSkill assets. The default cache roots are `~/.cache/openpi` and `~/.maniskill`, respectively.
