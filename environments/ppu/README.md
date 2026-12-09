# PPU training environment

[All environments](../README.md)

This directory records the environment used for Base SFT and AE/readout training, using the package export from the saved PPU training image and the original training launch settings.

| Component | Recorded version |
| --- | --- |
| Operating system | Ubuntu 24.04.2 LTS |
| Python | 3.12.3 |
| PyTorch / torchvision / torchaudio | 2.8.0 / 0.23.0 / 2.8.0, supplied by the PPU image |
| Triton | 3.4.0+gitd427786a, supplied by the PPU image |
| Transformers | 4.53.2, with the repository's model integration patch |
| JAX / JAXlib / Flax | 0.5.3 / 0.5.3 / 0.10.2 |
| NumPy | 1.26.4 |
| LeRobot | Commit `0cf864870cf29f4738d3ade893e6fd13fbd7cdb5` |

- [`requirements-ppu.txt`](requirements-ppu.txt) pins the application dependencies for the training and data pipelines.
- [`constraints-ppu.txt`](constraints-ppu.txt) preserves the image-provided framework versions when resolving application dependencies.
- [`recorded-versions.json`](recorded-versions.json) records the selected package versions and the wheel filenames and hashes present in the export. PPU framework wheels come from the training image; matching a public package's version number alone does not identify the same build.
- [`setup_env.sh`](setup_env.sh) loads the PPU SDK environment and this checkout's source paths.
- [`check_runtime.py`](check_runtime.py) provides an optional BF16 and collective-communication check on PPU hardware.

The application list combines the original PPU dependency recipe with the packages used by the SFT data pipeline. All listed versions were matched against the supplied image export. Source code is loaded from this checkout, and LeRobot is pinned separately in the installation instructions.

The four exported Gemma, PaliGemma, and SigLIP file hashes match the bundled Transformers integration files. Their SHA-256 values are stored in `recorded-versions.json`. The environment export also records that the standalone `ffmpeg` command was absent from `PATH`; Python video dependencies are listed separately in the package record.

## Installation

The recorded runtime uses the Alibaba Cloud PPU 2.0 image:

```text
ppu-training:2.0.0-pytorch2.8.0-ppu-py312-cu129-ubuntu24.04
```

Keep the image-provided framework packages. The PPU runtime uses PyTorch's CUDA-compatible interface; project code is loaded from source through `PYTHONPATH`.

Run these commands from the repository root:

```bash
source environments/ppu/setup_env.sh
python -m pip install -c environments/ppu/constraints-ppu.txt \
  -r environments/ppu/requirements-ppu.txt
python -m pip install --no-deps \
  'lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5'
python scripts/apply_transformers_patch.py
```

Source `environments/ppu/setup_env.sh` in each new training shell. JAX runs on CPU for configuration and data utilities; PyTorch runs training on PPU.

On PPU hardware, optionally check BF16 backward and distributed communication:

```bash
python environments/ppu/check_runtime.py
python -m torch.distributed.run --standalone --nproc_per_node=16 \
  environments/ppu/check_runtime.py
```

## Training layout

| Stage | Layout | Instructions |
| --- | --- | --- |
| Base SFT | 16 devices; BF16; global batch 32; 2 samples per rank | [Base fine-tuning](../../README.md#base-training) |
| AE / readout | 16 devices; BF16; micro-batch 1 per rank; accumulation 16; global batch 256 | [Feature extraction and readout training](../../README.md#readout-training) |

Base SFT uses 30,000 training steps and saves a checkpoint every 5,000 steps. The executable settings are in [`src/openpi/training/config.py`](../../src/openpi/training/config.py), with readable snapshots in [`configs/sft`](../../configs/sft).

For readout training, use `--method rlt` for reconstruction AE or `--method sight` for Action-Q. Changing `--gpus` adjusts accumulation to preserve global batch 256; available memory and throughput depend on the device and readout.
