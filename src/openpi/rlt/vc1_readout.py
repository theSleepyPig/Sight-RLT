"""Official VC-1 ViT-L/16 weights, frozen CLS readout for DINO-matched controls.

Architecture follows facebookresearch/eai-vc vc1_vitl.yaml: 24 blocks,
1024 channels, 16 heads, qkv bias, LayerNorm eps1e-6, normalized CLS.
The existing image_readout preprocessing and per-camera concatenation are
intentionally shared with the DINO baseline (224 bicubic, ImageNet norm).
No MAE decoder, random projection, augmentation, or backbone finetuning.
"""

from functools import partial
from pathlib import Path
import sys

import torch

DEFAULT_SOURCE = Path("resources/vc1-large/vc1_vitl.pth")
TIMM_VERSION = "1.0.20"


def build_model(source=DEFAULT_SOURCE):
    # Keep this additional dependency isolated from the shared running jobs.
    runtime = Path(source).resolve().parent / "runtime"
    if runtime.is_dir() and str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    import timm
    from timm.models.vision_transformer import VisionTransformer

    if timm.__version__ != TIMM_VERSION:
        raise ValueError(f"VC-1 requires timm {TIMM_VERSION}, got {timm.__version__}")
    return VisionTransformer(
        img_size=224,
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
        num_classes=0,
        global_pool="token",
        drop_path_rate=0.0,
        weight_init="skip",
    )


def load_vc1_readout(name, *, source="", device="cuda", dtype="bfloat16", local_files_only=True):
    from openpi.rlt.image_readout import FrozenImageReadout
    from openpi.rlt.image_readout import _resolve_dtype

    checkpoint = Path(source or DEFAULT_SOURCE).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Official VC-1-L checkpoint missing: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = payload["model"]
    # Same exclusions as the official load_mae_encoder; strict load checks all
    # encoder parameters. There is no classifier or newly initialized head.
    state = {k: v for k, v in state.items() if "decoder" not in k and "mask_token" not in k}
    # Discarded initializer draws must not alter the downstream TD3 seed.
    with torch.random.fork_rng(devices=[]):
        model = build_model(checkpoint)
    model.load_state_dict(state, strict=True, assign=True)
    return FrozenImageReadout(
        name=name,
        model=model,
        per_view_dim=1024,
        device=device,
        dtype=_resolve_dtype(dtype, device=device),
        source=str(checkpoint),
        local_files_only=local_files_only,
    )
