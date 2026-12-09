"""Native SigLIP image tokens plus frozen, pre-VLM language input embeddings.

The 2048-wide transport tensor zero-pads the 1152-wide image block. Those
padding channels never enter its LayerNorm/projection. Each modality has its
own input projection into the existing 288-wide four-query attention memory.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

SOURCE = "siglip_native_plus_input_language"
ARCH = "four_query_siglip_prompt"
FORMAT = "siglip_native_prompt_virtual_v1"
IMAGE_TOKENS = 768
LANGUAGE_TOKENS = 200
IMAGE_WIDTH = 1152
LANGUAGE_WIDTH = 2048
TOKENS = IMAGE_TOKENS + LANGUAGE_TOKENS


def validate_config(cfg):
    expected = {
        "arch": ARCH,
        "decoder_mode": "none",
        "prefix_hidden_source": SOURCE,
        "emb_dim": LANGUAGE_WIDTH,
        "max_tokens": TOKENS,
        "rl_token_dim": IMAGE_WIDTH,
        "query_num_queries": 4,
        "query_hidden_dim": 288,
        "query_num_heads": 8,
        "query_num_layers": 1,
        "query_num_self_attention_layers": 0,
        "query_global_cosine_mixing": False,
        "query_image_token_count": IMAGE_TOKENS,
        "query_tokens_per_image": 256,
    }
    if any(getattr(cfg, k, None) != v for k, v in expected.items()):
        raise ValueError("Invalid native-image/input-language 4Q config")
    if cfg.query_group_mode not in ("base_wrist_prompt_all", "base_wrist_side_all"):
        raise ValueError("Use the task's Full 4Q routing")


class ModalityProjection(nn.Module):
    def __init__(self, width=288):
        super().__init__()
        self.image_norm = nn.LayerNorm(IMAGE_WIDTH)
        self.language_norm = nn.LayerNorm(LANGUAGE_WIDTH)
        self.image_proj = nn.Linear(IMAGE_WIDTH, width)
        self.language_proj = nn.Linear(LANGUAGE_WIDTH, width)

    def forward(self, packed):
        image = self.image_proj(self.image_norm(packed[:, :IMAGE_TOKENS, :IMAGE_WIDTH]))
        language = self.language_proj(self.language_norm(packed[:, IMAGE_TOKENS:]))
        return torch.cat((image, language), dim=1)


def install_projection(readout, cfg):
    validate_config(cfg)
    readout._input_norm = nn.Identity()  # noqa: SLF001
    readout._input_proj = ModalityProjection(cfg.query_hidden_dim)  # noqa: SLF001


def pack(image, language):
    image, language = np.asarray(image), np.asarray(language)
    if image.shape[-2:] != (IMAGE_TOKENS, IMAGE_WIDTH) or language.shape[-2:] != (LANGUAGE_TOKENS, LANGUAGE_WIDTH):
        raise ValueError("Expected native768x1152 and language200x2048")
    if image.shape[:-2] != language.shape[:-2]:
        raise ValueError("Image/language batch shapes differ")
    result = np.zeros((*image.shape[:-2], TOKENS, LANGUAGE_WIDTH), dtype=image.dtype)
    result[..., :IMAGE_TOKENS, :IMAGE_WIDTH] = image
    result[..., IMAGE_TOKENS:, :] = language
    return result


def extract_tokens(policy, obs, *, threeview, noise=None, reference=False):
    from openpi.rlt.siglip_token_readout import extract_tokens as extract_image

    _, observation, _ = policy._prepare_inputs(obs, noise=noise)  # noqa: SLF001
    language_mask = observation.tokenized_prompt_mask[0].detach().cpu().numpy().astype(bool)
    captured = []
    embedding = policy._model.paligemma_with_expert.paligemma.language_model.embed_tokens  # noqa: SLF001

    def hook(_module, _inputs, output):
        if output.shape != (1, LANGUAGE_TOKENS, LANGUAGE_WIDTH):
            raise ValueError("Expected original padded language input embedding")
        # Match embed_prefix: multiply in the embedding's BF16 dtype before casting.
        captured.append((output * math.sqrt(LANGUAGE_WIDTH)).detach().float()[0].cpu().numpy())

    handle = embedding.register_forward_hook(hook)
    try:
        image, image_mask, result = extract_image(policy, obs, threeview=threeview, noise=noise, reference=reference)
    finally:
        handle.remove()
    if len(captured) != 1 or not language_mask.any():
        raise ValueError("Expected one language embedding call in the reference prefill")
    return pack(image, captured[0]), np.concatenate((image_mask, language_mask)), result
