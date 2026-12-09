"""Fixed (no-trainable-parameter) pooling helpers for RLT direct-embedding mode.

RLT-B0 / B1 use these to compress VLA `prefix_out: [M, emb]` down to a flat
state vector that goes into TD3 actor/critic without a learned pooling projector.

All functions accept numpy arrays (consistent with what `PolicyRLT` returns)
and return numpy arrays. Shapes:
  prefix_out:  [M, emb]      float32
  prefix_mask: [M]           bool / 0-1
returns:       [out_dim]     float32

``image_prompt_mean`` is the CenteredPeg full-prefix control: the first 768
fixed VLA slots are the three image blocks and the remaining slots are the
prompt/discrete-state block.  Each block is mask-pooled independently before
the two 2048-D means are concatenated.  The absent third camera therefore does
not enter the image denominator, and prompt padding does not enter the prompt
denominator.

``image_prompt_equal_mean`` uses the same two masked block means but averages
them with fixed 0.5/0.5 weights, preserving the historical 2048-D interface.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from openpi.rlt import full_dynamic_subset as _full_subset
from openpi.rlt import full_selected_subset as _selected_subset
from openpi.rlt import image_token_subset as _token_subset

PoolingMode = Literal[
    "mean",
    "last_valid",
    "mean_max",
    "image_prompt_mean",
    "image_prompt_equal_mean",
    "image_view_mean_2",
    "image_view_mean_3",
    "image_random50_2",
    "image_top50_2",
    "image_random50_3",
    "image_top50_3",
    "image_temporal50_2",
    "image_temporal50_3",
    "image_dynamic50_2",
    "image_dynamic50_3",
    "full_dynamic64_3",
    "full_dynamic128_2",
    "full_magnitude128_3",
    "full_right128_3",
]


_IMAGE_PROMPT_SPLIT_INDEX = 768


def pooled_dim(emb_dim: int, mode: PoolingMode) -> int:
    """Output dimensionality of the chosen pooling mode."""
    if mode in (*_token_subset.MODES, *_full_subset.MODES, *_selected_subset.MODES):
        return emb_dim
    if mode == "mean":
        return emb_dim
    if mode == "last_valid":
        return emb_dim
    if mode == "mean_max":
        return 2 * emb_dim
    if mode == "image_prompt_mean":
        return 2 * emb_dim
    if mode == "image_prompt_equal_mean":
        return emb_dim
    if mode in ("image_view_mean_2", "image_view_mean_3"):
        return int(mode[-1]) * emb_dim
    raise ValueError(f"Unknown pooling mode: {mode}")


def pool_prefix(
    prefix_out: np.ndarray,
    prefix_mask: np.ndarray,
    *,
    mode: PoolingMode = "mean",
) -> np.ndarray:
    """Pool a single example.

    Args:
        prefix_out: [M, emb] float array.
        prefix_mask: [M] bool / 0-1 array. True for valid tokens.
        mode: pooling strategy.

    Returns:
        Pooled embedding, [emb] or [2*emb], float32.
    """
    if prefix_out.ndim != 2:
        raise ValueError(f"prefix_out must be 2-D [M, emb], got shape {prefix_out.shape}")
    if prefix_mask.shape != (prefix_out.shape[0],):
        raise ValueError(
            f"prefix_mask must have shape [{prefix_out.shape[0]}], got {prefix_mask.shape}"
        )

    prefix_out = np.asarray(prefix_out, dtype=np.float32)
    mask = np.asarray(prefix_mask, dtype=np.float32)

    if mode in _selected_subset.MODES:
        return _selected_subset.pool(prefix_out, mask, mode)
    if mode in _token_subset.MODES:
        return _token_subset.pool_batch(prefix_out[None], mask[None], mode)[0]
    if mode == "mean":
        return _masked_mean(prefix_out, mask)
    if mode == "last_valid":
        return _last_valid(prefix_out, mask)
    if mode == "mean_max":
        mean = _masked_mean(prefix_out, mask)
        max_ = _masked_max(prefix_out, mask)
        return np.concatenate([mean, max_], axis=-1)
    if mode == "image_prompt_mean":
        return _image_prompt_mean(prefix_out, mask)
    if mode == "image_prompt_equal_mean":
        return _image_prompt_equal_mean(prefix_out, mask)
    if mode in ("image_view_mean_2", "image_view_mean_3"):
        return _image_view_mean_batch(prefix_out[None], mask[None], int(mode[-1]))[0]
    raise ValueError(f"Unknown pooling mode: {mode}")


def pool_prefix_batch(
    prefix_out: np.ndarray,
    prefix_mask: np.ndarray,
    *,
    mode: PoolingMode = "mean",
) -> np.ndarray:
    """Batched version.

    Args:
        prefix_out: [B, M, emb] float array.
        prefix_mask: [B, M] bool / 0-1 array.
        mode: pooling strategy.

    Returns:
        Pooled embeddings, [B, emb] or [B, 2*emb], float32.
    """
    if prefix_out.ndim != 3:
        raise ValueError(f"prefix_out must be 3-D [B, M, emb], got shape {prefix_out.shape}")
    if prefix_mask.shape != prefix_out.shape[:2]:
        raise ValueError(
            f"prefix_mask must have shape {prefix_out.shape[:2]}, got {prefix_mask.shape}"
        )

    prefix_out = np.asarray(prefix_out, dtype=np.float32)
    mask = np.asarray(prefix_mask, dtype=np.float32)

    if mode in _selected_subset.MODES:
        return np.stack([_selected_subset.pool(x, m, mode) for x, m in zip(prefix_out, mask, strict=True)])
    if mode in _token_subset.MODES:
        return _token_subset.pool_batch(prefix_out, mask, mode)
    if mode == "mean":
        return _masked_mean_batch(prefix_out, mask)
    if mode == "last_valid":
        return _last_valid_batch(prefix_out, mask)
    if mode == "mean_max":
        mean = _masked_mean_batch(prefix_out, mask)
        max_ = _masked_max_batch(prefix_out, mask)
        return np.concatenate([mean, max_], axis=-1)
    if mode == "image_prompt_mean":
        return _image_prompt_mean_batch(prefix_out, mask)
    if mode == "image_prompt_equal_mean":
        return _image_prompt_equal_mean_batch(prefix_out, mask)
    if mode in ("image_view_mean_2", "image_view_mean_3"):
        return _image_view_mean_batch(prefix_out, mask, int(mode[-1]))
    raise ValueError(f"Unknown pooling mode: {mode}")


def _image_view_mean_batch(x: np.ndarray, mask: np.ndarray, views: int) -> np.ndarray:
    """Fixed camera slots; preserve per-camera means without prompt/state."""
    if x.shape[1] != 768:
        raise ValueError("Per-view image MeanPool requires exactly the first 768 image slots")
    if views == 2 and mask[:, 512:768].any():
        raise ValueError("Two-view MeanPool requires the third camera to be masked")
    parts = []
    for index in range(views):
        block = slice(index * 256, (index + 1) * 256)
        if not mask[:, block].all():
            raise ValueError(f"Per-view MeanPool requires every token of camera{index} to be valid")
        parts.append(_masked_mean_batch(x[:, block], mask[:, block]))
    return np.concatenate(parts, axis=-1)


def _masked_mean(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    denom = max(float(mask.sum()), 1.0)
    weighted = x * mask[:, None]
    return weighted.sum(axis=0) / denom


def _masked_mean_batch(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # x: [B, M, emb], mask: [B, M].
    denom = np.maximum(mask.sum(axis=1, keepdims=True), 1.0)  # [B, 1]
    weighted = x * mask[..., None]
    return weighted.sum(axis=1) / denom


def _validate_image_prompt_length(token_count: int) -> None:
    if token_count <= _IMAGE_PROMPT_SPLIT_INDEX:
        raise ValueError(
            "image_prompt_mean requires a full prefix with prompt/state slots after "
            f"index {_IMAGE_PROMPT_SPLIT_INDEX}, got {token_count} tokens"
        )


def _image_prompt_mean(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    _validate_image_prompt_length(x.shape[0])
    image = _masked_mean(
        x[:_IMAGE_PROMPT_SPLIT_INDEX], mask[:_IMAGE_PROMPT_SPLIT_INDEX]
    )
    prompt_state = _masked_mean(
        x[_IMAGE_PROMPT_SPLIT_INDEX:], mask[_IMAGE_PROMPT_SPLIT_INDEX:]
    )
    return np.concatenate([image, prompt_state], axis=-1)


def _image_prompt_mean_batch(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    _validate_image_prompt_length(x.shape[1])
    image = _masked_mean_batch(
        x[:, :_IMAGE_PROMPT_SPLIT_INDEX], mask[:, :_IMAGE_PROMPT_SPLIT_INDEX]
    )
    prompt_state = _masked_mean_batch(
        x[:, _IMAGE_PROMPT_SPLIT_INDEX:], mask[:, _IMAGE_PROMPT_SPLIT_INDEX:]
    )
    return np.concatenate([image, prompt_state], axis=-1)


def _image_prompt_equal_mean(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    split = _image_prompt_mean(x, mask)
    image, prompt_state = np.split(split, 2, axis=-1)
    return 0.5 * (image + prompt_state)


def _image_prompt_equal_mean_batch(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    split = _image_prompt_mean_batch(x, mask)
    image, prompt_state = np.split(split, 2, axis=-1)
    return 0.5 * (image + prompt_state)


def _last_valid(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # index of the last True position in mask. Falls back to 0 if mask is all False.
    valid = np.where(mask > 0)[0]
    if valid.size == 0:
        return np.zeros(x.shape[1], dtype=np.float32)
    return x[int(valid[-1])]


def _last_valid_batch(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # For each row, take the last valid token.
    out = np.zeros((x.shape[0], x.shape[2]), dtype=np.float32)
    for i in range(x.shape[0]):
        out[i] = _last_valid(x[i], mask[i])
    return out


def _masked_max(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # Replace invalid positions with -inf before max, then bring nan/-inf back to 0
    # if mask is empty.
    very_neg = np.full_like(x, fill_value=-1e30)
    masked = np.where(mask[:, None] > 0, x, very_neg)
    out = masked.max(axis=0)
    if mask.sum() == 0:
        out = np.zeros_like(out)
    return out


def _masked_max_batch(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    very_neg = np.full_like(x, fill_value=-1e30)
    masked = np.where(mask[..., None] > 0, x, very_neg)
    out = masked.max(axis=1)
    # Return zero for rows without valid tokens.
    empty_rows = mask.sum(axis=1) == 0
    if np.any(empty_rows):
        out[empty_rows] = 0.0
    return out
