"""Deterministic Full-prefix subsets: LIFT magnitude128 and CHARGER right128."""

import numpy as np

MODES = ("full_magnitude128_3", "full_right128_3")


def contract(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown Full selected subset: {mode}")
    return {
        "full_selected_subset_version": 1,
        "prefix_hidden_source": "final_norm",
        "image_view_order": ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"],
        "image_tokens_per_view": 256,
        "image_selected_tokens_per_view": 128,
        "image_slot_count": 768,
        "selection_rule": "per_observation_mean_absolute_feature_top128"
        if mode == MODES[0]
        else "fixed_right_half_columns8_to15_of_row_major16x16",
        "selection_tie_break": "ascending_token_index",
        "selection_rng": None,
        "pooling_formula": "(2*sum(selected_image)+sum(valid_nonimage))/count(all_valid_prefix)",
        "pooled_values": "current_signed_final_hidden_float32",
        "replay_readout": "store_collected_pooled_state_and_next_state; no_SGD_reselection",
    }


def validate_contract(spec):
    expected = dict(
        version=1,
        embedding_mode="direct_pool",
        direct_pool_token_limit=0,
        direct_pool_token_start=0,
        **contract(spec.get("pooling_mode")),
    )
    for key, value in expected.items():
        if key not in spec or spec[key] != value:
            raise ValueError(f"Full selected subset checkpoint mismatch: {key}")


def selected_indices(x, mask, mode):
    contract(mode)
    if x.ndim != 2 or x.shape[0] <= 768 or x.shape[1] != 2048 or mask.shape != x.shape[:1]:
        raise ValueError("Full selected subset requires complete prefix [M>768,2048] and mask")
    if not mask[:768].all():
        raise ValueError("Full selected subset requires three valid cameras")
    if not np.isfinite(x[mask]).all():
        raise ValueError("Non-finite valid prefix features")
    indices = []
    for v in range(3):
        if mode == MODES[0]:
            scores = np.abs(x[v * 256 : (v + 1) * 256]).mean(axis=-1, dtype=np.float32)
            chosen = np.sort(np.argsort(-scores, kind="stable")[:128])
        else:
            chosen = np.arange(256).reshape(16, 16)[:, 8:].reshape(-1)
        indices.append(chosen + v * 256)
    return np.concatenate(indices)


def pool(x, mask, mode):
    x, mask = np.asarray(x, dtype=np.float32), np.asarray(mask, dtype=bool)
    ix = selected_indices(x, mask, mode)
    return (
        (2 * x[ix].sum(axis=0, dtype=np.float32) + x[768:][mask[768:]].sum(axis=0, dtype=np.float32)) / mask.sum()
    ).astype(np.float32)
