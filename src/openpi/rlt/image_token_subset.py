"""Version-1 balanced image-token subsets for the Peg/Lift h18 ablation.

The VLA still runs on all inputs. Every camera contributes 128 of its 256
final-normalized tokens; selected *signed* vectors are averaged to 2048D.
Random masks are fixed across observations, training seeds and eval flows.
"""

from functools import lru_cache

import numpy as np

STATELESS_MODES = ("image_random50_2", "image_top50_2", "image_random50_3", "image_top50_3")
TEMPORAL_MODES = ("image_temporal50_2", "image_temporal50_3")
DYNAMIC_MODES = ("image_dynamic50_2", "image_dynamic50_3")
STATEFUL_MODES = (*TEMPORAL_MODES, *DYNAMIC_MODES)
MODES = (*STATELESS_MODES, *STATEFUL_MODES)
MASK_SEEDS = {2: 20261015, 3: 20261016}


def parse_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown image-token subset: {mode}")
    kind = (
        "dynamic"
        if mode in DYNAMIC_MODES
        else "temporal"
        if mode in TEMPORAL_MODES
        else ("random" if "random" in mode else "top")
    )
    return kind, int(mode[-1])


@lru_cache(maxsize=2)
def fixed_indices(views):
    """Return immutable tuples; use an isolated RNG, never the policy RNG."""
    rng = np.random.Generator(np.random.PCG64(MASK_SEEDS[views]))
    return tuple(tuple(sorted(rng.choice(256, 128, replace=False).tolist())) for _ in range(views))


def contract(mode):
    kind, views = parse_mode(mode)
    spec = {
        "token_subset_version": 1,
        "prefix_hidden_source": "final_norm",
        "image_view_order": ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"][:views],
        "image_tokens_per_view": 256,
        "image_selected_tokens_per_view": 128,
        "image_pooling": "balanced_selected_signed_token_mean",
        "image_output_dim": 2048,
        "selection_rule": "fixed_random" if kind == "random" else "dynamic_mean_abs",
        "selection_score_space": "h18_final_norm_float32",
        "selection_tie_break": "ascending_token_index",
        "selection_mask_seed": MASK_SEEDS[views] if kind == "random" else None,
        "selection_rng": "numpy_PCG64" if kind == "random" else None,
        "selection_fixed_indices": [list(x) for x in fixed_indices(views)] if kind == "random" else None,
    }
    if kind == "temporal":
        spec.update(
            selection_rule="dynamic_mean_abs_temporal_difference",
            temporal_history="previous_executed_chunk_boundary_readout",
            temporal_first_frame="magnitude_top50_per_camera",
            temporal_reset="every_episode_including_after_dimension_probe",
            temporal_bootstrap="preview_without_history_advance",
            temporal_output="current_signed_features_not_difference",
        )
    if kind == "dynamic":
        spec.update(
            selection_rule="fresh_uniform_per_camera_per_control_readout",
            selection_rng="numpy_PCG64_SeedSequence",
            selection_rng_key="[20261106,views,training_seed_or_eval_flow,evaluation_flag,episode_index,readout_index]",
            selection_mask_seed=20261106,
            selection_fixed_indices=None,
            dynamic_bootstrap="preview_same_next_mask_without_counter_advance",
            dynamic_replay="store_collected_pooled_state_and_next_state; no_SGD_remasking",
            dynamic_eval="fresh_subset_per_readout; one_action_prediction_no_mask_ensemble",
        )
    return spec


def validate_contract(spec):
    mode = spec.get("pooling_mode")
    expected = {
        "version": 1,
        "embedding_mode": "direct_pool",
        "direct_pool_token_limit": 768,
        "direct_pool_token_start": 0,
        **contract(mode),
    }
    for key, value in expected.items():
        if key not in spec or spec[key] != value:
            raise ValueError(f"Token subset checkpoint mismatch: {key}")


def selected_indices(x, mask, mode, *, previous=None):
    """Select on [B,768,2048], returning absolute indices [B,views*128]."""
    kind, views = parse_mode(mode)
    if kind == "dynamic":
        raise ValueError("Dynamic pooling requires an explicit episode/readout RNG stream")
    if x.ndim != 3 or x.shape[1:] != (768, 2048) or mask.shape != x.shape[:2]:
        raise ValueError("Token subset requires [B,768,2048] image slots and matching mask")
    if not mask[:, : views * 256].all() or (views == 2 and mask[:, 512:].any()):
        raise ValueError("Token subset camera validity differs from the pinned task")
    if not np.isfinite(x[:, : views * 256]).all():
        raise ValueError("Non-finite valid image features")
    if previous is not None:
        if kind != "temporal" or previous.shape != x.shape:
            raise ValueError("Temporal history must match the current image feature shape")
        if not np.isfinite(previous[:, : views * 256]).all():
            raise ValueError("Non-finite temporal history")
    parts = []
    for view in range(views):
        if kind == "random":
            indices = np.broadcast_to(np.asarray(fixed_indices(views)[view]), (x.shape[0], 128))
        else:
            values = x[:, view * 256 : (view + 1) * 256]
            if kind == "temporal" and previous is not None:
                values = values - previous[:, view * 256 : (view + 1) * 256]
            scores = np.abs(values).mean(axis=-1, dtype=np.float32)
            # Stable sorting fixes tie behavior; sort chosen positions again so
            # summation order is independent of the rank of their magnitudes.
            indices = np.sort(np.argsort(-scores, axis=-1, kind="stable")[:, :128], axis=-1)
        parts.append(indices + view * 256)
    return np.concatenate(parts, axis=-1)


def pool_batch(x, mask, mode):
    if mode in TEMPORAL_MODES:
        raise ValueError("Temporal pooling requires explicit ordered history via the adapter")
    x = np.asarray(x, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    indices = selected_indices(x, mask, mode)
    selected = np.take_along_axis(x, indices[..., None], axis=1)
    return selected.mean(axis=1, dtype=np.float32)


def pool_temporal(x, mask, mode, previous):
    """One ordered observation; None history falls back to magnitude ranking."""
    if mode not in TEMPORAL_MODES:
        raise ValueError("Expected temporal pooling mode")
    current = np.asarray(x, dtype=np.float32)[None]
    history = None if previous is None else np.asarray(previous, dtype=np.float32)[None]
    indices = selected_indices(current, np.asarray(mask, dtype=bool)[None], mode, previous=history)
    return np.take_along_axis(current, indices[..., None], axis=1).mean(axis=1, dtype=np.float32)[0]


class DynamicReadout:
    """Counter-keyed masks isolate sampling from policy RNG and bootstrap previews."""

    def __init__(self, mode):
        if mode not in DYNAMIC_MODES:
            raise ValueError("Expected dynamic random mode")
        self.views = parse_mode(mode)[1]
        self.reset(0, 0, evaluation=False)

    def reset(self, seed, episode, *, evaluation):
        self.key = [20261106, self.views, int(seed), int(evaluation), int(episode)]
        self.counter = 0

    def indices(self):
        rng = np.random.default_rng(np.random.SeedSequence([*self.key, self.counter]))
        return np.concatenate([np.sort(rng.choice(256, 128, replace=False)) + v * 256 for v in range(self.views)])

    def pool(self, x, mask, *, advance=True):
        x, mask = np.asarray(x, dtype=np.float32), np.asarray(mask, dtype=bool)
        if x.shape != (768, 2048) or mask.shape != (768,):
            raise ValueError("Dynamic subset expects 768 image slots with 2048 channels")
        if not mask[: self.views * 256].all() or mask[self.views * 256 :].any():
            raise ValueError("Dynamic subset camera validity differs from task")
        if not np.isfinite(x[: self.views * 256]).all():
            raise ValueError("Non-finite valid image features")
        result = x[self.indices()].mean(axis=0, dtype=np.float32)
        if advance:
            self.counter += 1
        return result
