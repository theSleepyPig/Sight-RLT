"""Full-prefix dynamic image subsets with unchanged image/non-image total weights."""

import numpy as np

MODES = ("full_dynamic64_3", "full_dynamic128_2")


def parameters(mode):
    if mode not in MODES:
        raise ValueError(f"Unknown Full-prefix dynamic subset: {mode}")
    return (64, 3) if mode == MODES[0] else (128, 2)


def contract(mode):
    k, views = parameters(mode)
    return {
        "full_subset_version": 1,
        "prefix_hidden_source": "final_norm",
        "image_view_order": ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"][:views],
        "image_tokens_per_view": 256,
        "image_selected_tokens_per_view": k,
        "image_slot_count": 768,
        "selection_rule": "fresh_uniform_without_replacement_per_camera_per_readout",
        "selection_rng": "numpy_PCG64_SeedSequence",
        "selection_rng_key": "[20261109,k,views,training_seed_or_eval_flow,evaluation_flag,episode_index,readout_index]",
        "pooling_formula": "((256/k)*sum(selected_image)+sum(valid_nonimage))/count(all_valid_prefix)",
        "dynamic_bootstrap": "preview_same_next_mask_without_counter_advance",
        "dynamic_replay": "store_collected_pooled_state_and_next_state; no_SGD_remasking",
        "dynamic_eval": "fresh_subset_per_readout; one_action_prediction_no_mask_ensemble",
    }


def validate_contract(spec):
    expected = {
        "version": 1,
        "embedding_mode": "direct_pool",
        "direct_pool_token_limit": 0,
        "direct_pool_token_start": 0,
        **contract(spec.get("pooling_mode")),
    }
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(f"Full subset checkpoint mismatch: {key}")


class DynamicReadout:
    def __init__(self, mode):
        self.k, self.views = parameters(mode)
        self.reset(0, 0, evaluation=False)

    def reset(self, seed, episode, *, evaluation):
        self.key = [20261109, self.k, self.views, int(seed), int(evaluation), int(episode)]
        self.counter = 0

    def indices(self):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([*self.key, self.counter])))
        return np.concatenate([np.sort(rng.choice(256, self.k, replace=False)) + v * 256 for v in range(self.views)])

    def pool(self, x, mask, *, advance=True):
        x, mask = np.asarray(x, dtype=np.float32), np.asarray(mask, dtype=bool)
        if x.ndim != 2 or x.shape[1] != 2048 or x.shape[0] <= 768 or mask.shape != x.shape[:1]:
            raise ValueError("Full subset requires complete prefix hidden [M>768,2048] and mask")
        if not mask[: self.views * 256].all() or mask[self.views * 256 : 768].any():
            raise ValueError("Full subset camera validity differs from pinned task")
        if not np.isfinite(x[mask]).all():
            raise ValueError("Non-finite valid prefix features")
        image_sum = x[self.indices()].sum(axis=0, dtype=np.float32) * (256 / self.k)
        other_sum = x[768:][mask[768:]].sum(axis=0, dtype=np.float32)
        result = (image_sum + other_sum) / mask.sum()
        if advance:
            self.counter += 1
        return result.astype(np.float32)
