"""Immutable contracts for CenteredPeg V583--V586 (not legacy V580/V582)."""

MODES = (
    "action_image_allsteps",
    "action_structured_last",
    "action_structured_allsteps",
    "action_full_last",
)
STRUCTURED_MODES = MODES[1:3]
POOL_MODES = (MODES[0], MODES[3])
ARCH = "four_query_action_attention_v2"


def contract(mode: str) -> dict:
    if mode not in MODES:
        raise ValueError(f"Unknown action ablation {mode}")
    structured = mode in STRUCTURED_MODES
    return {
        "action_ablation_contract": 1,
        "action_layer": "final",
        "action_horizon": 10,
        "denoise_steps": 10,
        "time_selection": "all10" if "allsteps" in mode else "last_t_approx_0.1",
        "key_scope": (
            "full_prefix_structured_base_wrist_prompt_global"
            if structured
            else "visual_prefix_768"
            if mode == MODES[0]
            else "full_prefix_and_action_suffix"
        ),
        "normalization": "original_full_attention" if mode == MODES[3] else "per_candidate_head_before_reduction",
        "reduction": "learned4x512" if structured else "uniform_mean_time_query",
        "value_space": "pre_output_projection_head_concat_2048",
    }


def packed_format(all_steps: bool) -> str:
    return "all10_final_ae_q0q9_v256_a800" if all_steps else "last_final_ae_q0q9_v256_a80"
