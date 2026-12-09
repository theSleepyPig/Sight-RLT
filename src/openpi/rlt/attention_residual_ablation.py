"""Contracts for attention/residual representation ablations."""

from typing import Any

VLM_ATTN_O_PROJ_POOL = "vlm_attn_o_proj_pool"
ACTION_IMAGE_RESIDUAL_POOL = "action_image_residual_pool"
ACTION_FINAL_HIDDEN_POOL = "action_final_hidden_pool"
MODES = (VLM_ATTN_O_PROJ_POOL, ACTION_IMAGE_RESIDUAL_POOL, ACTION_FINAL_HIDDEN_POOL)
ACTION_EXPERT_HIDDEN_DIM = 1024


def contract(mode: str) -> dict[str, Any]:
    if mode == VLM_ATTN_O_PROJ_POOL:
        return {
            "ablation_parent": "V539",
            "ablation_layer": "final_vlm_self_attention",
            "ablation_token_scope": "leading_768_image_tokens",
            "ablation_query_reduction": "masked_mean_image_tokens",
            "ablation_value_space": "post_o_proj_pre_first_residual",
            "ablation_output_dim": 2048,
        }
    if mode == ACTION_IMAGE_RESIDUAL_POOL:
        return {
            "ablation_parent": "V580",
            "ablation_layer": "final_action_expert_block",
            "ablation_flow_time": "last_denoise_t_approx_0.1",
            "ablation_attention_scope": "leading_768_image_prefix_values_per_head_renormalized",
            "ablation_query_reduction": "mean_q0_q9",
            "ablation_value_space": "image_only_attention_then_ae_o_proj_two_gated_residuals_and_final_norm",
            "ablation_output_dim": ACTION_EXPERT_HIDDEN_DIM,
        }
    if mode == ACTION_FINAL_HIDDEN_POOL:
        return {
            "ablation_parent": "V586",
            "ablation_layer": "final_action_expert_hidden",
            "ablation_flow_time": "last_denoise_t_approx_0.1",
            "ablation_attention_scope": "native_full_prefix_and_action_suffix",
            "ablation_query_reduction": "mean_q0_q9",
            "ablation_value_space": "native_final_ae_hidden_after_two_gated_residuals_and_final_norm",
            "ablation_output_dim": ACTION_EXPERT_HIDDEN_DIM,
        }
    raise ValueError(f"Unknown attention/residual ablation mode: {mode!r}")
