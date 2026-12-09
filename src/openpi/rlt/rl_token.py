"""RLT-B2: RL-token autoencoder over frozen VLA prefix embeddings.

The frozen VLA gives us `prefix_out: [M, emb]` token embeddings (with a validity
`mask: [M]`). B1 compressed those with a fixed masked-mean pool. B2 instead
*learns* a small encoder-decoder bottleneck:

    encode:  prefix_out [B,M,emb] (+ mask) -> z_rl [B, d_rl]
    decode:  z_rl [B, d_rl]                -> z_hat [B,M,emb]
    loss  :  masked_mse(z_hat, stop_grad(prefix_out))

After training, the decoder is thrown away and the (frozen) encoder produces
`z_rl`, which replaces the mean-pool vector inside the RL state for B3. The VLA
stays frozen in JAX; this module is pure PyTorch so it shares the device/stack
with the TD3 networks.

Encoder architectures and decoder modes are described below.

Encoders (`arch`):
  * "transformer" (default): append a learnable `<rl>` token to
        the prefix sequence `[z_1:M, e_rl]`, run a TransformerEncoder with a
        key-padding mask, and read out the `<rl>` position as `z_rl` (Eq 1).
  * "attn_pool"  : a single learnable query attends once over the prefix tokens
        -> z_rl. Roughly a one-layer transformer.
  * "four_query_readout": four learned queries cross-attend one or more times
        to a projected full-token memory, pass through query-only FFNs, and
        concatenate to `z_rl`. This encoder-only control shares the exact
        readout module used by online TD3 token-readout experiments.
  * "mean_mlp"   : masked-mean -> MLP -> z_rl.

Decoders (`decoder_mode`):
  * "self_attention" (RLinf ManiSkill stage-1): concatenate the projected RL
        token with learned prefix queries, run non-causal self-attention, and
        reconstruct every prefix position in parallel.  The decoder never sees
        ground-truth prefix tokens, so all sample-specific information must pass
        through `z_rl`.
  * "autoregressive" (paper Eq 2, default): a causal decoder-only transformer
        reconstructs `z_bar_i = h(d([z_rl, z_bar_1:i-1]))` with teacher forcing.
  * "parallel"   : learnable position queries cross-attend to `z_rl` as memory
        and emit all `[M, emb]` tokens in one shot. This matches openpi-RLT's
        no-teacher-forcing information constraint, but not RLinf's exact decoder.

`z_rl` defaults to `rl_token_dim == emb_dim` (the paper compresses the *sequence*
dimension M->1, not the feature dimension). The transformer's internal width
`d_model` is separate and also defaults to `emb_dim`; lower it for faster/lighter
ablations.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.nn import functional as nn_functional

RLTokenArch = Literal[
    "transformer",
    "rlinf_transformer",
    "attn_pool",
    "four_query_readout",
    "four_query_siglip_prompt",
    "four_query_native_kv",
    "four_query_action_attention",
    "four_query_action_attention_v2",
    "mean_mlp",
]
DecoderMode = Literal["autoregressive", "parallel", "self_attention", "none"]
QueryGroupMode = Literal[
    "all",
    "image_prompt_2x2",
    "image_image_prompt_all",
    "image_all_wrist_prompt_all",
    "base_wrist_prompt_all",
    "wrist_side_prompt_all",
    "base_side_prompt_all",
    "base_wrist_side_all",
    "base_wrist_side_prompt_all",
    "base_wrist_side_image_all",
    "base_wrist_image_all",
    "base_wrist_image_all_global",
]


# ---------------------------------------------------------------------------
# Config.
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RLTokenConfig:
    emb_dim: int = 2048
    # Prefix length the AE operates over. With language tokens dropped this is
    # the number of image tokens (e.g. 768 for pi05_libero); otherwise the full
    # padded prefix length. Set from the dataset `meta.json` at train time.
    max_tokens: int = 768
    # z_rl dimensionality. Paper = emb_dim (sequence compression, NOT feature
    # compression). Lowering it is only an ablation.
    rl_token_dim: int = 2048

    arch: RLTokenArch = "transformer"
    decoder_mode: DecoderMode = "autoregressive"

    # ---- transformer encoder/decoder dims (used by arch="transformer") ----
    # Internal transformer width. Defaults to emb_dim when left as 0 (see
    # __post_init__), so the `<rl>` readout is a genuine emb_dim bottleneck.
    d_model: int = 0
    n_heads: int = 8
    ff_dim: int = 4096
    enc_layers: int = 2
    dec_layers: int = 2
    dropout: float = 0.0

    # ---- mean_mlp / attn_pool fallbacks ----
    enc_hidden: int = 512
    enc_mlp_layers: int = 2
    attn_heads: int = 4

    # ---- lightweight four-query full-token readout ----
    query_num_queries: int = 4
    query_hidden_dim: int = 512
    query_num_heads: int = 8
    query_ff_multiplier: int = 4
    query_num_layers: int = 1
    query_num_self_attention_layers: int = 0
    # Parameter-matched query-interaction ablation. After the single cross
    # block, the final (global) slot receives a cosine-weighted mixture of the
    # other three slots through one zero-initialized learned scalar gate.
    query_global_cosine_mixing: bool = False
    query_global_cosine_temperature: float = 0.1
    # Fixed per-query visibility. "all" is the original V559 readout.
    query_group_mode: QueryGroupMode = "all"
    query_image_token_count: int = 0
    query_tokens_per_image: int = 0

    # ---- optim (consumed by the training script, stored for provenance) ----
    lr: float = 3e-4
    weight_decay: float = 0.0

    # Data readout point; metadata only, never changes the encoder architecture.
    prefix_hidden_source: Literal[
        "final_norm",
        "h17_input_norm",
        "siglip_last_hidden_state",
        "siglip_native_plus_input_language",
        "resnet10_layer4_spatial",
    ] = "final_norm"

    def __post_init__(self) -> None:
        if self.prefix_hidden_source not in (
            "final_norm",
            "h17_input_norm",
            "siglip_last_hidden_state",
            "siglip_native_plus_input_language",
            "resnet10_layer4_spatial",
        ):
            raise ValueError("Unknown AE prefix hidden source")
        if self.arch == "four_query_siglip_prompt" or self.prefix_hidden_source == "siglip_native_plus_input_language":
            from openpi.rlt.siglip_prompt_fourq import validate_config

            validate_config(self)
        if self.d_model is None or int(self.d_model) <= 0:
            self.d_model = int(self.emb_dim)
        if self.arch in (
            "four_query_readout",
            "four_query_siglip_prompt",
            "four_query_native_kv",
            "four_query_action_attention",
            "four_query_action_attention_v2",
        ):
            allowed_modes = ("none", "autoregressive") if self.arch == "four_query_readout" else ("none",)
            if self.decoder_mode not in allowed_modes:
                raise ValueError(f"{self.arch} requires decoder_mode in {allowed_modes}")
            if self.decoder_mode == "autoregressive" and self.rl_token_dim != self.d_model:
                raise ValueError("four_query_readout AR-GT requires rl_token_dim == d_model")
            values = (
                self.query_num_queries,
                self.query_hidden_dim,
                self.query_num_heads,
                self.query_ff_multiplier,
                self.query_num_layers,
            )
            if min(values) <= 0:
                raise ValueError("four-query readout dimensions must be positive")
            if self.query_num_self_attention_layers < 0:
                raise ValueError("query_num_self_attention_layers must be non-negative")
            if self.query_global_cosine_temperature <= 0:
                raise ValueError("query_global_cosine_temperature must be positive")
            if self.query_global_cosine_mixing:
                if self.query_num_queries != 4:
                    raise ValueError("query_global_cosine_mixing requires exactly four queries")
                if self.query_num_layers != 1 or self.query_num_self_attention_layers != 0:
                    raise ValueError(
                        "query_global_cosine_mixing is the one-cross/no-self-block ablation and requires "
                        "query_num_layers=1 and query_num_self_attention_layers=0"
                    )
            if self.query_hidden_dim % self.query_num_heads:
                raise ValueError("query_hidden_dim must be divisible by query_num_heads")
            if self.query_num_queries * self.query_hidden_dim != self.rl_token_dim:
                raise ValueError(
                    "query_num_queries * query_hidden_dim must equal rl_token_dim: "
                    f"{self.query_num_queries} * {self.query_hidden_dim} != {self.rl_token_dim}"
                )
            if self.arch == "four_query_native_kv":
                if self.emb_dim % 2 or self.emb_dim // 2 != 256:
                    raise ValueError("four_query_native_kv requires 256D native K and 256D native V")
                if self.query_num_layers != 1 or self.query_num_self_attention_layers != 0:
                    raise ValueError(
                        "four_query_native_kv uses one native cross-attention layer and no query self-attention"
                    )
                if self.query_global_cosine_mixing:
                    raise ValueError("four_query_native_kv does not use global cosine mixing")
                if self.query_group_mode != "base_wrist_prompt_all":
                    raise ValueError("four_query_native_kv requires base_wrist_prompt_all routing")
                if self.query_num_queries != 4 or self.query_num_heads != 8:
                    raise ValueError("four_query_native_kv requires four queries and eight 256D attention heads")
                if not (0 < 2 * self.query_tokens_per_image <= self.query_image_token_count < self.max_tokens):
                    raise ValueError("four_query_native_kv requires two image slots and trailing prompt/state slots")
            if self.arch in ("four_query_action_attention", "four_query_action_attention_v2"):
                widths = (336, 1056) if self.arch.endswith("_v2") else (336,)
                if self.emb_dim not in widths or self.query_num_queries != 4 or self.query_num_heads != 8:
                    raise ValueError("four_query_action_attention requires packed V256+A10x8 and four 8-head queries")
                if self.query_num_layers != 1 or self.query_num_self_attention_layers != 0:
                    raise ValueError("four_query_action_attention requires one cross layer and no self-attention")
                if self.query_global_cosine_mixing or self.query_group_mode != "base_wrist_prompt_all":
                    raise ValueError("four_query_action_attention requires fixed base/wrist/prompt/global routing")
                if (self.max_tokens, self.query_image_token_count, self.query_tokens_per_image) != (968, 768, 256):
                    raise ValueError("four_query_action_attention requires the Base30k full prefix layout")
            if self.query_group_mode not in (
                "all",
                "image_prompt_2x2",
                "image_image_prompt_all",
                "image_all_wrist_prompt_all",
                "base_wrist_prompt_all",
                "wrist_side_prompt_all",
                "base_side_prompt_all",
                "base_wrist_side_all",
                "base_wrist_side_prompt_all",
                "base_wrist_side_image_all",
                "base_wrist_image_all",
                "base_wrist_image_all_global",
            ):
                raise ValueError(f"Unknown query_group_mode: {self.query_group_mode}")


# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------


class NativeKVFourQueryReadout(nn.Module):
    """Action-trained structured queries against frozen VLM's native K/V.

    Input tokens are ``concat(rotary_key, value)`` from the final VLM layer,
    each 256D. No learned K/V projection is inserted: scores are Q·K and
    contexts are attention·V, as in the frozen Base Action Expert. The learned
    4Q block maps four 2048D head-concatenated contexts to 4×512D = 2048D.
    """

    def __init__(self, cfg: RLTokenConfig):
        super().__init__()
        self.token_count = cfg.max_tokens
        self.head_dim = cfg.emb_dim // 2
        self.num_heads = cfg.query_num_heads
        self.num_queries = cfg.query_num_queries
        hidden = cfg.query_hidden_dim
        self._queries = nn.Parameter(torch.randn(1, self.num_queries, hidden) * 0.02)
        self._query_norm = nn.LayerNorm(hidden)
        self._q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=False)
        self._context_proj = nn.Linear(self.num_heads * self.head_dim, hidden)
        self._ff_norm = nn.LayerNorm(hidden)
        self._ff = nn.Sequential(
            nn.Linear(hidden, hidden * cfg.query_ff_multiplier),
            nn.GELU(),
            nn.Linear(hidden * cfg.query_ff_multiplier, hidden),
        )
        self._output_norm = nn.LayerNorm(hidden)

        allowed = torch.zeros(self.num_queries, self.token_count, dtype=torch.bool)
        slot = cfg.query_tokens_per_image
        allowed[0, :slot] = True
        allowed[1, slot : 2 * slot] = True
        allowed[2, cfg.query_image_token_count :] = True
        allowed[3, :] = True
        self.register_buffer("_query_allowed_tokens", allowed, persistent=False)

    def _forward_impl(
        self, tokens: torch.Tensor, token_mask: torch.Tensor, *, return_attention: bool
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3 or tokens.shape[1:] != (self.token_count, 2 * self.head_dim):
            raise ValueError(f"native VLM K/V tokens must be [B,{self.token_count},{2 * self.head_dim}]")
        if token_mask.shape != tokens.shape[:2]:
            raise ValueError("native VLM K/V token mask shape mismatch")
        valid = token_mask.bool()[:, None, :] & self._query_allowed_tokens[None]
        if not torch.all(valid.any(dim=-1)):
            raise ValueError("every structured query must see at least one valid VLM K/V token")

        key, value = tokens.split(self.head_dim, dim=-1)
        queries = self._queries.expand(tokens.shape[0], -1, -1)
        q = self._q_proj(self._query_norm(queries))
        q = q.reshape(tokens.shape[0], self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.einsum("bhqd,btd->bhqt", q.float(), key.float()) * self.head_dim**-0.5
        scores = scores.masked_fill(~valid[:, None], torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        context = torch.einsum("bhqt,btd->bhqd", weights, value.float())
        context = context.transpose(1, 2).contiguous().reshape(tokens.shape[0], self.num_queries, -1)
        queries = queries + self._context_proj(context.to(queries.dtype))
        queries = queries + self._ff(self._ff_norm(queries))
        representation = self._output_norm(queries).reshape(tokens.shape[0], -1)
        if return_attention:
            return representation, weights[:, None]
        return representation

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        result = self._forward_impl(tokens, token_mask, return_attention=False)
        assert isinstance(result, torch.Tensor)
        return result

    def forward_with_attention(
        self, tokens: torch.Tensor, token_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = self._forward_impl(tokens, token_mask, return_attention=True)
        assert isinstance(result, tuple)
        return result


class ActionAttentionFourQueryReadout(nn.Module):
    """Structured 4Q over frozen Base30k t≈0.1 Action-Q→VLM-K/V maps.

    Packed rows contain VLM V[256] and the eight-head attention probabilities
    of frozen Action Expert q0--q9 [80]. Four learned queries first choose a
    sample-conditioned mixture of those ten action queries, then each follows
    its fixed base/wrist/prompt/global route over the original prefix grid.
    No new Q replaces the frozen Action Expert's VLM cross-attention.
    """

    def __init__(self, cfg: RLTokenConfig):
        super().__init__()
        self.token_count = cfg.max_tokens
        self.hidden = cfg.query_hidden_dim
        self.num_queries = 4
        self.num_heads = 8
        self.action_horizon = 10
        self.input_width = cfg.emb_dim
        self.candidate_count = (cfg.emb_dim - 256) // 8
        self.normalize_before_mix = cfg.arch == "four_query_action_attention_v2"
        self._queries = nn.Parameter(torch.randn(1, 4, self.hidden) * 0.02)
        self._action_context_norm = nn.LayerNorm(2048)
        self._action_context_proj = nn.Linear(2048, self.hidden)
        self._query_norm = nn.LayerNorm(self.hidden)
        self._action_memory_norm = nn.LayerNorm(self.hidden)
        self._context_proj = nn.Linear(2048, self.hidden)
        self._ff_norm = nn.LayerNorm(self.hidden)
        self._ff = nn.Sequential(
            nn.Linear(self.hidden, self.hidden * cfg.query_ff_multiplier),
            nn.GELU(),
            nn.Linear(self.hidden * cfg.query_ff_multiplier, self.hidden),
        )
        self._output_norm = nn.LayerNorm(self.hidden)
        allowed = torch.zeros(4, self.token_count, dtype=torch.bool)
        allowed[0, :256] = True
        allowed[1, 256:512] = True
        allowed[2, 768:] = True
        allowed[3, :] = True
        self.register_buffer("_query_allowed_tokens", allowed, persistent=False)

    def _forward_impl(
        self, tokens: torch.Tensor, token_mask: torch.Tensor, *, return_attention: bool
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if tokens.ndim != 3 or tokens.shape[1:] != (self.token_count, self.input_width):
            raise ValueError(f"packed Action-Q/VLM-V tokens must be [B,{self.token_count},{self.input_width}]")
        if token_mask.shape != tokens.shape[:2]:
            raise ValueError("packed Action-Q/VLM-V mask shape mismatch")
        values = tokens[..., :256].float()
        weights = tokens[..., 256:].reshape(tokens.shape[0], self.token_count, self.candidate_count, 8)
        weights = weights.permute(0, 3, 2, 1).float()
        weights = weights.masked_fill(~token_mask[:, None, None, :].bool(), 0.0)
        if torch.any(weights < 0):
            raise ValueError("frozen Action Expert attention probabilities must be non-negative")

        # A slot's mixture is conditioned only on its own permitted prefix
        # region. This keeps base/wrist/prompt routing strict, not merely a
        # post-hoc mask on an all-prefix query state.
        valid = token_mask[:, None, :].bool() & self._query_allowed_tokens[None]
        routed_action_weights = weights[:, :, None] * valid[:, None, :, None, :]
        action_mass = routed_action_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        action_context = torch.einsum("bhiap,bpd->bhiad", routed_action_weights / action_mass, values)
        action_context = action_context.permute(0, 2, 3, 1, 4).reshape(tokens.shape[0], 4, self.candidate_count, 2048)
        action_memory = self._action_context_proj(self._action_context_norm(action_context))
        queries = self._queries.expand(tokens.shape[0], -1, -1)
        mix_scores = (
            torch.einsum("bid,biad->bia", self._query_norm(queries), self._action_memory_norm(action_memory))
            * self.hidden**-0.5
        )
        if self.normalize_before_mix:
            # FP16 storage can zero very small attention masses. Exclude a
            # candidate only if all heads are empty; empty heads contribute 0.
            candidate_valid = routed_action_weights.sum(dim=-1).sum(dim=1) > 0
            if torch.any(~candidate_valid.any(dim=-1)):
                raise ValueError("a structured route has no nonzero candidate attention")
            mix_scores = mix_scores.masked_fill(~candidate_valid, -torch.inf)
        mix = torch.softmax(mix_scores.float(), dim=-1)

        if self.normalize_before_mix:
            # V584/V585: uniform learned scores reproduce the uniform mean of
            # per-candidate route-normalized contexts, independent of raw mass.
            slot_weights = torch.einsum("bia,bhiap->bhip", mix, routed_action_weights / action_mass)
            slot_context = torch.einsum("bia,biad->bid", mix, action_context)
            queries = queries + self._context_proj(slot_context.to(queries.dtype))
            queries = queries + self._ff(self._ff_norm(queries))
            representation = self._output_norm(queries).reshape(tokens.shape[0], -1)
            if return_attention:
                return representation, slot_weights[:, None]
            return representation

        # Reuse the frozen AE->VLM attention itself, then apply V580-style
        # within-scope renormalization before multiplying by native VLM V.
        slot_weights = torch.einsum("bia,bhap->bhip", mix, weights)
        slot_weights = slot_weights.masked_fill(~valid[:, None], 0.0)
        denominator = slot_weights.sum(dim=-1, keepdim=True)
        if torch.any(denominator <= 0):
            raise ValueError("a structured 4Q route has zero frozen AE attention mass")
        slot_weights = slot_weights / denominator
        slot_context = torch.einsum("bhip,bpd->bhid", slot_weights, values)
        slot_context = slot_context.permute(0, 2, 1, 3).reshape(tokens.shape[0], 4, 2048)
        queries = queries + self._context_proj(slot_context.to(queries.dtype))
        queries = queries + self._ff(self._ff_norm(queries))
        representation = self._output_norm(queries).reshape(tokens.shape[0], -1)
        if return_attention:
            return representation, slot_weights[:, None]
        return representation

    def forward(self, tokens: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        result = self._forward_impl(tokens, token_mask, return_attention=False)
        assert isinstance(result, torch.Tensor)
        return result

    def forward_with_attention(
        self, tokens: torch.Tensor, token_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        result = self._forward_impl(tokens, token_mask, return_attention=True)
        assert isinstance(result, tuple)
        return result


def _mlp(in_dim: int, out_dim: int, hidden: int, n_layers: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for _ in range(max(0, n_layers)):
        layers.append(nn.Linear(last, hidden))
        layers.append(nn.ReLU(inplace=True))
        last = hidden
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x: [B,M,emb], mask: [B,M] (0/1) -> [B,emb], averaged over valid tokens."""
    m = mask.to(x.dtype).unsqueeze(-1)  # [B,M,1]
    denom = m.sum(dim=1).clamp_min(1.0)  # [B,1]
    return (x * m).sum(dim=1) / denom


def _causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Boolean attention mask [L,L]: True = NOT allowed to attend (above diag).

    Kept bool (rather than additive float) so it matches the bool
    `src_key_padding_mask` and avoids PyTorch's mixed-type deprecation path.
    """
    return torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)


def _sinusoidal_pe_init(seq_len: int, embed_dim: int) -> torch.Tensor:
    """Match the trainable sinusoidal initialisation in RLinf's RLT port."""
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / embed_dim))
    pe = torch.zeros(seq_len, embed_dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe


class _RLinfGeGLU(nn.Module):
    """The GeGLU sub-layer used by RLinf's current third-party RLT implementation."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim * 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(inputs).chunk(2, dim=-1)
        return x * nn_functional.gelu(gate)


class _RLinfSelfAttentionLayer(nn.Module):
    """Pre-LN self-attention plus RLinf's large GeGLU FFN."""

    def __init__(self, dim: int, *, num_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        mlp_dim = int(dim * mlp_ratio)
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.Dropout(dropout),
            _RLinfGeGLU(mlp_dim),
            nn.Linear(mlp_dim, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        causal: bool = False,
    ) -> torch.Tensor:
        key_padding_mask = None if mask is None else ~mask.to(device=x.device, dtype=torch.bool)
        residual = x
        x_norm = self.self_norm(x)
        attn_mask = _causal_mask(x.shape[1], x.device) if causal else None
        x = self.self_attn(
            x_norm,
            x_norm,
            x_norm,
            key_padding_mask=key_padding_mask,
            attn_mask=attn_mask,
            need_weights=False,
        )[0]
        x = residual + x
        return x + self.mlp(self.mlp_norm(x))

    def incremental_step(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """One causal inference step with an explicit K/V cache.

        This is used only for the AR decoder's held-out free-running diagnostic.
        Training still uses the regular full-sequence causal attention above.
        """
        if x.shape[1] != 1:
            raise ValueError(f"incremental_step expects one token, got shape={tuple(x.shape)}")
        residual = x
        x_norm = self.self_norm(x)
        qkv = nn_functional.linear(x_norm, self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.chunk(3, dim=-1)
        b, _, d = q.shape
        h = self.self_attn.num_heads
        head_dim = d // h

        def split_heads(value: torch.Tensor) -> torch.Tensor:
            return value.view(b, 1, h, head_dim).transpose(1, 2)

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        attn = nn_functional.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=0.0,
            is_causal=False,
        )
        attn = attn.transpose(1, 2).reshape(b, 1, d)
        attn = self.self_attn.out_proj(attn)
        x = residual + attn
        x = x + self.mlp(self.mlp_norm(x))
        return x, (k, v)


class _RLinfEncoder(nn.Module):
    """Exact information flow of RLinf's current PyTorch RLT encoder port."""

    def __init__(self, cfg: RLTokenConfig):
        super().__init__()
        d = cfg.d_model
        self.input_proj = nn.Linear(cfg.emb_dim, d) if cfg.emb_dim != d else nn.Identity()
        self.rl_token_embed = nn.Parameter(_sinusoidal_pe_init(1, d))
        self.prefix_pos_enc = nn.Parameter(_sinusoidal_pe_init(cfg.max_tokens, d))
        self.rl_token_pos_enc = nn.Parameter(_sinusoidal_pe_init(1, d))
        self.layers = nn.ModuleList(
            [
                _RLinfSelfAttentionLayer(
                    d,
                    num_heads=cfg.n_heads,
                    mlp_ratio=cfg.ff_dim / d,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.enc_layers)
            ]
        )

    def forward(self, prefix_out: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, m, _ = prefix_out.shape
        prefix = self.input_proj(prefix_out) + self.prefix_pos_enc[:m]
        rl = (self.rl_token_embed + self.rl_token_pos_enc).unsqueeze(0).expand(b, -1, -1)
        x = torch.cat([prefix, rl.to(dtype=prefix.dtype)], dim=1)
        valid = torch.cat([mask.to(torch.bool), torch.ones(b, 1, dtype=torch.bool, device=mask.device)], dim=1)
        for layer in self.layers:
            x = layer(x, valid)
        return x[:, -1]


class _RLinfDecoder(nn.Module):
    """RLinf's non-causal learned-prefix-token decoder; no target values enter."""

    def __init__(self, cfg: RLTokenConfig):
        super().__init__()
        d = cfg.d_model
        self.prefix_token_embed = nn.Parameter(_sinusoidal_pe_init(cfg.max_tokens, d))
        self.prefix_pos_enc = nn.Parameter(_sinusoidal_pe_init(cfg.max_tokens, d))
        self.rl_token_pos_enc = nn.Parameter(_sinusoidal_pe_init(1, d))
        self.layers = nn.ModuleList(
            [
                _RLinfSelfAttentionLayer(
                    d,
                    num_heads=cfg.n_heads,
                    mlp_ratio=cfg.ff_dim / d,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.dec_layers)
            ]
        )
        self.output_proj = nn.Linear(d, cfg.emb_dim) if d != cfg.emb_dim else nn.Identity()

    def forward(self, z_rl: torch.Tensor, target_seq_len: int) -> torch.Tensor:
        b = z_rl.shape[0]
        rl = z_rl.unsqueeze(1) + self.rl_token_pos_enc[:1]
        prefix = (
            (self.prefix_token_embed[:target_seq_len] + self.prefix_pos_enc[:target_seq_len])
            .unsqueeze(0)
            .expand(b, -1, -1)
        )
        x = torch.cat([rl, prefix.to(dtype=rl.dtype)], dim=1)
        for layer in self.layers:
            x = layer(x)
        return self.output_proj(x[:, -target_seq_len:])


class _RLinfAutoregressiveDecoder(nn.Module):
    """Matched RLinf-large decoder with causal ground-truth teacher forcing.

    Position 0 receives only ``z_rl`` and predicts prefix token 0. Position i
    receives stop-grad ground-truth token i-1 and predicts token i. Therefore
    the target token being scored is never visible at its own or a future
    position, while earlier ground-truth tokens are available exactly as in
    teacher forcing.
    """

    def __init__(self, cfg: RLTokenConfig):
        super().__init__()
        d = cfg.d_model
        self.input_proj = nn.Linear(cfg.emb_dim, d) if cfg.emb_dim != d else nn.Identity()
        self.prefix_pos_enc = nn.Parameter(_sinusoidal_pe_init(cfg.max_tokens, d))
        self.rl_token_pos_enc = nn.Parameter(_sinusoidal_pe_init(1, d))
        self.layers = nn.ModuleList(
            [
                _RLinfSelfAttentionLayer(
                    d,
                    num_heads=cfg.n_heads,
                    mlp_ratio=cfg.ff_dim / d,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.dec_layers)
            ]
        )
        self.output_proj = nn.Linear(d, cfg.emb_dim) if d != cfg.emb_dim else nn.Identity()

    def forward(
        self,
        z_rl: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b, m, _ = target.shape
        first = z_rl.unsqueeze(1) + self.rl_token_pos_enc[:1]
        if m > 1:
            previous = self.input_proj(target.detach()[:, : m - 1])
            x = torch.cat([first, previous], dim=1)
        else:
            x = first
        x = x + self.prefix_pos_enc[:m].unsqueeze(0)
        if mask is not None and m > 1:
            valid = torch.cat(
                [
                    torch.ones(b, 1, dtype=torch.bool, device=mask.device),
                    mask[:, : m - 1].to(torch.bool),
                ],
                dim=1,
            )
        else:
            valid = None
        for layer in self.layers:
            x = layer(x, valid, causal=True)
        return self.output_proj(x)

    @torch.no_grad()
    def generate(self, z_rl: torch.Tensor, target_seq_len: int) -> torch.Tensor:
        """Strict free-running reconstruction with per-layer K/V caches."""
        if target_seq_len <= 0 or target_seq_len > self.prefix_pos_enc.shape[0]:
            raise ValueError(f"target_seq_len must be in [1,{self.prefix_pos_enc.shape[0]}], got {target_seq_len}")
        caches: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.layers)
        current = z_rl.unsqueeze(1) + self.rl_token_pos_enc[:1]
        outputs: list[torch.Tensor] = []
        for position in range(target_seq_len):
            x = current + self.prefix_pos_enc[position : position + 1].unsqueeze(0)
            for index, layer in enumerate(self.layers):
                x, caches[index] = layer.incremental_step(x, caches[index])
            prediction = self.output_proj(x)
            outputs.append(prediction)
            current = self.input_proj(prediction)
        return torch.cat(outputs, dim=1)


# ---------------------------------------------------------------------------
# Autoencoder.
# ---------------------------------------------------------------------------


class RLTokenAutoencoder(nn.Module):
    def __init__(self, cfg: RLTokenConfig):
        super().__init__()
        self._cfg = cfg
        d = cfg.d_model

        if cfg.arch == "rlinf_transformer":
            if cfg.decoder_mode not in ("self_attention", "autoregressive"):
                raise ValueError("rlinf_transformer requires decoder_mode='self_attention' or 'autoregressive'")
            if cfg.rl_token_dim != d:
                raise ValueError(
                    "rlinf_transformer directly passes the encoder token to the decoder, "
                    f"so rl_token_dim ({cfg.rl_token_dim}) must equal d_model ({d})"
                )
            self._rlinf_encoder = _RLinfEncoder(cfg)
            if cfg.decoder_mode == "self_attention":
                self._rlinf_decoder = _RLinfDecoder(cfg)
            else:
                self._rlinf_decoder = _RLinfAutoregressiveDecoder(cfg)
            return

        if cfg.arch in ("four_query_readout", "four_query_siglip_prompt"):
            # Keep one implementation contract with the Critic-supervised
            # online control. Import lazily to avoid making the historical AE
            # module depend on TD3 unless this architecture is selected.
            from openpi.rlt.td3 import FourQueryTokenReadout

            self._four_query_readout = FourQueryTokenReadout(
                input_dim=cfg.emb_dim,
                token_count=cfg.max_tokens,
                num_queries=cfg.query_num_queries,
                hidden_dim=cfg.query_hidden_dim,
                num_heads=cfg.query_num_heads,
                ff_multiplier=cfg.query_ff_multiplier,
                output_dim=cfg.rl_token_dim,
                num_layers=cfg.query_num_layers,
                num_self_attention_layers=cfg.query_num_self_attention_layers,
                global_cosine_mixing=cfg.query_global_cosine_mixing,
                global_cosine_temperature=cfg.query_global_cosine_temperature,
                query_group_mode=cfg.query_group_mode,
                image_token_count=cfg.query_image_token_count,
                tokens_per_image=cfg.query_tokens_per_image,
            )
            if cfg.arch == "four_query_siglip_prompt":
                from openpi.rlt.siglip_prompt_fourq import install_projection

                install_projection(self._four_query_readout, cfg)
            if cfg.decoder_mode == "autoregressive":
                # Independent, training-only RLT AR-GT reconstruction branch.
                # Modules initialize on CPU before .to(device). Preserve the
                # RNG stream used by the existing downstream action head.
                with torch.random.fork_rng(devices=[]):
                    self._rlinf_decoder = _RLinfAutoregressiveDecoder(cfg)
            return

        if cfg.arch == "four_query_native_kv":
            self._four_query_native_kv = NativeKVFourQueryReadout(cfg)
            return

        if cfg.arch in ("four_query_action_attention", "four_query_action_attention_v2"):
            self._four_query_action_attention = ActionAttentionFourQueryReadout(cfg)
            return

        # -- Encoder --------------------------------------------------------
        if cfg.arch == "transformer":
            self._enc_in_proj = nn.Linear(cfg.emb_dim, d)
            self._enc_pos = nn.Parameter(torch.zeros(1, cfg.max_tokens, d))
            self._rl_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.ff_dim,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self._encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.enc_layers)
            self._z_readout = nn.Linear(d, cfg.rl_token_dim)
        elif cfg.arch == "attn_pool":
            self._query = nn.Parameter(torch.randn(1, 1, cfg.emb_dim) * 0.02)
            self._attn = nn.MultiheadAttention(embed_dim=cfg.emb_dim, num_heads=cfg.attn_heads, batch_first=True)
            self._enc = _mlp(cfg.emb_dim, cfg.rl_token_dim, cfg.enc_hidden, cfg.enc_mlp_layers)
        elif cfg.arch == "mean_mlp":
            self._enc = _mlp(cfg.emb_dim, cfg.rl_token_dim, cfg.enc_hidden, cfg.enc_mlp_layers)
        else:
            raise ValueError(f"Unknown arch: {cfg.arch}")

        # -- Decoder (only the configured mode is built) --------------------
        self._dec_z_proj = nn.Linear(cfg.rl_token_dim, d)
        self._dec_pos = nn.Parameter(torch.zeros(1, cfg.max_tokens, d))
        self._dec_out_proj = nn.Linear(d, cfg.emb_dim)

        if cfg.decoder_mode == "autoregressive":
            self._dec_in_proj = nn.Linear(cfg.emb_dim, d)
            dec_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.ff_dim,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self._decoder = nn.TransformerEncoder(dec_layer, num_layers=cfg.dec_layers)
        elif cfg.decoder_mode == "parallel":
            dec_layer = nn.TransformerDecoderLayer(
                d_model=d,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.ff_dim,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self._decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.dec_layers)
        elif cfg.decoder_mode == "self_attention":
            # RLinf's ManiSkill RLT decoder receives only one sample-dependent
            # token (`z_rl`) plus M learned prefix queries. There is deliberately
            # no target projection and no causal mask: queries may communicate
            # with one another, but the true prefix is never an input.
            self._dec_rl_pos = nn.Parameter(torch.zeros(1, 1, d))
            self._dec_queries = nn.Parameter(torch.randn(1, cfg.max_tokens, d) * 0.02)
            dec_layer = nn.TransformerEncoderLayer(
                d_model=d,
                nhead=cfg.n_heads,
                dim_feedforward=cfg.ff_dim,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self._decoder = nn.TransformerEncoder(dec_layer, num_layers=cfg.dec_layers)
        else:
            raise ValueError(f"Unknown decoder_mode: {cfg.decoder_mode}")

    @property
    def cfg(self) -> RLTokenConfig:
        return self._cfg

    @property
    def global_query_mix_gate(self) -> torch.Tensor | None:
        if self._cfg.arch not in ("four_query_readout", "four_query_siglip_prompt"):
            return None
        return self._four_query_readout.global_query_mix_gate

    # -- encode -----------------------------------------------------------

    def encode(self, prefix_out: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """[B,M,emb], [B,M] -> [B, rl_token_dim]."""
        if self._cfg.arch == "rlinf_transformer":
            return self._rlinf_encoder(prefix_out, mask)

        if self._cfg.arch in ("four_query_readout", "four_query_siglip_prompt"):
            return self._four_query_readout(prefix_out, mask)

        if self._cfg.arch == "four_query_native_kv":
            return self._four_query_native_kv(prefix_out, mask)
        if self._cfg.arch in ("four_query_action_attention", "four_query_action_attention_v2"):
            return self._four_query_action_attention(prefix_out, mask)

        if self._cfg.arch == "transformer":
            b, m, _ = prefix_out.shape
            h = self._enc_in_proj(prefix_out) + self._enc_pos[:, :m]  # [B,M,d]
            rl = self._rl_token.expand(b, -1, -1)  # [B,1,d]
            seq = torch.cat([h, rl], dim=1)  # [B,M+1,d]
            # key_padding_mask: True = ignore. mask is 1 for valid; rl token always valid.
            valid = torch.cat(
                [mask.to(torch.bool), torch.ones(b, 1, dtype=torch.bool, device=prefix_out.device)],
                dim=1,
            )
            out = self._encoder(seq, src_key_padding_mask=~valid)  # [B,M+1,d]
            return self._z_readout(out[:, -1])  # <rl> position -> [B, rl_token_dim]

        if self._cfg.arch == "attn_pool":
            b = prefix_out.shape[0]
            q = self._query.expand(b, -1, -1)  # [B,1,emb]
            key_padding_mask = mask <= 0  # True = ignore
            attn_out, _ = self._attn(q, prefix_out, prefix_out, key_padding_mask=key_padding_mask)
            return self._enc(attn_out.squeeze(1))

        # mean_mlp
        pooled = masked_mean(prefix_out, mask)  # [B,emb]
        return self._enc(pooled)

    def encode_with_attention(
        self,
        prefix_out: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode and expose [B, layer, head, query, token] attention maps."""
        if self._cfg.arch == "four_query_native_kv":
            return self._four_query_native_kv.forward_with_attention(prefix_out, mask)
        if self._cfg.arch in ("four_query_action_attention", "four_query_action_attention_v2"):
            return self._four_query_action_attention.forward_with_attention(prefix_out, mask)
        if self._cfg.arch not in ("four_query_readout", "four_query_siglip_prompt"):
            raise ValueError("attention maps are only available for four-query readouts")
        return self._four_query_readout.forward_with_attention(prefix_out, mask)

    def encode_with_all_attention(
        self,
        prefix_out: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Also expose [B, self_layer, head, query, query] self-attention."""
        if self._cfg.arch not in ("four_query_readout", "four_query_siglip_prompt"):
            raise ValueError("attention maps are only available for four_query_readout")
        return self._four_query_readout.forward_with_all_attention(prefix_out, mask)

    # -- decode -----------------------------------------------------------

    def decode(
        self,
        z_rl: torch.Tensor,
        target: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[B, rl_token_dim] (+target/mask for AR) -> z_hat [B, M, emb].

        For "parallel" and "self_attention" modes, target values are ignored;
        when supplied, only their sequence length is used. For "autoregressive"
        mode `target` (the stop-grad VLA embeddings) is required for teacher
        forcing; M is inferred from it.
        """
        if self._cfg.arch == "four_query_readout" and self._cfg.decoder_mode == "autoregressive":
            if target is None:
                raise ValueError("four_query_readout AR-GT decode requires `target` for teacher forcing")
            return self._rlinf_decoder(z_rl, target, mask)

        if self._cfg.arch in (
            "four_query_readout",
            "four_query_siglip_prompt",
            "four_query_native_kv",
            "four_query_action_attention",
            "four_query_action_attention_v2",
        ):
            raise ValueError(f"{self._cfg.arch} is encoder-only and has no decoder")

        if self._cfg.arch == "rlinf_transformer":
            if self._cfg.decoder_mode == "self_attention":
                m = self._cfg.max_tokens if target is None else target.shape[1]
                return self._rlinf_decoder(z_rl, m)
            if target is None:
                raise ValueError("rlinf autoregressive decode requires `target` for teacher forcing")
            return self._rlinf_decoder(z_rl, target, mask)

        if self._cfg.decoder_mode == "parallel":
            b = z_rl.shape[0]
            m = self._cfg.max_tokens if target is None else target.shape[1]
            memory = self._dec_z_proj(z_rl).unsqueeze(1)  # [B,1,d]
            queries = self._dec_pos[:, :m].expand(b, -1, -1)  # [B,M,d]
            out = self._decoder(tgt=queries, memory=memory)  # [B,M,d]
            return self._dec_out_proj(out)

        if self._cfg.decoder_mode == "self_attention":
            b = z_rl.shape[0]
            m = self._cfg.max_tokens if target is None else target.shape[1]
            z = self._dec_z_proj(z_rl).unsqueeze(1) + self._dec_rl_pos  # [B,1,d]
            queries = (self._dec_queries[:, :m] + self._dec_pos[:, :m]).expand(b, -1, -1)
            seq = torch.cat([z, queries], dim=1)  # [B,1+M,d]
            out = self._decoder(seq)  # non-causal self-attention
            return self._dec_out_proj(out[:, 1:])

        # autoregressive (teacher forcing, parallel over the sequence at train time)
        if target is None:
            raise ValueError("autoregressive decode requires `target` for teacher forcing.")
        b, m, _ = target.shape
        tgt = target.detach()  # z_bar = sg(z)
        bos = self._dec_z_proj(z_rl).unsqueeze(1)  # [B,1,d]  (sequence position 0)
        if m > 1:
            prev = self._dec_in_proj(tgt[:, : m - 1])  # [B,M-1,d]  (z_bar_1..z_bar_{M-1})
            seq = torch.cat([bos, prev], dim=1)  # [B,M,d]
        else:
            seq = bos
        seq = seq + self._dec_pos[:, :m]
        attn_mask = _causal_mask(m, seq.device)
        # key padding: input pos 0 (z_rl) always valid; pos j>=1 valid iff target token j-1 valid.
        if mask is not None and m > 1:
            valid = torch.cat(
                [torch.ones(b, 1, dtype=torch.bool, device=seq.device), mask[:, : m - 1].to(torch.bool)],
                dim=1,
            )
            kpm = ~valid
        else:
            kpm = None
        out = self._decoder(seq, mask=attn_mask, src_key_padding_mask=kpm)  # [B,M,d]
        return self._dec_out_proj(out)  # predicts z_bar_1..z_bar_M

    @torch.no_grad()
    def decode_free_running(self, z_rl: torch.Tensor, target_seq_len: int) -> torch.Tensor:
        """Reconstruct without any ground-truth prefix values.

        Currently implemented for the matched RLinf-large AR decoder, whose
        explicit K/V cache keeps the diagnostic practical at long prefix length.
        """
        if (
            self._cfg.arch not in ("rlinf_transformer", "four_query_readout")
            or self._cfg.decoder_mode != "autoregressive"
        ):
            raise ValueError("free-running decode is implemented only for rlinf autoregressive")
        return self._rlinf_decoder.generate(z_rl, target_seq_len)

    def forward(self, prefix_out: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_rl = self.encode(prefix_out, mask)
        z_hat = self.decode(z_rl, target=prefix_out, mask=mask)
        return z_rl, z_hat

    # -- loss -------------------------------------------------------------

    @staticmethod
    def recon_loss(z_hat: torch.Tensor, prefix_out: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Masked MSE between reconstruction and stop-grad target prefix_out.

        Only valid tokens (mask=1) contribute. Returns a scalar.
        """
        target = prefix_out.detach()
        m = mask.to(z_hat.dtype).unsqueeze(-1)  # [B,M,1]
        sq = (z_hat - target) ** 2 * m
        denom = m.sum().clamp_min(1.0) * z_hat.shape[-1]
        return sq.sum() / denom

    @staticmethod
    def explained_variance(z_hat: torch.Tensor, prefix_out: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """1 - mse/var over valid tokens. ~0 means no better than predicting mean."""
        target = prefix_out.detach()
        m = mask.to(z_hat.dtype).unsqueeze(-1)
        n = m.sum().clamp_min(1.0) * z_hat.shape[-1]
        mse = ((z_hat - target) ** 2 * m).sum() / n
        mean = (target * m).sum() / n
        var = ((target - mean) ** 2 * m).sum() / n
        return 1.0 - mse / var.clamp_min(1e-8)


# ---------------------------------------------------------------------------
# Checkpoint I/O.
# ---------------------------------------------------------------------------


def save_rl_token(ae: RLTokenAutoencoder, path: str, *, extra: dict[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {
        "model": ae.state_dict(),
        "config": dataclasses.asdict(ae.cfg),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_rl_token(path: str, *, device: str | torch.device = "cpu") -> tuple[RLTokenAutoencoder, RLTokenConfig]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    saved = dict(payload["config"])
    # Tolerate older/newer config field sets: drop unknown keys, keep defaults
    # for missing ones.
    known = {f.name for f in dataclasses.fields(RLTokenConfig)}
    cfg = RLTokenConfig(**{k: v for k, v in saved.items() if k in known})
    ae = RLTokenAutoencoder(cfg).to(device)
    ae.load_state_dict(payload["model"])
    ae.eval()
    return ae, cfg


# Keep shared-workspace imports compatible with evaluators that imported an
# earlier adapter revision. Both names use the unchanged full AE loader.
load_frozen_rl_token_encoder = load_rl_token
