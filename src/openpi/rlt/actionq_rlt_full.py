"""Replace only the historical pooling branch with frozen Full-prefix RLT."""

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

MODE = "actionq_rlt_full"


def read_bundle(path):
    bundle = json.loads(Path(path).read_text())
    if bundle["mode"] != MODE:
        raise ValueError("Wrong Action-Q / Full RLT bundle")
    return bundle


def contract(bundle_path):
    path = Path(bundle_path).resolve()
    b = read_bundle(path)
    return {
        "version": 1,
        "embedding_mode": MODE,
        "pooling_mode": "mean",
        "direct_pool_token_limit": 0,
        "direct_pool_token_start": 0,
        "prefix_hidden_source": "final_norm",
        "readout_checkpoint": str(path),
        "readout_bundle_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "actionq_checkpoint": b["actionq_checkpoint"],
        "actionq_sha256": b["actionq_sha256"],
        "rlt_checkpoint": b["rlt_checkpoint"],
        "rlt_sha256": b["rlt_sha256"],
        "readout_scope": "full_final_vlm_prefix",
        "readout_token_count": 968,
        # Preserve the historical Action-Q tower and change only pooling's slot.
        "fusion_source_order": ["full_rlt_recon", "full_action_fourq"],
        "fusion_source_dimensions": [2048, 2048],
        "independent_branch_parameters": True,
    }


def validate_rlt_config(cfg):
    expected = {
        "arch": "rlinf_transformer",
        "decoder_mode": "autoregressive",
        "emb_dim": 2048,
        "rl_token_dim": 2048,
        "max_tokens": 968,
        "prefix_hidden_source": "final_norm",
        "d_model": 2048,
        "n_heads": 8,
        "ff_dim": 8192,
        "enc_layers": 2,
        "dec_layers": 2,
        "dropout": 0.0,
    }
    wrong = {k: (getattr(cfg, k, None), v) for k, v in expected.items() if getattr(cfg, k, None) != v}
    if wrong:
        raise ValueError(f"Full RLT reconstruction config mismatch: {wrong}")


def validate_runtime_readout(args):
    if (
        args.embedding_mode != MODE
        or args.pooling != "mean"
        or args.direct_pool_token_limit
        or args.direct_pool_token_start
        or not args.rl_token_ckpt
        or args.image_encoder_name
        or args.rl_state_norm_path
        or getattr(args, "online_token_readout", False)
        or getattr(args, "prefix_hidden_source", "final_norm") not in ("", "final_norm")
    ):
        raise ValueError("Action-Q / Full RLT requires two frozen full-prefix readouts")


class ActionQRLTFullAdapter:
    def __init__(self, native, rlt_encoder, *, bundle_path):
        from openpi.rlt.fourq_global_siglip import validate_ae_config

        if native.embedding_mode != "rl_token":
            raise ValueError("Expected native Action-Q adapter")
        cfg = native.rl_token_cfg
        validate_ae_config(cfg, threeview=cfg.query_group_mode == "base_wrist_side_all")
        validate_rlt_config(rlt_encoder.cfg)
        self.native = native
        self.rlt_encoder = rlt_encoder.eval()
        self.rlt_encoder.requires_grad_(requires_grad=False)
        self.bundle_path = str(Path(bundle_path).resolve())

    def __getattr__(self, name):
        return getattr(self.native, name)

    @property
    def embedding_mode(self):
        return MODE

    @property
    def representation_spec(self):
        return contract(self.bundle_path)

    @classmethod
    def from_checkpoint(cls, config_name, checkpoint_dir, *, embedding_mode, **options):
        import torch

        from openpi.rlt.openpi_adapter import RLTBaseAdapter
        from openpi.rlt.rl_token import load_rl_token

        if (
            embedding_mode != MODE
            or options.get("pooling_mode", "mean") != "mean"
            or options.get("direct_pool_token_limit", 0)
            or options.get("direct_pool_token_start", 0)
            or options.get("prefix_hidden_source", "final_norm") != "final_norm"
            or not options.get("rl_token_ckpt")
            or options.get("image_encoder_name")
            or options.get("rl_state_norm_path")
            or options.get("rl_state_norm_payload") is not None
        ):
            raise ValueError("Invalid Action-Q / Full RLT adapter options")
        path = options["rl_token_ckpt"]
        bundle = read_bundle(path)
        if Path(checkpoint_dir).resolve() != Path(bundle["base_policy_dir"]).resolve():
            raise ValueError("Bundle belongs to a different frozen Base")
        for name in ("actionq", "rlt"):
            with Path(bundle[f"{name}_checkpoint"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != bundle[f"{name}_sha256"]:
                    raise ValueError(f"Frozen {name} checkpoint changed")
        native = RLTBaseAdapter.from_checkpoint(
            config_name,
            checkpoint_dir,
            embedding_mode="rl_token",
            **dict(options, rl_token_ckpt=bundle["actionq_checkpoint"]),
        )
        # Loading the auxiliary encoder must not consume the policy's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            rlt_encoder, _ = load_rl_token(bundle["rlt_checkpoint"], device=options.get("rl_token_device") or "cpu")
        return cls(native, rlt_encoder, bundle_path=path)

    def infer_reference(self, obs, *, noise=None, advance_readout_history=True):
        import torch

        step = self.native.infer_reference(obs, noise=noise, advance_readout_history=advance_readout_history)
        if step.prefix_embeddings.shape != (968, 2048) or step.prefix_mask.shape != (968,):
            raise ValueError("Both readouts require the same Full 968-token hidden sequence")
        device = next(self.rlt_encoder.parameters()).device
        with torch.no_grad():
            tokens = torch.as_tensor(step.prefix_embeddings, dtype=torch.float32, device=device).unsqueeze(0)
            mask = torch.as_tensor(step.prefix_mask, dtype=torch.float32, device=device).unsqueeze(0)
            recon = self.rlt_encoder.encode(tokens, mask)[0].detach().cpu().numpy().astype(np.float32)
        actionq = step.pooled_embedding
        if any(x.shape != (2048,) or not np.isfinite(x).all() for x in (recon, actionq)):
            raise ValueError("Both frozen readouts must produce finite 2048D features")
        return dataclasses.replace(step, pooled_embedding=np.concatenate((recon, actionq)))

    def state_dim(self, *, emb_dim, proprio_dim):
        if emb_dim != 2048:
            raise ValueError("Expected historical 2048D VLA features")
        return 4096 + proprio_dim


def restore_from_checkpoint(args, payload):
    spec = payload.get("representation_spec", {})
    if spec.get("embedding_mode") != MODE:
        return
    if args.embedding_mode not in ("direct_pool", MODE):
        raise ValueError("Conflicting Action-Q / Full RLT representation")
    saved = spec["readout_checkpoint"]
    for key, value in contract(saved).items():
        if spec.get(key) != value:
            raise ValueError(f"Action-Q / Full RLT contract mismatch: {key}")
    if args.rl_token_ckpt and Path(args.rl_token_ckpt).resolve() != Path(saved).resolve():
        raise ValueError("Conflicting readout bundle")
    args.embedding_mode, args.rl_token_ckpt = MODE, saved
    validate_runtime_readout(args)
