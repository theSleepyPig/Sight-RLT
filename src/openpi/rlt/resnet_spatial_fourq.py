"""Frozen ResNet Action-4Q512/2048 with same-source GAP mean512 or concat1536."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

SOURCE = "resnet10_layer4_spatial"
NAMES = (
    "resnet10_spatial_fourq512",
    "resnet10_spatial_mean_fourq512",
    "resnet10_spatial_fourq2048",
    "resnet10_spatial_concat1536_fourq2048",
)
PROFILES = {
    NAMES[0]: (512, None),
    NAMES[1]: (512, "mean"),
    NAMES[2]: (2048, None),
    NAMES[3]: (2048, "concat"),
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(actual, expected):
    wrong = {k: (actual.get(k), v) for k, v in expected.items() if actual.get(k) != v}
    if wrong:
        raise ValueError(f"ResNet spatial 4Q contract mismatch: {wrong}")


def validate_training_contract(args, meta):
    output_dim = args.rl_token_dim
    if output_dim not in (512, 2048):
        raise ValueError("ResNet 4Q requires output512 or output2048")
    require(
        meta,
        {
            "prefix_hidden_source": SOURCE,
            "emb_dim": 512,
            "max_tokens": 147,
            "n_image_tokens": 147,
            "feature_source": "resnet10_layer4",
        },
    )
    require(
        vars(args),
        {
            "arch": "four_query_readout",
            "decoder_mode": "none",
            "rl_token_dim": output_dim,
            "query_num_queries": 4,
            "query_hidden_dim": output_dim // 4,
            "query_num_heads": 8,
            "query_group_mode": "base_wrist_side_image_all",
            "query_tokens_per_image": 49,
            "query_num_layers": 1,
            "query_num_self_attention_layers": 0,
            "query_global_cosine_mixing": False,
            "recon_loss_weight": 0.0,
            "action_loss_weight": 0.5,
            "prefix_token_limit": 0,
            "recon_token_limit": 0,
        },
    )
    if not args.action_data_dir or args.future_data_dir:
        raise ValueError("ResNet 4Q uses only aligned H10 action supervision")


def validate_config(cfg, output_dim=512):
    if output_dim not in (512, 2048):
        raise ValueError("Unsupported ResNet 4Q output dimension")
    require(
        vars(cfg),
        {
            "prefix_hidden_source": SOURCE,
            "arch": "four_query_readout",
            "decoder_mode": "none",
            "emb_dim": 512,
            "rl_token_dim": output_dim,
            "max_tokens": 147,
            "query_num_queries": 4,
            "query_hidden_dim": output_dim // 4,
            "query_num_heads": 8,
            "query_image_token_count": 147,
            "query_tokens_per_image": 49,
            "query_group_mode": "base_wrist_side_image_all",
            "query_num_layers": 1,
            "query_num_self_attention_layers": 0,
            "query_global_cosine_mixing": False,
        },
    )


def read_manifest(path, output_dim=512):
    manifest = json.loads(Path(path).read_text())
    require(
        manifest,
        {
            "format": f"resnet10_spatial_fourq{output_dim}_v1",
            "complete": True,
            "view_order": ["base", "wrist", "side"],
            "token_shape": [147, 512],
            "output_dim": output_dim,
            "supervision": "action_h10x8",
        },
    )
    for key in ("resnet", "fourq"):
        if sha(manifest[f"{key}_path"]) != manifest[f"{key}_sha256"]:
            raise ValueError(f"Frozen {key} weights changed")
    return manifest


def contract(name, path):
    output_dim, pooled_mode = PROFILES[name]
    manifest = read_manifest(path, output_dim)
    return {
        "spatial_manifest_sha256": sha(path),
        "spatial_token_shape": [147, 512],
        "spatial_source": SOURCE,
        "spatial_fourq_sha256": manifest["fourq_sha256"],
        "spatial_resnet_sha256": manifest["resnet_sha256"],
        "spatial_source_order": [pooled_mode, "fourq"] if pooled_mode else ["fourq"],
        "spatial_source_dims": ([1536 if pooled_mode == "concat" else 512] if pooled_mode else []) + [output_dim],
    }


def validate_saved_contract(spec, explicit_source=""):
    name, path = spec["image_encoder_name"], spec["image_encoder_source"]
    if name not in NAMES or (explicit_source and Path(explicit_source).resolve() != Path(path).resolve()):
        raise ValueError("ResNet 4Q saved source conflicts with evaluation")
    require(spec, contract(name, path))


class SpatialFourQReadout:
    def __init__(self, name, spatial, fourq, source):
        if name not in NAMES:
            raise ValueError("Unknown ResNet 4Q readout")
        output_dim, self.pooled_mode = PROFILES[name]
        validate_config(fourq.cfg, output_dim)
        self.fourq_dim = output_dim
        self.name, self.spatial, self.fourq = name, spatial, fourq
        self.source = str(Path(source).resolve())
        self.device, self.dtype = spatial.device, torch.float32
        self.local_files_only = True
        self.output_dim = output_dim + (1536 if self.pooled_mode == "concat" else 512 if self.pooled_mode else 0)
        self._contract = contract(name, source)
        self.fourq.eval()
        for parameter in self.fourq.parameters():
            parameter.requires_grad = False

    @classmethod
    def load(cls, name, source, *, device, dtype):
        if dtype not in ("float32", "fp32"):
            raise ValueError("ResNet spatial readout fixes FP32 inference")
        from openpi.rlt.image_readout import load_frozen_image_readout
        from openpi.rlt.rl_token import load_rl_token

        manifest = read_manifest(source, PROFILES[name][0])
        spatial = load_frozen_image_readout(
            "resnet10_threeview_mean",
            source=manifest["resnet_path"],
            device=device,
            dtype="float32",
            local_files_only=True,
        )
        encoder, _ = load_rl_token(manifest["fourq_path"], device=device)
        return cls(name, spatial, encoder, source)

    def contract(self):
        return dict(self._contract)

    @torch.inference_mode()
    def encode_observation(self, obs):
        if self.fourq_dim == 2048:
            # Preserve the production per-view GAP reduction exactly, using
            # the same single backbone forward as the learned spatial branch.
            feature_map = self.spatial.model(self.spatial._pixels(obs)).float()  # noqa: SLF001
            if feature_map.shape != (3, 512, 7, 7):
                raise ValueError("ResNet spatial readout requires three 7x7 feature maps")
            tokens = feature_map.permute(0, 2, 3, 1).reshape(147, 512).cpu().numpy()
            mean = feature_map.mean(dim=(-2, -1)).reshape(1536).cpu().numpy()
        else:
            tokens, mean = self.spatial.encode_spatial(obs)
        memory = torch.as_tensor(tokens, dtype=torch.float32, device=self.device)[None]
        mask = torch.ones(1, 147, dtype=torch.bool, device=self.device)
        learned = self.fourq.encode(memory, mask)[0].float().cpu().numpy()
        pooled_dim = 1536 if self.fourq_dim == 2048 else 512
        if mean.shape != (pooled_dim,) or learned.shape != (self.fourq_dim,) or not np.isfinite(learned).all():
            raise ValueError("ResNet mean/4Q output contract failed")
        return np.concatenate([mean, learned]) if self.pooled_mode else learned
