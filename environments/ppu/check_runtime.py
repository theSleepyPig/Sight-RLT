"""Minimal PPU/PCCL smoke test with no OpenPI checkpoint dependency."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def main() -> None:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if not torch.cuda.is_available():
        raise RuntimeError(
            "The PPU CUDA-compatible device is unavailable. Run this inside a DLC/DSW job with PPU resources."
        )

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if world_size > 1:
        dist.init_process_group(backend="nccl", init_method="env://")

    x = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16, requires_grad=True)
    y = torch.randn(1024, 1024, device=device, dtype=torch.bfloat16)
    loss = (x @ y).float().square().mean()
    loss.backward()
    grad_norm = x.grad.float().norm()

    collective = torch.tensor(float(rank + 1), device=device)
    if world_size > 1:
        dist.all_reduce(collective, op=dist.ReduceOp.SUM)

    torch.cuda.synchronize(device)
    expected = world_size * (world_size + 1) / 2
    if collective.item() != expected:
        raise RuntimeError(f"all_reduce mismatch: got {collective.item()}, expected {expected}")

    print(
        {
            "rank": rank,
            "world_size": world_size,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
            "bf16_backward": True,
            "grad_norm": grad_norm.item(),
            "all_reduce_sum": collective.item(),
        },
        flush=True,
    )

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

