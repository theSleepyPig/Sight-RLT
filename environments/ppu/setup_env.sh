#!/usr/bin/env bash
# Source this file in the PPU training image from any working directory.
_sight_rlt_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -f /usr/local/PPU_SDK/envsetup.sh ]]; then
  source /usr/local/PPU_SDK/envsetup.sh cuda
fi
export PYTHONPATH="${_sight_rlt_root}/src:${_sight_rlt_root}/packages/openpi-client/src:${_sight_rlt_root}/third_party/ManiSkill:${_sight_rlt_root}/scripts/rlt:${_sight_rlt_root}"
export JAX_PLATFORMS=cpu
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
if [[ -d /sys/class/net/hpn0 ]]; then
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-hpn0}"
fi
unset _sight_rlt_root
