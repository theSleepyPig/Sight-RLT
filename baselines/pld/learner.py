"""PLD specialist identity around the independently shared SAC numerical engine.

This is the common-benchmark action-chunk adaptation of the PLD specialist.
The online actor conditions on observation and Base action. The PLD core owns
its paper-derived configuration and Cal-QL warm start; no PD configuration or
progressive exploration defaults are silently substituted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from baselines.policy_decorator.learner import ResidualSACAgent
from baselines.policy_decorator.learner import ResidualSACConfig


class PLDAgent(ResidualSACAgent):
    """Residual SAC with a distinct checkpoint identity, incompatible with PD."""

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        state["method"] = "pld_residual_sac"
        return state

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("method") != "pld_residual_sac" or state.get("format_version") != 1:
            raise ValueError("Not a supported PLD residual SAC checkpoint")
        super().load_state_dict({**state, "method": "policy_decorator_residual_sac"})

    def __init__(self, cfg: ResidualSACConfig, *, device: str | torch.device = "cpu"):
        super().__init__(cfg, device=device)
        if cfg.optimizer != "adamw":
            raise ValueError("The PLD specialist requires its AdamW configuration")
        if self._alpha_opt is not None:
            self._alpha_opt = torch.optim.AdamW([self._log_alpha], lr=cfg.alpha_lr, weight_decay=cfg.weight_decay)


class PDMatchedPLDAgent(PLDAgent):
    """Explicit PD numerical recipe, with PLD stage/checkpoint identity."""

    def __init__(self, cfg: ResidualSACConfig, *, device: str | torch.device = "cpu"):
        ResidualSACAgent.__init__(self, cfg, device=device)


def build_agent(cfg, *, adaptation=None, device="cpu"):
    if adaptation not in (None, "pd_v23"):
        raise ValueError("Unknown PLD adaptation")
    cls = PDMatchedPLDAgent if adaptation == "pd_v23" else PLDAgent
    return cls(cfg, device=device)
