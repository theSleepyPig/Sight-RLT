"""Opt-in Lift Stable V7/V8 gate, shared by TD3 training, evaluation and probes.

This observes state only. It never changes physics, reward or task success.
The caller latches the first crossing, allowing subsequent release/withdrawal.
"""

import dataclasses
import math
from typing import Any

ENV_ID = "LiftPegUprightStable-v7"
ENV_IDS = frozenset((ENV_ID, "LiftPegUprightStable-v8"))


@dataclasses.dataclass(frozen=True)
class Gate:
    max_angle_deg: float = 10.0
    min_bottom_clearance: float = 0.04
    hold_steps: int = 3
    max_goal_xy_distance: float = 0.0  # Zero preserves V1/V2's unrestricted transfer gate.

    def __post_init__(self):
        if not math.isfinite(self.max_angle_deg) or not 0 < self.max_angle_deg < 90:
            raise ValueError("Lift upright angle must be finite and in (0, 90) degrees")
        if not math.isfinite(self.min_bottom_clearance) or self.min_bottom_clearance <= 0:
            raise ValueError("Lift bottom clearance must be finite and positive")
        if isinstance(self.hold_steps, bool) or not isinstance(self.hold_steps, int) or self.hold_steps < 1:
            raise ValueError("Lift hold_steps must be a positive integer")
        if not math.isfinite(self.max_goal_xy_distance) or self.max_goal_xy_distance < 0:
            raise ValueError("Lift goal XY distance must be finite and nonnegative (zero disables)")


class Tracker:
    """Count distinct consecutive control steps, never repeated boundary queries."""

    def __init__(self, gate: Gate):
        self.gate = gate
        self.last_step = -1
        self.streak = 0
        self.result = None

    def observe(self, step: int, metrics: dict[str, Any] | None):
        if step == self.last_step:
            return self.result
        if step != self.last_step + 1:
            self.streak = 0  # Do not infer unobserved steps (or carry across resets).
        self.last_step = step
        self.result = None
        valid = metrics is not None and metrics.get("grasped") is True and step > 0
        if valid:
            angle = metrics.get("angle_deg", math.nan)
            clearance = metrics.get("bottom_clearance", math.nan)
            valid = (
                math.isfinite(angle)
                and 0 <= angle <= self.gate.max_angle_deg
                and math.isfinite(clearance)
                and clearance >= self.gate.min_bottom_clearance
            )
            if self.gate.max_goal_xy_distance > 0:
                distance = metrics.get("goal_xy_distance", math.nan)
                valid = valid and math.isfinite(distance) and 0 <= distance <= self.gate.max_goal_xy_distance
        self.streak = self.streak + 1 if valid else 0
        if self.streak >= self.gate.hold_steps:
            self.result = {**metrics, "gate_streak": self.streak, "step": step}
        return self.result


def from_args(args, *, evaluation=False):
    prefix = "td3" if evaluation else "handoff"
    return Gate(
        getattr(args, f"{prefix}_lift_upright_angle_deg"),
        getattr(args, f"{prefix}_lift_upright_min_clearance"),
        getattr(args, f"{prefix}_lift_upright_hold_steps"),
        getattr(args, f"{prefix}_lift_upright_max_goal_xy_distance", 0.0),
    )


def validate_args(args, *, evaluation=False):
    """Run the same gate compatibility checks in launch preflight and runtime."""
    if args.env_id not in ENV_IDS:
        raise ValueError("lift_upright requires LiftPegUprightStable-v7 or LiftPegUprightStable-v8")
    if not evaluation and (not args.handoff_enabled or args.intervention_enabled):
        raise ValueError("lift_upright requires enabled handoff without scripted intervention")
    return from_args(args, evaluation=evaluation)


def ready(env, args, *, evaluation=False):
    """Query once per control step; env.reset clears the per-episode trackers."""
    if env.env_id not in ENV_IDS:
        raise ValueError("lift_upright requires LiftPegUprightStable-v7 or LiftPegUprightStable-v8")
    gate = from_args(args, evaluation=evaluation)
    trackers = env._lift_stable_gate_trackers  # noqa: SLF001 -- private wrapper-owned episode cache
    tracker = trackers.setdefault(gate, Tracker(gate))
    # Avoid querying contacts twice at a chunk boundary.
    if tracker.last_step == env.control_steps:
        return tracker.result
    return tracker.observe(env.control_steps, env.lift_stable_metrics())
