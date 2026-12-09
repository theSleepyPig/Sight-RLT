"""Shared, opt-in Charger pose handoff for training and evaluation."""

import math
from typing import Any

import numpy as np


def validate_gate(*, max_distance: float, max_angle_rad: float, max_lateral: float | None = None) -> None:
    if not math.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("Charger handoff distance must be finite and positive.")
    if not math.isfinite(max_angle_rad) or not 0 < max_angle_rad <= math.pi:
        raise ValueError("Charger handoff angle must be finite and in (0, pi] radians.")
    if max_lateral is not None and (not math.isfinite(max_lateral) or max_lateral <= 0):
        raise ValueError("Charger pose handoff lateral threshold must be finite and positive when enabled.")


def validate_mouth_gap_gate(*, max_gap: float, max_lateral: float) -> None:
    if not math.isfinite(max_gap) or max_gap < 0:
        raise ValueError("Charger mouth-gap handoff gap must be finite and non-negative.")
    if not math.isfinite(max_lateral) or max_lateral <= 0:
        raise ValueError("Charger mouth-gap handoff lateral threshold must be finite and positive.")


def charger_mouth_gap_gate(
    env: Any,
    *,
    max_gap: float,
    max_lateral: float,
    require_grasp: bool = True,
) -> dict[str, float] | None:
    """Peg-style gate using the Charger tip midpoint in the goal frame.

    ``mouth_gap`` is the signed axial distance from the midpoint of the two
    prong tips to the physical mouth plane: positive outside, zero at the
    mouth and negative after entry.  Like CenteredPeg's mouth gate, this checks
    tip position but deliberately has no explicit orientation requirement.
    ``max_lateral`` is deliberately an approach-region threshold, not the tiny
    physical socket clearance. V307 uses 25 mm per axis, close to the measured
    CenteredPeg mean lateral error at handoff while rejecting wider outliers.
    """
    geometry = env.plug_charger_geometry()
    if geometry is None:
        return None
    if require_grasp and not env.rlinf_consecutive_grasped(min_steps=5):
        return None

    goal_mat = np.asarray(geometry["goal_mat"], dtype=np.float64)
    charger_mat = np.asarray(geometry["charger_mat"], dtype=np.float64)
    prong_length = float(np.asarray(geometry["prong_length"]))
    charger_in_goal = np.linalg.inv(goal_mat) @ charger_mat
    tip_midpoint = charger_in_goal @ np.asarray([prong_length, 0.0, 0.0, 1.0], dtype=np.float64)
    tip_x = float(tip_midpoint[0])
    abs_y = abs(float(tip_midpoint[1]))
    abs_z = abs(float(tip_midpoint[2]))
    mouth_gap = -tip_x
    values = (mouth_gap, tip_x, abs_y, abs_z, prong_length)
    if not all(math.isfinite(value) for value in values):
        return None
    if (
        mouth_gap > max_gap
        or abs_y > max_lateral
        or abs_z > max_lateral
    ):
        return None
    return {
        "mouth_gap": mouth_gap,
        "tip_x": tip_x,
        "abs_y": abs_y,
        "abs_z": abs_z,
        "prong_length": prong_length,
        "max_lateral": float(max_lateral),
    }


def charger_pose_gate(
    env: Any,
    *,
    max_distance: float,
    max_angle_rad: float,
    max_lateral: float | None = None,
) -> dict[str, float] | None:
    """Latch only after Base has carried a stably grasped, oriented charger near goal.

    Distance retains the legacy charger-origin to goal-origin definition, with
    no lower bound. When ``max_lateral`` is enabled, both charger-origin
    coordinates transverse to the insertion axis must independently satisfy
    ``abs(y), abs(z) <= max_lateral`` in the receptacle goal frame. Full
    relative rotation is checked, including roll (unlike an insertion-axis-only
    test). The 20-degree contact-force test inside consecutive_grasped is NOT
    this pose-angle test. This function only observes state; it never moves or
    resets the object.
    """
    distance = env.peg_hole_distance()
    if distance is None or not math.isfinite(distance) or not 0 <= distance <= max_distance:
        return None
    metrics = env.charger_alignment_metrics()
    if metrics is None:
        return None
    snapshot = {key: float(value) for key, value in metrics.items()}
    angle_deg = snapshot.get("full_ang", math.nan)
    if not all(math.isfinite(value) for value in snapshot.values()):
        return None
    if max_lateral is not None:
        abs_y = snapshot.get("abs_y", math.nan)
        abs_z = snapshot.get("abs_z", math.nan)
        if not math.isfinite(abs_y) or not math.isfinite(abs_z):
            return None
        if abs_y > max_lateral or abs_z > max_lateral:
            return None
    if not math.isfinite(angle_deg) or not 0 <= angle_deg <= math.degrees(max_angle_rad):
        return None
    if not env.rlinf_consecutive_grasped(min_steps=5):
        return None
    result = {
        **snapshot,
        "distance": float(distance),
        "angle_rad": math.radians(angle_deg),
    }
    if max_lateral is not None:
        result["max_lateral"] = float(max_lateral)
    return result


def charger_pose_staged_gate(
    env: Any,
    *,
    max_distance: float,
    max_angle_rad: float,
    max_lateral: float | None = None,
    fallback_max_distance: float | None = None,
    fallback_max_angle_rad: float | None = None,
    fallback_max_lateral: float | None = None,
) -> dict[str, float] | None:
    """Apply the primary pose gate, then an optional closer fallback gate.

    The primary gate is always checked first.  The fallback is useful when a
    cleanly oriented handoff is preferred in the wider approach region, while
    a larger orientation error should not permanently prevent handoff once the
    frozen Base has carried the charger very close to the goal.  A numeric
    ``gate_stage`` field is recorded for JSON compatibility: 0=primary,
    1=fallback.
    """
    primary = charger_pose_gate(
        env,
        max_distance=max_distance,
        max_angle_rad=max_angle_rad,
        max_lateral=max_lateral,
    )
    if primary is not None:
        return {**primary, "gate_stage": 0.0}
    if fallback_max_distance is None or fallback_max_angle_rad is None:
        return None
    fallback = charger_pose_gate(
        env,
        max_distance=fallback_max_distance,
        max_angle_rad=fallback_max_angle_rad,
        max_lateral=fallback_max_lateral,
    )
    if fallback is None:
        return None
    return {**fallback, "gate_stage": 1.0}
