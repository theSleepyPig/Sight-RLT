"""Charger v9 expert: 3 mm insertion targets plus one shallow recovery demo."""

from __future__ import annotations

from scripts.rlt import charger_slowalign_motionplan as base
from scripts.rlt.charger_recovery_motionplan import ALL_VARIANT_IDS
from scripts.rlt.charger_recovery_motionplan import get_recovery_variant

CONTACT_STEP_M = 0.003
SHALLOW_RECOVERY_VARIANT_ID = 12
SHALLOW_RECOVERY_SCALE = 0.5
SHALLOW_PROBE_GAP_M = 0.014
SHALLOW_RETREAT_M = 0.002
SHALLOW_RECOVERY_HARD_GATE = False
SHALLOW_REALIGN_MAX_CORRECTIONS = 2
PERTURBED_STAGING_GAP_M = 0.06


def solve(
    env,
    seed=None,
    *,
    debug=False,
    vis=False,
    traj_seed=0,
    route_seed=None,
    variant_id=0,
    planner_attempt=0,
):
    return base.solve(
        env,
        seed=seed,
        debug=debug,
        vis=vis,
        traj_seed=traj_seed,
        route_seed=route_seed,
        variant_id=variant_id,
        planner_attempt=planner_attempt,
        contact_step_m=CONTACT_STEP_M,
        shallow_recovery_variant_id=SHALLOW_RECOVERY_VARIANT_ID,
        shallow_recovery_scale=SHALLOW_RECOVERY_SCALE,
        shallow_probe_gap_m=SHALLOW_PROBE_GAP_M,
        shallow_retreat_m=SHALLOW_RETREAT_M,
        shallow_recovery_hard_gate=SHALLOW_RECOVERY_HARD_GATE,
        shallow_realign_max_corrections=SHALLOW_REALIGN_MAX_CORRECTIONS,
        perturbed_staging_gap_m=PERTURBED_STAGING_GAP_M,
    )
