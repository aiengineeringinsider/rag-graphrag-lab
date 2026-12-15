"""Checking a DR plan against RPO and RTO (Chapter 20)."""

from __future__ import annotations

from typing import Any

# region book: ch20-check-dr-plan-against
STRATEGY_RTO_HOURS = {
    "backup_restore": 24.0,
    "pilot_light": 4.0,
    "warm_standby": 0.5,
    "active_active": 0.02,
}


def check_dr_plan(
    assets: list[dict[str, Any]], rpo_target_h: float, rto_target_h: float, strategy: str
) -> list[str]:
    """assets: {"name", "backup_interval_h", "restore_h", "rebuildable", "rebuild_h"}."""
    problems = []
    if STRATEGY_RTO_HOURS[strategy] > rto_target_h:
        problems.append(f"strategy {strategy} cannot meet RTO {rto_target_h}h")
    for a in assets:
        if a["backup_interval_h"] > rpo_target_h and not a.get("rebuildable"):
            problems.append(
                f"{a['name']}: backups every {a['backup_interval_h']}h "
                f"exceed RPO {rpo_target_h}h"
            )
        recover_h = (
            min(a["restore_h"], a.get("rebuild_h", float("inf")))
            if a.get("rebuildable")
            else a["restore_h"]
        )
        if recover_h > rto_target_h:
            problems.append(
                f"{a['name']}: recovery takes {recover_h}h, RTO is {rto_target_h}h"
            )
    return problems


# endregion
