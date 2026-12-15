"""HPA and queue-based replica calculations (Chapter 20)."""

from __future__ import annotations

import math
from typing import Any


# region book: ch20-hpa-queue-based-replica
def hpa_desired(
    current: int,
    metric: float,
    target: float,
    *,
    min_r: int,
    max_r: int,
    tolerance: float = 0.1,
) -> int:
    """Kubernetes HPA rule: ceil(current * metric / target), ignoring small deviations."""
    ratio = metric / target
    if abs(ratio - 1.0) <= tolerance:
        return current
    return max(min_r, min(max_r, math.ceil(current * ratio)))


def queue_desired(
    backlog: int,
    per_worker_rate: float,
    drain_target_s: float,
    min_r: int = 0,
    max_r: int = 50,
) -> int:
    """Workers needed to drain the backlog within the target time."""
    if backlog <= 0:
        return min_r
    return max(min_r, min(max_r, math.ceil(backlog / (per_worker_rate * drain_target_s))))


def capped_by_downstream(
    replicas: int,
    per_replica_rps: float,
    provider_rps_limit: float,
    db_connections: int,
    conns_per_replica: int,
) -> dict[str, Any]:
    """Replicas beyond the provider or database limit add queueing, not throughput."""
    cap = min(
        math.floor(provider_rps_limit / per_replica_rps),
        db_connections // conns_per_replica,
    )
    return {"replicas": min(replicas, cap), "capped": replicas > cap, "cap": cap}


# endregion
