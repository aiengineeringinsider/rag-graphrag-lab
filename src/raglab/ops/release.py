"""Canary analysis and percentage feature flags (Chapter 20)."""

from __future__ import annotations

import hashlib
from typing import Any

# region book: ch20-canary-analysis-percentage-feature
DEFAULT_GUARDS = {  # metric: (direction, allowed relative or absolute change)
    "error_rate": ("max_abs", 0.005),
    "p95_latency_ms": ("max_rel", 0.15),
    "abstain_rate": ("max_abs", 0.03),
    "thumbs_down_rate": ("max_abs", 0.02),
    "faithfulness": ("min_abs", -0.02),
}


def canary_decision(
    baseline: dict[str, Any],
    canary: dict[str, Any],
    canary_requests: int,
    min_requests: int = 500,
    guards: dict[str, Any] = DEFAULT_GUARDS,
) -> dict[str, Any]:
    if canary_requests < min_requests:
        return {"decision": "wait", "violations": []}
    violations = []
    for metric, (kind, limit) in guards.items():
        b, c = baseline[metric], canary[metric]
        if kind == "max_abs" and c - b > limit:
            violations.append(f"{metric} +{c - b:.4f} > {limit}")
        elif kind == "max_rel" and b > 0 and (c - b) / b > limit:
            violations.append(f"{metric} +{(c - b) / b:.1%} > {limit:.0%}")
        elif kind == "min_abs" and c - b < limit:
            violations.append(f"{metric} {c - b:.4f} < {limit}")
    return {"decision": "rollback" if violations else "promote", "violations": violations}


def in_rollout(flag: str, subject: str, percent: float) -> bool:
    """Deterministic bucketing: the same user stays in or out as the percentage grows."""
    bucket = int(hashlib.sha256(f"{flag}:{subject}".encode()).hexdigest()[:8], 16) % 10_000
    return bucket < percent * 100


# endregion
