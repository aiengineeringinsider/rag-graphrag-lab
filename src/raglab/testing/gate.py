"""A CI gate comparing a run with the baseline (Chapter 17)."""

from __future__ import annotations

from typing import Any


# region book: ch17-ci-gate-comparing-run
def quality_gate(
    baseline: dict[str, float],
    candidate: dict[str, float],
    tolerances: dict[str, float],
    higher_is_better: set[str],
) -> dict[str, Any]:
    """Fail if any gated metric moves the wrong way by more than its tolerance."""
    failures = []
    for metric, tol in tolerances.items():
        if metric not in baseline or metric not in candidate:
            failures.append(f"{metric}: missing")
            continue
        delta = candidate[metric] - baseline[metric]
        worse = -delta if metric in higher_is_better else delta
        if worse > tol:
            failures.append(f"{metric}: {baseline[metric]:.3f} -> {candidate[metric]:.3f}")
    return {"passed": not failures, "failures": failures}


# endregion
