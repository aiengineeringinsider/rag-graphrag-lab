"""Per-case and per-segment retrieval regression reports (Chapter 17)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


# region book: ch17-per-case-per-segment
def retrieval_regressions(
    baseline: dict[str, dict[str, Any]],
    candidate: dict[str, dict[str, Any]],
    metric: str = "recall@5",
    tolerance: float = 0.02,
) -> dict[str, Any]:
    """Inputs map case id to {"segment": str, metric: float}; returns deltas and losers."""
    seg_base: dict[str, list[float]] = defaultdict(list)
    seg_cand: dict[str, list[float]] = defaultdict(list)
    losers = []
    for cid, b in baseline.items():
        c = candidate.get(cid)
        if c is None or b.get(metric) is None or c.get(metric) is None:
            continue
        seg_base[b["segment"]].append(b[metric])
        seg_cand[b["segment"]].append(c[metric])
        if c[metric] < b[metric]:
            losers.append((cid, b[metric], c[metric]))
    deltas = {
        s: sum(seg_cand[s]) / len(seg_cand[s]) - sum(seg_base[s]) / len(seg_base[s])
        for s in seg_base
    }
    failed = sorted(s for s, d in deltas.items() if d < -tolerance)
    return {
        "segment_deltas": deltas,
        "failed_segments": failed,
        "regressed_cases": sorted(losers),
        "passed": not failed,
    }


# endregion
