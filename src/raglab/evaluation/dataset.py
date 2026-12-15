"""Golden cases and coverage checks (Chapter 16)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any


# region book: ch16-golden-case-coverage-checks
@dataclass
class GoldenCase:
    id: str
    question: str
    reference_answer: str | None  # None for unanswerable questions
    relevant: list[str] = field(default_factory=list)  # doc#section or quote ids
    query_class: str = "factual"
    difficulty: str = "medium"

    @property
    def answerable(self) -> bool:
        return self.reference_answer is not None


def coverage_report(
    cases: list[GoldenCase],
    min_per_class: int = 20,
    unanswerable_share: tuple[float, float] = (0.1, 0.2),
) -> dict[str, Any]:
    """Flag thin query classes and an unanswerable share outside the target band."""
    by_class = Counter(c.query_class for c in cases)
    share = sum(not c.answerable for c in cases) / max(1, len(cases))
    lo, hi = unanswerable_share
    return {
        "per_class": dict(by_class),
        "thin_classes": sorted(k for k, n in by_class.items() if n < min_per_class),
        "unanswerable_share": round(share, 3),
        "unanswerable_ok": lo <= share <= hi,
        "duplicate_ids": sorted(
            k for k, n in Counter(c.id for c in cases).items() if n > 1
        ),
    }


# endregion
