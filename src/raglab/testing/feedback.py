"""Turning reviewed feedback into golden-case candidates (Chapter 17)."""

from __future__ import annotations

from collections import Counter
from typing import Any

# region book: ch17-turning-reviewed-feedback-golden
CAUSES = {
    "retrieval_miss",
    "wrong_document",
    "generation_error",
    "missing_content",
    "user_error",
    "other",
}


def triage_summary(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    """reviews: {"trace_id", "cause", "reference_answer"?, "segment"}."""
    causes = Counter(r["cause"] if r["cause"] in CAUSES else "other" for r in reviews)
    return {"total": len(reviews), "by_cause": dict(causes.most_common())}


def golden_candidates(
    reviews: list[dict[str, Any]], traces: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Reviewed failures with a reference answer become new golden cases."""
    out = []
    for r in reviews:
        t = traces.get(r["trace_id"])
        if t and r.get("reference_answer") and r["cause"] != "user_error":
            out.append(
                {
                    "id": f"fb-{r['trace_id']}",
                    "question": t["question"],
                    "reference_answer": r["reference_answer"],
                    "query_class": r.get("segment", "factual"),
                    "source": "feedback",
                }
            )
    return out


# endregion
