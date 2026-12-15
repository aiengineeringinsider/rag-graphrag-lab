"""Trust weighting and anomaly signals for new documents (Chapter 18)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

# region book: ch18-trust-weighting-anomaly-signals
SOURCE_TRUST = {"policy_repo": 1.0, "confluence": 0.8, "wiki_open": 0.5, "tickets": 0.4}


def trust_weighted(
    results: list[dict[str, Any]], floor: float = 0.3
) -> list[dict[str, Any]]:
    """Scale scores by source trust; unknown sources get the floor."""
    out = [
        {**r, "score": r["score"] * SOURCE_TRUST.get(str(r.get("source")), floor)}
        for r in results
    ]
    return sorted(out, key=lambda r: r["score"], reverse=True)


def stuffing_score(text: str) -> float:
    """Share of tokens taken by the single most repeated content word."""
    words = list(re.findall(r"[a-z]{4,}", text.lower()))
    if len(words) < 20:
        return 0.0
    return Counter(words).most_common(1)[0][1] / len(words)


def poisoning_signals(
    doc: dict[str, Any], popular_query_sims: list[float], near_duplicate_of_trusted: bool
) -> list[str]:
    signals = []
    if sum(s > 0.85 for s in popular_query_sims) >= 5:
        signals.append("unusually_close_to_many_popular_queries")
    if stuffing_score(doc["text"]) > 0.15:
        signals.append("keyword_stuffing")
    if near_duplicate_of_trusted and SOURCE_TRUST.get(str(doc.get("source")), 0.3) < 0.8:
        signals.append("low_trust_copy_of_trusted_document")
    return signals


# endregion
