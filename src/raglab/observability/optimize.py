"""Ranking optimisation levers from the measured breakdown (Chapter 19)."""

from __future__ import annotations

from typing import Any

# region book: ch19-ranking-optimisation-levers-measured
LEVERS = [
    # (name, stage it acts on, metric, expected fraction saved, quality risk 1-3)
    ("prompt caching of the system prefix", "generate", "usd", 0.15, 1),
    ("response and semantic caching", "total", "usd", 0.20, 2),
    ("fewer, reranked chunks (K 10 to 6)", "generate", "usd", 0.25, 2),
    ("route simple queries to a small model", "generate", "usd", 0.50, 2),
    ("parallel retrieval branches", "retrieve", "ms", 0.50, 1),
    ("smaller or quantised reranker", "rerank", "ms", 0.40, 2),
    ("stream tokens to the client", "generate", "ttft_ms", 0.70, 1),
]


def rank_levers(breakdown: dict[str, dict[str, float]], goal: str) -> list[dict[str, Any]]:
    """breakdown[stage][metric]; goal is usd, ms or ttft_ms. Best saving per risk first."""
    ranked = []
    for name, stage, metric, fraction, risk in LEVERS:
        if metric != goal:
            continue
        base = (
            sum(s.get(metric, 0.0) for s in breakdown.values())
            if stage == "total"
            else breakdown.get(stage, {}).get(metric, 0.0)
        )
        saving = base * fraction
        if saving > 0:
            ranked.append(
                {
                    "lever": name,
                    "saving": round(saving, 6),
                    "risk": risk,
                    "score": saving / risk,
                }
            )
    return sorted(ranked, key=lambda r: r["score"], reverse=True)


# endregion
