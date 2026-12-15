"""Benchmarking configurations and the Pareto front (Chapter 17)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


# region book: ch17-running-configurations-marking-pareto
def run_benchmark(
    configs: dict[str, dict[str, Any]], evaluate: Callable[[dict[str, Any]], dict[str, Any]]
) -> list[dict[str, Any]]:
    """evaluate(config) returns {"quality": float, "p95_ms": float, "usd_per_1k": float}."""
    rows = [{"name": name, **evaluate(cfg)} for name, cfg in configs.items()]
    for r in rows:
        r["pareto"] = not any(
            o is not r
            and o["quality"] >= r["quality"]
            and o["p95_ms"] <= r["p95_ms"]
            and o["usd_per_1k"] <= r["usd_per_1k"]
            and (o["quality"], -o["p95_ms"], -o["usd_per_1k"])
            != (r["quality"], -r["p95_ms"], -r["usd_per_1k"])
            for o in rows
        )
    return sorted(rows, key=lambda r: r["quality"], reverse=True)


# endregion
