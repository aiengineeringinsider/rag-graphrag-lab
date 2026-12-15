"""Availability arithmetic and provider failover (Chapter 20)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any


# region book: ch20-availability-arithmetic-llm-provider
def chain_availability(*availabilities: float) -> float:
    result = 1.0
    for a in availabilities:
        result *= a
    return result


def redundant_availability(a: float, copies: int) -> float:
    """Independent replicas: the service is down only if every copy is down."""
    return 1.0 - (1.0 - a) ** copies


class FailoverLLM:
    """Try providers in order; skip one for cooldown_s after it fails."""

    def __init__(
        self,
        providers: list[tuple[str, Callable[[list[dict[str, Any]]], dict[str, Any]]]],
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.providers, self.cooldown, self.clock = providers, cooldown_s, clock
        self.down_until: dict[str, float] = {}

    def __call__(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        errors = []
        for name, call in self.providers:
            if self.down_until.get(name, 0.0) > self.clock():
                continue
            try:
                out = call(messages)
                out["provider"] = name
                return out
            except Exception as exc:
                self.down_until[name] = self.clock() + self.cooldown
                errors.append(f"{name}: {type(exc).__name__}")
        raise RuntimeError("all providers failed: " + "; ".join(errors))


# endregion
