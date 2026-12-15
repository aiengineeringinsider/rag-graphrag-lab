"""A latency-aware circuit breaker and a measured degradation ladder (Chapter 20)."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypeVar

from raglab.core.errors import ProviderError

logger = logging.getLogger(__name__)
T = TypeVar("T")


class CircuitOpenError(ProviderError):
    """The dependency is out of rotation; fail fast or use a fallback."""


# region book: ch20-circuit-breaker-degradation
class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Trips on failures or on slow calls, whichever degrades first.

    An endpoint that answers in 30 seconds is worse than one that fails fast:
    the request holds a worker and the user waits. An error-only breaker
    never opens on that condition, so latency is a first-class trip signal.
    """

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        window_s: float = 60.0,
        slow_call_ms: float = 8000.0,
        slow_call_ratio: float = 0.5,
        min_calls: int = 5,  # a ratio over one call is not evidence
        reset_timeout_s: float = 30.0,
        half_open_probes: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name, self.clock = name, clock
        self.failure_threshold, self.window_s = failure_threshold, window_s
        self.slow_call_ms, self.slow_call_ratio = slow_call_ms, slow_call_ratio
        self.min_calls, self.reset_timeout_s = min_calls, reset_timeout_s
        self.half_open_probes = half_open_probes
        self.state = BreakerState.CLOSED
        self._opened_at, self._probes_left = 0.0, 0
        self._events: deque[tuple[float, bool, float]] = deque()  # (time, ok, ms)
        self._lock = threading.Lock()

    def call(self, fn: Callable[[], T]) -> T:
        with self._lock:
            if self.state is BreakerState.OPEN:
                if self.clock() - self._opened_at < self.reset_timeout_s:
                    raise CircuitOpenError(
                        f"{self.name} circuit open", provider=self.name, retryable=True
                    )
                self.state, self._probes_left = (
                    BreakerState.HALF_OPEN,
                    self.half_open_probes,
                )
        started = self.clock()
        try:
            result = fn()
        except Exception:
            self._record(ok=False, ms=(self.clock() - started) * 1000)
            raise
        self._record(ok=True, ms=(self.clock() - started) * 1000)
        return result

    def _record(self, *, ok: bool, ms: float) -> None:
        now = self.clock()
        with self._lock:
            self._events.append((now, ok, ms))
            if self.state is BreakerState.HALF_OPEN:
                if not ok:
                    self._open(now, "reopened")
                    return
                self._probes_left -= 1
                if self._probes_left <= 0:
                    self.state = BreakerState.CLOSED
                    self._events.clear()
                return
            if self._should_trip(now):
                self._open(now, "opened")

    def _should_trip(self, now: float) -> bool:
        while self._events and now - self._events[0][0] > self.window_s:
            self._events.popleft()
        failures = sum(1 for _, ok, _ in self._events if not ok)
        if failures >= self.failure_threshold:
            return True
        if len(self._events) < self.min_calls:
            return False
        slow = sum(1 for _, _, ms in self._events if ms >= self.slow_call_ms)
        return slow / len(self._events) >= self.slow_call_ratio

    def _open(self, now: float, event: str) -> None:
        self.state, self._opened_at = BreakerState.OPEN, now
        logger.warning("breaker.state_change", extra={"breaker": self.name, "event": event})


@dataclass(frozen=True, slots=True)
class DegradationRung:
    """One step down, with its latency saving and its measured quality cost."""

    name: str
    overrides: Mapping[str, Any]
    saves_ms: float
    quality_cost: str  # measured on the golden set, not guessed


LADDER: Sequence[DegradationRung] = (
    DegradationRung("lower_ef_search", {"ef_search": 40}, 8, "recall@10 -0.4 points"),
    DegradationRung("disable_rerank", {"rerank": False}, 220, "precision@5 -11 points"),
    DegradationRung(
        "shrink_context", {"top_k": 3, "token_budget": 1200}, 400, "faithfulness -3 points"
    ),
    DegradationRung("skip_condensation", {"condense": False}, 250, "multi-turn recall -9"),
)


def degrade(config: Mapping[str, Any], pressure: int) -> dict[str, Any]:
    """Apply the first ``pressure`` rungs in order: deliberate, explainable trades."""
    degraded = dict(config)
    for rung in LADDER[: max(0, pressure)]:
        degraded.update(rung.overrides)
        logger.warning(
            "degrade.applied", extra={"rung": rung.name, "cost": rung.quality_cost}
        )
    return degraded


# endregion
