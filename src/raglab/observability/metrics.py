"""Latency, tokens, cost, outcomes, errors, cache, and feedback metrics (Chapter 19)."""

from __future__ import annotations

import math
import time as _time
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


# region book: ch19-per-stage-latency-percentiles
class StageLatency:
    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)

    def record(self, stage: str, ms: float) -> None:
        self.samples[stage].append(ms)

    def percentile(self, stage: str, p: float) -> float:
        """Nearest-rank percentile; p in (0, 100]."""
        values = sorted(self.samples[stage])
        if not values:
            return 0.0
        rank = max(1, math.ceil(p / 100 * len(values)))
        return values[rank - 1]

    def over_budget(self, budgets_p95: dict[str, float]) -> dict[str, float]:
        return {
            s: self.percentile(s, 95)
            for s, b in budgets_p95.items()
            if self.percentile(s, 95) > b
        }


# endregion


# region book: ch19-token-accounting-per-request
@dataclass
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class RequestUsage:
    by_stage: dict[str, dict[str, Usage]] = field(
        default_factory=dict
    )  # stage -> model -> usage

    def add(
        self,
        stage: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> None:
        u = self.by_stage.setdefault(stage, {}).setdefault(model, Usage())
        u.input_tokens += input_tokens
        u.cached_input_tokens += cached_input_tokens
        u.output_tokens += output_tokens

    def totals(self) -> Usage:
        t = Usage()
        for models in self.by_stage.values():
            for u in models.values():
                t.input_tokens += u.input_tokens
                t.cached_input_tokens += u.cached_input_tokens
                t.output_tokens += u.output_tokens
        return t


# endregion


# region book: ch19-cost-recorded-usage-price
PRICES_PER_MTOK = {  # USD per million tokens: (input, cached_input, output); illustrative
    "large": (3.00, 0.30, 15.00),
    "small": (0.25, 0.03, 1.25),
    "embed": (0.02, 0.02, 0.0),
}


def request_cost(
    usage: RequestUsage,
    extra_calls_usd: float = 0.0,
    prices: dict[str, Any] = PRICES_PER_MTOK,
) -> dict[str, Any]:
    by_model: dict[str, float] = {}
    for models in usage.by_stage.values():
        for model, u in models.items():
            p_in, p_cached, p_out = prices[model]
            fresh = u.input_tokens - u.cached_input_tokens
            usd = (
                fresh * p_in + u.cached_input_tokens * p_cached + u.output_tokens * p_out
            ) / 1e6
            by_model[model] = by_model.get(model, 0.0) + usd
    total = sum(by_model.values()) + extra_calls_usd
    return {"total_usd": round(total, 6), "by_model": by_model}


# endregion


# region book: ch19-classifying-retrieval-outcomes-rolling
def retrieval_outcome(
    results: list[dict[str, Any]],
    error: bool,
    min_score: float,
    max_age_days: float | None = None,
    now: float | None = None,
) -> str:
    if error:
        return "error"
    if not results:
        return "empty"
    if results[0]["score"] < min_score:
        return "low_confidence"
    if max_age_days is not None and "updated" in results[0]:
        now = _time.time() if now is None else now
        if (now - results[0]["updated"]) / 86400 > max_age_days:
            return "stale"
    return "ok"


class RollingRates:
    """Outcome rates over the last window_s seconds."""

    def __init__(
        self, window_s: float = 300, clock: Callable[[], float] = _time.time
    ) -> None:
        self.window, self.clock = window_s, clock
        self.events: deque[tuple[float, str]] = deque()

    def add(self, outcome: str) -> None:
        self.events.append((self.clock(), outcome))

    def rates(self) -> dict[str, float]:
        cutoff = self.clock() - self.window
        while self.events and self.events[0][0] < cutoff:
            self.events.popleft()
        counts = Counter(o for _, o in self.events)
        n = sum(counts.values())
        return {k: v / n for k, v in counts.items()} if n else {}


# endregion


# region book: ch19-error-taxonomy-model-calls
def classify_llm_outcome(  # noqa: PLR0911 (a flat taxonomy reads best as one ladder)
    status: int | None = None,
    exc: Exception | None = None,
    finish_reason: str | None = None,
    valid: bool = True,
) -> str:
    if exc is not None and "timeout" in type(exc).__name__.lower():
        return "timeout"
    if status == 429:
        return "rate_limited"
    if status is not None and status >= 500:
        return "provider_error"
    if exc is not None:
        return "client_error"
    if finish_reason in {"content_filter", "refusal"}:
        return "refused"
    if finish_reason in {"length", "max_tokens"}:
        return "truncated"
    return "ok" if valid else "invalid_output"


# endregion


# region book: ch19-per-layer-hit-rates
class CacheStats:
    def __init__(self) -> None:
        self.counts: dict[str, list[int]] = defaultdict(
            lambda: [0, 0]
        )  # layer -> [hits, misses]

    def record(self, layer: str, hit: bool) -> None:
        self.counts[layer][0 if hit else 1] += 1

    def hit_rate(self, layer: str) -> float:
        hits, misses = self.counts[layer]
        return hits / (hits + misses) if hits + misses else 0.0


# endregion


# region book: ch19-feedback-rates-segment-intervals
def feedback_by_segment(
    events: list[dict[str, Any]], z: float = 1.96
) -> dict[str, dict[str, Any]]:
    """events: {"segment", "signal": "up"|"down"|"rephrase"|"escalate"}."""
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for e in events:
        groups[e["segment"]][e["signal"]] += 1
    report = {}
    for seg, c in groups.items():
        rated = c["up"] + c["down"]
        p = c["down"] / rated if rated else 0.0
        half = z * math.sqrt(p * (1 - p) / rated) if rated else 0.0
        report[seg] = {
            "rated": rated,
            "down_rate": p,
            "down_ci": (max(0.0, p - half), min(1.0, p + half)),
            "rephrase": c["rephrase"],
            "escalate": c["escalate"],
        }
    return report


# endregion
