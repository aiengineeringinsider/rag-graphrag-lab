"""Model selection, sampling presets, provider fallback, routing, and cascades."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Unpack

from raglab.core.errors import ProviderError
from raglab.core.protocols import ChatModel
from raglab.core.types import Completion, Message, SamplingParams

logger = logging.getLogger(__name__)
LONG_CONTEXT_TOKENS = 12_000
MAX_DOCS_FOR_SMALL = 3
HARD_CLASSES = frozenset({"comparison", "multi_hop", "summary"})


# region book: ch13-select-model
@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    context_window: int
    usd_per_mtok_in: float
    usd_per_mtok_out: float
    p95_ms: int
    quality: float  # e.g. answer correctness on your golden set
    regions: frozenset[str] = field(default_factory=lambda: frozenset({"us", "eu"}))


def select_model(
    specs: Sequence[ModelSpec],
    *,
    min_window: int,
    region: str,
    max_p95_ms: int,
    max_usd_per_mtok_in: float,
) -> ModelSpec | None:
    """Filter by hard constraints, then pick the best quality, breaking ties on cost."""
    ok = [
        s
        for s in specs
        if s.context_window >= min_window
        and region in s.regions
        and s.p95_ms <= max_p95_ms
        and s.usd_per_mtok_in <= max_usd_per_mtok_in
    ]
    return max(ok, key=lambda s: (s.quality, -s.usd_per_mtok_in), default=None)


# endregion


# region book: ch13-presets
SAMPLING_PRESETS: dict[str, SamplingParams] = {
    "grounded_qa": {"temperature": 0.1, "max_tokens": 400},
    "extraction": {"temperature": 0.0, "max_tokens": 800},
    "judge": {"temperature": 0.0, "max_tokens": 200},
    "query_variants": {"temperature": 0.7, "max_tokens": 200},
    "synthetic_qa": {"temperature": 0.9, "top_p": 0.95, "max_tokens": 600},
}


def sampling_for(task: str, **overrides: Unpack[SamplingParams]) -> SamplingParams:
    """Preset for the task (grounded_qa by default) with explicit overrides."""
    return {**SAMPLING_PRESETS.get(task, SAMPLING_PRESETS["grounded_qa"]), **overrides}


# endregion


class AllModelsFailedError(ProviderError):
    """Every model in a fallback chain failed with a retryable error."""


# region book: ch13-fallback
class FallbackChain:
    """A ``ChatModel`` that tries each model in order on retryable provider errors."""

    def __init__(
        self,
        models: Sequence[ChatModel],
        *,
        retries_per_model: int = 1,
        backoff_s: float = 0.2,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.models, self.retries, self.backoff = list(models), retries_per_model, backoff_s
        self.name = "fallback(" + ",".join(m.name for m in self.models) + ")"
        self.last_used: str | None = None
        self._sleep = sleep

    def complete(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Completion:
        errors = []
        for model in self.models:
            for attempt in range(self.retries + 1):
                try:
                    out = model.complete(messages, **params)
                except ProviderError as exc:
                    if not exc.retryable:
                        raise  # a bad request fails the same way everywhere
                    errors.append(f"{model.name}: {exc}")
                    logger.warning("llm.fallback", extra={"model": model.name})
                    self._sleep(self.backoff * 2**attempt)
                else:
                    self.last_used = model.name
                    return out
        raise AllModelsFailedError(
            "all models failed: " + "; ".join(errors), provider="fallback", retryable=True
        )

    def stream(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Iterator[str]:
        # Fall back before the first token only; switching mid-stream garbles output.
        yield self.complete(messages, **params).text


# endregion


# region book: ch13-route-cascade
def route_model(
    query_class: str,
    n_docs: int,
    context_tokens: int,
    *,
    small: str = "small",
    large: str = "large",
) -> str:
    """Hard classes, many documents, or long contexts go to the large model."""
    if query_class in HARD_CLASSES or n_docs > MAX_DOCS_FOR_SMALL:
        return large
    return large if context_tokens > LONG_CONTEXT_TOKENS else small


def cascade(
    messages: Sequence[Message],
    small: ChatModel,
    large: ChatModel,
    passes: Callable[[str], bool],
) -> tuple[str, str]:
    """Try the small model; escalate only if its answer fails validation."""
    first = small.complete(messages).text
    if passes(first):
        return first, small.name
    return large.complete(messages).text, large.name


# endregion
