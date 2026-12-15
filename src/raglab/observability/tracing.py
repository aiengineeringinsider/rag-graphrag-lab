"""Tracing with OpenTelemetry GenAI attribute names and W3C trace context (Chapter 19).

``Tracer`` keeps spans in memory, which is what tests and the book's examples
need. In production, export the same spans with the OpenTelemetry SDK; the
attribute names below follow the GenAI semantic conventions so any backend
(Tempo, Jaeger, Honeycomb, Langfuse, Phoenix) understands them.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Unpack

from raglab.core.protocols import ChatModel, Filters, Retriever
from raglab.core.types import Completion, Hit, Message, SamplingParams

FILTER_HASH_HEX = 12


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    start: float
    attrs: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    duration_ms: float = 0.0


# region book: ch19-minimal-tracer-traced-retriever
class Tracer:
    """Collects spans in memory; production code exports them via OpenTelemetry."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._stack: list[Span] = []

    @contextmanager
    def span(
        self, name: str, attrs: dict[str, Any] | None = None, trace_id: str | None = None
    ) -> Iterator[Span]:
        parent = self._stack[-1] if self._stack else None
        s = Span(
            name=name,
            span_id=uuid.uuid4().hex[:16],
            trace_id=trace_id or (parent.trace_id if parent else uuid.uuid4().hex),
            parent_id=parent.span_id if parent else None,
            start=time.perf_counter(),
            attrs=dict(attrs or {}),
        )
        self._stack.append(s)
        try:
            yield s
        except Exception as exc:
            s.status, s.attrs["error.type"] = "error", type(exc).__name__
            raise
        finally:
            s.duration_ms = (time.perf_counter() - s.start) * 1000
            self._stack.pop()
            self.spans.append(s)


class TracedRetriever:
    """A ``Retriever`` decorator that records what was asked and what came back."""

    def __init__(self, tracer: Tracer, name: str, inner: Retriever) -> None:
        self.tracer, self.name, self.inner = tracer, name, inner

    def retrieve(self, query: str, k: int, filters: Filters | None = None) -> list[Hit]:
        flt = dict(filters or {})
        digest = hashlib.sha256(json.dumps(flt, sort_keys=True, default=str).encode())
        attrs = {
            "retrieval.query": query,
            "retrieval.k": k,
            "retrieval.filter_hash": digest.hexdigest()[:FILTER_HASH_HEX],
            "retrieval.filter_keys": sorted(flt),
        }
        with self.tracer.span(f"retrieve.{self.name}", attrs) as s:
            results = self.inner.retrieve(query, k, filters)
            s.attrs["retrieval.ids"] = [r["id"] for r in results]
            s.attrs["retrieval.scores"] = [round(r.get("score", 0.0), 4) for r in results]
            s.attrs["retrieval.count"] = len(results)
            return results


# endregion


# region book: ch19-tracing-model-call-genai
class TracedChatModel:
    """A ``ChatModel`` decorator emitting one GenAI span per call."""

    def __init__(
        self, tracer: Tracer, provider: str, inner: ChatModel, prompt_version: str = ""
    ) -> None:
        self.tracer, self.provider, self.inner = tracer, provider, inner
        self.name, self.prompt_version = inner.name, prompt_version

    def complete(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Completion:
        attrs = {
            "gen_ai.system": self.provider,
            "gen_ai.request.model": self.inner.name,
            "gen_ai.request.temperature": params.get("temperature"),
            "gen_ai.request.max_tokens": params.get("max_tokens"),
            "prompt.version": self.prompt_version,
        }
        with self.tracer.span("gen_ai.chat", attrs) as s:
            out = self.inner.complete(messages, **params)
            s.attrs.update(
                {
                    "gen_ai.response.model": out.model,
                    "gen_ai.usage.input_tokens": out.usage.input_tokens,
                    "gen_ai.usage.output_tokens": out.usage.output_tokens,
                    "gen_ai.response.finish_reasons": [out.finish_reason],
                }
            )
            return out

    def stream(
        self, messages: Sequence[Message], **params: Unpack[SamplingParams]
    ) -> Iterator[str]:
        with self.tracer.span("gen_ai.chat.stream", {"gen_ai.system": self.provider}):
            yield from self.inner.stream(messages, **params)


# endregion


@dataclass(frozen=True, slots=True)
class TraceContext:
    trace_id: str
    parent_id: str
    sampled: bool


# region book: ch19-creating-parsing-w3c-traceparent
TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


def make_traceparent(
    trace_id: str | None = None, span_id: str | None = None, sampled: bool = True
) -> str:
    trace_id = trace_id or uuid.uuid4().hex
    span_id = span_id or uuid.uuid4().hex[:16]
    return f"00-{trace_id}-{span_id}-{'01' if sampled else '00'}"


def parse_traceparent(header: str | None) -> TraceContext | None:
    """Return the trace id, parent span id, and sampled flag, or None if invalid."""
    m = TRACEPARENT.match((header or "").strip().lower())
    if not m or m.group(1) == "0" * 32 or m.group(2) == "0" * 16:
        return None
    return TraceContext(m.group(1), m.group(2), m.group(3) == "01")


# endregion
