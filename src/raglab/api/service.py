"""The RAG service core behind the HTTP API (Chapter 20)."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from raglab.core.config import Settings
from raglab.core.types import Message
from raglab.generation.pipeline import RAGPipeline
from raglab.security.auth import Principal

logger = logging.getLogger(__name__)
HealthCheck = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    citations: list[str]
    abstained: bool
    request_id: str
    latency_ms: float
    reason: str | None = None


# region book: ch20-settings-environment-rag-service
@dataclass
class RAGService:
    """Transport-free core: the API, a CLI, and tests all call answer()."""

    settings: Settings
    pipeline: RAGPipeline
    checks: Mapping[str, HealthCheck] = field(default_factory=dict)

    def answer(
        self, question: str, principal: Principal, history: Sequence[Message] = ()
    ) -> Answer:
        start = time.perf_counter()
        request_id = uuid.uuid4().hex
        # Access scope comes from the verified principal, never from the request.
        filters = {"tenant_id": principal.tenant_id, "acl_groups": sorted(principal.groups)}
        result = self.pipeline.query(
            question, filters=filters, top_k=self.settings.top_k, history=history
        )
        latency = round((time.perf_counter() - start) * 1000, 1)
        logger.info(
            "rag.answer",
            extra={
                "request_id": request_id,
                "latency_ms": latency,
                "abstained": result.abstained,
                **result.timings_ms,
            },
        )
        return Answer(
            result.answer,
            [h["id"] for h in result.sources],
            result.abstained,
            request_id,
            latency,
            result.reason,
        )

    def ready(self) -> dict[str, bool]:
        """Readiness: every dependency check must pass before traffic is sent here."""
        results = {}
        for name, check in self.checks.items():
            try:
                results[name] = bool(check())
            except Exception:
                logger.exception("readiness.check_failed", extra={"check": name})
                results[name] = False
        return results


# endregion
