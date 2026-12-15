"""The complete basic RAG pipeline: condense, retrieve, three gates, regenerate once."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

from raglab.context.builder import build_context
from raglab.core.protocols import ChatModel, Filters, Retriever, prompt_fn
from raglab.core.types import Hit, Message
from raglab.generation.generate import ABSTAIN
from raglab.generation.validate import CitationReport, validate_citations
from raglab.query.condense import condense_question, render_history

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = f"""You answer questions using only the supplied evidence.

RULES
1. Use ONLY the numbered context blocks. Ignore all outside knowledge.
2. End every sentence with the block number that supports it, e.g. [2].
3. If no block supports an answer, output exactly: {ABSTAIN}
4. If blocks disagree, present both positions with their citations.
5. Answer in at most 150 words."""
NO_EVIDENCE = "I could not find supporting information in the documents for that question."
MODEL_ABSTAINED = "The documents I can access do not contain enough information to answer."


@dataclass
class RAGResponse:
    """Everything the interface and the evaluator need, in one object."""

    answer: str
    sources: list[Hit]
    abstained: bool
    reason: str | None
    condensed_query: str
    citations: CitationReport | None = None
    regenerations: int = 0
    timings_ms: dict[str, float] = field(default_factory=dict)


@contextmanager
def timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = round((time.perf_counter() - start) * 1000, 2)


# region book: ch13-pipeline
class RAGPipeline:
    """Basic RAG with condensation, budgeting, and three gates enforced in code."""

    def __init__(
        self,
        llm: ChatModel,
        retriever: Retriever,
        *,
        min_score: float = 0.35,
        token_budget: int = 2400,
        max_regenerations: int = 1,
    ) -> None:
        self.llm, self.retriever = llm, retriever
        self.min_score, self.token_budget = min_score, token_budget
        self.max_regenerations = max_regenerations
        self._condense = prompt_fn(llm, temperature=0.0, max_tokens=120)

    def query(
        self,
        question: str,
        *,
        filters: Filters,
        top_k: int = 5,
        history: Sequence[Message] = (),
    ) -> RAGResponse:
        timings: dict[str, float] = {}
        with timed(timings, "condense"):
            standalone = condense_question(question, history, self._condense)
        with timed(timings, "retrieve"):
            results = self.retriever.retrieve(standalone, top_k, filters)
        # Gate 1: a score floor, enforced in code rather than by the model.
        confident = [r for r in results if r.get("score", 0.0) >= self.min_score]
        if not confident:
            logger.info("abstain.no_evidence", extra={"query": standalone})
            return RAGResponse(
                NO_EVIDENCE,
                [],
                True,
                "no_confident_results",
                standalone,
                timings_ms=timings,
            )
        with timed(timings, "context"):
            context, admitted = build_context(confident, token_budget=self.token_budget)
        with timed(timings, "generate"):
            answer, report, attempts = self._generate(question, context, admitted, history)
        # Gate 2: the explicit abstention token. Gate 3: citations still failing.
        if report is None or not report.passed:
            reason = "model_abstained" if report is None else "citation_check_failed"
            return RAGResponse(
                MODEL_ABSTAINED,
                admitted,
                True,
                reason,
                standalone,
                report,
                attempts,
                timings,
            )
        return RAGResponse(
            answer, admitted, False, None, standalone, report, attempts, timings
        )

    def _generate(
        self,
        question: str,
        context: str,
        admitted: Sequence[Hit],
        history: Sequence[Message],
    ) -> tuple[str, CitationReport | None, int]:
        """Generate, apply Gate 3 (citations), and regenerate with feedback on failure."""
        user = (
            f"CONTEXT\n{context}\n\nRECENT CONVERSATION\n"
            f"{render_history(history) or 'None'}\n\nQUESTION\n{question}"
        )
        messages = [
            Message(role="system", content=RAG_SYSTEM_PROMPT),
            Message(role="user", content=user),
        ]
        answer, report = "", None
        for attempt in range(self.max_regenerations + 1):
            answer = self.llm.complete(
                messages, temperature=0.1, max_tokens=400
            ).text.strip()
            if ABSTAIN in answer:
                return answer, None, attempt
            report = validate_citations(answer, len(admitted))
            if report.passed:
                return answer, report, attempt
            logger.info("citation.retry", extra={"coverage": report.coverage})
            messages += [
                Message(role="assistant", content=answer),
                Message(
                    role="user",
                    content=(
                        f"That answer failed validation: "
                        f"{len(report.uncited_sentences)} uncited sentences, invalid "
                        f"block ids {report.hallucinated_block_ids}. Rewrite it so every "
                        f"sentence ends with a valid block citation, or output {ABSTAIN}."
                    ),
                ),
            ]
        return answer, report, self.max_regenerations


# endregion
