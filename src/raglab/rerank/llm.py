"""LLM-as-reranker with defensive parsing and a retrieval-score fallback."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from raglab.core.protocols import PromptFn

logger = logging.getLogger(__name__)

SCORE_PATTERN = re.compile(r"(\d+(?:\.\d+)?)")
MAX_SCORE = 10.0
MAX_PASSAGE_CHARS = 1200

RERANK_PROMPT = """Rate how well the passage answers the question.

SCALE
0  = unrelated
5  = related topic, does not answer
10 = directly and completely answers

Output a single integer from 0 to 10. No words, no punctuation.

QUESTION: {question}

PASSAGE: {passage}

SCORE:"""


# region book: ch10-llm-rerank
def parse_score(raw: str, fallback: float) -> float:
    """Extract the first number and clamp it to [0, 1], or return ``fallback``.

    Falling back to the retrieval score rather than to zero matters: a parse
    failure is a formatting problem, not evidence that the chunk is irrelevant.
    """
    match = SCORE_PATTERN.search(raw or "")
    if not match:
        logger.warning("rerank.parse_failed", extra={"raw": raw[:80]})
        return fallback
    return max(0.0, min(MAX_SCORE, float(match.group(1)))) / MAX_SCORE


class LLMScorer:
    """``CrossScorer`` that asks a model for a 0-10 grade, with calls in parallel."""

    def __init__(
        self, llm: PromptFn, *, max_workers: int = 8, fallback_score: float = 0.0
    ) -> None:
        self.llm = llm
        self.fallback_score = fallback_score
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="llm-rerank"
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        # Truncate passages so one long chunk cannot exhaust the judge's context.
        prompts = [
            RERANK_PROMPT.format(question=query, passage=p[:MAX_PASSAGE_CHARS])
            for p in passages
        ]
        replies = list(self._pool.map(self.llm, prompts))  # parallel, order kept
        return [parse_score(r, self.fallback_score) for r in replies]


# endregion
