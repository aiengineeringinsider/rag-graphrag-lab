"""Follow-up detection, ordinal resolution, and sticky session filters (Chapter 15)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

# region book: ch15-detect-condense-guard-follow
FOLLOW_UP = re.compile(
    r"^(and|but|also|what about|how about|what if|same for)\b|"
    r"\b(it|its|that|this|those|these|they|them|there|the same)\b",
    re.I,
)


def is_follow_up(question: str, has_history: bool) -> bool:
    return has_history and (len(question.split()) <= 6 or bool(FOLLOW_UP.search(question)))


CONDENSE_PROMPT = """Rewrite the last user question as a standalone question, using the
conversation only to resolve references. Do not answer it. Do not add new requirements.
Conversation:
{history}
Last question: {question}
Standalone question:"""

STOP = {
    "what",
    "about",
    "which",
    "there",
    "their",
    "these",
    "those",
    "that",
    "this",
    "with",
    "does",
    "have",
    "also",
    "same",
    "how",
    "and",
    "then",
    "them",
    "they",
}


def condense(
    question: str,
    recent: list[tuple[str, str]],
    llm: Callable[[str], str],
    max_growth: int = 25,
) -> str:
    """Return a standalone question, or the original if the rewrite fails the guard."""
    if not is_follow_up(question, bool(recent)):
        return question
    history = "\n".join(f"{role}: {text}" for role, text in recent[-6:])
    rewrite = llm(CONDENSE_PROMPT.format(history=history, question=question)).strip()
    content = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", question)} - STOP
    if (
        not rewrite
        or len(rewrite.split()) > len(question.split()) + max_growth
        or not all(w in rewrite.lower() for w in content)
    ):
        return question
    return rewrite


# endregion


# region book: ch15-resolving-ordinals-against-last
ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "last": -1}
ORDINAL_REF = re.compile(
    r"\bthe (first|second|third|fourth|fifth|last)( one| option| plan)?\b", re.I
)


def resolve_ordinals(question: str, last_list: list[str]) -> tuple[str, bool]:
    """Replace 'the second one' with the item it refers to; return (text, resolved)."""
    match = ORDINAL_REF.search(question)
    if not match or not last_list:
        return question, False
    index = ORDINALS[match.group(1).lower()]
    if index >= len(last_list):
        return question, False
    return question[: match.start()] + last_list[index] + question[match.end() :], True


# endregion


# region book: ch15-retrieval-condensation-sticky-session
def conversational_retrieve(
    question: str,
    session: dict[str, Any],
    condense_fn: Callable[[str], str],
    retrieve: Callable[[str, dict[str, Any]], list[dict[str, Any]]],
    *,
    new_filters: dict[str, Any] | None = None,
    carry_boost: float = 0.05,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve for the standalone question with merged filters and a carry-over boost."""
    standalone = condense_fn(question)
    filters = {**session.get("filters", {}), **(new_filters or {})}
    session["filters"] = filters  # sticky for later turns
    previous = set(session.get("last_doc_ids", []))
    hits = retrieve(standalone, filters)
    if standalone != question and previous:
        hits = sorted(
            (
                {**h, "score": h["score"] + carry_boost * (h["doc_id"] in previous)}
                for h in hits
            ),
            key=lambda h: h["score"],
            reverse=True,
        )
    session["last_doc_ids"] = [h["doc_id"] for h in hits[:5]]
    return standalone, hits


# endregion
