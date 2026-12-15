"""Follow-up condensation with a cheap guard that skips the model when possible."""

from __future__ import annotations

from collections.abc import Sequence

from raglab.core.protocols import PromptFn
from raglab.core.types import Message

CONDENSE_PROMPT = """Rewrite the follow-up question as a standalone question.

RULES
1. Resolve every pronoun and reference using the conversation.
2. Preserve the user's terminology exactly. Do not add new concepts.
3. If the question is already standalone, return it unchanged.
4. Output the rewritten question only, with no preamble.

CONVERSATION
{history}

FOLLOW-UP
{question}

STANDALONE QUESTION"""

# References that signal the question depends on prior turns.
DEPENDENT_MARKERS = (
    "it",
    "that",
    "this",
    "those",
    "these",
    "they",
    "them",
    "the second",
    "the first",
    "the former",
    "the latter",
    "he",
    "she",
    "there",
    "instead",
    "also",
    "same",
)
SELF_CONTAINED_WORDS = 6
HISTORY_TURNS = 4


def render_history(history: Sequence[Message], turns: int = HISTORY_TURNS) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in history[-turns:])


# region book: ch08-condense
def needs_condensing(question: str) -> bool:
    lowered = f" {question.lower()} "
    depends = any(f" {marker} " in lowered for marker in DEPENDENT_MARKERS)
    return depends or len(question.split()) <= SELF_CONTAINED_WORDS


def condense_question(question: str, history: Sequence[Message], llm: PromptFn) -> str:
    """Rewrite a follow-up into a standalone query, skipping the LLM when possible.

    The marker check avoids a model call on most turns, which removes 200 to
    600 ms from the latency budget of every self-contained question.
    """
    if not history or not needs_condensing(question):
        return question
    rewritten = llm(
        CONDENSE_PROMPT.format(history=render_history(history), question=question)
    ).strip()
    # Guard against a degenerate rewrite, which small models produce
    # roughly 2 to 5 percent of the time.
    if not rewritten or len(rewritten) > 4 * len(question) + 80:
        return question
    return rewritten


# endregion
