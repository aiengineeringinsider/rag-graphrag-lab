"""Context window budgeting, structural compression, probes, and history trimming."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from raglab.core.protocols import TokenCounter
from raglab.core.types import Hit, Message


class WindowExceededError(ValueError):
    """The fixed parts of the prompt alone do not fit the model's window."""


# region book: ch12-budget
@dataclass(frozen=True, slots=True)
class Budget:
    window: int
    output_reserve: int = 1024
    context_share: float = 0.7  # of what remains after system and question

    def split(self, system: str, question: str, count: TokenCounter) -> tuple[int, int]:
        """Return (context_tokens, history_tokens) available for this request."""
        remaining = self.window - count(system) - count(question) - self.output_reserve
        if remaining <= 0:
            raise WindowExceededError("system prompt and question exceed the window")
        context = int(remaining * self.context_share)
        return context, remaining - context


def fill_by_rank(chunks: Sequence[Hit], budget: int, count: TokenCounter) -> list[Hit]:
    """Greedily keep chunks in rank order; skip any that do not fit, never cut mid-text."""
    kept, used = [], 0
    for chunk in chunks:
        cost = count(chunk["text"])
        if used + cost <= budget:
            kept.append(chunk)
            used += cost
    return kept


# endregion


HORIZONTAL_SPACE = re.compile(r"[ \t]+")
BLANK_LINES = re.compile(r"\n{3,}")
TABLE_RULE = re.compile(r"(\|\s*-{3,}\s*)+\|")
SEPARATOR_LINE = re.compile(r"(?m)^\s*[-=_*]{4,}\s*$")


# region book: ch12-compress
def structural_compress(text: str) -> str:
    """Collapse whitespace, Markdown table rules, and decorative separator lines."""
    text = HORIZONTAL_SPACE.sub(" ", text)
    text = BLANK_LINES.sub("\n\n", text)
    text = TABLE_RULE.sub("|---|", text)
    return SEPARATOR_LINE.sub("", text).strip()


def compression_ratio(before: str, after: str, count: TokenCounter) -> float:
    return count(after) / max(1, count(before))


# endregion


# region book: ch12-position-probe
def position_probe(
    answer_chunk: Hit, distractors: Sequence[Hit], ask: Callable[[list[Hit]], bool]
) -> list[tuple[int, bool]]:
    """Place the answer chunk at each position; ask() is True if answered correctly."""
    return [
        (pos, ask([*distractors[:pos], answer_chunk, *distractors[pos:]]))
        for pos in range(len(distractors) + 1)
    ]


# endregion


# region book: ch12-history
def trim_history(
    turns: Sequence[Message], budget: int, count: TokenCounter, summary: str = ""
) -> list[Message]:
    """Keep the newest turns that fit; prepend the running summary if it fits too."""
    used = count(summary) if summary else 0
    if used > budget:
        summary, used = "", 0
    kept: list[Message] = []
    for turn in reversed(turns):
        cost = count(turn["content"])
        if used + cost > budget:
            break
        kept.append(turn)
        used += cost
    kept.reverse()
    if summary:
        kept.insert(0, Message(role="system", content=f"Conversation so far: {summary}"))
    return kept


# endregion
