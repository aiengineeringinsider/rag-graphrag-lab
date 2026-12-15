"""Turn buffers, rolling summaries, and long-term memory with provenance (Chapter 15)."""

from __future__ import annotations

import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# region book: ch15-structured-turns-bounded-history
@dataclass
class Turn:
    role: str  # "user" or "assistant"
    content: str
    chunk_ids: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    ts: float = field(default_factory=time.time)


class HistoryBuffer:
    """Keep the last max_turns turns; return evicted ones so they can be summarised."""

    def __init__(self, max_turns: int = 12):
        self.turns: deque[Turn] = deque()
        self.max_turns = max_turns

    def add(self, turn: Turn) -> list[Turn]:
        self.turns.append(turn)
        evicted = []
        while len(self.turns) > self.max_turns:
            evicted.append(self.turns.popleft())
        return evicted

    def recent(self, n: int) -> list[Turn]:
        return list(self.turns)[-n:]


# endregion


# region book: ch15-long-term-memory-store
@dataclass
class MemoryItem:
    user_id: str
    text: str
    kind: str  # preference, fact, task_outcome
    source_turn: str
    vector: np.ndarray | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created: float = field(default_factory=time.time)


class LongTermMemory:
    def __init__(self, embed: Callable[[str], list[float]]) -> None:
        self.embed = embed
        self.items: dict[str, MemoryItem] = {}

    def remember(self, user_id: str, text: str, kind: str, source_turn: str) -> MemoryItem:
        for item in self.items.values():  # exact-duplicate guard
            if item.user_id == user_id and item.text.lower() == text.lower():
                return item
        vec = np.asarray(self.embed(text), dtype=float)
        item = MemoryItem(
            user_id, text, kind, source_turn, vec / (np.linalg.norm(vec) + 1e-12)
        )
        self.items[item.id] = item
        return item

    def list(self, user_id: str) -> list[MemoryItem]:
        return [m for m in self.items.values() if m.user_id == user_id]

    def forget(self, user_id: str, item_id: str | None = None) -> int:
        """Delete one item or every item for the user; returns the number deleted."""
        doomed = [
            i
            for i, m in self.items.items()
            if m.user_id == user_id and (item_id is None or i == item_id)
        ]
        for i in doomed:
            del self.items[i]
        return len(doomed)


# endregion


# region book: ch15-incremental-rolling-summary
SUMMARY_PROMPT = """Update the conversation summary.
Keep: user facts and constraints, decisions made, open questions, products and versions.
Drop: greetings, thanks, and anything already resolved. At most {max_words} words.
Current summary: {summary}
New turns:
{turns}
Updated summary:"""


class RollingSummary:
    def __init__(self, llm: Callable[[str], str], max_words: int = 120):
        self.llm, self.max_words, self.text = llm, max_words, ""

    def update(self, evicted: list[Turn]) -> str:
        if not evicted:
            return self.text
        turns = "\n".join(f"{t.role}: {t.content}" for t in evicted)
        new = self.llm(
            SUMMARY_PROMPT.format(
                max_words=self.max_words, summary=self.text or "(empty)", turns=turns
            )
        )
        words = new.split()
        self.text = " ".join(words[: self.max_words])
        return self.text


# endregion


# region book: ch15-scoring-memories-relevance-recency
def recall(
    store: LongTermMemory,
    user_id: str,
    query: str,
    *,
    k: int = 3,
    min_score: float = 0.3,
    half_life_days: float = 90.0,
    now: float | None = None,
) -> list[tuple[MemoryItem, float]]:
    """Top-k of the user's own memories by similarity times a recency decay."""
    q = np.asarray(store.embed(query), dtype=float)
    q = q / (np.linalg.norm(q) + 1e-12)
    now = time.time() if now is None else now
    scored = []
    for m in store.list(user_id):
        age_days = max(0.0, (now - m.created) / 86400)
        score = float(q @ m.vector) * 0.5 ** (age_days / half_life_days)
        if m.kind == "preference":
            score = max(score, min_score)  # preferences always qualify
        if score >= min_score:
            scored.append((m, score))
    return sorted(scored, key=lambda ms: ms[1], reverse=True)[:k]


# endregion
