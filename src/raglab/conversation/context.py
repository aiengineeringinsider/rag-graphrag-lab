"""Per-turn context allocation and labelled assembly (Chapter 15)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


# region book: ch15-per-turn-allocation-priority
def allocate_turn(
    budget: int, parts: list[tuple[str, list[str]]], count: Callable[[str], int]
) -> dict[str, list[str]]:
    """parts are (name, items) in priority order; items are taken in order until full."""
    used, out = 0, {}
    for name, items in parts:
        kept = []
        for item in items:
            cost = count(item)
            if used + cost <= budget:
                kept.append(item)
                used += cost
        out[name] = kept
    return out


# endregion


# region book: ch15-assembling-one-turn-s
def assemble_turn(
    question: str,
    sources_block: str,
    summary: str,
    recent: list[tuple[str, str]],
    memories: list[str],
) -> list[dict[str, Any]]:
    """Messages for one turn; history and memories are context, sources are evidence."""
    context_parts = []
    if memories:
        context_parts.append(
            "<user_memory>\n" + "\n".join(f"- {m}" for m in memories) + "\n</user_memory>"
        )
    if summary:
        context_parts.append(f"<conversation_summary>\n{summary}\n</conversation_summary>")
    messages = [
        {
            "role": "system",
            "content": (
                "Answer from the sources only. Use the conversation and user memory "
                "to understand the question and to personalise the answer, "
                "never as evidence for facts."
            ),
        }
    ]
    if context_parts:
        messages.append({"role": "system", "content": "\n".join(context_parts)})
    messages += [{"role": role, "content": text} for role, text in recent]
    messages.append({"role": "user", "content": f"{sources_block}\n\nQuestion: {question}"})
    return messages


# endregion
