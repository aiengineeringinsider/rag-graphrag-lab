"""Rubric and pairwise LLM judges with defensive parsing (Chapter 16)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

# region book: ch16-rubric-judge-structured-verdicts
CORRECTNESS_RUBRIC = """You grade an answer against a reference answer.
Labels:
- correct: all material facts of the reference are present and nothing contradicts it
- partial: some material facts are missing, nothing contradicts the reference
- incorrect: a material fact contradicts the reference, or the answer is off topic
Reply with JSON: {{"label": "correct|partial|incorrect", "reason": "<one sentence>"}}
Question: {question}
Reference: {reference}
Answer: {answer}"""

LABEL_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def judge_correctness(
    question: str, reference: str, answer: str, llm: Callable[[str], str]
) -> dict[str, Any]:
    """Return {'label', 'score', 'reason'}; label 'unparseable' has score None."""
    raw = llm(
        CORRECTNESS_RUBRIC.format(question=question, reference=reference, answer=answer)
    )
    try:
        data = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        label = str(data.get("label", "")).strip().lower()
    except (json.JSONDecodeError, AttributeError):
        label, data = "unparseable", {}
    if label not in LABEL_SCORE:
        return {"label": "unparseable", "score": None, "reason": raw[:200]}
    return {"label": label, "score": LABEL_SCORE[label], "reason": data.get("reason", "")}


# endregion


# region book: ch16-position-swapped-pairwise-comparison
PAIRWISE_PROMPT = """Which answer better answers the question with correct, supported facts?
Question: {question}
Answer 1: {first}
Answer 2: {second}
Reply with exactly one of: 1, 2, tie"""


def _pick(raw: str) -> str:
    token = raw.strip().lower().split()[0] if raw.strip() else ""
    return token if token in {"1", "2", "tie"} else "tie"


def compare(question: str, a: str, b: str, llm: Callable[[str], str]) -> str:
    """Return 'a', 'b', or 'tie'; a win counts only if both orderings agree."""
    first = _pick(llm(PAIRWISE_PROMPT.format(question=question, first=a, second=b)))
    second = _pick(llm(PAIRWISE_PROMPT.format(question=question, first=b, second=a)))
    if first == "1" and second == "2":
        return "a"
    if first == "2" and second == "1":
        return "b"
    return "tie"


def win_rate(results: list[str]) -> dict[str, Any]:
    n = len(results)
    wins, losses = results.count("b"), results.count("a")
    return {
        "n": n,
        "b_wins": wins,
        "a_wins": losses,
        "ties": n - wins - losses,
        "b_win_rate": (wins + 0.5 * (n - wins - losses)) / n if n else 0.0,
    }


# endregion
