"""Judging GraphRAG against vector RAG.

The criteria are the four Edge et al. (2024) used for sensemaking questions. Each
pair is judged twice with the answers swapped, because LLM judges favour one position
(Zheng et al., 2023). A verdict counts only when both orders agree.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from enum import StrEnum

from raglab.core.protocols import PromptFn

CRITERIA = {
    "comprehensiveness": "How much detail does the answer give to cover all aspects "
    "and details of the question?",
    "diversity": "How varied and rich is the answer in giving different perspectives "
    "and insights on the question?",
    "empowerment": "How well does the answer help the reader understand the topic and "
    "make informed judgements?",
    "directness": "How specifically and clearly does the answer address the question?",
}


class PairVerdict(StrEnum):
    A = "a"
    B = "b"
    TIE = "tie"
    INCONSISTENT = "inconsistent"


def _position(reply: str) -> str:
    """Which position the judge preferred: first, second, or tie."""
    word = reply.strip().upper().split()[0].strip(".:,") if reply.strip() else ""
    return {"1": "first", "2": "second"}.get(word, "tie")


# region book: ch22-pairwise
def judge_pair(
    question: str, answer_a: str, answer_b: str, criterion: str, llm: PromptFn
) -> PairVerdict:
    """Return a, b, tie, or inconsistent when the two orders disagree."""

    def ask(first: str, second: str) -> str:
        return _position(
            llm(
                f"Criterion: {CRITERIA[criterion]}\nQuestion: {question}\n"
                f"Answer 1:\n{first}\n\nAnswer 2:\n{second}\n\n"
                "Which answer is better on this criterion? Reply 1, 2 or TIE first, "
                "then one sentence of reasoning."
            )
        )

    forward = {"first": PairVerdict.A, "second": PairVerdict.B}.get(
        ask(answer_a, answer_b), PairVerdict.TIE
    )
    backward = {"first": PairVerdict.B, "second": PairVerdict.A}.get(
        ask(answer_b, answer_a), PairVerdict.TIE
    )
    return forward if forward == backward else PairVerdict.INCONSISTENT


def win_rate(verdicts: Sequence[str]) -> dict[str, float]:
    """Win rate of system a, ties counted as half, inconsistent pairs set aside."""
    counts = Counter(verdicts)
    decided = counts["a"] + counts["b"] + counts["tie"]
    total = decided + counts["inconsistent"]
    rate = (counts["a"] + 0.5 * counts["tie"]) / decided if decided else 0.0
    return {
        "win_rate": round(rate, 3),
        "decided": decided,
        "consistency": round(decided / total, 3) if total else 0.0,
        "p_value": round(binomial_two_sided_p(counts["a"], counts["a"] + counts["b"]), 4),
    }


def binomial_two_sided_p(wins: int, n: int) -> float:
    """Exact sign test against a 50 percent win rate (ties excluded)."""
    if n == 0:
        return 1.0
    k = max(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / float(2**n)
    return min(1.0, 2 * tail)


# endregion
