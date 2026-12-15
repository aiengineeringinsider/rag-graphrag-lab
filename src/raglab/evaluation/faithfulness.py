"""Claim-level faithfulness with defensive parsing (Chapter 16).

A judge failure is missing data, not a zero. Scoring an unparseable reply as
0.0 makes the metric measure the judge's formatting compliance instead of the
system's groundedness, so every failure path here returns ``score=None``.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from raglab.core.protocols import PromptFn

logger = logging.getLogger(__name__)

CONTEXT_CHARS = 6000


class Verdict(StrEnum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"


# region book: ch16-claim-faithfulness
CLAIM_EXTRACT_PROMPT = """Break the answer into atomic factual claims.

RULES
1. One verifiable statement per claim.
2. Resolve pronouns so each claim stands alone.
3. Keep conditionals intact; do not split them into parts.
4. Ignore hedges, greetings, and meta commentary.
5. Output a JSON array of strings and nothing else.

ANSWER
{answer}

JSON"""

CLAIM_VERDICT_PROMPT = """Decide whether the context supports the claim.
Answer with exactly one word:
SUPPORTED    - the context states or directly entails the claim
CONTRADICTED - the context states the opposite
UNSUPPORTED  - the context is silent on this claim

CONTEXT
{context}

CLAIM
{claim}

VERDICT:"""

# Most specific first, with word boundaries: "SUPPORTED" is a substring of
# "UNSUPPORTED", so a naive `in` check scores every unsupported claim as
# supported and reports 1.0 for an ungrounded answer.
_VERDICT_PATTERNS = [(v, re.compile(rf"\b{v.value}\b")) for v in Verdict][::-1]


def match_verdict(reply: str) -> Verdict | None:
    upper = reply.upper()
    return next((v for v, pattern in _VERDICT_PATTERNS if pattern.search(upper)), None)


def extract_json_array(reply: str) -> list[object] | None:
    """The first JSON array in a possibly chatty reply, or None."""
    start, end = reply.find("["), reply.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(reply[start : end + 1])
    except json.JSONDecodeError:
        logger.warning("judge.json_parse_failed", extra={"raw": reply[:120]})
        return None
    return parsed if isinstance(parsed, list) else None


@dataclass(frozen=True, slots=True)
class FaithfulnessResult:
    score: float | None  # None when the judge failed: exclude, do not zero
    claims: list[str] = field(default_factory=list)
    verdicts: list[Verdict | None] = field(default_factory=list)
    reason: str | None = None

    @property
    def contradicted(self) -> int:
        return self.verdicts.count(Verdict.CONTRADICTED)


def faithfulness(answer: str, context: str, judge: PromptFn) -> FaithfulnessResult:
    """Share of the answer's atomic claims that the context supports."""
    raw_claims = extract_json_array(judge(CLAIM_EXTRACT_PROMPT.format(answer=answer)))
    claims = [c.strip() for c in raw_claims or [] if isinstance(c, str) and c.strip()]
    if not claims:
        return FaithfulnessResult(None, reason="claim_extraction_failed")
    verdicts = [
        match_verdict(
            judge(CLAIM_VERDICT_PROMPT.format(context=context[:CONTEXT_CHARS], claim=c))
        )
        for c in claims
    ]
    scored = [v for v in verdicts if v is not None]
    if not scored:
        return FaithfulnessResult(None, claims, verdicts, "all_verdicts_unparseable")
    supported = scored.count(Verdict.SUPPORTED) / len(scored)
    return FaithfulnessResult(supported, claims, verdicts)


# endregion


def mean_present(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None
