"""Generation metrics: relevancy, correctness, groundedness, citations (Chapter 16)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np


# region book: ch16-answer-relevancy-reverse-generated
def answer_relevancy(
    question: str,
    answer: str,
    llm: Callable[[str], str],
    embed: Callable[[str], list[float]],
    n: int = 3,
) -> float:
    """Mean cosine similarity between the question and questions the answer implies."""
    raw = llm(f"Write {n} questions that this answer responds to, one per line.\n{answer}")
    generated = [q.strip() for q in raw.splitlines() if q.strip()][:n]
    if not generated:
        return 0.0
    q = np.asarray(embed(question), dtype=float)
    q /= np.linalg.norm(q) + 1e-12
    sims = []
    for g in generated:
        v = np.asarray(embed(g), dtype=float)
        sims.append(float(q @ (v / (np.linalg.norm(v) + 1e-12))))
    return float(np.mean(sims))


# endregion


# region book: ch16-token-f1-claim-level
def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(prediction: str, reference: str) -> float:
    p, r = Counter(_tokens(prediction)), Counter(_tokens(reference))
    overlap = sum((p & r).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / sum(p.values()), overlap / sum(r.values())
    return 2 * precision * recall / (precision + recall)


def claim_f1(
    answer_claims: list[str],
    reference_claims: list[str],
    matches: Callable[[str, str], bool],
) -> float:
    """F1 over claims; matches(a, b) says whether claim a expresses claim b."""
    tp = sum(any(matches(a, r) for r in reference_claims) for a in answer_claims)
    fp = len(answer_claims) - tp
    fn = sum(not any(matches(a, r) for a in answer_claims) for r in reference_claims)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


# endregion


# region book: ch16-sentence-level-groundedness-against
CITE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def groundedness(
    answer: str, sources: dict[str, str], supports: Callable[[str, str], bool]
) -> dict[str, Any]:
    """Share of sentences that cite a source which supports them."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
    ungrounded = []
    for s in sentences:
        ids = [i.strip() for g in CITE.findall(s) for i in g.split(",")]
        evidence = " ".join(sources[i] for i in ids if i in sources)
        if not evidence or not supports(CITE.sub("", s).strip(), evidence):
            ungrounded.append(s)
    n = len(sentences)
    return {"score": (n - len(ungrounded)) / n if n else 0.0, "ungrounded": ungrounded}


# endregion


# region book: ch16-answer-claim-level-hallucination
def hallucination_rates(verdicts: list[list[str]]) -> dict[str, Any]:
    """verdicts[i] are claim labels for answer i: supported, contradicted, not_found."""
    answered = [v for v in verdicts if v]
    claims = [label for v in answered for label in v]
    bad = {"contradicted", "not_found"}
    return {
        "answers": len(answered),
        "answer_level": sum(any(label in bad for label in v) for v in answered)
        / len(answered)
        if answered
        else 0.0,
        "claim_level": sum(label in bad for label in claims) / len(claims)
        if claims
        else 0.0,
        "contradicted_share": claims.count("contradicted") / len(claims) if claims else 0.0,
    }


# endregion


# region book: ch16-citation-precision-recall
def citation_accuracy(
    answer: str, sources: dict[str, str], supports: Callable[[str, str], bool]
) -> dict[str, Any]:
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s]
    pairs, good_pairs, supported_sentences = 0, 0, 0
    for s in sentences:
        claim = CITE.sub("", s).strip()
        ids = [i.strip() for g in CITE.findall(s) for i in g.split(",")]
        ok = [i in sources and supports(claim, sources[i]) for i in ids]
        pairs += len(ok)
        good_pairs += sum(ok)
        supported_sentences += any(ok)
    return {
        "citation_precision": good_pairs / pairs if pairs else 0.0,
        "citation_recall": supported_sentences / len(sentences) if sentences else 0.0,
    }


# endregion
