"""Post-generation validation: citations, entailment, refusals, and fallbacks."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from raglab.chunking.sentences import split_sentences
from raglab.context.citations import CITE, cited_ids
from raglab.core.types import Hit
from raglab.generation.generate import ABSTAIN

Entails = Callable[[str, str], float]  # (evidence, claim) -> probability
BLOCK_CITATION = re.compile(r"\[(\d+)\]")
CITATION_ONLY = re.compile(r"^(?:\s*\[\d+\])+[.\s]*$")
REFUSAL_PATTERNS = re.compile(
    r"\b(i can(no|')t help with|i('m| am) (not able|unable) to (help|assist|provide)|"
    r"i won't (help|provide)|against (my|the) (policy|guidelines))\b",
    re.IGNORECASE,
)
REFUSAL_SCAN_CHARS = 300


def answer_sentences(answer: str) -> list[str]:
    """Split into sentences, re-attaching a citation written after the full stop."""
    merged: list[str] = []
    for sentence in split_sentences(answer):
        if merged and CITATION_ONLY.match(sentence):
            merged[-1] = f"{merged[-1]} {sentence.strip()}"
        else:
            merged.append(sentence)
    return merged


# region book: ch13-citation-gate
@dataclass(frozen=True, slots=True)
class CitationReport:
    sentence_count: int
    uncited_sentences: list[str]
    hallucinated_block_ids: list[int]

    @property
    def coverage(self) -> float:
        if not self.sentence_count:
            return 0.0
        return 1.0 - len(self.uncited_sentences) / self.sentence_count

    @property
    def passed(self) -> bool:
        return not self.uncited_sentences and not self.hallucinated_block_ids


def validate_citations(answer: str, n_blocks: int) -> CitationReport:
    """Every sentence must cite a numbered block that exists.

    Cheap and deterministic: it does not prove the block supports the claim
    (that needs an entailment check), but it catches invented block numbers
    and uncited assertions, most attribution defects on small models.
    """
    sentences = answer_sentences(answer)
    uncited, invalid = [], set()
    for sentence in sentences:
        cited = {int(m) for m in BLOCK_CITATION.findall(sentence)}
        if not cited:
            uncited.append(sentence)
        invalid |= {c for c in cited if not 1 <= c <= n_blocks}
    return CitationReport(len(sentences), uncited, sorted(invalid))


# endregion


# region book: ch13-supported-only
def supported_only(
    answer: str, id_map: Mapping[str, Hit], entails: Entails, threshold: float = 0.5
) -> tuple[str, list[str]]:
    """Keep sentences whose cited sources entail them; return (kept_text, removed)."""
    kept, removed = [], []
    for sentence in split_sentences(answer):
        claim = CITE.sub("", sentence).strip()
        evidence = " ".join(id_map[i]["text"] for i in cited_ids(sentence) if i in id_map)
        if evidence and entails(evidence, claim) >= threshold:
            kept.append(sentence)
        else:
            removed.append(sentence)
    return " ".join(kept), removed


# endregion


# region book: ch13-fallbacks
FALLBACKS = {
    "no_relevant_sources": "I could not find this in the documents I can access. "
    "These may help: {links}",
    "ambiguous": "Did you mean {options}? Tell me which and I will answer.",
    "out_of_scope": "I can only answer questions about {scope}.",
    "unsupported": "I found related material but could not confirm an answer. "
    "Closest sources: {links}",
}


def fallback(cause: str, **values: str) -> str:
    template = FALLBACKS.get(cause, FALLBACKS["no_relevant_sources"])
    try:
        return template.format(**values)
    except KeyError:
        return "I could not answer this reliably."


# endregion


class ResponseKind(StrEnum):
    ABSTENTION = "abstention"
    REFUSAL = "refusal"
    ANSWER = "answer"


# region book: ch13-refusal
def classify_response(answer: str) -> ResponseKind:
    text = answer.strip()
    if text.startswith(ABSTAIN):
        return ResponseKind.ABSTENTION
    if REFUSAL_PATTERNS.search(text[:REFUSAL_SCAN_CHARS]):
        return ResponseKind.REFUSAL
    return ResponseKind.ANSWER


# endregion


@dataclass
class ValidationReport:
    kind: ResponseKind
    problems: list[str] = field(default_factory=list)
    unsupported: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.kind is ResponseKind.ANSWER and not self.problems


# region book: ch13-validate
def validate_answer(
    answer: str,
    id_map: Mapping[str, Hit],
    *,
    max_words: int = 200,
    entails: Entails | None = None,
) -> ValidationReport:
    """Cheap checks first; the support check only if an entailment function is given."""
    report = ValidationReport(classify_response(answer))
    if report.kind is not ResponseKind.ANSWER:
        return report
    sentences: Sequence[str] = split_sentences(answer)
    if len(answer.split()) > max_words:
        report.problems.append("too_long")
    if any(not CITE.search(s) for s in sentences):
        report.problems.append("uncited_sentence")
    if any(i not in id_map for s in sentences for i in cited_ids(s)):
        report.problems.append("unknown_citation")
    if entails is not None and not report.problems:
        _, report.unsupported = supported_only(answer, id_map, entails)
        if report.unsupported:
            report.problems.append("unsupported_claim")
    return report


# endregion
