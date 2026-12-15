"""Golden-set evaluation runner with per-segment reporting (Chapters 16 and 17)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from raglab.core.protocols import Filters, PromptFn
from raglab.core.types import Hit
from raglab.evaluation.dataset import GoldenCase
from raglab.evaluation.faithfulness import faithfulness, mean_present
from raglab.evaluation.ranking import hit_rate_at_k, recall_at_k, reciprocal_rank
from raglab.generation.pipeline import RAGPipeline

METRICS = ("recall_at_k", "hit_rate", "mrr", "faithfulness", "correct_abstention")


def doc_ids(hits: Sequence[Hit]) -> list[str]:
    """Retrieved document ids in rank order, without repeats."""
    return list(dict.fromkeys(str(h.get("doc_id", h["id"])) for h in hits))


def relevant_docs(case: GoldenCase) -> set[str]:
    """Golden labels are ``doc#section``; retrieval is scored at document level."""
    return {r.split("#", 1)[0] for r in case.relevant}


# region book: ch17-evaluation-runner
@dataclass
class CaseResult:
    case_id: str
    segment: str
    abstained: bool
    scores: dict[str, float | None] = field(default_factory=dict)


def evaluate_case(
    case: GoldenCase, pipeline: RAGPipeline, judge: PromptFn, filters: Filters, k: int
) -> CaseResult:
    response = pipeline.query(case.question, filters=filters, top_k=k)
    retrieved, relevant = doc_ids(response.sources), relevant_docs(case)
    result = CaseResult(case.id, case.query_class, response.abstained)
    result.scores |= {
        "recall_at_k": recall_at_k(retrieved, relevant, k),
        "hit_rate": hit_rate_at_k(retrieved, relevant, k),
        "mrr": reciprocal_rank(retrieved, relevant) if relevant else None,
    }
    # Unanswerable cases measure abstention, not faithfulness.
    if not case.answerable or response.abstained:
        result.scores["correct_abstention"] = float(response.abstained != case.answerable)
        result.scores["faithfulness"] = None
    else:
        context = "\n\n".join(h["text"] for h in response.sources)
        result.scores["faithfulness"] = faithfulness(response.answer, context, judge).score
        result.scores["correct_abstention"] = None
    return result


def summarize(results: Sequence[CaseResult]) -> dict[str, dict[str, float | None]]:
    """Mean of each metric overall and per segment, skipping None rather than zeroing.

    Segmentation is not optional: an aggregate gain that hides a regression on
    one question class is how a bad change passes evaluation.
    """
    groups: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        groups["overall"].append(r)
        groups[r.segment].append(r)
    return {
        name: {
            "n": float(len(rows)),
            **{m: mean_present([r.scores.get(m) for r in rows]) for m in METRICS},
        }
        for name, rows in groups.items()
    }


# endregion


def evaluate_dataset(
    cases: Sequence[GoldenCase],
    pipeline: RAGPipeline,
    judge: PromptFn,
    filters: Filters,
    k: int = 5,
) -> dict[str, dict[str, float | None]]:
    return summarize([evaluate_case(c, pipeline, judge, filters, k) for c in cases])
