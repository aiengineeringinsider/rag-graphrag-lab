"""Thin adapters for RAGAS, DeepEval, LangSmith, and Phoenix (Chapter 17)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from raglab.core.optional import optional_import, require

ragas_metrics = optional_import("ragas.metrics.collections")
deepeval = optional_import("deepeval")
deepeval_metrics = optional_import("deepeval.metrics")
deepeval_cases = optional_import("deepeval.test_case")
langsmith = optional_import("langsmith")
phoenix_otel = optional_import("phoenix.otel")
phoenix_evals = optional_import("phoenix.evals")


# region book: ch17-thin-ragas-adapter-pinned
def ragas_faithfulness(samples: list[dict[str, Any]], llm: Any) -> list[float]:
    """samples: {"question", "answer", "contexts"}; llm: a RAGAS llm_factory(...) model."""
    metric = require(ragas_metrics, "ragas", "eval").Faithfulness(llm=llm)

    async def score_all() -> list[float]:
        results: list[float] = []
        for s in samples:
            r = await metric.ascore(
                user_input=s["question"],
                response=s["answer"],
                retrieved_contexts=s["contexts"],
            )
            results.append(float(r.value))
        return results

    return asyncio.run(score_all())


# endregion


# region book: ch17-deepeval-check-one-rag
def deepeval_check(
    question: str,
    answer: str,
    contexts: list[str],
    expected: str | None,
    *,
    faithfulness_min: float = 0.8,
    relevancy_min: float = 0.7,
) -> None:
    """Raise AssertionError (via deepeval.assert_test) if a metric is below threshold."""
    metrics = require(deepeval_metrics, "deepeval", "eval")
    case = require(deepeval_cases, "deepeval", "eval").LLMTestCase(
        input=question,
        actual_output=answer,
        expected_output=expected,
        retrieval_context=contexts,
    )
    require(deepeval, "deepeval", "eval").assert_test(
        case,
        [
            metrics.FaithfulnessMetric(threshold=faithfulness_min),
            metrics.AnswerRelevancyMetric(threshold=relevancy_min),
        ],
    )


# endregion


# region book: ch17-langsmith-experiment-custom-evaluator
def cites_a_source(
    outputs: dict[str, Any], reference_outputs: dict[str, Any]
) -> dict[str, Any]:
    """Custom evaluator: the answer must cite at least one source id."""
    return {"key": "has_citation", "score": int("[S" in outputs.get("answer", ""))}


def langsmith_experiment(
    target: Callable[[dict[str, Any]], dict[str, Any]],
    dataset_name: str,
    prefix: str = "rag",
) -> Any:
    """target(inputs) -> outputs; runs every example in the named LangSmith dataset."""
    return (
        require(langsmith, "langsmith", "eval")
        .Client()
        .evaluate(
            target, data=dataset_name, evaluators=[cites_a_source], experiment_prefix=prefix
        )
    )


# endregion


# region book: ch17-phoenix-tracing-registration-relevance
def phoenix_tracing(project: str = "rag-v2") -> Any:
    """Register an OpenTelemetry tracer that sends spans to Phoenix."""
    otel = require(phoenix_otel, "arize-phoenix", "eval")
    return otel.register(project_name=project, auto_instrument=True)


def phoenix_relevance(dataframe: Any, provider: str, model: str) -> Any:
    """dataframe has 'input' and 'document' columns; adds a relevance label per row."""
    evals = require(phoenix_evals, "arize-phoenix", "eval")
    relevance = evals.create_classifier(
        name="relevance",
        prompt_template="Is the document relevant to the question?\n"
        "Question: {input}\nDocument: {document}",
        llm=evals.LLM(provider=provider, model=model),
        choices={"relevant": 1.0, "unrelated": 0.0},
    )
    return evals.evaluate_dataframe(dataframe=dataframe, evaluators=[relevance])


# endregion
