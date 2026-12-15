"""The production pipeline end to end, offline: index, retrieve, generate, gate."""

from __future__ import annotations

from raglab.cli import evaluate_retrieval, main
from raglab.evaluation.dataset import GoldenCase
from raglab.generation.pipeline import RAGPipeline
from raglab.ingestion.indexer import chunk_file, index_paths
from raglab.providers.fakes import FakeChatModel, extractive_responder
from raglab.retrieval.dense import DenseRetriever

SCOPE = {"tenant_id": "default", "acl_groups": ["everyone"]}


def build(corpus_dir, embedder, store, **kwargs):
    index_paths([corpus_dir], embedder, store, tenant_id="default", acl_groups=["everyone"])
    llm = FakeChatModel(responder=extractive_responder)
    return llm, RAGPipeline(llm, DenseRetriever(embedder, store), min_score=0.25, **kwargs)


def test_chunks_carry_breadcrumb_tenant_and_acl(corpus_dir):
    chunks = chunk_file(
        corpus_dir / "water-damage-policy.md", tenant_id="t", acl_groups=["g"]
    )
    deadline = next(
        c for c in chunks if c.metadata["section_path"].endswith("Claim deadline")
    )
    assert deadline.text.startswith("Water Damage Coverage > Claim deadline\n")
    assert deadline.metadata["tenant_id"] == "t" and deadline.metadata["acl_groups"] == [
        "g"
    ]
    assert all(c.text.strip() for c in chunks)  # no heading-only chunks


def test_answers_with_citations(corpus_dir, embedder, store):
    _, pipeline = build(corpus_dir, embedder, store)
    out = pipeline.query("How long do I have to report water damage?", filters=SCOPE)
    assert not out.abstained and "60 days" in out.answer and out.answer.endswith("[1].")
    assert out.citations is not None and out.citations.passed
    assert {"condense", "retrieve", "context", "generate"} <= set(out.timings_ms)


def test_abstains_without_evidence_and_never_calls_the_model(corpus_dir, embedder, store):
    llm, pipeline = build(corpus_dir, embedder, store)
    out = pipeline.query("Does Halden cover earthquakes in Portugal?", filters=SCOPE)
    assert out.abstained and out.reason == "no_confident_results" and llm.calls == []


def test_other_tenants_see_nothing(corpus_dir, embedder, store):
    _, pipeline = build(corpus_dir, embedder, store)
    other = {"tenant_id": "globex", "acl_groups": ["everyone"]}
    assert pipeline.query("How long to report water damage?", filters=other).abstained


def test_uncited_answers_are_regenerated_then_rejected(corpus_dir, embedder, store):
    index_paths([corpus_dir], embedder, store, tenant_id="default", acl_groups=["everyone"])
    llm = FakeChatModel(responses=["Sixty days.", "Still no citation."])
    pipeline = RAGPipeline(llm, DenseRetriever(embedder, store), min_score=0.25)
    out = pipeline.query("How long do I have to report water damage?", filters=SCOPE)
    assert out.abstained and out.reason == "citation_check_failed" and len(llm.calls) == 2


def test_golden_set_retrieval_scores(corpus_dir, embedder, store):
    index_paths([corpus_dir], embedder, store, tenant_id="default", acl_groups=["everyone"])
    cases = [
        GoldenCase(
            "a",
            "Up to what amount can an adjuster approve a payment?",
            "25,000",
            ["claims-handling-guide#Payment authority"],
        ),
        GoldenCase("b", "Is earthquake damage covered?", None),
    ]
    scores = evaluate_retrieval(cases, DenseRetriever(embedder, store), SCOPE, k=3)
    assert scores == {"recall_at_k": 1.0, "mrr": 1.0}


def test_cli_eval_gate(corpus_dir, capsys):
    golden = corpus_dir.parent / "golden.jsonl"
    assert (
        main(["eval", str(golden), "--corpus", str(corpus_dir), "--min-recall", "0.8"]) == 0
    )
    assert main(["eval", str(golden), "--corpus", str(corpus_dir), "--min-mrr", "1.1"]) == 1
    assert "quality gate failed" in capsys.readouterr().err
