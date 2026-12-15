"""Ebook v2, Chapter 7: BM25, inverted indexes, and indexing pipelines."""

import asyncio

import pytest

from raglab.index.bm25 import BM25, InvertedIndex, analyze, phrase_match
from raglab.index.pipeline import (
    IndexRegistry,
    PermanentError,
    index_in_batches,
    process_with_retry,
)


def _index():
    idx = InvertedIndex()
    idx.add("a1", "Refunds for annual plans are processed within 60 days.")
    idx.add("a2", "The office is closed on public holidays.")
    idx.add("a3", "Error ERR-4471 appears when the refund service is down.")
    return idx


def test_analyzer_keeps_identifiers_and_stems_words():
    assert "err-4471" in analyze("Error ERR-4471")
    assert analyze("refunds processed") == ["refund", "process"]


def test_bm25_ranks_rare_identifier_first():
    results = BM25(_index()).search("error ERR-4471 refund", k=3)
    assert results[0][0] == "a3"
    assert {doc for doc, _ in results} == {"a1", "a3"}


def test_readding_a_document_is_idempotent():
    idx = _index()
    idx.add("a2", "The office is closed on public holidays.")
    assert idx.df("office") == 1 and idx.tf("office", "a2") == 1


def test_phrase_matching_respects_order():
    idx = InvertedIndex()
    idx.add("c1", "force majeure clause applies")
    idx.add("c2", "majeure events and force")
    assert phrase_match(idx, "force majeure") == {"c1"}


def test_async_batches_cover_every_chunk_once():
    written = []

    async def embed(texts):
        return [[1.0]] * len(texts)

    async def write(rows):
        written.extend(r["id"] for r in rows)

    chunks = [{"id": i, "text": str(i)} for i in range(10)]
    assert asyncio.run(index_in_batches(chunks, embed, write, batch_size=3)) == 10
    assert sorted(written) == list(range(10))


def test_retry_then_dead_letter():
    attempts, dlq = [], []

    def flaky(item):
        attempts.append(1)
        if len(attempts) < 3:
            raise TimeoutError("slow")

    assert process_with_retry({"id": 1}, flaky, dlq, sleep=lambda s: None)
    assert len(attempts) == 3 and dlq == []

    def corrupt(item):
        raise PermanentError("bad pdf")

    assert not process_with_retry({"id": 2}, corrupt, dlq, sleep=lambda s: None)
    assert dlq[0].attempts == 1 and "bad pdf" in dlq[0].error


def test_registry_promotes_only_without_regression():
    reg = IndexRegistry()
    reg.create("v7", "nomic:v1.5")
    reg.promote("live", "v7", 0.86, 0.0)
    reg.create("v8", "new:v1")
    with pytest.raises(ValueError):
        reg.promote("live", "v8", 0.80, 0.86)
    assert reg.resolve("live") == ("v7", "nomic:v1.5")
    reg.create("v9", "new:v2")
    assert reg.promote("live", "v9", 0.89, 0.86) == "v7"
    assert reg.versions["v7"].status == "rollback-window"
