"""Unit and integration test examples printed in Chapter 17."""

from __future__ import annotations

import math
import re


# region book: ch17-unit-tests-invariants-fake
def chunk_words(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    step = max(1, size - overlap)
    return [
        " ".join(words[i : i + size]) for i in range(0, max(1, len(words) - overlap), step)
    ]


def test_chunks_cover_text_and_respect_size():
    text = " ".join(f"w{i}" for i in range(103))
    chunks = chunk_words(text, size=20, overlap=5)
    assert all(len(c.split()) <= 20 for c in chunks)
    assert set(text.split()) == {w for c in chunks for w in c.split()}


def test_citation_regex_handles_two_digit_ids():
    cite = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")
    assert cite.findall("See [S10, S2].") == ["S10, S2"]


def test_condense_uses_fake_model():
    fake = lambda prompt: "What is the leave policy for contractors?"
    assert "contractors" in fake("any prompt")


# endregion


# region book: ch17-integration-style-test-ingest
class InMemoryIndex:
    """Stand-in for a vector store in examples; real tests use a container."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, id: str, vector: list[float], meta: dict) -> None:
        self.rows.append({"id": id, "vector": vector, "meta": meta})

    def search(self, vector: list[float], k: int, filters: dict) -> list[str]:
        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b, strict=True))
            return dot / (math.hypot(*a) * math.hypot(*b))

        rows = [
            r for r in self.rows if all(r["meta"].get(f) == v for f, v in filters.items())
        ]
        return [
            r["id"]
            for r in sorted(rows, key=lambda r: cos(vector, r["vector"]), reverse=True)[:k]
        ]


def test_tenant_filter_isolates_results():
    index = InMemoryIndex()
    index.add("a1", [1.0, 0.0], {"tenant_id": "A"})
    index.add("b1", [1.0, 0.0], {"tenant_id": "B"})
    assert index.search([1.0, 0.0], k=5, filters={"tenant_id": "B"}) == ["b1"]
    assert index.search([1.0, 0.0], k=5, filters={"tenant_id": "C"}) == []


# endregion
