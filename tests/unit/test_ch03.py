"""Ebook v2, Chapter 3: cleaning, normalization, metadata. No services needed."""

import pytest

from raglab.cleaning.boilerplate import remove_boilerplate
from raglab.cleaning.quality import validate_chunk
from raglab.cleaning.versioning import chunk_id, diff_versions


def test_boilerplate_lines_present_in_most_docs_are_removed():
    docs = {
        f"d{i}": f"Home | Products | Support\nUnique fact number {i}" for i in range(50)
    }
    cleaned = remove_boilerplate(docs)
    assert all("Home" not in t for t in cleaned.values())
    assert cleaned["d7"] == "Unique fact number 7"


def _chunk(text, **meta):
    base = {
        "doc_id": "d",
        "tenant_id": "t",
        "acl": ["g"],
        "source": "s",
        "content_hash": "h",
    }
    base.update(meta)
    return {"text": text, "metadata": base, "token_count": 50}


def test_quality_gate_accepts_good_and_flags_bad_chunks():
    assert validate_chunk(_chunk("Annual plans can be refunded within sixty days.")) == []
    problems = validate_chunk(_chunk("12 34 56 78 90 11 22 33 44 55 66 77", acl=None))
    assert "low_alpha_ratio" in problems and "missing_acl" in problems


def test_chunk_ids_are_deterministic_and_diff_reuses_unchanged_chunks():
    assert chunk_id("doc", 0, "a") == chunk_id("doc", 0, "a")
    old = {chunk_id("doc", i, t) for i, t in enumerate(["a", "b", "c"])}
    diff = diff_versions("doc", old, ["a", "b", "C"])
    assert list(diff.to_embed.values()) == ["C"] and diff.unchanged == 2
    assert diff.to_delete == {chunk_id("doc", 2, "c")}


def test_near_duplicates_are_grouped():
    pytest.importorskip("datasketch")
    from raglab.cleaning.dedup import find_near_duplicates

    body = " ".join(f"word{i}" for i in range(200))
    groups = find_near_duplicates(
        {"v1": body, "v2": body + " extra", "other": "completely different text here"}
    )
    assert "v2" in groups["v1"] and groups["other"] == []


def test_metadata_schema_rejects_unknown_doc_type():
    pytest.importorskip("pydantic")
    from pydantic import ValidationError

    from raglab.cleaning.schema import ChunkMetadata

    good = {
        "doc_id": "d",
        "tenant_id": "t",
        "acl_groups": ["g"],
        "source": "s",
        "doc_type": "wiki",
        "version": "v1",
        "modified_at": "2026-12-01T00:00:00Z",
        "chunk_id": "c",
        "position": 0,
        "token_count": 10,
    }
    assert ChunkMetadata(**good).doc_type.value == "wiki"
    with pytest.raises(ValidationError):
        ChunkMetadata(**{**good, "doc_type": "Page"})
