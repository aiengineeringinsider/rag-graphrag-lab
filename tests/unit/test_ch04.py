"""Ebook v2, Chapter 4: chunking strategies. No services needed."""

import pytest

from raglab.chunking.code import python_code_chunks


def test_code_chunks_follow_function_and_class_boundaries():
    source = (
        "import os\n\nclass Store:\n    def get(self):\n        return 1\n\n"
        "def helper(x):\n    return x * 2\n"
    )
    chunks = python_code_chunks(source, "pkg/store.py")
    symbols = {c.symbol for c in chunks}
    assert {"Store", "get", "helper"} <= symbols
    helper = next(c for c in chunks if c.symbol == "helper")
    assert helper.text.startswith("# file: pkg/store.py\n# function: helper")
    assert "return x * 2" in helper.text


def test_sentence_chunks_never_split_a_sentence():
    pytest.importorskip("pysbd")
    pytest.importorskip("langchain_text_splitters")
    pytest.importorskip("tiktoken")
    from raglab.chunking.chunkers import sentence_chunks

    text = (
        "Per Sec. 4.2, e.g. for v2.1 clients, the fee is 2.5%. "
        "Refunds take 5 days. Contact support."
    )
    chunks = sentence_chunks(
        text, max_tokens=12, count_tokens=lambda s: len(s.split()), overlap_sentences=0
    )
    assert chunks[0].startswith("Per Sec. 4.2, e.g. for v2.1 clients")
    assert all(c.rstrip().endswith(".") for c in chunks)


def test_token_chunks_respect_size_and_overlap():
    pytest.importorskip("tiktoken")
    pytest.importorskip("pysbd")
    pytest.importorskip("langchain_text_splitters")
    import tiktoken

    from raglab.chunking.chunkers import token_chunks

    try:
        enc = tiktoken.get_encoding("cl100k_base")  # downloads once, then cached
    except Exception as exc:  # offline machine
        pytest.skip(f"tiktoken encoding unavailable: {exc}")
    text = " ".join(f"token{i}" for i in range(500))
    chunks = token_chunks(text, size=100, overlap=20)
    assert all(len(enc.encode(c)) <= 101 for c in chunks)
    assert len(chunks) > 1
