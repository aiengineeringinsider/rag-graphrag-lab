"""Shared fixtures. Unit and contract tests run offline; integration needs `make up`."""

from __future__ import annotations

from pathlib import Path

import pytest

from raglab.providers.fakes import HashEmbedder
from raglab.stores.memory import InMemoryVectorStore

ROOT = Path(__file__).resolve().parents[1]
SCOPE = {"tenant_id": "default", "acl_groups": ["everyone"]}


@pytest.fixture
def corpus_dir() -> Path:
    return ROOT / "evals" / "corpus"


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def store(embedder: HashEmbedder) -> InMemoryVectorStore:
    return InMemoryVectorStore(embedder.dimension)
