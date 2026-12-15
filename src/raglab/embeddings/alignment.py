"""Embedding specs: the model, version, and prefixes that define a vector space."""

from __future__ import annotations

from dataclasses import dataclass


# region book: ch05-alignment
@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    """Everything that defines an embedding space. Store it with the index."""

    model: str
    version: str
    dims: int
    query_prefix: str = ""
    document_prefix: str = ""
    normalized: bool = True

    @property
    def spec_id(self) -> str:
        norm = "norm" if self.normalized else "raw"
        return f"{self.model}:{self.version}:{self.dims}:{norm}"

    def prepare_query(self, text: str) -> str:
        return f"{self.query_prefix}{text}"

    def prepare_document(self, text: str) -> str:
        return f"{self.document_prefix}{text}"


NOMIC_V15 = EmbeddingSpec(
    "nomic-embed-text",
    "v1.5",
    768,
    query_prefix="search_query: ",
    document_prefix="search_document: ",
)
# endregion
