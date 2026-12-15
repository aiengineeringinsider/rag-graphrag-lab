"""The typed metadata contract every chunk must satisfy before indexing."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class DocType(StrEnum):
    POLICY = "policy"
    CONTRACT = "contract"
    TICKET = "ticket"
    WIKI = "wiki"
    EMAIL = "email"
    SLIDE = "slide"
    OTHER = "other"


# region book: ch03-schema
class ChunkMetadata(BaseModel):
    """Version 3 of the chunk metadata schema; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 3
    # document level, denormalized for filtering
    doc_id: str
    tenant_id: str
    acl_groups: list[str] = Field(min_length=1)
    source: str
    doc_type: DocType
    language: str = "und"
    version: str
    is_current: bool = True
    modified_at: datetime
    # chunk level
    chunk_id: str
    position: int = Field(ge=0)
    section_path: str = ""
    page_start: int | None = None
    page_end: int | None = None
    content_type: str = "prose"  # prose | table | code | list
    parent_id: str | None = None
    token_count: int = Field(ge=0)
    extra: dict[str, str] = Field(default_factory=dict)  # namespaced source fields


# endregion
