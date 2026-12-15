"""The structural unit every loader emits."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from raglab.core.types import Metadata

ElementKind = Literal["title", "text", "table", "note", "code", "list_item"]


@dataclass(frozen=True, slots=True)
class Element:
    """One structural element: a title, paragraph, table row, list item, or note."""

    kind: ElementKind
    text: str
    metadata: Metadata = field(default_factory=dict)
