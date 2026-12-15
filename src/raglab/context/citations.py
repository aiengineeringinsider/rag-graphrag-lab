"""Citation parsing, attribution back to documents, and footnote rendering."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from raglab.chunking.sentences import split_sentences
from raglab.core.types import Hit

CITE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


@dataclass(frozen=True, slots=True)
class CitedSource:
    id: str
    doc_id: str
    title: str | None
    url: str | None


@dataclass(frozen=True, slots=True)
class Attribution:
    sources: list[CitedSource]
    unknown_ids: list[str]
    uncited_sentences: list[str]


def cited_ids(sentence: str) -> list[str]:
    return [i.strip() for group in CITE.findall(sentence) for i in group.split(",")]


# region book: ch12-attribute
def attribute(answer: str, id_map: Mapping[str, Hit]) -> Attribution:
    """Return cited documents, unknown ids, and sentences without any citation."""
    cited: list[str] = []
    unknown: set[str] = set()
    uncited: list[str] = []
    for sentence in split_sentences(answer):
        ids = cited_ids(sentence)
        if not ids:
            uncited.append(sentence)
        cited += [i for i in ids if i in id_map]
        unknown |= {i for i in ids if i not in id_map}
    sources = []
    for sid in dict.fromkeys(cited):
        hit = id_map[sid]
        meta = hit.get("metadata", {})
        sources.append(
            CitedSource(
                sid, hit.get("doc_id", hit["id"]), meta.get("title"), meta.get("url")
            )
        )
    return Attribution(sources, sorted(unknown), uncited)


# endregion


# region book: ch12-footnotes
def render_footnotes(answer: str, id_map: Mapping[str, Hit]) -> tuple[str, list[str]]:
    """Replace [S7] markers with [1], [2] in order of first use, plus a reference list."""
    order: dict[str, int] = {}

    def renumber(match: re.Match[str]) -> str:
        nums = []
        for sid in (i.strip() for i in match.group(1).split(",")):
            if sid in id_map:
                order.setdefault(sid, len(order) + 1)
                nums.append(str(order[sid]))
        return f"[{', '.join(nums)}]" if nums else ""

    text = CITE.sub(renumber, answer)
    refs = []
    for sid, n in order.items():
        meta = id_map[sid].get("metadata", {})
        where = " / ".join(x for x in (meta.get("title"), meta.get("section")) if x)
        url = meta.get("url", "")
        refs.append(f"[{n}] {where} ({meta.get('updated', 'undated')}) {url}".rstrip())
    return text, refs


# endregion
