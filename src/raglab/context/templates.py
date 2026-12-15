"""Versioned prompt templates, instruction fragments, and a rollout registry."""

from __future__ import annotations

import hashlib
import string
import zlib
from dataclasses import dataclass, field

FINGERPRINT_HEX = 12
BUCKETS = 1000


# region book: ch12-template
@dataclass(frozen=True, slots=True)
class PromptTemplate:
    name: str
    version: str
    text: str
    model: str = "any"
    variables: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        names = {f for _, f, _, _ in string.Formatter().parse(self.text) if f}
        object.__setattr__(self, "variables", frozenset(names))

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:FINGERPRINT_HEX]

    def render(self, **values: str) -> str:
        missing, extra = self.variables - values.keys(), values.keys() - self.variables
        if missing or extra:
            raise ValueError(
                f"{self.name}@{self.version}: missing={sorted(missing)} "
                f"extra={sorted(extra)}"
            )
        return self.text.format(**values)


# endregion


FRAGMENTS = {
    "comparison": "Present the comparison as a Markdown table, one row per attribute.",
    "procedure": "Answer as numbered steps in the order they must be performed.",
    "identifier": "Answer in one sentence with the exact value from the source.",
    "summary": "Give a short overview first, then at most five bullet points.",
    "conflict": "Sources disagree: state each position with its citation and date.",
    "voice": "Use plain sentences without tables, lists, or citation markers.",
}


# region book: ch12-fragments
def build_instructions(
    base: str, query_class: str, channel: str = "chat", *, conflicting: bool = False
) -> tuple[str, list[str]]:
    """Return the instruction text and the ids of fragments used (for logging)."""
    wanted = (
        query_class,
        "conflict" if conflicting else None,
        "voice" if channel == "voice" else None,
    )
    used = [k for k in wanted if k in FRAGMENTS]
    return "\n".join([base, *(FRAGMENTS[k] for k in used)]), used


# endregion


# region book: ch12-registry
class PromptRegistry:
    """Immutable versions, one live version per name, and an optional canary share."""

    def __init__(self) -> None:
        self._versions: dict[str, dict[str, PromptTemplate]] = {}
        self._live: dict[str, str] = {}
        self._canary: dict[str, tuple[str, float]] = {}

    def register(self, template: PromptTemplate) -> None:
        versions = self._versions.setdefault(template.name, {})
        if template.version in versions:
            raise ValueError("versions are immutable; register a new version")
        versions[template.version] = template

    def promote(self, name: str, version: str) -> None:
        self._get(name, version)
        self._live[name] = version
        self._canary.pop(name, None)

    def canary(self, name: str, version: str, share: float) -> None:
        self._get(name, version)
        self._canary[name] = (version, share)

    def resolve(self, name: str, request_key: str) -> PromptTemplate:
        """Stable per-key choice between the live version and the canary."""
        version = self._live[name]
        if name in self._canary:
            candidate, share = self._canary[name]
            if zlib.crc32(request_key.encode()) % BUCKETS < share * BUCKETS:
                version = candidate
        return self._get(name, version)

    def _get(self, name: str, version: str) -> PromptTemplate:
        try:
            return self._versions[name][version]
        except KeyError:
            raise KeyError(f"unknown prompt {name}@{version}") from None


# endregion
