"""Query rewriting with a drift guard, and synonym expansion for the lexical branch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from raglab.core.protocols import PromptFn

REWRITE_PROMPT = """Rewrite the search query so it matches the wording of formal company
documents. Fix spelling, expand abbreviations, remove chit-chat. Do not add facts,
names, or constraints that are not in the query. Return only the rewritten query.
Glossary: {glossary}
Query: {query}"""
MIN_BASELINE_CHARS = 20

SYNONYMS: dict[str, list[str]] = {
    "refund": ["reimbursement", "money back"],
    "laptop": ["notebook", "computer"],
    "cancel": ["terminate", "end subscription"],
}


# region book: ch08-rewrite
def rewrite_query(
    query: str, llm: PromptFn, glossary: str = "", max_growth: float = 3.0
) -> str:
    """Rewrite into document vocabulary, falling back to the original on drift."""
    rewritten = llm(REWRITE_PROMPT.format(query=query, glossary=glossary))
    rewritten = rewritten.strip().strip('"')
    # Drift guard: reject empty or wildly longer rewrites, keep the original instead.
    if not rewritten or len(rewritten) > max_growth * max(len(query), MIN_BASELINE_CHARS):
        return query
    return rewritten


# endregion


# region book: ch08-expand
def expand_query(
    query: str, synonyms: Mapping[str, Sequence[str]] = SYNONYMS, max_terms: int = 6
) -> str:
    """Append synonyms of query words. Used for BM25, not for dense retrieval."""
    words = query.lower().split()
    extra = [s for w in words for s in synonyms.get(w.strip("?.,!"), [])]
    return query if not extra else f"{query} " + " ".join(extra[:max_terms])


# endregion
