"""An inverted index with positions, BM25 scoring, and phrase matching.

Suitable for tests, small corpora, and as a readable reference. At scale use
the database's full-text index (PostgreSQL ``tsvector``, OpenSearch, Tantivy).
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from raglab.core.types import Hit

STOP_WORDS = frozenset(
    {"a", "an", "the", "of", "to", "in", "and", "or", "is", "are", "for", "on", "with"}
)
TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
SUFFIXES = ("ingly", "edly", "ing", "ies", "ed", "es", "s")
MIN_STEM = 3


def light_stem(token: str) -> str:
    """A tiny suffix stripper. Swap in Snowball for a real language analyzer."""
    for suffix in SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= MIN_STEM:
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


def analyze(
    text: str, *, stem: bool = True, stop_words: frozenset[str] = STOP_WORDS
) -> list[str]:
    tokens = [t for t in TOKEN.findall(text.lower()) if t not in stop_words]
    return [light_stem(t) for t in tokens] if stem else tokens


# region book: ch07-inverted-index
class InvertedIndex:
    """term -> doc -> positions, plus document lengths for BM25."""

    def __init__(self, *, stem: bool = True) -> None:
        self.stem = stem
        self.postings: dict[str, dict[str, list[int]]] = defaultdict(dict)
        self.doc_len: dict[str, int] = {}
        self.total_len = 0
        self._doc_terms: dict[str, set[str]] = {}
        self._text: dict[str, str] = {}

    def add(self, doc_id: str, text: str) -> None:
        self.remove(doc_id)  # re-adding is idempotent
        terms = analyze(text, stem=self.stem)
        self.doc_len[doc_id] = len(terms)
        self.total_len += len(terms)
        self._doc_terms[doc_id] = set(terms)
        self._text[doc_id] = text
        for position, term in enumerate(terms):
            self.postings[term].setdefault(doc_id, []).append(position)

    def remove(self, doc_id: str) -> None:
        for term in self._doc_terms.pop(doc_id, set()):  # touch only this doc's terms
            self.postings[term].pop(doc_id, None)
            if not self.postings[term]:
                del self.postings[term]
        self.total_len -= self.doc_len.pop(doc_id, 0)
        self._text.pop(doc_id, None)

    def tf(self, term: str, doc_id: str) -> int:
        return len(self.postings.get(term, {}).get(doc_id, []))

    def df(self, term: str) -> int:
        return len(self.postings.get(term, {}))

    def text(self, doc_id: str) -> str:
        return self._text[doc_id]


# endregion


# region book: ch07-bm25
class BM25:
    """Okapi BM25 with the Lucene IDF, which is never negative."""

    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75) -> None:
        self.index, self.k1, self.b = index, k1, b

    def idf(self, term: str) -> float:
        n, df = len(self.index.doc_len), self.index.df(term)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, query_terms: list[str], doc_id: str) -> float:
        avgdl = self.index.total_len / max(len(self.index.doc_len), 1)
        norm = self.k1 * (1 - self.b + self.b * self.index.doc_len[doc_id] / avgdl)
        total = 0.0
        for term in query_terms:
            if f := self.index.tf(term, doc_id):
                total += self.idf(term) * f * (self.k1 + 1) / (f + norm)
        return total

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        terms = analyze(query, stem=self.index.stem)
        candidates = set().union(*(self.index.postings.get(t, {}) for t in terms))
        scored = [(doc_id, self.score(terms, doc_id)) for doc_id in candidates]
        return sorted(scored, key=lambda pair: pair[1], reverse=True)[:k]

    def retrieve(self, query: str, k: int, filters: object = None) -> list[Hit]:
        """``Retriever`` protocol. Filtering belongs to the store, so it is ignored."""
        return [
            Hit(id=doc_id, text=self.index.text(doc_id), score=score)
            for doc_id, score in self.search(query, k)
        ]


# endregion


# region book: ch07-phrase
def phrase_match(index: InvertedIndex, phrase: str, slop: int = 0) -> set[str]:
    """Documents containing the analyzed phrase in order, within slop extra positions."""
    terms = analyze(phrase, stem=index.stem)
    if not terms:
        return set()
    candidates = set(index.postings.get(terms[0], {}))
    for term in terms[1:]:
        candidates &= set(index.postings.get(term, {}))
    return {doc_id for doc_id in candidates if _has_phrase(index, terms, doc_id, slop)}


def _has_phrase(index: InvertedIndex, terms: list[str], doc_id: str, slop: int) -> bool:
    for start in index.postings[terms[0]][doc_id]:
        position = start
        for term in terms[1:]:
            following = [
                p
                for p in index.postings[term][doc_id]
                if position < p <= position + 1 + slop
            ]
            if not following:
                break
            position = following[0]
        else:
            return True
    return False


# endregion
