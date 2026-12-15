"""Global (community) search as map-reduce over community summaries."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

from raglab.core.protocols import PromptFn

MAP_PROMPT = """Using only this community summary, answer the question. On the first
line write SCORE: n, where n is 0 to 100 for how helpful the summary is.
Summary:
{summary}
Question: {question}"""

REDUCE_PROMPT = """Combine these partial answers into one answer, removing repetition.
{partials}

Question: {question}"""

NO_ANSWER = "No community summary was relevant to the question."


def parse_scored_answer(reply: str) -> tuple[int, str]:
    """Split "SCORE: n" from the answer; unparseable scores count as zero."""
    first, _, rest = reply.partition("\n")
    try:
        score = int(first.split(":", 1)[1].strip())
    except (IndexError, ValueError):
        score = 0
    return score, rest.strip()


# region book: ch11-global-search
def global_search(
    question: str,
    community_summaries: Sequence[str],
    llm: PromptFn,
    *,
    top_n: int = 5,
    max_workers: int = 8,
) -> str:
    """Map: a partial answer and score per community, in parallel. Reduce: synthesise."""
    prompts = [MAP_PROMPT.format(summary=s, question=question) for s in community_summaries]
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        partials = [parse_scored_answer(r) for r in pool.map(llm, prompts)]
    useful = sorted((p for p in partials if p[0] > 0 and p[1]), reverse=True)[:top_n]
    if not useful:
        return NO_ANSWER
    joined = "\n\n".join(text for _, text in useful)
    return llm(REDUCE_PROMPT.format(partials=joined, question=question))


# endregion
