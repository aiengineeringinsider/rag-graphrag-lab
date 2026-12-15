"""Statistical boilerplate removal by line document frequency."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

MIN_REPEATS = 2


# region book: ch03-boilerplate
def remove_boilerplate(
    docs: Mapping[str, str], max_doc_fraction: float = 0.05
) -> dict[str, str]:
    """Drop lines that appear in more than max_doc_fraction of all documents."""
    line_df: Counter[str] = Counter()
    for text in docs.values():
        line_df.update({line.strip() for line in text.splitlines() if line.strip()})
    limit = max(MIN_REPEATS, int(max_doc_fraction * len(docs)))
    boilerplate = {line for line, df in line_df.items() if df > limit}
    return {
        doc_id: "\n".join(
            line for line in text.splitlines() if line.strip() not in boilerplate
        )
        for doc_id, text in docs.items()
    }


# endregion
