"""Table serialisation that keeps every value next to its column name."""

from __future__ import annotations

from collections.abc import Sequence


# region book: ch02-tables
def serialize_table(
    header: Sequence[str], rows: Sequence[Sequence[str]], caption: str
) -> list[str]:
    """Return one retrievable line per row plus a Markdown rendering of the table."""
    lines = [
        f"{caption}. "
        + "; ".join(f"{h}: {v}" for h, v in zip(header, row, strict=True) if v)
        for row in rows
    ]
    markdown = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    markdown += ["| " + " | ".join(row) + " |" for row in rows]
    return [*lines, caption + "\n" + "\n".join(markdown)]


# endregion
