"""Check that every listing in the book matches the code it was cut from.

Each synced listing in ebook-v2 is preceded by a line such as
``% raglab: src/raglab/retrieval/fusion.py#ch09-weighted-rrf``. This script reads
those markers, extracts the named ``# region book: <id>`` blocks (or whole files for
SQL, YAML, and the like), and compares them with the listing body. It exits 1 and
prints each mismatch, so CI fails when the book and the code drift apart.

Usage: python scripts/check_book_parity.py [path/to/ebook-v2]
"""

from __future__ import annotations

import difflib
import re
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_BOOK = REPO.parent / "ebook-v2"
REGION_START = re.compile(r"^\s*(?:#|--)\s*region book:\s*(\S+)\s*$")
REGION_END = re.compile(r"^\s*(?:#|--)\s*endregion\b")
MARKED_LISTING = re.compile(
    r"^% raglab: (?P<refs>[^\n]+)\n(?:\\codecaption\{[^\n]*\}\n)?"
    r"\\begin\{lstlisting\}(?:\[[^\]]*\])?\n(?P<body>.*?)\\end\{lstlisting\}",
    re.DOTALL | re.MULTILINE,
)


def region_text(path: Path, region_id: str) -> str | None:
    """The dedented body of one region, or the whole file for non-Python sources."""
    text = path.read_text(encoding="utf-8")
    if region_id.startswith("file-"):
        return text.strip("\n")
    lines = text.splitlines()
    stack: list[tuple[str, int]] = []
    for i, line in enumerate(lines):
        if match := REGION_START.match(line):
            stack.append((match.group(1), i + 1))
        elif REGION_END.match(line) and stack:
            rid, start = stack.pop()
            if rid == region_id:
                body = [
                    ln
                    for ln in lines[start:i]
                    if not REGION_START.match(ln) and not REGION_END.match(ln)
                ]
                return textwrap.dedent("\n".join(body)).strip("\n")
    return None


def expected_body(refs: str) -> tuple[str | None, str]:
    parts = []
    for ref in refs.split():
        rel, _, rid = ref.partition("#")
        path = REPO / rel
        if not path.exists():
            return None, f"missing file {rel}"
        text = region_text(path, rid)
        if text is None:
            return None, f"missing region {rid} in {rel}"
        parts.append(text)
    return "\n\n".join(parts), ""


def check(book: Path) -> int:
    failures = checked = 0
    for chapter in sorted(book.glob("chapter_*.tex")):
        for match in MARKED_LISTING.finditer(chapter.read_text(encoding="utf-8")):
            checked += 1
            want, problem = expected_body(match.group("refs"))
            got = match.group("body").rstrip("\n")
            if want is None or want != got:
                failures += 1
                print(f"{chapter.name}: {match.group('refs')}: {problem or 'differs'}")
                if want is not None:
                    diff = difflib.unified_diff(
                        want.splitlines(), got.splitlines(), "code", "book", lineterm=""
                    )
                    print("\n".join(list(diff)[:20]))
    print(f"{checked} listings checked, {failures} out of sync")
    return 1 if failures or not checked else 0


if __name__ == "__main__":
    sys.exit(check(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BOOK))
