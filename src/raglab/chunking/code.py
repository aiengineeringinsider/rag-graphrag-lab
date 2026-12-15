"""Code-aware chunking along function and class boundaries."""

from __future__ import annotations

import ast
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CodeChunk:
    text: str
    symbol: str
    start_line: int
    end_line: int
    content_type: str = "code"


# region book: ch04-code
def python_code_chunks(source: str, path: str) -> list[CodeChunk]:
    """One chunk per function or class, headed by its file and symbol name."""
    lines = source.splitlines()
    chunks = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            end = node.end_lineno or node.lineno
            body = "\n".join(lines[node.lineno - 1 : end])
            kind = "class" if isinstance(node, ast.ClassDef) else "function"
            header = f"# file: {path}\n# {kind}: {node.name}"
            chunks.append(CodeChunk(f"{header}\n{body}", node.name, node.lineno, end))
    return chunks


# endregion
