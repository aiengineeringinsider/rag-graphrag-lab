"""Format-dispatching loaders that keep document structure as typed elements.

Parsers for Office formats are optional dependencies (``raglab[ingest]``);
each loader checks for its parser and raises ``ConfigurationError`` if absent.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from raglab.core.optional import optional_import, require
from raglab.ingestion.elements import Element

openpyxl = optional_import("openpyxl")
pptx = optional_import("pptx")

Loader = Callable[[Path], list[Element]]


def load_text(path: Path) -> list[Element]:
    """Plain text and Markdown: one element per blank-line-separated block."""
    blocks = path.read_text(encoding="utf-8").split("\n\n")
    return [
        Element("text", block.strip(), {"source": path.name, "block": i})
        for i, block in enumerate(blocks)
        if block.strip()
    ]


# region book: ch02-loaders
def load_pptx(path: Path) -> list[Element]:
    """Slides become a title element, text elements, and the speaker notes."""
    presentation = require(pptx, "python-pptx", "ingest").Presentation(str(path))
    elements: list[Element] = []
    for number, slide in enumerate(presentation.slides, start=1):
        title_shape = slide.shapes.title
        title = title_shape.text if title_shape else f"Slide {number}"
        meta = {"source": path.name, "slide": number, "slide_title": title}
        elements.append(Element("title", title, meta))
        for shape in slide.shapes:
            if shape.has_text_frame and shape != title_shape:
                elements.append(Element("text", shape.text_frame.text, meta))
        if slide.has_notes_slide:  # speaker notes carry the explanation
            notes = slide.notes_slide.notes_text_frame.text
            elements.append(Element("note", notes, meta))
    return elements


def load_xlsx(path: Path) -> list[Element]:
    """One element per row, with every value labelled by its column header."""
    xl = require(openpyxl, "openpyxl", "ingest")
    workbook = xl.load_workbook(path, data_only=True, read_only=True)  # values only
    elements: list[Element] = []
    for sheet in workbook.worksheets:
        rows = list(sheet.iter_rows(values_only=True))
        if not rows:
            continue
        header = [str(c) if c is not None else "" for c in rows[0]]
        for index, row in enumerate(rows[1:], start=2):
            pairs = [
                f"{h}: {v}" for h, v in zip(header, row, strict=False) if v is not None
            ]
            if pairs:
                meta = {"source": path.name, "sheet": sheet.title, "row": index}
                elements.append(Element("table", "; ".join(pairs), meta))
    return elements


LOADERS: dict[str, Loader] = {
    ".pptx": load_pptx,
    ".xlsx": load_xlsx,
    ".md": load_text,
    ".txt": load_text,
}


def load(path: Path) -> list[Element]:
    """Dispatch on the file extension; unknown formats fail loudly."""
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"No loader registered for {path.suffix}")
    return loader(path)


# endregion
