"""Main-content extraction from HTML with the heading path preserved."""

from __future__ import annotations

from dataclasses import dataclass, field

from raglab.core.optional import optional_import, require

bs4 = optional_import("bs4")

NOISE_TAGS = ("script", "style", "nav", "header", "footer", "aside", "form", "noscript")
CONTENT_TAGS = ("h1", "h2", "h3", "p", "li", "pre", "table")
HEADINGS = ("h1", "h2", "h3")


@dataclass(frozen=True, slots=True)
class WebSection:
    url: str
    section_path: str
    text: str


@dataclass
class _SectionBuilder:
    url: str
    path: list[str] = field(default_factory=list)
    buffer: list[str] = field(default_factory=list)
    sections: list[WebSection] = field(default_factory=list)

    def heading(self, level: int, title: str) -> None:
        self.flush()
        self.path[:] = [*self.path[: level - 1], title]

    def flush(self) -> None:
        if self.buffer:
            self.sections.append(
                WebSection(self.url, " > ".join(self.path), "\n".join(self.buffer))
            )
            self.buffer.clear()


# region book: ch02-web
def html_to_sections(html: str, url: str) -> list[WebSection]:
    """Drop page chrome, then emit one section per heading with its path."""
    soup = require(bs4, "beautifulsoup4", "ingest").BeautifulSoup(html, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    canonical = soup.find("link", rel="canonical")
    builder = _SectionBuilder(
        url=str(canonical["href"]) if canonical and canonical.get("href") else url
    )
    for node in root.find_all(CONTENT_TAGS):
        text = node.get_text(" ", strip=True)
        if node.name in HEADINGS:
            builder.heading(int(node.name[1]), text)
        elif text:
            builder.buffer.append(text)
    builder.flush()
    return builder.sections


# endregion
