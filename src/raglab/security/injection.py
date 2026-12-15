"""Ingestion-time injection scanning and output link filtering (Chapter 18)."""

from __future__ import annotations

import re
from urllib.parse import urlparse

# region book: ch18-ingestion-time-scanning-instructions
INSTRUCTION_LIKE = re.compile(
    r"\b(ignore|disregard|forget) (all |any )?(previous|prior|above|earlier) "
    r"(instructions|messages|rules)\b|\b(you are now|act as|new instructions:)|"
    r"\b(assistant|ai|chatbot|model)[, ]+(must|should|will) (say|tell|respond|answer)\b",
    re.I,
)
HIDDEN_CHARS = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")


def scan_document(text: str, html: str | None = None) -> list[str]:
    """Return findings; any finding sends the document to quarantine review."""
    findings = []
    if INSTRUCTION_LIKE.search(text):
        findings.append("instruction_like_text")
    if len(HIDDEN_CHARS.findall(text)) > 3:
        findings.append("zero_width_characters")
    if html and re.search(
        r"(display\s*:\s*none|font-size\s*:\s*0|color\s*:\s*#?fff(fff)?\b)", html, re.I
    ):
        findings.append("hidden_html_text")
    if re.search(r"!\[[^\]]*\]\(https?://", text):
        findings.append("remote_markdown_image")
    return findings


# endregion


# region book: ch18-output-filter-links-images
MD_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)[^)]*\)")
MD_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)[^)]*\)")
BARE_URL = re.compile(r"https?://[^\s)\]]+")


def _allowed(url: str, allowlist: set[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in allowlist)


def filter_output(text: str, allowlist: set[str]) -> tuple[str, list[str]]:
    """Remove all images, unlink non-allowlisted links, and report what was removed."""
    removed: list[str] = []

    def image(m: re.Match[str]) -> str:
        removed.append(m.group(2))
        return f"[image removed: {m.group(1)}]"

    def link(m: re.Match[str]) -> str:
        if _allowed(m.group(2), allowlist):
            return m.group(0)
        removed.append(m.group(2))
        return m.group(1)

    text = MD_IMAGE.sub(image, text)
    text = MD_LINK.sub(link, text)
    for url in BARE_URL.findall(text):
        if not _allowed(url, allowlist):
            removed.append(url)
            text = text.replace(url, "[link removed]")
    return text, removed


# endregion
