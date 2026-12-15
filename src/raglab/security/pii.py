"""PII detection, redaction, and keyed pseudonymisation (Chapter 18)."""

from __future__ import annotations

import hashlib
import hmac
import re

# region book: ch18-detection-validation-redaction-keyed
PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"),
    "PHONE": re.compile(
        r"(?<!\w)\+?\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)"
    ),
    "CARD": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b"),
}


def luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)][::-1]
    total = sum(
        d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2)
        for i, d in enumerate(digits)
    )
    return len(digits) >= 13 and total % 10 == 0


def find_pii(text: str) -> list[tuple[str, int, int]]:
    hits = []
    for kind, pattern in PATTERNS.items():
        for m in pattern.finditer(text):
            if kind == "CARD" and not luhn_ok(m.group()):
                continue
            hits.append((kind, m.start(), m.end()))
    hits.sort(key=lambda h: (h[1], -(h[2] - h[1])))
    merged: list[tuple[str, int, int]] = []
    for h in hits:  # drop overlaps, keep the longest first
        if not merged or h[1] >= merged[-1][2]:
            merged.append(h)
    return merged


def redact(text: str, pseudonym_key: bytes | None = None) -> str:
    """Replace PII with [KIND] or, given a key, with a stable pseudonym [KIND:abcd1234]."""
    out, last = [], 0
    for kind, start, end in find_pii(text):
        value = text[start:end]
        if pseudonym_key:
            digest = hmac.new(pseudonym_key, value.encode(), hashlib.sha256).hexdigest()
            token = f"[{kind}:{digest[:8]}]"
        else:
            token = f"[{kind}]"
        out += [text[last:start], token]
        last = end
    return "".join([*out, text[last:]])


# endregion
