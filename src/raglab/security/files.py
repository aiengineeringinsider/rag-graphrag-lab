"""Pre-parse file checks (Chapter 18)."""

from __future__ import annotations

import io
import zipfile

# region book: ch18-pre-parse-checks-type
MAGIC = {b"%PDF-": "pdf", b"PK\x03\x04": "zip"}  # docx, xlsx, pptx are zip containers


def sniff(data: bytes) -> str:
    return next(
        (kind for magic, kind in MAGIC.items() if data.startswith(magic)), "unknown"
    )


def file_findings(
    name: str, data: bytes, max_bytes: int = 50_000_000, max_ratio: float = 100.0
) -> list[str]:
    findings = []
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    kind = sniff(data)
    if len(data) > max_bytes:
        findings.append("too_large")
    if (ext == "pdf" and kind != "pdf") or (
        ext in {"docx", "xlsx", "pptx"} and kind != "zip"
    ):
        findings.append("type_mismatch")
    if kind == "pdf" and any(
        t in data
        for t in (b"/JavaScript", b"/JS", b"/OpenAction", b"/Launch", b"/EmbeddedFile")
    ):
        findings.append("pdf_active_content")
    if kind == "zip":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                names = z.namelist()
                total = sum(i.file_size for i in z.infolist())
                if any(n.lower().endswith("vbaproject.bin") for n in names):
                    findings.append("office_macros")
                if total > max_ratio * max(1, len(data)):
                    findings.append("decompression_bomb")
        except zipfile.BadZipFile:
            findings.append("corrupt_container")
    return findings


# endregion
