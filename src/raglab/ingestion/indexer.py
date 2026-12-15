"""Load, chunk, embed and store documents: the write path in one function."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

from raglab.chunking.chunkers import structure_chunks
from raglab.core.protocols import Embedder, VectorStore
from raglab.core.types import Chunk
from raglab.ingestion.loaders import LOADERS, load

logger = logging.getLogger(__name__)


def discover(paths: Iterable[Path]) -> list[Path]:
    """Expand directories into the files a registered loader can read."""
    found: list[Path] = []
    for path in paths:
        candidates = sorted(path.rglob("*")) if path.is_dir() else [path]
        found += [p for p in candidates if p.is_file() and p.suffix.lower() in LOADERS]
    return found


def chunk_file(
    path: Path, *, tenant_id: str, acl_groups: Sequence[str], max_tokens: int = 400
) -> list[Chunk]:
    """One file to chunks with stable ids, tenant, ACL, and section path metadata."""
    markdown = "\n\n".join(
        f"# {el.text}" if el.kind == "title" else el.text for el in load(path)
    )
    content_hash = hashlib.sha256(markdown.encode()).hexdigest()
    doc_id = path.stem
    return [
        Chunk(
            id=f"{doc_id}:{i}",
            doc_id=doc_id,
            text=piece.text,
            metadata={
                "tenant_id": tenant_id,
                "acl_groups": list(acl_groups),
                "section_path": piece.section_path,
                "source": str(path),
                "content_hash": content_hash,
                "position": i,
            },
        )
        for i, piece in enumerate(structure_chunks(markdown, max_tokens))
    ]


def index_paths(
    paths: Iterable[Path],
    embedder: Embedder,
    store: VectorStore,
    *,
    tenant_id: str,
    acl_groups: Sequence[str],
    batch_size: int = 64,
) -> int:
    """Index every readable file under ``paths``; return the number of chunks written."""
    written = 0
    for path in discover(paths):
        chunks = chunk_file(path, tenant_id=tenant_id, acl_groups=acl_groups)
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            store.upsert(batch, embedder.embed_documents([c.text for c in batch]))
        written += len(chunks)
        logger.info("indexed", extra={"path": str(path), "chunks": len(chunks)})
    return written
