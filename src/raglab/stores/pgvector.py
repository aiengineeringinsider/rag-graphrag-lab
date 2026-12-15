"""A permission-aware pgvector store over psycopg 3 (Chapter 20).

Schema: ``deploy/sql/schema.sql``. Every query runs inside a transaction that
sets ``app.tenant_id``, so PostgreSQL row-level security enforces tenancy even
if application code forgets a filter. ACL groups are checked in SQL as well.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from raglab.core.errors import AccessDeniedError
from raglab.core.optional import optional_import, require
from raglab.core.protocols import Filters
from raglab.core.types import Chunk, Hit, Vector

psycopg_pool = optional_import("psycopg_pool")
VECTOR_DECIMALS = 6


@dataclass(frozen=True, slots=True)
class SearchScope:
    """Who is asking: the store refuses to search without both fields."""

    tenant_id: str
    groups: frozenset[str]

    @classmethod
    def from_filters(cls, filters: Filters | None) -> SearchScope:
        f = dict(filters or {})
        tenant, groups = f.get("tenant_id"), f.get("acl_groups")
        if not tenant or not groups:
            raise AccessDeniedError("search needs tenant_id and at least one acl group")
        return cls(str(tenant), frozenset(str(g) for g in groups))


def to_pgvector(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{x:.{VECTOR_DECIMALS}f}" for x in vector) + "]"


# region book: ch20-permission-aware-pgvector-store
SEARCH_SQL = """
SELECT id, document_id, text, 1 - (embedding <=> %(vec)s::vector) AS score
FROM chunks
WHERE tenant_id = %(tenant)s
  AND index_version = %(version)s
  AND acl_groups && %(groups)s::text[]
  AND is_active
ORDER BY embedding <=> %(vec)s::vector
LIMIT %(k)s
"""


class PgVectorStore:
    """``VectorStore`` with tenant isolation (RLS) and ACL filtering in SQL."""

    def __init__(
        self, pool: Any, *, index_version: str, embed_model: str, ef_search: int = 80
    ) -> None:
        self.pool, self.index_version = pool, index_version
        self.embed_model, self.ef_search = embed_model, int(ef_search)

    @classmethod
    def connect(
        cls,
        dsn: str,
        *,
        index_version: str,
        embed_model: str,
        min_size: int = 1,
        max_size: int = 10,
    ) -> PgVectorStore:
        pool_cls = require(psycopg_pool, "psycopg-pool", "postgres").ConnectionPool
        pool = pool_cls(dsn, min_size=min_size, max_size=max_size, open=True)
        return cls(pool, index_version=index_version, embed_model=embed_model)

    def search(self, vector: Vector, k: int, filters: Filters | None = None) -> list[Hit]:
        scope = SearchScope.from_filters(filters)
        params = {
            "vec": to_pgvector(vector),
            "tenant": scope.tenant_id,
            "groups": sorted(scope.groups),
            "version": self.index_version,
            "k": int(k),
        }
        with self.pool.connection() as conn, conn.transaction():
            # RLS reads these settings; the WHERE clause repeats them (defence in depth).
            conn.execute("SELECT set_config('app.tenant_id', %s, true)", (scope.tenant_id,))
            groups = ",".join(sorted(scope.groups))
            conn.execute("SELECT set_config('app.user_groups', %s, true)", (groups,))
            conn.execute(f"SET LOCAL hnsw.ef_search = {self.ef_search}")  # an int we own
            rows = conn.execute(SEARCH_SQL, params).fetchall()
        return [
            Hit(
                id=r[0],
                doc_id=r[1],
                text=r[2],
                score=float(r[3]),
                metadata={"tenant_id": scope.tenant_id},
            )
            for r in rows
        ]

    # endregion

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Vector]) -> None:
        rows = [
            (
                c.id,
                c.doc_id,
                str(c.metadata["tenant_id"]),
                int(c.metadata.get("position", 0)),
                c.text,
                str(c.metadata.get("section_path", "")),
                list(c.metadata.get("acl_groups", [])),
                self.embed_model,
                self.index_version,
                to_pgvector(v),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        documents = {
            (c.doc_id, str(c.metadata["tenant_id"])): (
                str(c.metadata.get("source", c.doc_id)),
                str(c.metadata.get("content_hash", "")),
                list(c.metadata.get("acl_groups", [])),
            )
            for c in chunks
        }
        doc_rows = [(doc, tenant, *rest) for (doc, tenant), rest in documents.items()]
        with self.pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.executemany(DOCUMENT_UPSERT_SQL, doc_rows)
            cur.executemany(UPSERT_SQL, rows)

    def delete_document(self, doc_id: str) -> int:
        with self.pool.connection() as conn, conn.transaction():
            cur = conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
            return int(cur.rowcount)

    def ping(self) -> bool:
        with self.pool.connection() as conn:
            return conn.execute("SELECT 1").fetchone() is not None

    def close(self) -> None:
        self.pool.close()


DOCUMENT_UPSERT_SQL = """
INSERT INTO documents (id, tenant_id, source_uri, content_hash, acl_groups)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (id) DO UPDATE SET
    source_uri = EXCLUDED.source_uri, content_hash = EXCLUDED.content_hash,
    acl_groups = EXCLUDED.acl_groups, updated_at = now(), deleted_at = NULL
"""

UPSERT_SQL = """
INSERT INTO chunks (id, document_id, tenant_id, ordinal, text, section_path,
                    acl_groups, embed_model, index_version, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (id) DO UPDATE SET
    text = EXCLUDED.text, section_path = EXCLUDED.section_path,
    acl_groups = EXCLUDED.acl_groups, embed_model = EXCLUDED.embed_model,
    index_version = EXCLUDED.index_version, embedding = EXCLUDED.embedding,
    is_active = true
"""
