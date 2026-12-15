"""PgVectorStore against a real Postgres with pgvector (`make up` first).

Skipped unless RAGLAB_TEST_DB_URL points at a database initialised with
deploy/sql/001_schema.sql.
"""

from __future__ import annotations

import os

import pytest

from raglab.core.errors import AccessDeniedError
from raglab.core.types import Chunk
from raglab.providers.fakes import HashEmbedder

pytestmark = pytest.mark.integration
DB_URL = os.environ.get("RAGLAB_TEST_DB_URL")


@pytest.fixture
def pg_store():
    if not DB_URL:
        pytest.skip("RAGLAB_TEST_DB_URL not set")
    pytest.importorskip("psycopg_pool")
    from raglab.stores.pgvector import PgVectorStore

    store = PgVectorStore.connect(DB_URL, index_version="test", embed_model="hash-1024")
    yield store
    store.delete_document("it-doc")
    store.close()


def test_tenant_and_acl_are_enforced_in_sql(pg_store):
    emb = HashEmbedder(dimension=1024)
    chunks = [
        Chunk(
            "it-doc:0",
            "it-doc",
            "claims must be reported within 60 days",
            {"tenant_id": "acme", "acl_groups": ["claims"]},
        ),
    ]
    pg_store.upsert(chunks, emb.embed_documents([c.text for c in chunks]))
    query = emb.embed_query("report claims within days")
    assert pg_store.search(query, 3, {"tenant_id": "acme", "acl_groups": ["claims"]})
    assert not pg_store.search(query, 3, {"tenant_id": "acme", "acl_groups": ["hr"]})
    assert not pg_store.search(query, 3, {"tenant_id": "globex", "acl_groups": ["claims"]})
    with pytest.raises(AccessDeniedError):
        pg_store.search(query, 3, {"tenant_id": "acme", "acl_groups": []})
