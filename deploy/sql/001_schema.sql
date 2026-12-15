-- Documents and chunks with HNSW, ACLs, and tenant row-level security (Chapters 6 and 20).
-- Applied on first start by docker-compose; PgVectorStore reads and writes these tables.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;   -- fuzzy identifier matching (Chapter 7)

CREATE TABLE IF NOT EXISTS documents (
    id           text PRIMARY KEY,
    tenant_id    text NOT NULL,
    source_uri   text NOT NULL,
    content_hash text NOT NULL,           -- idempotent re-ingestion
    acl_groups   text[] NOT NULL DEFAULT '{}',
    updated_at   timestamptz NOT NULL DEFAULT now(),
    deleted_at   timestamptz
);

CREATE TABLE IF NOT EXISTS chunks (
    id            text PRIMARY KEY,       -- stable: document, position, content hash
    document_id   text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id     text NOT NULL,
    ordinal       int  NOT NULL,
    text          text NOT NULL,
    section_path  text NOT NULL DEFAULT '',
    metadata      jsonb NOT NULL DEFAULT '{}'::jsonb,
    acl_groups    text[] NOT NULL DEFAULT '{}',
    embed_model   text NOT NULL,          -- guards against embedding version skew
    index_version text NOT NULL,
    is_active     boolean NOT NULL DEFAULT true,   -- soft delete during re-indexing
    embedding     vector(1024) NOT NULL
);

-- Approximate nearest neighbour over cosine distance.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128);
-- Selective indexes for the filters that appear in every query.
CREATE INDEX IF NOT EXISTS chunks_scope ON chunks (tenant_id, index_version) WHERE is_active;
CREATE INDEX IF NOT EXISTS chunks_acl ON chunks USING gin (acl_groups);
CREATE INDEX IF NOT EXISTS chunks_metadata ON chunks USING gin (metadata jsonb_path_ops);

-- Isolation enforced by the database, not by the application.
ALTER TABLE chunks ENABLE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation ON chunks
    USING (tenant_id = current_setting('app.tenant_id', true));
