-- pgvector query tuning examples (Chapter 19). Run by hand, not at init.

-- Vector index built with explicit parameters (build once, offline).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128);

-- Supporting indexes for filters and lexical search.
CREATE INDEX IF NOT EXISTS chunks_tenant_collection ON chunks (tenant_id, collection);
CREATE INDEX IF NOT EXISTS chunks_acl_gin ON chunks USING gin (acl_allow);
CREATE INDEX IF NOT EXISTS chunks_fts_gin ON chunks USING gin (to_tsvector('english', content));

-- Per-query search effort and iterative scans for selective filters (pgvector 0.8+).
SET LOCAL hnsw.ef_search = 100;
SET LOCAL hnsw.iterative_scan = relaxed_order;

SELECT id, doc_id, 1 - (embedding <=> $1) AS score
FROM chunks
WHERE tenant_id = $2 AND collection = $3 AND acl_allow && $4
ORDER BY embedding <=> $1
LIMIT 50;

-- After bulk loads, refresh planner statistics.
ANALYZE chunks;
