-- Lexical retrieval alongside the vector index (Chapter 7).

-- Materialise the lexical vector so it is indexed, not recomputed per query.
ALTER TABLE chunks
    ADD COLUMN IF NOT EXISTS text_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;

CREATE INDEX IF NOT EXISTS chunks_text_tsv ON chunks USING gin (text_tsv);

-- Trigram index for fuzzy identifier matching: catches typos in codes that
-- exact lexical search misses entirely.
CREATE INDEX IF NOT EXISTS chunks_text_trgm ON chunks USING gin (text gin_trgm_ops);
