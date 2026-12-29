-- Step 5: the project's own notes, split into chunks, for retrieval (RAG).
-- Keyword search always works; vector search is added by 004 when pgvector exists. Safe to run again.

CREATE TABLE IF NOT EXISTS assistant.doc_chunk (
    chunk_id     serial PRIMARY KEY,
    source       text NOT NULL,                  -- file name, e.g. aqi-pipeline-README.md
    heading      text NOT NULL,                  -- the markdown heading path the chunk sits under
    content      text NOT NULL,
    content_hash text NOT NULL UNIQUE,           -- same text, same hash: re-ingesting changes nothing
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', heading || ' ' || content)) STORED,
    created_at   timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_doc_chunk_tsv ON assistant.doc_chunk USING gin (tsv);
CREATE INDEX IF NOT EXISTS ix_doc_chunk_source ON assistant.doc_chunk (source);

GRANT SELECT ON assistant.doc_chunk TO aqi_reader;
