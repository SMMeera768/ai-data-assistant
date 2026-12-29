-- Step 5: vector search with pgvector, only where the extension is installed
-- (the pgvector/pgvector:pg16 Docker image has it; plain postgres:16 does not).
-- Without it the assistant still works, with keyword search alone. Safe to run again.

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'vector') THEN
        CREATE EXTENSION IF NOT EXISTS vector;
        -- 768 numbers per chunk: gemini-embedding-001 shortened with outputDimensionality.
        ALTER TABLE assistant.doc_chunk ADD COLUMN IF NOT EXISTS embedding vector(768);
        ALTER TABLE assistant.doc_chunk ADD COLUMN IF NOT EXISTS embedding_model text;
        -- HNSW: an approximate nearest-neighbour index for cosine distance.
        CREATE INDEX IF NOT EXISTS ix_doc_chunk_embedding
            ON assistant.doc_chunk USING hnsw (embedding vector_cosine_ops);
    ELSE
        RAISE NOTICE 'pgvector is not installed: keyword search only.';
    END IF;
EXCEPTION WHEN insufficient_privilege THEN
    -- CREATE EXTENSION vector needs a superuser (the Docker owner is one).
    RAISE NOTICE 'Not allowed to create the vector extension: keyword search only.';
END
$$;
