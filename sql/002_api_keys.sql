-- Step 2: API keys. Only a SHA-256 hash of each key is stored, never the key itself.
-- Lives in its own schema so the data tables in public stay separate. Safe to run again.

CREATE SCHEMA IF NOT EXISTS assistant;

CREATE TABLE IF NOT EXISTS assistant.api_key (
    key_id              serial PRIMARY KEY,
    name                text NOT NULL UNIQUE,
    key_hash            text NOT NULL UNIQUE CHECK (key_hash ~ '^[0-9a-f]{64}$'),
    requests_per_minute integer NOT NULL DEFAULT 30 CHECK (requests_per_minute BETWEEN 1 AND 1000),
    created_at          timestamptz NOT NULL DEFAULT now(),
    revoked_at          timestamptz
);

-- The API checks keys as aqi_reader, so it needs to read this table, and nothing more.
GRANT USAGE ON SCHEMA assistant TO aqi_reader;
GRANT SELECT ON assistant.api_key TO aqi_reader;
