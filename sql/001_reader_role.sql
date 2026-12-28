-- Step 1: a login role that can only read. The API and, later, the AI-written SQL use it.
-- Run by scripts/create_reader.py as the database owner. Safe to run again.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'aqi_reader') THEN
        CREATE ROLE aqi_reader LOGIN;
    END IF;
END
$$;

-- Even if a write slipped through the app, the database refuses it for this role.
ALTER ROLE aqi_reader SET default_transaction_read_only = on;
-- No single query from this role may run longer than 5 seconds.
ALTER ROLE aqi_reader SET statement_timeout = '5s';
ALTER ROLE aqi_reader CONNECTION LIMIT 10;

-- current_database(), so the same file works on aqi and on the test databases.
DO $$
BEGIN
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO aqi_reader', current_database());
END
$$;
GRANT USAGE ON SCHEMA public TO aqi_reader;
-- SELECT only: no INSERT, UPDATE, DELETE or TRUNCATE. Covers tables, views and mv_station_daily.
GRANT SELECT ON ALL TABLES IN SCHEMA public TO aqi_reader;
-- Tables and views the owner creates later are readable too.
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO aqi_reader;
