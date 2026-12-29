"""Each test session gets its own throwaway database: Project 1's schema, a few
known readings, and the aqi_reader role. The real aqi database is never touched."""

import os
import uuid
from pathlib import Path

import psycopg
import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from psycopg.conninfo import conninfo_to_dict, make_conninfo

from scripts.create_reader import create_reader, owner_conninfo

SCHEMA_DIR = Path(__file__).parent / "schema"
# aqi_reader is one role for the whole PostgreSQL server, test databases included. Reuse the
# real password when .env has one, so running the tests never locks the real API out.
load_dotenv()
READER_PASSWORD = os.environ.get("AQI_READER_PASSWORD") or "test-only-reader-pw"

SEED = """
INSERT INTO dim_station (station_id, station_name, city, state, latitude, longitude) VALUES
    (1, 'SIDCO Kurichi, Coimbatore - TNPCB', 'Coimbatore', 'TamilNadu', 10.9500, 76.9600),
    (2, 'PSG College, Coimbatore - TNPCB', 'Coimbatore', 'TamilNadu', 11.0200, 77.0000),
    (3, 'Anand Vihar, Delhi - DPCC', 'Delhi', 'Delhi', 28.6500, 77.3100);

-- Three hours for each station. Station 2's NO2 at the last hour is NA (NULL).
INSERT INTO fact_reading (station_id, pollutant_id, observed_at, min_value, max_value, avg_value, source_file)
SELECT s.station_id, p.pollutant_id, h.observed_at, 10, 30, 20 + s.station_id, 'test.json'
FROM (VALUES (1), (2), (3)) AS s(station_id)
CROSS JOIN (SELECT pollutant_id FROM dim_pollutant WHERE code IN ('NO2', 'PM2.5')) AS p
CROSS JOIN (VALUES ('2026-12-27 17:00+05:30'::timestamptz),
                   ('2026-12-27 18:00+05:30'::timestamptz),
                   ('2026-12-27 19:00+05:30'::timestamptz)) AS h(observed_at);

UPDATE fact_reading SET min_value = NULL, max_value = NULL, avg_value = NULL
WHERE station_id = 2 AND observed_at = '2026-12-27 19:00+05:30'
  AND pollutant_id = (SELECT pollutant_id FROM dim_pollutant WHERE code = 'NO2');

REFRESH MATERIALIZED VIEW mv_station_daily;
"""


@pytest.fixture(scope="session")
def test_db():
    load_dotenv()
    admin = owner_conninfo()
    name = f"aqi_test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(admin, autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    params = conninfo_to_dict(admin) | {"dbname": name}
    owner = make_conninfo(**params)
    try:
        with psycopg.connect(owner, autocommit=True) as conn:
            for path in sorted(SCHEMA_DIR.glob("*.sql")):
                conn.execute(path.read_text(encoding="utf-8"))
            conn.execute(SEED)
        create_reader(owner, READER_PASSWORD)
        reader = make_conninfo(**params | {"user": "aqi_reader", "password": READER_PASSWORD})
        yield {"name": name, "owner": owner, "reader": reader}
    finally:
        with psycopg.connect(admin, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture(scope="session")
def app_client(test_db):
    """A client with no API key. The pool opens and closes with the "with" block."""
    os.environ["POSTGRES_DB"] = test_db["name"]
    os.environ["AQI_READER_PASSWORD"] = READER_PASSWORD
    os.environ["LLM_PROVIDER"] = "fake"  # tests never call a real model, even if .env says groq
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def api_key(test_db):
    from scripts.manage_keys import create_key

    return create_key(test_db["owner"], "tests", rpm=1000)


@pytest.fixture
def client(app_client, api_key):
    """The same client, sending a valid key on every request."""
    app_client.headers["X-API-Key"] = api_key
    yield app_client
    app_client.headers.pop("X-API-Key", None)
