"""Step 1: the database itself stops the reader role from writing or running long queries."""

import psycopg
import pytest


def test_reader_can_select(test_db):
    with psycopg.connect(test_db["reader"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM fact_reading").fetchone()[0] == 18


def test_reader_cannot_write_even_without_read_only_mode(test_db):
    with psycopg.connect(test_db["reader"]) as conn:
        # Turn off the read-only default: the missing GRANT still blocks the write.
        conn.execute("SET default_transaction_read_only = off")
        conn.commit()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM fact_reading")


def test_reader_is_read_only_by_default(test_db):
    with psycopg.connect(test_db["reader"]) as conn:
        assert conn.execute("SHOW default_transaction_read_only").fetchone()[0] == "on"
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            conn.execute("CREATE TEMP TABLE t (x int)")


def test_reader_has_statement_timeout(test_db):
    with psycopg.connect(test_db["reader"]) as conn:
        assert conn.execute("SHOW statement_timeout").fetchone()[0] == "5s"
        conn.execute("SET statement_timeout = '200ms'")
        with pytest.raises(psycopg.errors.QueryCanceled):
            conn.execute("SELECT pg_sleep(2)")


def test_running_setup_twice_is_safe(test_db):
    from scripts.create_reader import create_reader
    from tests.conftest import READER_PASSWORD

    create_reader(test_db["owner"], READER_PASSWORD)
    create_reader(test_db["owner"], READER_PASSWORD)
