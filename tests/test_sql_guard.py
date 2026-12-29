"""Step 4: the SQL checker. Every query here is refused or rewritten before reaching the database."""

import pytest

from app.sql_guard import MAX_ROWS, UnsafeSQL, check_sql

ALLOWED = [
    "SELECT * FROM v_reading",
    "select station_name, avg_value from v_latest_reading where pollutant = 'PM2.5' order by avg_value desc",
    "WITH t AS (SELECT * FROM v_city_hourly) SELECT * FROM t LIMIT 5",
    "SELECT city FROM dim_station UNION SELECT city FROM dim_station",
    "SELECT d.city, COUNT(*) FROM fact_reading f JOIN dim_station d USING (station_id) GROUP BY d.city",
    "SELECT * FROM public.mv_station_daily",
    "SELECT * FROM v_reading WHERE station_name = 'x; DROP TABLE fact_reading'",  # text, not SQL
]

REFUSED = {
    "SELECT 1; DROP TABLE fact_reading": "one statement",
    "DELETE FROM fact_reading": "SELECT",
    "UPDATE fact_reading SET avg_value = 0": "SELECT",
    "INSERT INTO dim_station (station_name) VALUES ('x')": "SELECT",
    "DROP VIEW v_reading": "SELECT",
    "TRUNCATE fact_reading": "SELECT",
    "COPY fact_reading TO '/tmp/out.csv'": "SELECT",
    "SET ROLE aqi_user": "SELECT",
    "WITH d AS (DELETE FROM fact_reading RETURNING *) SELECT * FROM d": "DELETE",
    "SELECT * INTO copy_of_readings FROM v_reading": "INTO",
    "SELECT * FROM v_reading FOR UPDATE": "LOCK",
    "SELECT pg_sleep(30) FROM dim_station": "pg_sleep",
    "SELECT pg_read_file('/etc/passwd') FROM dim_station": "pg_read_file",
    "SELECT set_config('statement_timeout', '0', false) FROM dim_station": "set_config",
    "SELECT query_to_xml('delete from fact_reading', true, true, '')": "query_to_xml",
    "SELECT * FROM assistant.api_key": "schema",
    "SELECT * FROM api_key": "api_key",
    "SELECT * FROM pipeline_run": "pipeline_run",
    "SELECT * FROM pg_catalog.pg_roles": "schema",
    "SELECT * FROM information_schema.tables": "schema",
    "SELECT * FROM v_reading, secret_table": "secret_table",
    "SELECT now()": "at least one",
    "": "empty",
    "SELEKT * FRM v_reading": "",
}


@pytest.mark.parametrize("sql", ALLOWED)
def test_safe_reads_are_allowed(sql):
    assert check_sql(sql).sql.upper().startswith(("SELECT", "WITH"))


@pytest.mark.parametrize(("sql", "reason"), REFUSED.items())
def test_unsafe_sql_is_refused(sql, reason):
    with pytest.raises(UnsafeSQL) as info:
        check_sql(sql)
    assert reason.lower() in str(info.value).lower()


def test_missing_limit_is_added():
    checked = check_sql("SELECT * FROM v_reading")
    assert checked.sql.endswith(f"LIMIT {MAX_ROWS}") and checked.limit_added


def test_big_limit_is_lowered_and_small_limit_kept():
    assert check_sql("SELECT * FROM v_reading LIMIT 100000").sql.endswith(f"LIMIT {MAX_ROWS}")
    small = check_sql("SELECT * FROM v_reading LIMIT 7")
    assert small.sql.endswith("LIMIT 7") and not small.limit_added


def test_limit_that_is_not_a_number_is_replaced():
    assert check_sql("SELECT * FROM v_reading LIMIT (SELECT 1000000)").sql.endswith(f"LIMIT {MAX_ROWS}")


def test_comment_cannot_hide_a_second_statement():
    checked = check_sql("SELECT * FROM v_reading -- ; DELETE FROM fact_reading")
    assert checked.sql == "SELECT * FROM v_reading LIMIT 200"   # the comment is dropped


def test_tables_are_reported():
    assert check_sql("SELECT * FROM v_reading JOIN dim_station USING (station_id)").tables == (
        "dim_station", "v_reading",
    )


def test_desc_order_puts_na_last():
    sql = check_sql("SELECT station_name, avg_value FROM v_reading ORDER BY avg_value DESC LIMIT 5").sql
    assert "DESC NULLS LAST" in sql


def test_explicit_nulls_first_is_kept_and_asc_is_unchanged():
    assert "NULLS LAST" not in check_sql("SELECT * FROM v_reading ORDER BY avg_value DESC NULLS FIRST").sql
    assert "NULLS LAST" not in check_sql("SELECT * FROM v_reading ORDER BY avg_value").sql
