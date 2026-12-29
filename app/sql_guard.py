"""Step 4: check SQL written by the LLM before it runs.

The database already refuses writes (aqi_reader) and long queries (statement timeout).
This module is the layer in front of that: it parses the SQL with sqlglot and accepts
only one read-only SELECT over an allowlist of tables, with a row limit added.
"""

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

MAX_ROWS = 200

# The views and tables the assistant may read. Not here: assistant.api_key, pipeline_run,
# rejected_reading, and every system catalog (pg_catalog, information_schema).
ALLOWED_TABLES = frozenset({
    "v_reading",
    "v_latest_reading",
    "v_city_hourly",
    "v_hourly_quality",
    "mv_station_daily",
    "dim_station",
    "dim_pollutant",
    "fact_reading",
})

# Anything that writes, changes settings or runs other statements.
FORBIDDEN_NODES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
    exp.TruncateTable, exp.Copy, exp.Command, exp.Into, exp.Lock, exp.Set, exp.Transaction,
    exp.Commit, exp.Rollback, exp.Grant,
)

# Functions that sleep, read files, open connections, change settings or run SQL from text.
FORBIDDEN_FUNCTIONS = frozenset({
    "dblink", "dblink_exec", "lo_import", "lo_export", "set_config", "current_setting",
    "query_to_xml", "query_to_xml_and_xmlschema", "table_to_xml", "cursor_to_xml",
    "nextval", "setval", "txid_current",
})
FORBIDDEN_PREFIXES = ("pg_", "lo_", "dblink")

READ_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)


class UnsafeSQL(ValueError):
    """The SQL was refused. The message says why, in words safe to show the caller."""


@dataclass(frozen=True)
class CheckedSQL:
    sql: str
    tables: tuple[str, ...]
    limit_added: bool


def _function_name(node: exp.Func) -> str:
    return (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()


def check_sql(sql: str) -> CheckedSQL:
    if not sql or not sql.strip():
        raise UnsafeSQL("The SQL is empty.")
    if len(sql) > 5000:
        raise UnsafeSQL("The SQL is too long.")
    try:
        statements = [s for s in sqlglot.parse(sql, dialect="postgres") if s is not None]
    except ParseError as exc:
        raise UnsafeSQL("The SQL could not be parsed.") from exc

    if len(statements) != 1:
        raise UnsafeSQL("Only one statement is allowed.")
    tree = statements[0]
    if not isinstance(tree, READ_ROOTS):
        raise UnsafeSQL("Only SELECT queries are allowed.")

    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQL(f"{type(node).__name__.upper()} is not allowed.")
        if isinstance(node, exp.Func):
            name = _function_name(node)
            if name in FORBIDDEN_FUNCTIONS or name.startswith(FORBIDDEN_PREFIXES):
                raise UnsafeSQL(f"The function {name}() is not allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    tables = []
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        schema = (table.db or "").lower()
        if not schema and name in cte_names:
            continue                       # a WITH ... AS (...) name, not a real table
        if schema not in ("", "public") or table.catalog:
            raise UnsafeSQL(f"The schema {schema or table.catalog!r} is not allowed.")
        if name not in ALLOWED_TABLES:
            raise UnsafeSQL(f"The table {name!r} is not allowed.")
        tables.append(name)
    if not tables:
        raise UnsafeSQL("The query must read at least one allowed table.")

    # PostgreSQL sorts NULL first in DESC order, so "top 5 highest" would return 5 missing
    # (NA) readings. Put NULLs last unless the query asked for NULLS FIRST on purpose.
    if "nulls first" not in sql.lower():
        for order in tree.find_all(exp.Ordered):
            if order.args.get("desc"):
                order.set("nulls_first", False)

    # Add LIMIT 200 when missing, too big, or not a plain number.
    limit = tree.args.get("limit")
    value = limit.expression if limit is not None else None
    limit_added = not (isinstance(value, exp.Literal) and value.is_int and int(value.this) <= MAX_ROWS)
    if limit_added:
        tree = tree.limit(MAX_ROWS)
    # comments=False: comments in the model's SQL are dropped, so nothing hides in them.
    return CheckedSQL(tree.sql(dialect="postgres", comments=False), tuple(sorted(set(tables))), limit_added)
