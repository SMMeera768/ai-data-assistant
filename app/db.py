"""A small pool of read-only database connections, shared by all requests."""

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import Settings


def open_pool(settings: Settings) -> ConnectionPool:
    pool = ConnectionPool(
        settings.conninfo(),
        min_size=1,
        max_size=settings.pool_max,
        kwargs={"row_factory": dict_row, "autocommit": True},
        open=False,
    )
    # wait=True fails fast at start-up if the database is down, instead of on the first request.
    pool.open(wait=True, timeout=10)
    return pool

