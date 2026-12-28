"""Set up the database for this project: run every file in sql/ in name order as the
owner, then set the read-only role's password.

Connects as the owner from Project 1 (POSTGRES_USER / POSTGRES_PASSWORD) and takes
aqi_reader's password from AQI_READER_PASSWORD. Neither password is printed.
Safe to run again.
"""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql
from psycopg.conninfo import make_conninfo

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def owner_conninfo() -> str:
    return make_conninfo(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


def create_reader(conninfo: str, reader_password: str) -> list[str]:
    applied = []
    with psycopg.connect(conninfo, autocommit=True) as conn:
        for path in sorted(SQL_DIR.glob("*.sql")):
            conn.execute(path.read_text(encoding="utf-8"))
            applied.append(path.name)
        # ALTER ROLE takes no %s parameters, so sql.Literal quotes the password safely.
        conn.execute(sql.SQL("ALTER ROLE aqi_reader PASSWORD {}").format(sql.Literal(reader_password)))
    return applied


def main() -> None:
    load_dotenv()
    password = os.environ["AQI_READER_PASSWORD"]
    if len(password) < 12:
        raise SystemExit("AQI_READER_PASSWORD must be at least 12 characters.")
    for name in create_reader(owner_conninfo(), password):
        print(f"Applied {name}")
    print("aqi_reader is ready: read-only, 5 s statement timeout, SELECT on every table and view.")


if __name__ == "__main__":
    main()
