"""Create, list and revoke API keys. Runs as the owner, because aqi_reader cannot write.

    python -m scripts.manage_keys create demo --rpm 30
    python -m scripts.manage_keys list
    python -m scripts.manage_keys revoke demo

A new key is printed once and never stored; only its hash goes into the database.
"""

import argparse

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from app.auth import hash_key, new_key
from scripts.create_reader import owner_conninfo


def create_key(conninfo: str, name: str, rpm: int = 30) -> str:
    key = new_key()
    with psycopg.connect(conninfo) as conn:
        conn.execute(
            "INSERT INTO assistant.api_key (name, key_hash, requests_per_minute) VALUES (%s, %s, %s)",
            (name, hash_key(key), rpm),
        )
    return key


def revoke_key(conninfo: str, name: str) -> bool:
    with psycopg.connect(conninfo) as conn:
        cur = conn.execute(
            "UPDATE assistant.api_key SET revoked_at = now() WHERE name = %s AND revoked_at IS NULL",
            (name,),
        )
        return cur.rowcount == 1


def list_keys(conninfo: str) -> list[dict]:
    with psycopg.connect(conninfo, row_factory=dict_row) as conn:
        return conn.execute(
            "SELECT name, requests_per_minute, created_at, revoked_at FROM assistant.api_key ORDER BY name"
        ).fetchall()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("name")
    create.add_argument("--rpm", type=int, default=30, help="requests per minute")
    sub.add_parser("list")
    revoke = sub.add_parser("revoke")
    revoke.add_argument("name")
    args = parser.parse_args()

    conninfo = owner_conninfo()
    if args.command == "create":
        key = create_key(conninfo, args.name, args.rpm)
        print(f"Key for {args.name!r} (shown once, store it safely):\n{key}")
    elif args.command == "revoke":
        print("Revoked." if revoke_key(conninfo, args.name) else "No active key with that name.")
    else:
        for row in list_keys(conninfo):
            state = "revoked" if row["revoked_at"] else "active"
            print(f"{row['name']:<20} {row['requests_per_minute']:>4}/min  {state}")


if __name__ == "__main__":
    main()
