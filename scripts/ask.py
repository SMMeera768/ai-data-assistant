"""Ask the database a question from the command line, without starting the API.

    python -m scripts.ask "Which 5 stations had the highest PM2.5 in the latest hour?"

Uses LLM_PROVIDER from .env (groq or gemini for a real model) and connects as aqi_reader.
"""

import sys

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from app.config import load_settings
from app.llm import client_from_env
from app.text_to_sql import QueryFailed, answer


def main() -> None:
    load_dotenv()
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    question = " ".join(sys.argv[1:])
    llm = client_from_env()
    with psycopg.connect(load_settings().conninfo(), row_factory=dict_row, autocommit=True) as conn:
        try:
            result = answer(question, llm, conn)
        except QueryFailed as exc:
            raise SystemExit(f"Could not answer: {exc}") from exc
    print(f"Model:       {llm.name}")
    print(f"Explanation: {result.explanation}")
    print(f"SQL:         {result.sql}")
    print(f"Attempts:    {result.attempts}")
    if result.columns:
        print("\n" + " | ".join(result.columns))
        for row in result.rows[:20]:
            print(" | ".join("NA" if v is None else str(v) for v in row))
        print(f"\n{len(result.rows)} row(s)")


if __name__ == "__main__":
    main()
