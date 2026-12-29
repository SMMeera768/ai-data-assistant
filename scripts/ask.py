"""Ask the assistant anything from the command line, without starting the API.

    python -m scripts.ask "Which 5 stations had the highest PM2.5 in the latest hour?"
    python -m scripts.ask "Why are the pollutant units unverified?"

The router sends the question to the data (SQL), the notes (RAG), or both.
Uses LLM_PROVIDER from .env (groq or gemini for a real model) and connects as aqi_reader.
"""

import sys

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from app.assistant import ask
from app.config import load_settings
from app.embeddings import embedder_from_env
from app.llm import LLMError, client_from_env
from app.text_to_sql import QueryFailed


def main() -> None:
    load_dotenv()
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    question = " ".join(sys.argv[1:])
    llm, embedder = client_from_env(), embedder_from_env()
    with psycopg.connect(load_settings().conninfo(), row_factory=dict_row, autocommit=True) as conn:
        try:
            reply = ask(question, llm, conn, embedder)
        except (QueryFailed, LLMError) as exc:
            raise SystemExit(f"Could not answer: {exc}") from exc
    print(f"Route: {reply.route} ({reply.reason})   Model calls: {reply.calls}\n")
    print(reply.answer)
    if reply.sql:
        print(f"\nSQL: {reply.sql}")
        print(" | ".join(reply.columns))
        for row in reply.rows[:10]:
            print(" | ".join("NA" if v is None else str(v) for v in row))
    for i, hit in enumerate(reply.sources, start=1):
        print(f"[{i}] {hit.source} > {hit.heading}")


if __name__ == "__main__":
    main()
