"""Ask about the project itself, answered from its notes (RAG), from the command line.

    python -m scripts.explain "Why are the pollutant units unverified?"
"""

import sys

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from app.config import load_settings
from app.embeddings import embedder_from_env
from app.llm import client_from_env
from app.rag import DocsFailed, answer_from_docs


def main() -> None:
    load_dotenv()
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    question = " ".join(sys.argv[1:])
    llm, embedder = client_from_env(), embedder_from_env()
    with psycopg.connect(load_settings().conninfo(), row_factory=dict_row, autocommit=True) as conn:
        try:
            result = answer_from_docs(question, llm, conn, embedder)
        except DocsFailed as exc:
            raise SystemExit(f"Could not answer: {exc}") from exc
    print(f"Model: {llm.name}   Search: {'hybrid' if embedder else 'keyword only'}\n")
    print(result.answer + "\n")
    for i, hit in enumerate(result.sources, start=1):
        print(f"[{i}] {hit.source} > {hit.heading}  ({', '.join(hit.found_by)})")


if __name__ == "__main__":
    main()
