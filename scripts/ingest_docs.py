"""Load the project notes into assistant.doc_chunk (and embed them if EMBED_PROVIDER is set).

    python -m scripts.ingest_docs

Reads knowledge/*.md plus this project's README.md and PROBLEMS.md. Runs as the owner,
because aqi_reader cannot write. Safe to run again: unchanged chunks are skipped.
"""

from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

from app.embeddings import embedder_from_env
from app.rag import ingest
from scripts.create_reader import owner_conninfo

ROOT = Path(__file__).resolve().parent.parent


def note_files() -> list[Path]:
    return sorted((ROOT / "knowledge").glob("*.md")) + [ROOT / "README.md", ROOT / "PROBLEMS.md"]


def main() -> None:
    load_dotenv()
    embedder = embedder_from_env()
    with psycopg.connect(owner_conninfo(), row_factory=dict_row) as conn:
        counts = ingest(conn, note_files(), embedder)
    print(f"Embedder: {embedder.name if embedder else 'none (keyword search only)'}")
    for name, value in counts.items():
        print(f"{name:>9}: {value}")


if __name__ == "__main__":
    main()
