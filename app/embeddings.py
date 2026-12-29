"""Step 5: turn text into vectors (embeddings) so similar meanings end up close together.

GeminiEmbedder calls Google's free-tier gemini-embedding-001. FakeEmbedder needs no key:
it hashes words into a vector, so texts sharing words are close. Good enough for tests,
not for meaning ("car" and "vehicle" share nothing to it).
"""

import hashlib
import math
import os
import re
from typing import Protocol

import httpx

from app.llm import LLMError

DIMENSIONS = 768
WORD = re.compile(r"[a-z0-9.]+")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], *, for_query: bool = False) -> list[list[float]]: ...


def normalise(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / length for v in vector]


class FakeEmbedder:
    name = "fake-hash-768"

    def embed(self, texts: list[str], *, for_query: bool = False) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSIONS
            for word in WORD.findall(text.lower()):
                slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIMENSIONS
                vector[slot] += 1.0
            vectors.append(normalise(vector))
        return vectors


class GeminiEmbedder:
    """POST .../models/gemini-embedding-001:batchEmbedContents, up to 100 texts a call."""

    MODEL = "gemini-embedding-001"

    def __init__(self, api_key: str, *, transport: httpx.BaseTransport | None = None):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set.")
        self.name = f"{self.MODEL}-{DIMENSIONS}"
        self._http = httpx.Client(
            base_url="https://generativelanguage.googleapis.com/v1beta",
            headers={"x-goog-api-key": api_key},  # a header, so the key never appears in URLs or logs
            timeout=30.0,
            transport=transport,
        )

    def embed(self, texts: list[str], *, for_query: bool = False) -> list[list[float]]:
        task = "RETRIEVAL_QUERY" if for_query else "RETRIEVAL_DOCUMENT"
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 100):
            body = {"requests": [
                {"model": f"models/{self.MODEL}", "content": {"parts": [{"text": t}]},
                 "taskType": task, "outputDimensionality": DIMENSIONS}
                for t in texts[start:start + 100]
            ]}
            try:
                response = self._http.post(f"/models/{self.MODEL}:batchEmbedContents", json=body)
            except httpx.HTTPError as exc:
                raise LLMError(f"Could not reach the embedding API: {type(exc).__name__}.") from exc
            if response.status_code != 200:
                raise LLMError(f"The embedding API answered with HTTP {response.status_code}.")
            # Shortened (768-number) Gemini vectors are not unit length, so normalise them.
            vectors += [normalise(e["values"]) for e in response.json()["embeddings"]]
        return vectors


def embedder_from_env() -> Embedder | None:
    """EMBED_PROVIDER=gemini, fake, or none (default: keyword search only)."""
    provider = os.environ.get("EMBED_PROVIDER", "none").lower()
    if provider == "gemini":
        return GeminiEmbedder(os.environ.get("GEMINI_API_KEY", ""))
    if provider == "fake":
        return FakeEmbedder()
    return None


def to_pgvector(vector: list[float]) -> str:
    """pgvector reads vectors written as '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.6f}" for v in vector) + "]"
