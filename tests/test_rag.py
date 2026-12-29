"""Step 5: chunking, ingesting, hybrid search, the Gemini embedder and POST /explain."""

import json

import httpx
import psycopg
import pytest
from psycopg.rows import dict_row

from app.embeddings import DIMENSIONS, FakeEmbedder, GeminiEmbedder, normalise
from app.llm import FakeLLM, LLMError
from app.rag import MAX_CHUNK, has_vectors, ingest, search, split_markdown

NOTES = """# Pipeline notes

Intro line.

## Units

The pollutant units could not be verified. The values may be AQI sub-indices,
so they are stored with unit 'unverified'.

## Missing values

NA in the source is stored as NULL, never as 0.

```python
# this is code, not a heading
x = 1
```
"""


@pytest.fixture
def owner(test_db):
    with psycopg.connect(test_db["owner"], row_factory=dict_row, autocommit=True) as conn:
        yield conn


@pytest.fixture
def notes_file(tmp_path, owner):
    path = tmp_path / "test-notes.md"
    path.write_text(NOTES, encoding="utf-8")
    yield path
    owner.execute("DELETE FROM assistant.doc_chunk WHERE source = %s", (path.name,))


def test_split_keeps_heading_paths_and_ignores_code_comments():
    chunks = split_markdown("n.md", NOTES)
    headings = [c.heading for c in chunks]
    assert headings == ["Pipeline notes", "Pipeline notes > Units", "Pipeline notes > Missing values"]
    assert "# this is code" in chunks[-1].content


def test_long_sections_are_split_under_the_limit():
    text = "# Big\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(30))
    chunks = split_markdown("big.md", text)
    assert len(chunks) > 1
    assert all(len(c.content) <= MAX_CHUNK for c in chunks)
    assert "Paragraph 29" in chunks[-1].content


def test_ingest_is_idempotent_and_removes_old_text(owner, notes_file):
    first = ingest(owner, [notes_file], FakeEmbedder())
    again = ingest(owner, [notes_file], FakeEmbedder())
    assert first["added"] == 3 and again["added"] == 0 and again["removed"] == 0

    notes_file.write_text(NOTES.replace("never as 0", "never as zero"), encoding="utf-8")
    changed = ingest(owner, [notes_file], FakeEmbedder())
    assert changed["added"] == 1 and changed["removed"] == 1
    rows = owner.execute("SELECT content FROM assistant.doc_chunk WHERE source = %s", (notes_file.name,))
    assert not any("never as 0" in r["content"] for r in rows)


def test_keyword_search_finds_the_right_section(owner, notes_file):
    ingest(owner, [notes_file], None)
    hits = search(owner, "Why are the units unverified?", None)
    assert hits[0].heading.endswith("Units")
    assert hits[0].found_by == ["keyword"]


def test_hybrid_search_uses_both_and_ranks_agreement_first(owner, notes_file):
    if not has_vectors(owner):
        pytest.skip("pgvector is not installed in this database")
    ingest(owner, [notes_file], FakeEmbedder())
    hits = search(owner, "Is NA kept as NULL or as 0?", FakeEmbedder())
    assert hits[0].heading.endswith("Missing values")
    assert set(hits[0].found_by) == {"keyword", "vector"}


def test_odd_input_never_breaks_search(owner, notes_file):
    ingest(owner, [notes_file], None)
    for question in ["'); DROP TABLE x; --", "& | ! :*", "?", "a" * 400]:
        search(owner, question, None)   # websearch_to_tsquery never raises on user text


def test_reader_cannot_change_the_notes(test_db):
    with psycopg.connect(test_db["reader"]) as conn:
        conn.execute("SET default_transaction_read_only = off")
        conn.commit()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("DELETE FROM assistant.doc_chunk")


def test_notes_are_not_reachable_through_text_to_sql():
    from app.sql_guard import UnsafeSQL, check_sql
    with pytest.raises(UnsafeSQL):
        check_sql("SELECT content FROM assistant.doc_chunk")


# POST /explain


@pytest.fixture
def explain(client, owner, notes_file):
    ingest(owner, [notes_file], None)
    original = client.app.state.llm, client.app.state.embedder

    def _explain(question, answer="Units are unverified [1]."):
        fake = FakeLLM(default=answer)
        client.app.state.llm, client.app.state.embedder = fake, None
        return client.post("/explain", json={"question": question}), fake

    yield _explain
    client.app.state.llm, client.app.state.embedder = original


def test_explain_answers_from_numbered_notes(explain):
    response, fake = explain("Why are the units unverified?")
    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "Units are unverified [1]."
    assert body["sources"][0]["n"] == 1 and body["sources"][0]["heading"].endswith("Units")
    system = fake.calls[0][0]["content"]
    assert "[1] (test-notes.md > Pipeline notes > Units)" in system
    assert "ONLY the numbered" in system
    assert fake.calls[0][-1] == {"role": "user", "content": "Why are the units unverified?"}


def test_explain_without_matching_notes_does_not_call_the_model(explain):
    response, fake = explain("zzqx qqzz xxyz")
    assert response.json()["answer"] == "The project notes don't cover that."
    assert fake.calls == []


def test_explain_needs_a_key(app_client):
    assert app_client.post("/explain", json={"question": "Why NA?"}).status_code == 401


# Gemini embedder against a fake server


def test_gemini_embedder_request_and_normalised_result():
    seen = {}

    def handler(request):
        seen["key"] = request.headers["x-goog-api-key"]
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        n = len(seen["body"]["requests"])
        values = [3.0, 4.0] + [0.0] * (DIMENSIONS - 2)
        return httpx.Response(200, json={"embeddings": [{"values": values}] * n})

    embedder = GeminiEmbedder("test-key", transport=httpx.MockTransport(handler))
    vectors = embedder.embed(["a", "b"], for_query=True)
    assert seen["key"] == "test-key" and "test-key" not in seen["url"]
    assert seen["url"].endswith("/models/gemini-embedding-001:batchEmbedContents")
    first = seen["body"]["requests"][0]
    assert first["taskType"] == "RETRIEVAL_QUERY" and first["outputDimensionality"] == DIMENSIONS
    assert vectors[0][:2] == pytest.approx([0.6, 0.8])   # 3-4-5 triangle: length 1 after normalising


def test_gemini_embedder_batches_by_100_and_hides_errors():
    sizes = []

    def handler(request):
        n = len(json.loads(request.content)["requests"])
        sizes.append(n)
        return httpx.Response(200, json={"embeddings": [{"values": [1.0] * DIMENSIONS}] * n})

    assert len(GeminiEmbedder("k", transport=httpx.MockTransport(handler)).embed(["x"] * 250)) == 250
    assert sizes == [100, 100, 50]

    failing = GeminiEmbedder("secret", transport=httpx.MockTransport(lambda r: httpx.Response(403)))
    with pytest.raises(LLMError) as info:
        failing.embed(["x"])
    assert "403" in str(info.value) and "secret" not in str(info.value)


def test_fake_embedder_is_unit_length_and_deterministic():
    a, b = FakeEmbedder().embed(["NA is NULL", "NA is NULL"])
    assert a == b and sum(v * v for v in a) == pytest.approx(1.0)
    assert normalise([0.0, 0.0]) == [0.0, 0.0]


def test_not_covered_answer_shows_no_sources(explain):
    response, fake = explain("Why are the units unverified?", answer="The project notes don't cover that.")
    assert response.json()["sources"] == [] and len(fake.calls) == 1


def test_prompt_says_later_notes_win(explain):
    _, fake = explain("Why are the units unverified?")
    assert "trust the later step" in fake.calls[0][0]["content"]
