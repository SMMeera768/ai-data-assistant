"""Step 6: POST /ask routes each question to the data, the notes, both, or nowhere."""

import json

import psycopg
import pytest
from psycopg.rows import dict_row

from app.assistant import OTHER_ANSWER
from app.llm import LLMReply
from app.rag import ingest


class ScriptedLLM:
    """Gives replies in order, one per call, and records every prompt."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def complete(self, messages, *, json_mode=False):
        self.calls.append(messages)
        return LLMReply(text=self.replies[len(self.calls) - 1], model="scripted")


def route(name, reason="test"):
    return json.dumps({"route": name, "reason": reason})


def sql(query):
    return json.dumps({"sql": query, "explanation": "ok"})


TOP_NO2 = ("SELECT station_name, avg_value FROM v_latest_reading WHERE pollutant = 'NO2' "
           "AND avg_value IS NOT NULL ORDER BY avg_value DESC")


@pytest.fixture
def notes(test_db, tmp_path):
    path = tmp_path / "ask-notes.md"
    path.write_text("# Notes\n\n## Missing values\n\nNA readings are stored as NULL, never as 0.\n")
    with psycopg.connect(test_db["owner"], row_factory=dict_row, autocommit=True) as conn:
        ingest(conn, [path], None)
        yield
        conn.execute("DELETE FROM assistant.doc_chunk WHERE source = 'ask-notes.md'")


@pytest.fixture
def ask(client):
    original = client.app.state.llm, client.app.state.embedder

    def _ask(question, *replies):
        llm = ScriptedLLM(*replies)
        client.app.state.llm, client.app.state.embedder = llm, None
        return client.post("/ask", json={"question": question}), llm

    yield _ask
    client.app.state.llm, client.app.state.embedder = original


def test_data_question_runs_sql_and_summarises(ask):
    response, llm = ask("Which station has the highest NO2 now?",
                        route("data"), sql(TOP_NO2), "Anand Vihar is highest at 23.00.")
    body = response.json()
    assert response.status_code == 200
    assert body["route"] == "data" and body["llm_calls"] == 3
    assert body["answer"] == "Anand Vihar is highest at 23.00."
    assert body["rows"][0][0] == "Anand Vihar, Delhi - DPCC"
    assert body["sources"] == []
    summary_prompt = llm.calls[2][0]["content"]
    assert "Anand Vihar" in summary_prompt and "never call them" in summary_prompt   # rows + unit rule


def test_notes_question_uses_rag_only(ask, notes):
    response, llm = ask("Why are some values NA?", route("notes"), "NA is stored as NULL [1].")
    body = response.json()
    assert body["route"] == "notes" and body["llm_calls"] == 2
    assert body["sql"] is None and body["rows"] == []
    assert body["sources"][0]["source"] == "ask-notes.md"


def test_both_combines_numbers_and_explanation(ask, notes):
    response, llm = ask(
        "Which station has the highest NO2, and why are some readings NA?",
        route("both"), sql(TOP_NO2), "Anand Vihar is highest at 23.00.",
        "NA is stored as NULL [1].", "Anand Vihar leads at 23.00; NA means no reading [1].",
    )
    body = response.json()
    assert body["route"] == "both" and body["llm_calls"] == 5
    assert body["answer"] == "Anand Vihar leads at 23.00; NA means no reading [1]."
    assert body["rows"] and body["sources"]
    combine_prompt = llm.calls[4][0]["content"]
    assert "Data part: Anand Vihar is highest" in combine_prompt
    assert "Notes part: NA is stored" in combine_prompt


def test_off_topic_costs_one_call_and_touches_nothing(ask):
    response, llm = ask("Who will win the cricket world cup?", route("other"))
    body = response.json()
    assert body["route"] == "other" and body["answer"] == OTHER_ANSWER
    assert body["llm_calls"] == 1 and body["sql"] is None and body["sources"] == []


def test_bad_route_is_repaired_once(ask):
    response, llm = ask("How many stations?", '{"route": "database"}', route("data"),
                        sql("SELECT COUNT(*) AS n FROM dim_station"), "There are 3 stations.")
    body = response.json()
    assert body["route"] == "data" and body["rows"] == [[3]] and body["llm_calls"] == 4


def test_unsafe_sql_through_ask_is_still_refused(ask, test_db):
    delete = sql("DELETE FROM fact_reading")
    response, _ = ask("Remove Delhi", route("data"), delete, delete)
    assert response.status_code == 422
    with psycopg.connect(test_db["owner"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM fact_reading").fetchone()[0] == 18


def test_model_that_cannot_write_sql_gives_its_reason(ask):
    response, _ = ask("What's the PM2.5 on Mars?", route("data"),
                      json.dumps({"sql": None, "explanation": "There is no data for Mars."}))
    body = response.json()
    assert body["answer"] == "There is no data for Mars." and body["llm_calls"] == 2


def test_ask_needs_a_key(app_client):
    assert app_client.post("/ask", json={"question": "How many stations?"}).status_code == 401


def test_both_without_notes_says_so_instead_of_guessing(ask):
    response, llm = ask("Which station has the highest NO2, and why?", route("both"), sql(TOP_NO2),
                        "Anand Vihar is highest at 23.00.")
    body = response.json()
    expected = "Anand Vihar is highest at 23.00. The project notes don't explain the rest of the question."
    assert body["answer"] == expected
    assert "Do not explain causes" in llm.calls[2][0]["content"]


def test_both_searches_the_notes_with_the_why_part_only(ask, notes):
    decision = json.dumps({"route": "both", "reason": "x", "notes_question": "Why are some readings NA?"})
    response, llm = ask("Which station has the highest NO2, and why are some readings NA?",
                        decision, sql(TOP_NO2), "Anand Vihar is highest at 23.00.",
                        "NA is stored as NULL [1].", "Combined [1].")
    assert llm.calls[3][-1]["content"] == "Why are some readings NA?"
    assert response.json()["sources"][0]["source"] == "ask-notes.md"
