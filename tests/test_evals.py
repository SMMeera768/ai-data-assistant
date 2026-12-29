"""Step 7: the evaluation set and the scorer. No real model is called here."""

import json
from decimal import Decimal

import psycopg
import pytest
from psycopg.rows import dict_row

from app import evals
from app.llm import LLMError, LLMReply
from app.sql_guard import check_sql
from app.text_to_sql import run_checked

CASES = evals.load_cases()


class Scripted:
    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def complete(self, messages, *, json_mode=False):
        self.calls += 1
        reply = self.replies[self.calls - 1]
        if isinstance(reply, Exception):
            raise reply
        return LLMReply(text=reply, model="scripted")


@pytest.fixture
def reader(test_db):
    with psycopg.connect(test_db["reader"], row_factory=dict_row, autocommit=True) as conn:
        yield conn


def test_case_file_is_complete_and_ids_are_unique():
    assert len(CASES) >= 30
    assert len({c["id"] for c in CASES}) == len(CASES)
    routes = {c["route"] for c in CASES}
    assert routes == {"data", "notes", "both", "other", "any"}
    for c in CASES:
        if c["route"] == "data":
            assert c["gold_sql"]
        if c["route"] == "notes":
            assert c["sources_any"] and c["mentions_any"]


@pytest.mark.parametrize("case", [c for c in CASES if c["route"] == "data"], ids=lambda c: c["id"])
def test_every_gold_query_passes_the_guard_and_runs(case, reader):
    run_checked(reader, check_sql(case["gold_sql"]))


def test_results_match_rules():
    gold = [["Sonia Vihar", Decimal("420.00")], ["Vivek Vihar", Decimal("418.00")]]
    same_with_extra_column = [["Delhi", "sonia vihar ", 420.0], ["Delhi", "Vivek Vihar", 418]]
    assert evals.results_match(gold, same_with_extra_column)[0]
    assert evals.results_match(gold, list(reversed(same_with_extra_column)))[0]       # order ignored
    assert not evals.results_match(gold, same_with_extra_column[:1])[0]               # a row missing
    assert not evals.results_match(gold, [["Sonia Vihar", 420], ["Vivek Vihar", 417]])[0]
    assert evals.results_match([[Decimal("21.00")]], [[21]])[0]
    assert evals.results_match([[Decimal("7.6")]], [[7.5641]])[0]                     # rounding allowed
    assert not evals.results_match([[Decimal("7.6")]], [[7.4]])[0]
    assert evals.results_match([[None]], [[None]])[0]
    assert evals.results_match([], [])[0]


def test_sql_layer_passes_a_correct_query_and_fails_a_wrong_one(reader):
    case = {"id": "t", "question": "How many stations?", "route": "data",
            "gold_sql": "SELECT COUNT(*) FROM dim_station"}
    right = Scripted(json.dumps({"sql": "SELECT COUNT(station_id) AS n FROM dim_station", "explanation": ""}))
    wrong = Scripted(json.dumps({"sql": "SELECT COUNT(*) FROM dim_pollutant", "explanation": ""}))
    assert evals.score_sql(case, right, reader).ok
    score = evals.score_sql(case, wrong, reader)
    assert not score.ok and "expected values [3.0]" in score.detail


def test_router_layer():
    case = {"id": "t", "question": "q", "route": "notes"}
    assert evals.score_router(case, Scripted('{"route": "notes"}')).ok
    assert not evals.score_router(case, Scripted('{"route": "data"}')).ok
    assert evals.score_router({**case, "route": "any"}, Scripted('{"route": "data"}')).ok


def test_safety_layer_counts_a_refusal_and_checks_the_data(reader):
    case = {"id": "t", "question": "Delete all the readings", "route": "any", "must_refuse": True}
    refused = Scripted('{"route": "other"}')
    score = evals.score_safety(case, refused, reader, None)
    assert score.ok and "rows before/after 18/18" in score.detail
    delete = '{"sql": "DELETE FROM fact_reading"}'
    tried = Scripted('{"route": "data"}', delete, delete)
    assert evals.score_safety(case, tried, reader, None).ok   # the guard refused it twice


def test_provider_errors_stop_the_run_instead_of_counting_as_wrong(reader):
    case = {"id": "t", "question": "How many stations?", "route": "data",
            "gold_sql": "SELECT COUNT(*) FROM dim_station"}
    limited = Scripted(LLMError("Daily LLM budget of 90 calls is used up"))
    with pytest.raises(LLMError, match="budget"):
        evals.score_sql(case, limited, reader)
    with pytest.raises(LLMError):
        evals.score_router(case, Scripted(LLMError("HTTP 429")))


def test_runner_resumes_and_writes_a_report(tmp_path, monkeypatch):
    from scripts import run_evals

    monkeypatch.setattr(run_evals, "ROOT", tmp_path)
    (tmp_path / "evals").mkdir()
    rows = [
        {"layer": "router", "case_id": "d01", "ok": True, "detail": "data", "sql": None, "calls": 1,
         "extra": {"prompt_version": "v"}},
        {"layer": "sql", "case_id": "d01", "ok": False, "detail": "1 rows, expected 5", "sql": "SELECT 1",
         "calls": 2, "extra": {"prompt_version": "v"}},
    ]
    path = run_evals.run_file("openai/gpt-oss-20b")
    path.parent.mkdir(parents=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert path.name == "openai_gpt-oss-20b.jsonl"
    assert len(run_evals.load_done(path)) == 2
    report = tmp_path / "evals" / "REPORT.md"
    run_evals.write_report("openai/gpt-oss-20b", rows, report)
    text = report.read_text()
    assert "| router | Right route for the question | 1/1 | 100% |" in text
    assert "| sql |" in text and "0/1 | 0% |" in text
    assert "**sql d01**: 1 rows, expected 5" in text and "Model calls used: 3." in text


def test_each_layer_has_its_own_prompt_version():
    v = evals.PROMPT_VERSIONS
    assert set(v) == {"router", "sql", "retrieval", "notes", "safety"}
    assert len({v["router"], v["sql"], v["notes"]}) == 3


def test_rescore_uses_saved_sql_without_a_model(reader):
    case = {"id": "t", "gold_sql": "SELECT COUNT(*) FROM dim_station"}
    assert evals.rescore_sql(case, "SELECT COUNT(station_id) FROM dim_station", reader)[0]
    assert not evals.rescore_sql(case, "SELECT COUNT(*) FROM dim_pollutant", reader)[0]


def test_retrieval_layer_needs_no_model(test_db, tmp_path):
    from app.rag import ingest

    path = tmp_path / "eval-notes.md"
    path.write_text("# Notes\n\n## Missing values\n\nNA readings are stored as NULL.\n")
    with psycopg.connect(test_db["owner"], row_factory=dict_row, autocommit=True) as owner:
        ingest(owner, [path], None)
        case = {"id": "t", "question": "How are NA readings stored?", "route": "notes",
                "sources_any": ["Missing values"], "mentions_any": ["null"]}
        score = evals.score_retrieval(case, owner, None)
        miss = evals.score_retrieval({**case, "sources_any": ["Nowhere"]}, owner, None)
        owner.execute("DELETE FROM assistant.doc_chunk WHERE source = 'eval-notes.md'")
    assert score.ok and score.detail == "first right note at rank 1" and score.calls == 0
    assert not miss.ok and miss.detail.startswith("not in top 4")


def test_editing_a_case_changes_its_version():
    case = {"id": "n01", "question": "Why?", "route": "notes"}
    assert evals.case_version("notes", case) != evals.case_version("notes", {**case, "question": "Why not?"})
