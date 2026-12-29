"""Step 3: the LLM client, tested against a fake HTTP server (httpx.MockTransport).
No real provider is called and no key is needed."""

import json
from datetime import date

import httpx
import pytest
from pydantic import BaseModel

from app.llm import (
    DailyBudget,
    FakeLLM,
    LLMError,
    OpenAICompatibleClient,
    client_from_env,
    complete_json,
)

SECRET = "gsk_test_secret_value"


def ok_body(text="hello", model="openai/gpt-oss-20b"):
    return {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }


def make_client(handler, **kwargs):
    sleeps = []
    client = OpenAICompatibleClient(
        "https://llm.example/v1/", SECRET, "openai/gpt-oss-20b",
        transport=httpx.MockTransport(handler), sleep=sleeps.append, **kwargs,
    )
    return client, sleeps


def test_sends_an_openai_style_request():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body("hi there"))

    client, _ = make_client(handler)
    reply = client.complete([{"role": "user", "content": "Say hi"}], json_mode=True)

    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["body"]["model"] == "openai/gpt-oss-20b"
    assert seen["body"]["temperature"] == 0
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert reply.text == "hi there"
    assert (reply.prompt_tokens, reply.completion_tokens) == (12, 3)


def test_retries_429_using_retry_after_then_succeeds():
    answers = iter([httpx.Response(429, headers={"retry-after": "3"}), httpx.Response(200, json=ok_body())])
    client, sleeps = make_client(lambda request: next(answers))
    assert client.complete([{"role": "user", "content": "x"}]).text == "hello"
    assert sleeps == [3.0]


def test_backs_off_on_server_errors_then_gives_up():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    client, sleeps = make_client(handler)
    with pytest.raises(LLMError, match="HTTP 503"):
        client.complete([{"role": "user", "content": "x"}])
    assert len(calls) == 3          # first try + 2 retries
    assert sleeps == [1, 2]          # 2**0, 2**1 seconds


def test_wrong_key_is_not_retried_and_not_leaked():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"error": {"message": f"Invalid API key {SECRET}"}})

    client, _ = make_client(handler)
    with pytest.raises(LLMError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert len(calls) == 1
    assert SECRET not in str(info.value)
    assert "401" in str(info.value)


def test_timeout_becomes_a_clear_error():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    client, sleeps = make_client(handler)
    with pytest.raises(LLMError, match="did not answer in time"):
        client.complete([{"role": "user", "content": "x"}])
    assert sleeps == [1, 2]


def test_missing_key_or_model_fails_early():
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        OpenAICompatibleClient("https://x", "", "m")
    with pytest.raises(LLMError, match="LLM_MODEL"):
        OpenAICompatibleClient("https://x", "k", "")


def test_daily_budget_stops_calls_and_resets_next_day():
    day = [date(2026, 12, 28)]
    budget = DailyBudget(2, today=lambda: day[0])
    client, _ = make_client(lambda r: httpx.Response(200, json=ok_body()), budget=budget)
    message = [{"role": "user", "content": "x"}]
    client.complete(message)
    client.complete(message)
    with pytest.raises(LLMError, match="budget of 2"):
        client.complete(message)
    day[0] = date(2026, 12, 29)
    assert client.complete(message).text == "hello"


class Answer(BaseModel):
    city: str
    hours: int


def test_complete_json_parses_fenced_json():
    fake = FakeLLM(default='Here you go:\n```json\n{"city": "Delhi", "hours": 24}\n```')
    assert complete_json(fake, [{"role": "user", "content": "q"}], Answer) == Answer(city="Delhi", hours=24)


def test_complete_json_asks_once_more_after_a_bad_answer():
    replies = iter(['{"city": "Delhi"}', '{"city": "Delhi", "hours": 6}'])

    class TwoTries(FakeLLM):
        def complete(self, messages, *, json_mode=False):
            self.calls.append(messages)
            from app.llm import LLMReply
            return LLMReply(text=next(replies), model="fake")

    fake = TwoTries()
    assert complete_json(fake, [{"role": "user", "content": "q"}], Answer).hours == 6
    assert len(fake.calls) == 2
    assert "not valid" in fake.calls[1][-1]["content"]   # the model was shown its error


def test_complete_json_gives_up_after_two_bad_answers():
    fake = FakeLLM(default="no json here")
    with pytest.raises(LLMError, match="not valid JSON"):
        complete_json(fake, [{"role": "user", "content": "q"}], Answer)
    assert len(fake.calls) == 2


def test_fake_llm_matches_rules_and_records_calls():
    fake = FakeLLM(rules=[("delhi", "PM2.5 is high")])
    assert fake.complete([{"role": "user", "content": "How is DELHI?"}]).text == "PM2.5 is high"
    assert fake.complete([{"role": "user", "content": "Mumbai?"}]).text == "I don't know."
    assert len(fake.calls) == 2


def test_client_from_env(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert isinstance(client_from_env(), FakeLLM)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_API_KEY", "k")
    client = client_from_env()
    assert client.model == "openai/gpt-oss-20b"
    assert str(client._http.base_url).startswith("https://api.groq.com/openai/v1")
    monkeypatch.setenv("LLM_PROVIDER", "other")
    with pytest.raises(LLMError, match="fake, groq or gemini"):
        client_from_env()


def test_groq_invalid_json_400_is_retried_without_json_mode():
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"code": "json_validate_failed", "message": "..."}})
        return httpx.Response(200, json=ok_body('{"route": "other"}'))

    client, _ = make_client(handler)
    assert client.complete([{"role": "user", "content": "x"}], json_mode=True).text == '{"route": "other"}'
    assert "response_format" in bodies[0] and "response_format" not in bodies[1]


def test_error_code_is_shown_but_not_the_message():
    client, _ = make_client(lambda r: httpx.Response(
        400, json={"error": {"code": "context_length_exceeded", "message": f"echo {SECRET}"}}))
    with pytest.raises(LLMError) as info:
        client.complete([{"role": "user", "content": "x"}])
    assert "context_length_exceeded" in str(info.value) and SECRET not in str(info.value)
