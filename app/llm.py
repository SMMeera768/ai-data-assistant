"""Step 3: one small client for any OpenAI-style chat API (Groq, Gemini), plus a fake
model for tests. No provider SDK: a chat call is one HTTPS POST with JSON.
"""

import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

PROVIDERS = {
    # Free tiers, checked 28 Dec 2026. The model must exist on the provider: check its console.
    "groq": {"base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-20b"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "model": ""},
}


class LLMError(Exception):
    """The model could not give an answer. The message never contains the API key."""


@dataclass
class LLMReply:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class LLMClient(Protocol):
    name: str

    def complete(self, messages: list[dict], *, json_mode: bool = False) -> LLMReply: ...


class DailyBudget:
    """Stops calls before a free tier's daily cap is reached, so the project never pays or
    gets blocked mid-demo. Counts in memory, resets at midnight (server time)."""

    def __init__(self, limit: int, today=date.today):
        self.limit = limit
        self._today = today
        self._day = today()
        self._used = 0
        self._lock = threading.Lock()

    def take(self) -> None:
        with self._lock:
            if self._today() != self._day:
                self._day, self._used = self._today(), 0
            if self._used >= self.limit:
                raise LLMError(f"Daily LLM budget of {self.limit} calls is used up; try again tomorrow.")
            self._used += 1

    @property
    def used(self) -> int:
        return self._used


class OpenAICompatibleClient:
    """POST {base_url}/chat/completions with a Bearer key. Retries 429 and 5xx with backoff."""

    RETRY_STATUS = {429, 500, 502, 503, 504}

    def __init__(self, base_url: str, api_key: str, model: str, *, budget: DailyBudget | None = None,
                 timeout: float = 30.0, max_retries: int = 2, transport: httpx.BaseTransport | None = None,
                 sleep=time.sleep):
        if not api_key:
            raise LLMError("LLM_API_KEY is not set.")
        if not model:
            raise LLMError("LLM_MODEL is not set.")
        self.name = model
        self.model = model
        self.budget = budget
        self.max_retries = max_retries
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def complete(self, messages: list[dict], *, json_mode: bool = False) -> LLMReply:
        body = {"model": self.model, "messages": messages, "temperature": 0}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.budget:
            self.budget.take()
        started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                response = self._http.post("/chat/completions", json=body)
            except httpx.TimeoutException as exc:
                if attempt == self.max_retries:
                    raise LLMError("The model did not answer in time.") from exc
                self._sleep(2**attempt)
                continue
            except httpx.HTTPError as exc:
                raise LLMError(f"Could not reach the model: {type(exc).__name__}.") from exc
            if response.status_code in self.RETRY_STATUS and attempt < self.max_retries:
                wait = response.headers.get("retry-after")
                self._sleep(min(float(wait), 30.0) if wait and wait.isdigit() else 2**attempt)
                continue
            break
        if response.status_code == 400 and json_mode and _error_code(response) == "json_validate_failed":
            # Groq refuses its own output when the model's JSON is invalid. Ask again without
            # JSON mode: complete_json() still checks the answer.
            return self.complete(messages, json_mode=False)
        if response.status_code != 200:
            # The status and the provider's short error code only: error messages can echo the request.
            code = _error_code(response)
            raise LLMError(f"The model provider answered with HTTP {response.status_code}"
                           + (f" ({code})." if code else "."))
        data = response.json()
        usage = data.get("usage") or {}
        return LLMReply(
            text=data["choices"][0]["message"]["content"] or "",
            model=data.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=(time.perf_counter() - started) * 1000,
        )


def _error_code(response: httpx.Response) -> str | None:
    try:
        code = response.json().get("error", {}).get("code")
    except ValueError:
        return None
    return code if isinstance(code, str) and code.replace("_", "").isalnum() and len(code) < 60 else None


@dataclass
class FakeLLM:
    """For tests and CI: answers from a list of (substring, reply) rules, costs nothing,
    and records every call so tests can check the prompts."""

    rules: list[tuple[str, str]] = field(default_factory=list)
    default: str = "I don't know."
    calls: list[list[dict]] = field(default_factory=list)
    name: str = "fake"

    def complete(self, messages: list[dict], *, json_mode: bool = False) -> LLMReply:
        self.calls.append(messages)
        last = messages[-1]["content"]
        for needle, reply in self.rules:
            if needle.lower() in last.lower():
                return LLMReply(text=reply, model="fake")
        return LLMReply(text=self.default, model="fake")


T = TypeVar("T", bound=BaseModel)


def _extract_json(text: str) -> str:
    """Models sometimes wrap JSON in ```json fences or add a sentence; keep the {...} part."""
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


def complete_json(client: LLMClient, messages: list[dict], schema: type[T]) -> T:
    """Ask for JSON matching `schema`. If the reply doesn't fit, show the model its error
    once and ask again. A second bad reply raises LLMError."""
    reply = client.complete(messages, json_mode=True)
    for attempt in range(2):
        try:
            return schema.model_validate(json.loads(_extract_json(reply.text)))
        except (json.JSONDecodeError, ValidationError) as exc:
            if attempt == 1:
                raise LLMError("The model's answer was not valid JSON for this request.") from exc
            fix = [
                *messages,
                {"role": "assistant", "content": reply.text},
                {"role": "user", "content": f"That was not valid. Error: {str(exc)[:300]}. "
                                            "Reply with only the corrected JSON object."},
            ]
            reply = client.complete(fix, json_mode=True)
    raise AssertionError("unreachable")


def client_from_env() -> LLMClient:
    """LLM_PROVIDER=fake (default), groq or gemini. LLM_MODEL and LLM_BASE_URL override."""
    provider = os.environ.get("LLM_PROVIDER", "fake").lower()
    if provider == "fake":
        return FakeLLM()
    if provider not in PROVIDERS:
        raise LLMError(f"LLM_PROVIDER must be fake, groq or gemini, not {provider!r}.")
    defaults = PROVIDERS[provider]
    return OpenAICompatibleClient(
        base_url=os.environ.get("LLM_BASE_URL", defaults["base_url"]),
        api_key=os.environ.get("LLM_API_KEY", ""),
        model=os.environ.get("LLM_MODEL", defaults["model"]),
        budget=DailyBudget(int(os.environ.get("LLM_DAILY_LIMIT", "90"))),
    )
