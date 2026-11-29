"""Client LLM: retry có giới hạn, đếm token, ngân sách (T016). Dùng model giả, không gọi mạng."""

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from vnlegalagent.contracts.budget import BudgetExceeded
from vnlegalagent.infrastructure.llm.client import RetryingLlmClient, TransientLlmError
from vnlegalagent.infrastructure.llm.rate_limiter import RateLimiter


class Answer(BaseModel):
    text: str


class FakeRunnable:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    async def ainvoke(self, prompt: str) -> dict[str, Any]:
        self.calls += 1
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class FakeModel:
    def __init__(self, runnable: FakeRunnable) -> None:
        self.runnable = runnable

    def with_structured_output(self, schema: type[BaseModel], *, include_raw: bool) -> FakeRunnable:
        assert include_raw
        return self.runnable


def _ok(text: str, usage: dict[str, int] | None) -> dict[str, Any]:
    return {"raw": SimpleNamespace(usage_metadata=usage), "parsed": Answer(text=text)}


async def _nosleep(_: float) -> None: ...


def _client(
    outcomes: list[Any], *, max_attempts: int = 3, max_requests: int = 6
) -> tuple[RetryingLlmClient, FakeRunnable]:
    runnable = FakeRunnable(outcomes)
    limiter = RateLimiter(requests_per_minute=24, tokens_per_minute=12_800, sleep=_nosleep)
    client = RetryingLlmClient(
        FakeModel(runnable),  # type: ignore[arg-type]
        limiter=limiter,
        max_attempts=max_attempts,
        max_requests=max_requests,
        max_input_tokens=2000,
        retry_sleep=_nosleep,
    )
    return client, runnable


async def test_success_records_real_token_usage() -> None:
    client, _ = _client([_ok("xin chào", {"input_tokens": 50, "output_tokens": 7})])
    result = await client.generate_structured("hỏi", Answer)
    assert result.text == "xin chào"
    snap = client.usage()
    assert (snap.requests_made, snap.input_tokens, snap.output_tokens) == (1, 50, 7)
    assert snap.thinking_tokens is None


async def test_transient_error_is_retried_and_reported_but_not_capped() -> None:
    client, runnable = _client([TransientLlmError("429"), _ok("ok", {"input_tokens": 5})])
    assert (await client.generate_structured("hỏi", Answer)).text == "ok"
    assert runnable.calls == 2
    assert client.usage().requests_made == 2


async def test_transient_failures_do_not_exhaust_per_query_cap() -> None:
    boom = TimeoutError("503")
    client, _ = _client(
        [boom, boom, boom, _ok("a", None), _ok("b", None)], max_attempts=5, max_requests=2
    )
    assert (await client.generate_structured("hỏi", Answer)).text == "a"
    assert (await client.generate_structured("hỏi", Answer)).text == "b"  # vẫn còn hạn mức
    assert client.usage().requests_made == 5


async def test_schema_mismatch_is_retried_once_then_succeeds() -> None:
    bad = {"raw": SimpleNamespace(usage_metadata=None, content="xin lỗi"), "parsed": None}
    client, runnable = _client([bad, _ok("ok", None)])
    assert (await client.generate_structured("hỏi", Answer)).text == "ok"
    assert runnable.calls == 2


async def test_schema_mismatch_retry_is_bounded() -> None:
    bad = {"raw": SimpleNamespace(usage_metadata=None, content="?"), "parsed": None}
    client, runnable = _client([bad, bad, bad])
    with pytest.raises(ValueError):
        await client.generate_structured("hỏi", Answer)
    assert runnable.calls == 2


async def test_json_in_markdown_fence_is_salvaged() -> None:
    fenced = 'Đây:\n```json\n{"text": "ok"}\n```'
    raw = SimpleNamespace(usage_metadata=None, content=fenced)
    client, runnable = _client([{"raw": raw, "parsed": None}])
    assert (await client.generate_structured("hỏi", Answer)).text == "ok"
    assert runnable.calls == 1


async def test_retry_is_bounded() -> None:
    client, runnable = _client([TransientLlmError("429")] * 5, max_attempts=3)
    with pytest.raises(TransientLlmError):
        await client.generate_structured("hỏi", Answer)
    assert runnable.calls == 3


async def test_request_cap_per_query_raises_budget_exceeded() -> None:
    client, _ = _client([_ok("a", None), _ok("b", None)], max_requests=1)
    await client.generate_structured("hỏi", Answer)
    with pytest.raises(BudgetExceeded) as err:
        await client.generate_structured("hỏi", Answer)
    assert err.value.resource == "llm_requests_per_query"


async def test_oversized_prompt_is_rejected_before_calling() -> None:
    client, runnable = _client([_ok("a", None)])
    with pytest.raises(BudgetExceeded) as err:
        await client.generate_structured("x" * 20_000, Answer)
    assert err.value.resource == "max_input_tokens"
    assert runnable.calls == 0


async def test_unparseable_output_is_an_error_not_a_guess() -> None:
    bad = {"raw": SimpleNamespace(usage_metadata=None), "parsed": None}
    client, _ = _client([bad, bad])
    with pytest.raises(ValueError):
        await client.generate_structured("hỏi", Answer)


class Listing(BaseModel):
    items: list[str] = []


def _raw_content(text: str) -> dict[str, Any]:
    return {
        "raw": SimpleNamespace(
            usage_metadata=None, content=text, response_metadata={"finish_reason": "stop"}
        ),
        "parsed": None,
    }


async def test_schema_echo_is_not_accepted_as_an_empty_answer_and_is_retried_with_a_hint() -> None:
    echo = _raw_content(
        '{"$defs":{},"properties":{"items":{"type":"array"}},"title":"Listing","type":"object"}'
    )
    prompts: list[str] = []

    class Spy(FakeRunnable):
        async def ainvoke(self, prompt: str) -> dict[str, Any]:
            prompts.append(prompt)
            return await super().ainvoke(prompt)

    spy = Spy([echo, _raw_content('{"items": ["a"]}')])
    limiter = RateLimiter(requests_per_minute=24, tokens_per_minute=12_800, sleep=_nosleep)
    client = RetryingLlmClient(
        FakeModel(spy),
        limiter=limiter,
        max_attempts=3,
        max_requests=6,
        max_input_tokens=2000,
        retry_sleep=_nosleep,
    )  # type: ignore[arg-type]
    result = await client.generate_structured("hỏi", Listing)
    assert result.items == ["a"]
    assert prompts[0] == "hỏi" and "JSON Schema" in prompts[1] and "`items`" in prompts[1]


async def test_empty_object_is_still_a_valid_empty_answer() -> None:
    limiter = RateLimiter(requests_per_minute=24, tokens_per_minute=12_800, sleep=_nosleep)
    client = RetryingLlmClient(
        FakeModel(FakeRunnable([_raw_content("{}")])),
        limiter=limiter,
        max_attempts=3,
        max_requests=6,
        max_input_tokens=2000,
        retry_sleep=_nosleep,
    )  # type: ignore[arg-type]
    assert (await client.generate_structured("hỏi", Listing)).items == []


async def test_schema_echo_twice_is_an_error_not_an_empty_answer() -> None:
    echo = '{"$defs":{},"properties":{},"title":"Listing","type":"object"}'
    limiter = RateLimiter(requests_per_minute=24, tokens_per_minute=12_800, sleep=_nosleep)
    client = RetryingLlmClient(
        FakeModel(FakeRunnable([_raw_content(echo), _raw_content(echo)])),
        limiter=limiter,
        max_attempts=3,
        max_requests=6,
        max_input_tokens=2000,
        retry_sleep=_nosleep,
    )  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        await client.generate_structured("hỏi", Listing)
