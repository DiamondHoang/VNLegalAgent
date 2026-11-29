"""Client LLM (NVIDIA, API tương thích OpenAI) sinh đầu ra có cấu trúc, có retry giới hạn và ngân sách."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel
from tenacity import AsyncRetrying, stop_after_attempt, wait_exponential_jitter

from vnlegalagent.config import Limits, Settings
from vnlegalagent.contracts.budget import BudgetExceeded, BudgetSnapshot
from vnlegalagent.infrastructure.llm.rate_limiter import RateLimiter

T = TypeVar("T", bound=BaseModel)

# Ước lượng thô, dùng trước khi gọi để giữ hạn mức; số liệu thật thay thế sau khi có phản hồi.
_CHARS_PER_TOKEN = 3


from vnlegalagent.ports.llm import LlmOutputError  # noqa: E402


class TransientLlmError(Exception):
    """Lỗi tạm thời (429, 5xx, mạng) - được phép thử lại có giới hạn."""


class SchemaMismatchError(LlmOutputError):
    """Đầu ra LLM không khớp schema - thử lại có giới hạn (`_MAX_SCHEMA_ATTEMPTS`)."""


class SchemaEchoError(SchemaMismatchError):
    """Model chép lại chính JSON Schema (``$defs``/``properties``) thay vì trả dữ liệu: không phải câu trả lời."""


def _schema_echo_hint(schema: type[BaseModel]) -> str:
    keys = ", ".join(f"`{k}`" for k in schema.model_fields)
    return (
        "\n\nLưu ý: lần trước bạn trả về chính JSON Schema thay vì dữ liệu. Hãy trả về DỮ LIỆU: một đối tượng JSON "
        f"có các khóa {keys} (không có `$defs`, `properties`, `title`); không lặp lại schema."
    )


def _is_schema_echo(content: Any, schema: type[BaseModel]) -> bool:
    """Đầu ra là một đối tượng JSON không có khóa nào của schema (điển hình: model chép lại JSON Schema).
    Đối tượng rỗng `{}` vẫn là câu trả lời hợp lệ (mọi trường đều có mặc định)."""
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if not isinstance(content, str):
        return False
    fields = set(schema.model_fields) | {f.alias for f in schema.model_fields.values() if f.alias}
    start, end = content.find("{"), content.rfind("}")
    candidates = [m.group(1) for m in _FENCE.finditer(content)]
    if start != -1 and end > start:
        candidates.append(content[start : end + 1])
    for text in candidates:
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            continue
        if isinstance(data, dict) and data and not (set(data) & fields):
            return True
    return False


# Model hay bọc JSON trong ```json ...``` hoặc kèm lời dẫn; số lần gọi tối đa cho lỗi schema
# (mỗi lần vẫn tính vào ngân sách request) được giữ nhỏ để không ăn hết hạn mức của các bước sau.
_MAX_SCHEMA_ATTEMPTS = 2
_TRACE_PROMPT_CHARS = 2500  # số ký tự đầu của prompt lưu vào trace
_TRACE_RAW_CHARS = 6000  # số ký tự đầu ra thô lưu vào trace
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _has_schema_key(data: dict[str, Any], schema: type[BaseModel]) -> bool:
    fields = set(schema.model_fields) | {f.alias for f in schema.model_fields.values() if f.alias}
    return bool(set(data) & fields)


def _salvage[M: BaseModel](raw: Any, schema: type[M]) -> M | None:
    """Vớt JSON từ văn bản thô khi parser có sẵn của LangChain không đọc được."""
    content = getattr(raw, "content", None)
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if not isinstance(content, str):
        return None
    candidates = [m.group(1) for m in _FENCE.finditer(content)]
    start, end = content.find("{"), content.rfind("}")
    if start != -1 and end > start:
        candidates.append(content[start : end + 1])
    for text in candidates:
        try:
            data = json.loads(text)
            if isinstance(data, dict) and data and not _has_schema_key(data, schema):
                continue  # chép lại JSON Schema: không phải dữ liệu, không để rơi về giá trị mặc định rỗng
            return schema.model_validate(data)
        except (ValueError, TypeError):
            continue
    return None


class _StructuredModel(Protocol):
    def with_structured_output(self, schema: Any, *, include_raw: bool) -> Any: ...


def _is_transient(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None) or getattr(
        getattr(exc, "response", None), "status_code", None
    )
    if any("RateLimit" in t.__name__ for t in type(exc).__mro__):  # RateLimitError (429) của SDK
        return True
    return isinstance(exc, TimeoutError | ConnectionError) or status in (429, 500, 502, 503, 504)


class RetryingLlmClient:
    """Cài `LlmClient`. Một thể hiện = một lượt hỏi (đếm request/token của lượt đó)."""

    def __init__(
        self,
        model: _StructuredModel,
        *,
        limiter: RateLimiter,
        max_attempts: int,
        max_requests: int,
        max_input_tokens: int | None,  # None = không giới hạn (nhánh NVIDIA khi test)
        retry_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        retry_wait: tuple[float, float, float] = (5, 60, 5),
    ) -> None:
        self._retry_wait = retry_wait
        self._model = model
        self._limiter = limiter
        self._max_attempts = max_attempts
        self._max_requests = max_requests
        self._max_input_tokens = max_input_tokens
        self._retry_sleep = retry_sleep
        self._requests = 0
        self._transient_failures = 0
        self._input: int | None = None
        self._output: int | None = None
        self._thinking: int | None = None
        #: Trace từng lần gọi (prompt rút gọn, đầu ra thô, token, lỗi) để soi khi sai, không chỉ đếm số.
        self.trace: list[dict[str, Any]] = []

    def usage(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            requests_made=self._requests,
            input_tokens=self._input,
            output_tokens=self._output,
            thinking_tokens=self._thinking,
        )

    @staticmethod
    def _add(current: int | None, value: int | None) -> int | None:
        return current if value is None else (current or 0) + value

    async def generate_structured(self, prompt: str, schema: type[T]) -> T:
        estimate = len(prompt) // _CHARS_PER_TOKEN + 1
        if self._max_input_tokens is not None and estimate > self._max_input_tokens:
            raise BudgetExceeded(
                "max_input_tokens",
                f"prompt ~{estimate} token vượt giới hạn {self._max_input_tokens}",
            )
        runnable = self._model.with_structured_output(schema, include_raw=True)
        schema_failures = 0
        echoed = False

        def should_retry(state: Any) -> bool:
            nonlocal schema_failures, echoed
            exc = state.outcome.exception()
            echoed = echoed or isinstance(exc, SchemaEchoError)
            if isinstance(exc, SchemaMismatchError):
                schema_failures += 1
                return schema_failures < _MAX_SCHEMA_ATTEMPTS
            return isinstance(exc, TransientLlmError)

        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential_jitter(
                initial=self._retry_wait[0], max=self._retry_wait[1], jitter=self._retry_wait[2]
            ),
            retry=should_retry,
            sleep=self._retry_sleep,
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                sent = prompt + (_schema_echo_hint(schema) if echoed else "")
                return await self._call_once(
                    runnable, sent, schema, len(sent) // _CHARS_PER_TOKEN + 1
                )
        raise AssertionError("không tới được")  # pragma: no cover

    async def _call_once(self, runnable: Any, prompt: str, schema: type[T], estimate: int) -> T:
        # Lỗi tạm (429/5xx) không cho ra câu trả lời nên không ăn vào hạn mức request của lượt;
        # chúng có trần riêng để không thử lại vô hạn. `usage()` vẫn báo đủ mọi request đã gửi.
        answered = self._requests - self._transient_failures
        if answered >= self._max_requests:
            raise BudgetExceeded(
                "llm_requests_per_query", f"đã dùng {answered}/{self._max_requests} request"
            )
        if self._transient_failures >= 2 * self._max_requests:
            raise BudgetExceeded(
                "llm_transient_failures",
                f"{self._transient_failures} lần gọi lỗi tạm liên tiếp trong một lượt",
            )
        ticket = await self._limiter.acquire(estimate)
        self._requests += 1
        self._input = self._add(self._input, estimate)
        call: dict[str, Any] = {
            "attempt": self._requests,
            "schema": schema.__name__,
            "prompt_chars": len(prompt),
            "prompt_head": prompt[:_TRACE_PROMPT_CHARS],
            "input_tokens_est": estimate,
        }
        self.trace.append(call)
        t0 = time.perf_counter()
        try:
            result = await runnable.ainvoke(prompt)
        except Exception as exc:
            call["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            call["ms"] = int((time.perf_counter() - t0) * 1000)
            if _is_transient(exc):
                self._transient_failures += 1
                if getattr(exc, "status_code", None) != 429:
                    # 5xx/mạng: server không xử lý prompt -> trả lại token cho cửa sổ hạn mức.
                    self._limiter.record(
                        input_tokens=0, output_tokens=None, thinking_tokens=None, ticket=ticket
                    )
                raise TransientLlmError(str(exc)) from exc
            raise
        usage = getattr(result.get("raw"), "usage_metadata", None) or {}
        details = usage.get("output_token_details") or {}
        real_in, real_out = usage.get("input_tokens"), usage.get("output_tokens")
        thinking = details.get("reasoning")
        raw_content = getattr(result.get("raw"), "content", None)
        call.update(
            {
                "ms": int((time.perf_counter() - t0) * 1000),
                "input_tokens": real_in,
                "output_tokens": real_out,
                "finish_reason": (getattr(result.get("raw"), "response_metadata", None) or {}).get(
                    "finish_reason"
                ),
                "raw": (raw_content if isinstance(raw_content, str) else str(raw_content))[
                    :_TRACE_RAW_CHARS
                ],
                "parsing_error": str(result.get("parsing_error"))[:300]
                if result.get("parsing_error")
                else None,
            }
        )
        self._limiter.record(
            input_tokens=real_in, output_tokens=real_out, thinking_tokens=thinking, ticket=ticket
        )
        if real_in is not None:
            self._input = (self._input or 0) - estimate + real_in
        self._output = self._add(self._output, real_out)
        self._thinking = self._add(self._thinking, thinking)
        parsed = result.get("parsed")
        if not isinstance(parsed, schema):
            parsed = _salvage(result.get("raw"), schema)
        if not isinstance(parsed, schema):
            raw_meta = getattr(result.get("raw"), "response_metadata", None) or {}
            snippet = raw_content if isinstance(raw_content, str) else str(raw_content)
            error_cls = (
                SchemaEchoError if _is_schema_echo(raw_content, schema) else SchemaMismatchError
            )
            raise error_cls(
                f"đầu ra không khớp schema {schema.__name__}: {result.get('parsing_error')} "
                f"[finish_reason={raw_meta.get('finish_reason')}, dài={len(snippet)}, "
                f"đầu={snippet[:120]!r}, cuối={snippet[-120:]!r}]"
            )
        return parsed


def build_llm_client(
    settings: Settings, limiter: RateLimiter, limits: Limits | None = None
) -> RetryingLlmClient:
    """Dựng client NVIDIA (nhà cung cấp LLM duy nhất); `limiter` dùng chung giữa các lượt để hạn mức theo phút là toàn cục."""
    from vnlegalagent.infrastructure.llm.openai_compat import OpenAICompatChat

    limits = limits or settings.limits
    key = settings.llm_api_key
    # Settings._check_provider guarantees these NVIDIA values are present.
    assert settings.nvidia_model is not None
    assert settings.nvidia_base_url is not None
    assert settings.nvidia_timeout_seconds is not None
    assert settings.nvidia_max_attempts is not None
    assert settings.nvidia_retry_initial_seconds is not None
    assert settings.nvidia_retry_max_seconds is not None
    assert settings.nvidia_retry_jitter_seconds is not None
    model = OpenAICompatChat(
        api_key=key.get_secret_value(),
        model=settings.nvidia_model,
        base_url=settings.nvidia_base_url,
        max_output_tokens=settings.nvidia_max_output_tokens,  # chặn sinh lặp vô hạn (gây ReadTimeout/JSON cụt)
        timeout=settings.nvidia_timeout_seconds,
        reasoning_effort=settings.nvidia_reasoning_effort or None,
    )
    return RetryingLlmClient(
        model,
        limiter=limiter,
        max_attempts=settings.nvidia_max_attempts,
        retry_wait=(
            settings.nvidia_retry_initial_seconds,
            settings.nvidia_retry_max_seconds,
            settings.nvidia_retry_jitter_seconds,
        ),
        max_requests=limits.max_llm_requests_per_query,
        max_input_tokens=None,
    )


def build_rate_limiter(limits: Limits, settings: Settings | None = None) -> RateLimiter:
    """Hạn mức theo phút. Có `settings` thì dùng hạn mức NVIDIA (chỉ giới hạn số request, không giới hạn token)."""
    if settings is not None:
        assert (
            settings.nvidia_requests_per_minute is not None
        )  # guaranteed by Settings._check_provider
        return RateLimiter(
            requests_per_minute=settings.nvidia_requests_per_minute,
            tokens_per_minute=None,
            smooth_requests=True,
        )
    return RateLimiter(
        requests_per_minute=limits.requests_per_minute,
        tokens_per_minute=limits.input_tokens_per_minute,
    )
