"""ChatOpenAI cho agent gọi tool, đi qua cùng `RateLimiter` với `RetryingLlmClient`.

Không có lớp này, agent LangChain gọi NVIDIA ngoài hạn mức RPM chung và chỉ retry ngắn trong SDK
nên dồn dập 429. Ở đây SDK không tự retry (`max_retries=0`); mỗi lần gọi xin vé từ limiter và 429/5xx/mạng
được thử lại với backoff theo cấu hình NVIDIA_RETRY_*.
"""

from __future__ import annotations

import asyncio
from typing import Any

import openai
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from vnlegalagent.config import Settings
from vnlegalagent.infrastructure.llm.rate_limiter import RateLimiter

_CHARS_PER_TOKEN = 3
_TRANSIENT = (
    openai.RateLimitError,
    openai.APIConnectionError,  # gồm APITimeoutError
    openai.InternalServerError,
)


class RateLimitedChatOpenAI(ChatOpenAI):
    _limiter: RateLimiter | None = PrivateAttr(default=None)
    _max_attempts: int = PrivateAttr(default=5)
    _retry_wait: tuple[float, float, float] = PrivateAttr(default=(15.0, 60.0, 5.0))

    def attach_limiter(
        self, limiter: RateLimiter, max_attempts: int, retry_wait: tuple[float, float, float]
    ) -> RateLimitedChatOpenAI:
        self._limiter = limiter
        self._max_attempts = max_attempts
        self._retry_wait = retry_wait
        return self

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._limiter is None:
            return await super()._agenerate(messages, stop, run_manager, **kwargs)
        estimate = sum(len(str(m.content)) for m in messages) // _CHARS_PER_TOKEN + 1
        initial, maximum, jitter = self._retry_wait
        retrying = AsyncRetrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential_jitter(initial=initial, max=maximum, jitter=jitter),
            retry=retry_if_exception_type(_TRANSIENT),
            sleep=asyncio.sleep,
            reraise=True,
        )
        async for attempt in retrying:
            with attempt:
                ticket = await self._limiter.acquire(estimate)
                try:
                    result = await super()._agenerate(messages, stop, run_manager, **kwargs)
                except openai.RateLimitError:
                    raise
                except _TRANSIENT:
                    # 5xx/mạng: server không xử lý prompt -> trả lại vé như RetryingLlmClient.
                    self._limiter.record(
                        input_tokens=0, output_tokens=None, thinking_tokens=None, ticket=ticket
                    )
                    raise
                self._limiter.record(
                    input_tokens=None, output_tokens=None, thinking_tokens=None, ticket=ticket
                )
                return result
        raise AssertionError("không tới được")  # pragma: no cover


def build_agent_chat(
    settings: Settings, limiter: RateLimiter, **kwargs: Any
) -> RateLimitedChatOpenAI:
    """Model NVIDIA cho agent gọi tool; `limiter` là bộ dùng chung với `build_llm_client`."""
    assert settings.nvidia_retry_initial_seconds is not None
    assert settings.nvidia_retry_max_seconds is not None
    assert settings.nvidia_retry_jitter_seconds is not None
    assert settings.nvidia_max_attempts is not None
    model = RateLimitedChatOpenAI(
        model=settings.nvidia_model,
        api_key=settings.llm_api_key,
        base_url=settings.nvidia_base_url,
        temperature=0,
        max_tokens=settings.nvidia_max_output_tokens,
        max_retries=0,  # retry do lớp này lo, qua limiter
        timeout=settings.nvidia_agent_timeout_seconds,
        **kwargs,
    )
    return model.attach_limiter(
        limiter,
        settings.nvidia_max_attempts,
        (
            settings.nvidia_retry_initial_seconds,
            settings.nvidia_retry_max_seconds,
            settings.nvidia_retry_jitter_seconds,
        ),
    )
