"""Trace recorder: ghi chuỗi sự kiện có thứ tự vào `RunStore` (FR-011, FR-012, FR-014a/b).

Nội dung lưu và nội dung đẩy xuống giao diện là một (data-model.md). Tóm tắt dài bị cắt kèm cờ;
bản đầy đủ giữ lại để `GET /runs/{id}/tool-calls/{call_id}` trả về (FR-014b).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date, datetime
from types import TracebackType
from typing import Any, Literal
from uuid import UUID

from vnlegalagent.contracts.budget import BudgetExceeded
from vnlegalagent.contracts.trace import (
    AgentId,
    RunFinished,
    RunStarted,
    SlowWarning,
    StepFinished,
    StepStarted,
    ToolError,
    ToolFinished,
    ToolStarted,
    Warning_,
)
from vnlegalagent.ports.run_store import RunStore

DEFAULT_MAX_SUMMARY_CHARS = 2_000


class TraceRecorder:
    def __init__(
        self,
        run_id: UUID,
        store: RunStore,
        *,
        now: Callable[[], datetime],
        limits: dict[str, Any],
        max_summary_chars: int = DEFAULT_MAX_SUMMARY_CHARS,
    ) -> None:
        self.run_id = run_id
        self._store = store
        self._now = now
        self._limits = limits
        self._max = max_summary_chars
        self._seq = 0
        self._step_count = 0
        self._call_count = 0  # call_id duy nhất cả lượt (API chỉ có run_id + call_id)
        self._started_at: datetime | None = None
        self._payloads: dict[tuple[str, str], dict[str, Any]] = {}

    # ------------------------------------------------------------ nội bộ
    async def _emit(self, event_type: type[Any], **fields: Any) -> Any:
        self._seq += 1
        event = event_type(seq=self._seq, run_id=self.run_id, ts=self._now(), **fields)
        await self._store.append_event(event)
        return event

    def summarize(self, value: Any) -> tuple[dict[str, Any] | None, bool]:
        """Trả (tóm tắt có cờ `truncated`, đã bị cắt hay chưa)."""
        if value is None:
            return None, False
        data = value if isinstance(value, dict) else {"value": value}
        text = json.dumps(data, ensure_ascii=False, default=str)
        if len(text) <= self._max:
            return {**data, "truncated": False}, False
        return {"preview": text[: self._max], "truncated": True}, True

    def full_payload(self, step_id: str, call_id: str) -> dict[str, Any] | None:
        return self._payloads.get((step_id, call_id))

    def payloads(self) -> dict[str, dict[str, Any]]:
        """Nội dung đầy đủ của mọi lần gọi tool theo call_id (lưu bền cho FR-014b)."""
        return {call_id: payload for (_, call_id), payload in self._payloads.items()}

    def _ms_since(self, start: datetime) -> int:
        return max(int((self._now() - start).total_seconds() * 1000), 0)

    # ------------------------------------------------------------ vòng đời lượt chạy
    async def run_started(
        self, query: str, as_of_date: date, date_source: Literal["user", "default_today"]
    ) -> None:
        self._started_at = self._now()
        await self._emit(
            RunStarted,
            query=query,
            as_of_date=as_of_date,
            date_source=date_source,
            limits=self._limits,
        )

    async def run_finished(
        self,
        status: Literal["succeeded", "failed", "budget_exhausted"],
    ) -> None:
        started = self._started_at or self._now()
        await self._emit(RunFinished, status=status, duration_ms=self._ms_since(started))

    async def warning(
        self, code: str, detail: str, *, blocking: bool, step_id: str | None = None
    ) -> None:
        await self._emit(Warning_, code=code, detail=detail, blocking=blocking, step_id=step_id)

    async def slow_warning(self, elapsed_ms: int, *, running_step_id: str | None = None) -> None:
        await self._emit(SlowWarning, elapsed_ms=elapsed_ms, running_step_id=running_step_id)

    def step(
        self, agent: AgentId, kind: Literal["llm", "deterministic"], input_summary: Any
    ) -> StepRecorder:
        self._step_count += 1
        return StepRecorder(self, f"step-{self._step_count}", agent, kind, input_summary)


class StepRecorder:
    def __init__(
        self,
        rec: TraceRecorder,
        step_id: str,
        agent: AgentId,
        kind: Literal["llm", "deterministic"],
        input_summary: Any,
    ) -> None:
        self._rec = rec
        self.step_id = step_id
        self._agent = agent
        self._kind = kind
        self._input = input_summary
        self._output: dict[str, Any] | None = None
        self._warnings: list[str] = []
        self._tool_count = 0
        self._skipped = False
        self._start: datetime | None = None

    def output(self, summary: Any) -> None:
        self._output, _ = self._rec.summarize(summary)

    def warn(self, message: str) -> None:
        self._warnings.append(message)

    def skip(self, reason: str) -> None:
        """Đánh dấu bước bị bỏ qua (hiển thị rõ cho người dùng, FR-015)."""
        self._skipped = True
        self._warnings.append(reason)

    def tool(self, name: str, args: Any) -> ToolRecorder:
        self._tool_count += 1
        self._rec._call_count += 1
        call_id = f"call-{self._rec._call_count}"
        return ToolRecorder(self._rec, self, call_id, self._tool_count, name, args)

    async def __aenter__(self) -> StepRecorder:
        self._start = self._rec._now()
        summary, _ = self._rec.summarize(self._input)
        await self._rec._emit(
            StepStarted,
            step_id=self.step_id,
            agent=self._agent,
            kind=self._kind,
            input_summary=summary,
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        status: Literal["succeeded", "failed", "skipped", "budget_exhausted"] = (
            "skipped" if self._skipped else "succeeded"
        )
        if exc is not None:
            status = "budget_exhausted" if isinstance(exc, BudgetExceeded) else "failed"
            if isinstance(exc, BudgetExceeded):
                self._warnings.append(str(exc))
        assert self._start is not None
        await self._rec._emit(
            StepFinished,
            step_id=self.step_id,
            status=status,
            output_summary=self._output,
            duration_ms=self._rec._ms_since(self._start),
            warnings=self._warnings or None,
        )
        return False


class ToolRecorder:
    def __init__(
        self, rec: TraceRecorder, step: StepRecorder, call_id: str, order: int, tool: str, args: Any
    ) -> None:
        self._rec, self._step = rec, step
        self.call_id, self._order, self._tool, self._args = call_id, order, tool, args
        self._result: Any = None
        self._source_ids: list[str] | None = None
        self._rejected: str | None = None
        self._start: datetime | None = None

    def finish(self, result_summary: Any = None, *, source_ids: list[str] | None = None) -> None:
        self._result = result_summary
        self._source_ids = source_ids

    def reject(self, message: str) -> None:
        self._rejected = message

    async def __aenter__(self) -> ToolRecorder:
        self._start = self._rec._now()
        args_summary, _ = self._rec.summarize(self._args)
        await self._rec._emit(
            ToolStarted, step_id=self._step.step_id, call_id=self.call_id, order=self._order,
            tool=self._tool, args_summary=args_summary,
        )  # fmt: skip
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        _, args_cut = self._rec.summarize(self._args)
        result_summary, result_cut = self._rec.summarize(self._result)
        error: ToolError | None = None
        status: Literal["succeeded", "failed", "rejected"] = "succeeded"
        if exc is not None:
            status = "failed"
            error = ToolError(
                code=type(exc).__name__,
                message=str(exc),
                retryable=isinstance(exc, ConnectionError | TimeoutError),
            )
        elif self._rejected is not None:
            status = "rejected"
            error = ToolError(code="rejected", message=self._rejected, retryable=False)
        self._rec._payloads[(self._step.step_id, self.call_id)] = {
            "args": self._args,
            "result": self._result,
        }
        assert self._start is not None
        await self._rec._emit(
            ToolFinished, step_id=self._step.step_id, call_id=self.call_id, status=status,
            result_summary=result_summary, source_ids=self._source_ids, error=error,
            duration_ms=self._rec._ms_since(self._start), has_full_payload=args_cut or result_cut,
        )  # fmt: skip
        return False
