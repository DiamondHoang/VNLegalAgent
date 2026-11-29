"""Lưu lịch sử lượt chạy và sự kiện trace (PostgreSQL)."""

from typing import Any, Protocol, runtime_checkable
from uuid import UUID

from vnlegalagent.contracts.runs import RunDetail, RunSummary
from vnlegalagent.contracts.trace import TraceEvent


@runtime_checkable
class RunStore(Protocol):
    async def save_run(self, run: RunSummary) -> None: ...

    async def get_run(self, run_id: UUID) -> RunSummary | None: ...

    async def list_runs(self, *, limit: int, before: UUID | None = None) -> list[RunSummary]: ...

    async def append_event(self, event: TraceEvent) -> None: ...

    async def list_events(self, run_id: UUID, *, after_seq: int = 0) -> list[TraceEvent]: ...

    async def save_detail(self, detail: RunDetail) -> None:
        """Ghi/ghi đè kết quả đầy đủ của lượt (câu trả lời, chẩn đoán, câu hỏi làm rõ)."""
        ...

    async def get_detail(self, run_id: UUID) -> RunDetail | None: ...

    async def save_tool_payload(
        self, run_id: UUID, call_id: str, payload: dict[str, Any]
    ) -> None: ...

    async def get_tool_payload(self, run_id: UUID, call_id: str) -> dict[str, Any] | None: ...
