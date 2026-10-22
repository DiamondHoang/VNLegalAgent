"""Terminal presentation shared by the two retrieval CLIs.

The document lane and the semantic lane are deliberately separate programs —
mixing them in one prompt blurs the boundary the architecture works to keep —
but they should *look* the same, so stage timings and provision listings live
here and are imported by both.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from vnlegalagent.retrieval.document.collector import hierarchy_positions

QUIT_WORDS = frozenset({"q", "quit", "exit", "thoat", "thoát", ":q"})

PREVIEW_CHARS = 320
RULE = "  " + "─" * 70

STAGE_LABELS = {
    "model": "Nạp model embedding",
    "connect": "Kết nối PostgreSQL + Qdrant",
    "connect_postgres": "Kết nối PostgreSQL",
    "embed": "Embed câu hỏi",
    "qdrant": "Tìm ứng viên trong Qdrant",
    "postgres": "Lấy nguyên văn từ PostgreSQL",
    "document": "Truy vấn PostgreSQL",
    "agent": "Agent (LLM chọn truy vấn)",
}


@dataclass
class Progress:
    """Report each stage as it happens, and remember how long it took.

    ``sink`` receives finished lines. The default writes to stdout; tests pass
    a list so the output can be asserted without capturing streams.
    """

    sink: Callable[[str], None] = lambda line: print(line, flush=True)
    live: bool = True
    stages: dict[str, float] = field(default_factory=dict)
    _started: float | None = field(default=None, repr=False)
    _current: str | None = field(default=None, repr=False)
    _noisy: bool = field(default=False, repr=False)

    def start(self, name: str, *, noisy: bool = False) -> None:
        """Announce a stage. ``noisy`` stages may print output of their own.

        The elapsed time is normally appended to the same line, which reads
        well but only works when nothing else writes in between. Downloading
        model weights prints its own progress bars, and those would overwrite
        the half-finished line — so a noisy stage gets its own complete line
        and reports the time separately afterwards.
        """
        self._current = name
        self._started = time.perf_counter()
        self._noisy = noisy
        if self.live:
            label = STAGE_LABELS.get(name, name)
            if noisy:
                print(f"  → {label} …", flush=True)
            else:
                print(f"  → {label} ".ljust(42, "."), end="", flush=True)

    def done(self, name: str, detail: str = "") -> None:
        elapsed = (time.perf_counter() - (self._started or time.perf_counter())) * 1000
        self.stages[name] = elapsed
        suffix = f" · {detail}" if detail else ""
        if self.live:
            if self._noisy:
                label = STAGE_LABELS.get(name, name)
                print(
                    f"  ← {label} ".ljust(42, ".") + f" {elapsed:>8.1f} ms{suffix}",
                    flush=True,
                )
            else:
                print(f" {elapsed:>8.1f} ms{suffix}", flush=True)
        else:
            label = STAGE_LABELS.get(name, name)
            self.sink(f"{label}: {elapsed:.1f} ms{suffix}")
        self._current = None

    def fail(self, name: str, error: BaseException) -> None:
        elapsed = (time.perf_counter() - (self._started or time.perf_counter())) * 1000
        self.stages[name] = elapsed
        if self.live:
            print(f" {elapsed:>8.1f} ms · LỖI: {error}", flush=True)
        else:
            self.sink(f"{STAGE_LABELS.get(name, name)}: LỖI: {error}")

    @property
    def total(self) -> float:
        return sum(self.stages.values())


class NullProgress(Progress):
    """Record timings without printing anything."""

    def __init__(self) -> None:
        super().__init__(sink=lambda line: None, live=False)


def shorten(text: str, limit: int) -> str:
    """Collapse whitespace and cut to ``limit`` characters."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "…"


def render_chunks(
    chunks,
    documents,
    *,
    scores: dict[str, float] | None = None,
    full_text: bool = False,
    empty_message: str = "  Không tìm thấy điều khoản nào khớp.",
) -> str:
    """List provisions with their document, position and text."""
    lines: list[str] = []
    add = lines.append
    if not chunks:
        add("")
        add(empty_message)
        return "\n".join(lines)

    by_id = {d.id: d for d in documents}
    scores = scores or {}

    for position, chunk in enumerate(chunks, start=1):
        document = by_id.get(chunk.doc_id)
        number = (document.so_ky_hieu if document else None) or chunk.doc_id
        title = (document.title if document else "") or ""
        labels = hierarchy_positions(chunk.hierarchy_path)
        score = scores.get(chunk.chunk_id)

        add("")
        add(f"  [{position}] score {score:.4f}" if score is not None else f"  [{position}]")
        add(f"      Văn bản : {number}")
        if title:
            add(f"      Tiêu đề : {' '.join(title.split())}")
        if labels:
            add(f"      Vị trí  : {' › '.join(labels)}")
        add(f"      chunk_id: {chunk.chunk_id}")
        add(f"      Độ dài  : {len(chunk.content_text):,} ký tự")
        if document is not None:
            add(
                f"      Hiệu lực: {document.tinh_trang_hieu_luc or '—'}"
                f"   |   has_relationship: {document.has_relationship}"
            )
        add("")
        body = chunk.content_text if full_text else shorten(chunk.content_text, PREVIEW_CHARS)
        for line in body.splitlines() or [""]:
            add(f"      {line}")

    return "\n".join(lines)


def render_documents(documents, *, empty_message: str | None = None) -> str:
    """List document metadata for a lookup that returned no provisions."""
    lines: list[str] = []
    add = lines.append
    if not documents:
        add("")
        add(empty_message or "  Không có văn bản nào khớp.")
        return "\n".join(lines)

    for position, document in enumerate(documents, start=1):
        add("")
        add(f"  [{position}] {document.so_ky_hieu or '—'}")
        add(f"      id           : {document.id}")
        if document.title:
            add(f"      Tiêu đề      : {' '.join(document.title.split())}")
        add(f"      Loại         : {document.loai_van_ban or '—'}")
        add(f"      Cơ quan      : {document.co_quan_ban_hanh or '—'}")
        add(
            "      Ban hành     : "
            f"{document.ngay_ban_hanh.isoformat() if document.ngay_ban_hanh else '—'}"
            "   Hiệu lực từ: "
            f"{document.ngay_co_hieu_luc.isoformat() if document.ngay_co_hieu_luc else '—'}"
        )
        add(
            f"      Tình trạng   : {document.tinh_trang_hieu_luc or '—'}"
            f"   |   has_relationship: {document.has_relationship}"
        )
    return "\n".join(lines)


def render_footer(progress: Progress) -> str:
    return (
        f"{RULE}\n"
        f"  {len(progress.stages)} chặng · tổng {progress.total:,.1f} ms"
    )


def reconfigure_stdout() -> None:
    """Make Vietnamese output survive a Windows console."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


__all__ = [
    "PREVIEW_CHARS",
    "QUIT_WORDS",
    "RULE",
    "STAGE_LABELS",
    "NullProgress",
    "Progress",
    "reconfigure_stdout",
    "render_chunks",
    "render_documents",
    "render_footer",
    "shorten",
]
