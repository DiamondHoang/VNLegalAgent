"""Ask questions from the terminal and watch both lanes run.

Interactive session (the default)::

    python -m vnlegalagent.retrieval.cli

Type a question, read the provisions, ask another. ``q`` or ``quit`` ends the
session. The embedding model is loaded once at startup and reused, so only the
first question pays the ~2 GB load.

One-shot::

    python -m vnlegalagent.retrieval.cli "quy định về xử phạt vi phạm giao thông"

Either way the pipeline is the same and deterministic: embed the question,
search Qdrant for candidates, fetch the authoritative text from PostgreSQL.
No LLM is involved by default — the model only ever decides *which tool to
call with which arguments*, so leaving it out returns the same provisions and
keeps the timing honest. ``--agent`` routes through the real agent instead.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from vnlegalagent.contracts import (
    DocumentEvidence,
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
    SemanticCandidates,
    SemanticRetrievalRequest,
)
from vnlegalagent.retrieval.document.collector import hierarchy_labels
from vnlegalagent.retrieval.document.service import retrieve_documents
from vnlegalagent.retrieval.semantic.service import (
    chunk_ids_in_rank_order,
    retrieve_semantic_candidates,
)

PREVIEW_CHARS = 320
QUIT_WORDS = frozenset({"q", "quit", "exit", "thoat", "thoát", ":q"})

STAGE_LABELS = {
    "model": "Nạp model embedding",
    "connect": "Kết nối PostgreSQL + Qdrant",
    "embed": "Embed câu hỏi",
    "qdrant": "Tìm ứng viên trong Qdrant",
    "postgres": "Lấy nguyên văn từ PostgreSQL",
    "agent": "Agent (LLM chọn truy vấn)",
}


# -- progress reporting -----------------------------------------------------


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

    def start(self, name: str) -> None:
        self._current = name
        self._started = time.perf_counter()
        if self.live:
            label = STAGE_LABELS.get(name, name)
            # No newline: the elapsed time is appended when the stage finishes.
            print(f"  → {label} ".ljust(42, "."), end="", flush=True)

    def done(self, name: str, detail: str = "") -> None:
        elapsed = (time.perf_counter() - (self._started or time.perf_counter())) * 1000
        self.stages[name] = elapsed
        suffix = f" · {detail}" if detail else ""
        if self.live:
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


class _NullProgress(Progress):
    def __init__(self) -> None:
        super().__init__(sink=lambda line: None, live=False)


@dataclass
class AskResult:
    question: str
    candidates: SemanticCandidates
    evidence: DocumentEvidence
    progress: Progress


# -- pipeline ---------------------------------------------------------------


async def ask(
    question: str,
    embedder: Any,
    semantic_store: Any,
    document_store: Any,
    *,
    top_k: int = 5,
    min_score: float | None = None,
    doc_ids: list[str] | None = None,
    progress: Progress | None = None,
) -> AskResult:
    """Embed, search, then fetch the authoritative text.

    Stores are injected rather than constructed here, so the same function is
    exercised by unit tests with fakes.
    """
    reporter = progress or _NullProgress()

    # Embedding is timed separately from the vector search: on a cold CPU the
    # two differ by an order of magnitude and averaging them hides that.
    reporter.start("embed")
    vector = await embedder.embed_query(question)
    reporter.done("embed", f"{len(vector)} chiều")

    reporter.start("qdrant")
    candidates = await retrieve_semantic_candidates(
        SemanticRetrievalRequest(
            query=question, top_k=top_k, min_score=min_score, doc_ids=doc_ids
        ),
        _PrecomputedEmbedder(embedder, vector),
        semantic_store,
    )
    reporter.done("qdrant", f"{len(candidates.matches)} ứng viên")

    ordered = chunk_ids_in_rank_order(candidates)
    if not ordered:
        return AskResult(
            question,
            candidates,
            DocumentEvidence(documents=[], document_chunks=[]),
            reporter,
        )

    reporter.start("postgres")
    evidence = await retrieve_documents(
        DocumentRetrievalRequest(
            action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS, chunk_ids=ordered
        ),
        document_store,
    )
    reporter.done(
        "postgres",
        f"{len(evidence.document_chunks)} điều khoản, "
        f"{len(evidence.documents)} văn bản",
    )
    return AskResult(question, candidates, evidence, reporter)


class _PrecomputedEmbedder:
    """Hand the already-computed vector to the service.

    Lets the CLI time embedding on its own while still running the real
    service code path, including its dimension check.
    """

    def __init__(self, source: Any, vector: list[float]) -> None:
        self.dimensions = getattr(source, "dimensions", len(vector))
        self._vector = vector

    async def embed_query(self, text: str) -> list[float]:
        return self._vector


# -- rendering --------------------------------------------------------------


def render_results(result: AskResult, *, full_text: bool = False) -> str:
    """Format the provisions for a terminal."""
    lines: list[str] = []
    add = lines.append

    if not result.evidence.document_chunks:
        add("")
        add("  Không tìm thấy điều khoản nào khớp.")
        return "\n".join(lines)

    scores = {m.chunk_id: m.score for m in result.candidates.matches}
    documents = {d.id: d for d in result.evidence.documents}

    for position, chunk in enumerate(result.evidence.document_chunks, start=1):
        document = documents.get(chunk.doc_id)
        number = (document.so_ky_hieu if document else None) or chunk.doc_id
        title = (document.title if document else "") or ""
        labels = hierarchy_labels(chunk.hierarchy_path)
        score = scores.get(chunk.chunk_id)

        add("")
        add(f"  [{position}] score {score:.4f}" if score is not None else f"  [{position}]")
        add(f"      Văn bản : {number}")
        if title:
            add(f"      Tiêu đề : {_shorten(title, 68)}")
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
        body = (
            chunk.content_text
            if full_text
            else _shorten(chunk.content_text, PREVIEW_CHARS)
        )
        for line in body.splitlines() or [""]:
            add(f"      {line}")

    return "\n".join(lines)


def _shorten(text: str, limit: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "…"


def as_json(result: AskResult) -> str:
    scores = {m.chunk_id: m.score for m in result.candidates.matches}
    documents = {d.id: d for d in result.evidence.documents}
    return json.dumps(
        {
            "question": result.question,
            "timings_ms": {
                k: round(v, 1) for k, v in result.progress.stages.items()
            },
            "total_ms": round(result.progress.total, 1),
            "results": [
                {
                    "rank": position,
                    "score": scores.get(chunk.chunk_id),
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "so_ky_hieu": (
                        documents[chunk.doc_id].so_ky_hieu
                        if chunk.doc_id in documents
                        else None
                    ),
                    "labels": hierarchy_labels(chunk.hierarchy_path),
                    "content_length": len(chunk.content_text),
                    "content_text": chunk.content_text,
                }
                for position, chunk in enumerate(
                    result.evidence.document_chunks, start=1
                )
            ],
        },
        ensure_ascii=False,
        indent=2,
    )


# -- interactive session ----------------------------------------------------


@dataclass
class SessionState:
    """Settings a user can change mid-session, plus running statistics."""

    top_k: int = 5
    min_score: float | None = None
    full_text: bool = False
    doc_ids: list[str] = field(default_factory=list)
    asked: int = 0
    total_ms: float = 0.0

    @property
    def average_ms(self) -> float:
        return self.total_ms / self.asked if self.asked else 0.0


@dataclass
class Command:
    """What a line typed at the prompt means."""

    kind: str  # "quit" | "ask" | "settings" | "help" | "noop" | "error"
    text: str = ""


HELP = """\
  Gõ câu hỏi rồi Enter. Các lệnh:

    q, quit, exit      kết thúc phiên
    :help              bảng này
    :topk N            đổi số ứng viên (đang dùng: {top_k})
    :score X           đổi ngưỡng cosine, :score off để bỏ
    :full              bật/tắt in nguyên văn đầy đủ
    :doc ID            chỉ tìm trong văn bản này, :doc off để bỏ
    :set               xem cấu hình hiện tại\
"""


def parse_command(line: str, state: SessionState) -> Command:
    """Interpret one line of input. Pure, so it is easy to test."""
    text = line.strip()
    if not text:
        return Command("noop")
    if text.casefold() in QUIT_WORDS:
        return Command("quit")
    if not text.startswith(":"):
        return Command("ask", text)

    parts = text[1:].split(maxsplit=1)
    name = parts[0].casefold() if parts else ""
    value = parts[1].strip() if len(parts) > 1 else ""

    if name in ("help", "h", "?"):
        return Command("help")
    if name == "set":
        return Command("settings")
    if name == "full":
        state.full_text = not state.full_text
        return Command(
            "settings", f"in nguyên văn: {'bật' if state.full_text else 'tắt'}"
        )
    if name == "topk":
        try:
            state.top_k = max(1, min(int(value), 50))
        except ValueError:
            return Command("error", f":topk cần một số nguyên, nhận được {value!r}")
        return Command("settings", f"top_k = {state.top_k}")
    if name == "score":
        if value.casefold() in ("off", "none", ""):
            state.min_score = None
            return Command("settings", "bỏ ngưỡng cosine")
        try:
            state.min_score = float(value)
        except ValueError:
            return Command("error", f":score cần một số thực, nhận được {value!r}")
        return Command("settings", f"min_score = {state.min_score}")
    if name == "doc":
        if value.casefold() in ("off", "none", ""):
            state.doc_ids = []
            return Command("settings", "bỏ giới hạn văn bản")
        state.doc_ids = [value]
        return Command("settings", f"chỉ tìm trong văn bản {value}")
    return Command("error", f"Lệnh không rõ: :{name}. Gõ :help để xem danh sách.")


def describe_settings(state: SessionState) -> str:
    return (
        f"  top_k={state.top_k}"
        f"  min_score={state.min_score if state.min_score is not None else '—'}"
        f"  nguyên_văn={'bật' if state.full_text else 'tắt'}"
        f"  văn_bản={state.doc_ids[0] if state.doc_ids else 'tất cả'}"
    )


async def chat_loop(
    embedder: Any,
    semantic_store: Any,
    document_store: Any,
    state: SessionState,
    *,
    read_line: Callable[[], str] | None = None,
    write: Callable[[str], None] = print,
    ask_fn: Callable[..., Any] = ask,
    progress_factory: Callable[[], Progress] | None = None,
) -> SessionState:
    """Run the question/answer session until the user quits.

    ``read_line``, ``write`` and ``progress_factory`` are injectable so the
    loop can be driven by a scripted list of inputs in a test without writing
    to the real terminal.
    """
    reader = read_line or (lambda: input("\n❯ "))
    make_progress = progress_factory or Progress

    write("")
    write("  Phiên hỏi đáp VNLegalAgent. Gõ :help để xem lệnh, q để thoát.")
    write(describe_settings(state))

    while True:
        try:
            line = await asyncio.to_thread(reader)
        except (EOFError, KeyboardInterrupt):
            write("")
            break

        command = parse_command(line, state)
        if command.kind == "quit":
            break
        if command.kind == "noop":
            continue
        if command.kind == "help":
            write(HELP.format(top_k=state.top_k))
            continue
        if command.kind == "error":
            write(f"  {command.text}")
            continue
        if command.kind == "settings":
            if command.text:
                write(f"  ✓ {command.text}")
            write(describe_settings(state))
            continue

        write("")
        progress = make_progress()
        try:
            result = await ask_fn(
                command.text,
                embedder,
                semantic_store,
                document_store,
                top_k=state.top_k,
                min_score=state.min_score,
                doc_ids=state.doc_ids or None,
                progress=progress,
            )
        except Exception as error:  # keep the session alive on a failed query
            write(f"  Lỗi khi truy vấn: {error}")
            continue

        write(render_results(result, full_text=state.full_text))
        write("")
        write("  " + "─" * 70)
        write(
            f"  {len(progress.stages)} chặng · tổng {progress.total:,.1f} ms"
        )
        state.asked += 1
        state.total_ms += progress.total

    write("")
    if state.asked:
        write(
            f"  Kết thúc phiên: {state.asked} câu hỏi, "
            f"trung bình {state.average_ms:,.1f} ms/câu."
        )
    else:
        write("  Kết thúc phiên.")
    return state


# -- wiring -----------------------------------------------------------------


def _build_chat_model(settings):
    """Create a LangChain chat model for --agent, with a useful failure.

    The agents take a LangChain ``BaseChatModel`` directly; they do not go
    through the ``LLMProvider`` port, which is separate work.
    """
    if settings.provider != "ollama":
        raise SystemExit(
            f"--agent chỉ mới hỗ trợ LLM_PROVIDER=ollama, đang là {settings.provider!r}."
        )
    try:
        from langchain_ollama import ChatOllama
    except ImportError:
        raise SystemExit(
            "--agent cần gói langchain-ollama:\n"
            "    .venv\\Scripts\\pip install langchain-ollama\n"
            f"và Ollama đang chạy với model {settings.model}."
        ) from None
    return ChatOllama(model=settings.model, base_url=settings.base_url, temperature=0)


def _make_agent_ask(settings):
    """An ``ask``-compatible callable that lets the LLM choose the query."""
    from vnlegalagent.retrieval.semantic.agent import SemanticRetrievalAgent

    model = _build_chat_model(settings)

    async def agent_ask(
        question, embedder, semantic_store, document_store, *,
        top_k=5, min_score=None, doc_ids=None, progress=None,
    ) -> AskResult:
        reporter = progress or _NullProgress()
        agent = SemanticRetrievalAgent(model, embedder, semantic_store)

        reporter.start("agent")
        candidates = await agent.run(
            SemanticRetrievalRequest(
                query=question, top_k=top_k, min_score=min_score, doc_ids=doc_ids
            )
        )
        reporter.done("agent", f"{len(candidates.matches)} ứng viên")

        ordered = chunk_ids_in_rank_order(candidates)
        evidence = DocumentEvidence(documents=[], document_chunks=[])
        if ordered:
            reporter.start("postgres")
            evidence = await retrieve_documents(
                DocumentRetrievalRequest(
                    action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
                    chunk_ids=ordered,
                ),
                document_store,
            )
            reporter.done("postgres", f"{len(evidence.document_chunks)} điều khoản")
        return AskResult(question, candidates, evidence, reporter)

    return agent_ask


async def _run(args: argparse.Namespace) -> int:
    from vnlegalagent.config import LLMSettings
    from vnlegalagent.infrastructure.embedding.provider import (
        DocumentChunkEmbeddingProvider,
    )
    from vnlegalagent.infrastructure.postgres.connection import (
        PostgresSettings,
        create_connection_pool,
    )
    from vnlegalagent.infrastructure.postgres.document_store import (
        PostgresDocumentStore,
    )
    from vnlegalagent.infrastructure.qdrant.client import (
        QdrantSettings,
        create_qdrant_client,
    )
    from vnlegalagent.infrastructure.qdrant.semantic_store import QdrantSemanticStore

    startup = Progress(live=not args.json)

    startup.start("connect")
    pool = await create_connection_pool(PostgresSettings.from_env())
    qdrant_settings = QdrantSettings.from_env()
    client = create_qdrant_client(qdrant_settings)
    document_store = PostgresDocumentStore(pool)
    semantic_store = QdrantSemanticStore(client, qdrant_settings.collection_name)
    startup.done("connect")

    embedder = DocumentChunkEmbeddingProvider()
    ask_fn = _make_agent_ask(LLMSettings.from_env()) if args.agent else ask

    try:
        # Loaded once for the whole session; only the first question would
        # otherwise pay for ~2 GB of weights.
        startup.start("model")
        await embedder.warmup()
        startup.done("model", embedder.model_name)

        state = SessionState(
            top_k=args.top_k,
            min_score=args.min_score,
            full_text=args.full,
            doc_ids=list(args.doc_id or []),
        )

        if args.question:
            for question in args.question:
                progress = Progress(live=not args.json)
                result = await ask_fn(
                    question, embedder, semantic_store, document_store,
                    top_k=state.top_k, min_score=state.min_score,
                    doc_ids=state.doc_ids or None, progress=progress,
                )
                if args.json:
                    print(as_json(result))
                else:
                    print(render_results(result, full_text=state.full_text))
                    print("")
                    print(f"  Tổng {progress.total:,.1f} ms")
            return 0

        await chat_loop(embedder, semantic_store, document_store, state, ask_fn=ask_fn)
        return 0
    finally:
        await pool.close()
        await client.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vnlegalagent.retrieval.cli",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "question",
        nargs="*",
        help="Câu hỏi. Bỏ trống để vào phiên hỏi đáp tương tác.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Số ứng viên (mặc định 5)")
    parser.add_argument("--min-score", type=float, default=None, help="Ngưỡng cosine")
    parser.add_argument(
        "--doc-id", action="append", default=[], help="Giới hạn trong văn bản này"
    )
    parser.add_argument("--full", action="store_true", help="In nguyên văn, không cắt")
    parser.add_argument("--json", action="store_true", help="Xuất JSON (chỉ one-shot)")
    parser.add_argument(
        "--agent",
        action="store_true",
        help="Cho LLM chọn truy vấn (cần langchain-ollama + Ollama đang chạy)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
