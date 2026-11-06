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
from vnlegalagent.retrieval.console import (
    PREVIEW_CHARS,
    QUIT_WORDS,
    RULE,
    STAGE_LABELS,
    NullProgress as _NullProgress,
    Progress,
    reconfigure_stdout,
    render_chunks,
    render_documents as _render_documents,
    render_footer,
    shorten as _shorten,
)
from vnlegalagent.retrieval.document.collector import hierarchy_labels
from vnlegalagent.retrieval.document.service import retrieve_documents
from vnlegalagent.retrieval.semantic.parent_context import (
    ClauseReader,
    parent_contexts,
)
from vnlegalagent.retrieval.semantic.rerank import rerank_candidates


async def parent_context_map(
    evidence: DocumentEvidence, document_store: object
) -> dict[str, str]:
    """Ngữ cảnh khoản đầu của Điều cho những ứng viên quá ngắn.

    Kho nào không đọc được khoản anh em thì bỏ qua lặng lẽ — mất ngữ cảnh làm
    kết quả kém đi chứ không làm nó sai, nên đây không phải chỗ để ném lỗi.
    """
    if not isinstance(document_store, ClauseReader):
        return {}
    return await parent_contexts(evidence.document_chunks, document_store)


def doc_titles(evidence: DocumentEvidence) -> dict[str, str]:
    """``doc_id`` -> tên văn bản, lấy từ thứ bước PostgreSQL vừa trả về.

    Cross-encoder cần tên văn bản để phân biệt 125.640 chunk trùng nội dung
    nhau; lấy nó ở đây là miễn phí vì ``GET_CHUNKS_BY_IDS`` đã nạp sẵn danh
    sách văn bản đi kèm.
    """
    return {
        document.id: document.title
        for document in evidence.documents
        if document.title
    }
from vnlegalagent.retrieval.semantic.service import (
    FINAL_TOP_K,
    chunk_ids_in_rank_order,
    retrieve_hybrid_candidates,
    retrieve_semantic_candidates,
    take_top,
)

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
    top_k: int = FINAL_TOP_K,
    min_score: float | None = None,
    doc_ids: list[str] | None = None,
    reranker: Any | None = None,
    lexical_store: Any | None = None,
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

    request = SemanticRetrievalRequest(
        query=question, top_k=top_k, min_score=min_score, doc_ids=doc_ids
    )
    precomputed = _PrecomputedEmbedder(embedder, vector)

    reporter.start("qdrant")
    if lexical_store is None:
        # Một kênh. Trần lấy được@200 là 0,775; thiếu chỉ mục BM25 thì hệ
        # vẫn chạy, chỉ là chạy ở mức cũ.
        candidates = await retrieve_semantic_candidates(
            request, precomputed, semantic_store
        )
        reporter.done("qdrant", f"{len(candidates.matches)} ứng viên")
    else:
        candidates = await retrieve_hybrid_candidates(
            request, precomputed, semantic_store, lexical_store
        )
        reporter.done(
            "qdrant", f"{len(candidates.matches)} ứng viên (vector + BM25)"
        )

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

    # Rerank SAU khi đã có chữ, vì cross-encoder cần đọc cả câu hỏi lẫn
    # điều khoản — mà chữ chỉ có ở PostgreSQL. Đo trên 1.000 câu:
    # R@1 0,376 -> 0,450, net +4.792, không phải nhúng lại gì.
    if reranker is not None:
        reporter.start("rerank")
        candidates = await rerank_candidates(
            question,
            candidates,
            evidence.document_chunks,
            reranker,
            titles=doc_titles(evidence),
            contexts=await parent_context_map(evidence, document_store),
        )
        ordered = chunk_ids_in_rank_order(candidates)
        # Lấy lại điều khoản theo THỨ TỰ MỚI. Không làm bước này thì hạng
        # đã đổi nhưng danh sách điều khoản vẫn xếp theo thứ tự cũ, và
        # người đọc nhìn thấy đúng thứ tự mà rerank vừa bác bỏ.
        evidence = await retrieve_documents(
            DocumentRetrievalRequest(
                action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
                chunk_ids=ordered,
            ),
            document_store,
        )
        reporter.done("rerank", f"{len(ordered)} ứng viên xếp lại")

    # Cắt xuống số trả về CHỈ ở đây. Độ sâu ứng viên (200) và số điều khoản
    # giao đi (20) là hai con số khác nhau; gộp chúng lại là lý do cấu hình
    # đã đo từng không đặt được.
    candidates = take_top(candidates, top_k)
    kept = set(chunk_ids_in_rank_order(candidates))
    evidence = DocumentEvidence(
        documents=evidence.documents,
        document_chunks=[
            chunk for chunk in evidence.document_chunks if chunk.chunk_id in kept
        ],
    )

    return AskResult(question, candidates, evidence, reporter)


async def ask_document(
    payload: dict[str, Any],
    document_store: Any,
    *,
    limit: int | None = None,
    progress: Progress | None = None,
) -> AskResult:
    """Run one document-lane action straight against PostgreSQL.

    No embedding and no Qdrant: this is the exact-match lane. The result is
    wrapped in :class:`AskResult` with empty candidates so the same renderer
    and timing display work for both lanes.
    """
    reporter = progress or _NullProgress()
    arguments = dict(payload)
    action = arguments.pop("action")
    label = arguments.pop("label", None)

    request = DocumentRetrievalRequest(action=action, **arguments)

    reporter.start("document")
    if label is not None:
        # get_chunks_by_document takes a compiled predicate; the request
        # contract carries a nested dict, so the label goes straight to the
        # adapter instead.
        from vnlegalagent.infrastructure.postgres.hierarchy import compile_hierarchy

        chunks = await document_store.get_chunks_by_document(
            request.document_ids,
            hierarchy=compile_hierarchy(dieu=label),
            limit=limit,
        )
        documents = (
            await document_store.get_documents_by_ids(
                list(dict.fromkeys(chunk.doc_id for chunk in chunks))
            )
            if chunks
            else []
        )
        evidence = DocumentEvidence(documents=documents, document_chunks=chunks)
    else:
        evidence = await retrieve_documents(request, document_store)
    reporter.done(
        "document",
        f"{len(evidence.documents)} văn bản, "
        f"{len(evidence.document_chunks)} điều khoản",
    )

    return AskResult(
        question=f"{action.value}",
        candidates=SemanticCandidates(matches=[]),
        evidence=evidence,
        progress=reporter,
    )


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


def render_documents(result: AskResult) -> str:
    """Document metadata for a lookup that returned no provisions."""
    return _render_documents(
        result.evidence.documents,
        empty_message=(
            "  Không có văn bản nào khớp.\n"
            "  Lưu ý: lane document khớp CHÍNH XÁC — sai một ký tự là trượt."
        ),
    )


def render_results(result: AskResult, *, full_text: bool = False) -> str:
    """Provisions in semantic rank order, with their scores."""
    return render_chunks(
        result.evidence.document_chunks,
        result.evidence.documents,
        scores={m.chunk_id: m.score for m in result.candidates.matches},
        full_text=full_text,
    )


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

    top_k: int = FINAL_TOP_K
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

    kind: str  # quit | ask | document | settings | help | noop | error
    text: str = ""
    #: For ``kind == "document"``: the action and its arguments.
    payload: dict[str, Any] = field(default_factory=dict)


HELP = """\
  Gõ câu hỏi rồi Enter để chạy LANE SEMANTIC (Qdrant tìm, PostgreSQL lấy nguyên văn).

  LANE DOCUMENT — truy vấn PostgreSQL trực tiếp, khớp chính xác, không có embedding:

    :find SỐ_KÝ_HIỆU        tìm văn bản theo số ký hiệu, ví dụ :find 88/2025/TT-BTC
    :title CHUỖI            tìm văn bản có tiêu đề chứa chuỗi này
    :chunks DOC_ID          liệt kê điều khoản của một văn bản
    :chunks DOC_ID Điều 5   chỉ lấy điều khoản mang nhãn đó
    :get CHUNK_ID           lấy nguyên văn theo chunk_id
    :key DOC_ID TỪ_KHOÁ     tìm từ khoá trong điều khoản của văn bản đó

  CẤU HÌNH:

    :topk N            số ứng viên semantic (đang dùng: {top_k})
    :score X           ngưỡng cosine, :score off để bỏ
    :full              bật/tắt in nguyên văn đầy đủ
    :doc ID            giới hạn semantic trong văn bản này, :doc off để bỏ
    :set               xem cấu hình hiện tại

    q, quit, exit      kết thúc phiên\
"""

#: Chat command -> DocumentRetrievalAction. Keeps the mapping in one place so
#: a new action cannot be reachable from the prompt without being declared.
DOCUMENT_COMMANDS = {
    "find": DocumentRetrievalAction.FIND_DOCUMENTS,
    "title": DocumentRetrievalAction.FIND_DOCUMENTS,
    "chunks": DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
    "get": DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
    "key": DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
}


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
    if name in DOCUMENT_COMMANDS:
        return _parse_document_command(name, value, state)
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


def _parse_document_command(name: str, value: str, state: SessionState) -> Command:
    """Turn a document-lane command into request arguments.

    Every one of these hits PostgreSQL with an exact predicate — no embedding,
    no similarity. ``:find`` in particular matches ``so_ky_hieu`` exactly, so a
    single wrong character returns nothing; that is the lane's contract, not a
    defect. The one exception is the leading apostrophe carried by 587
    stored numbers, an Excel export artefact the query strips from both
    sides.
    """
    if not value:
        return Command("error", f":{name} cần tham số. Gõ :help để xem cú pháp.")

    action = DOCUMENT_COMMANDS[name]

    if name == "find":
        return Command("document", value, {"action": action, "so_ky_hieu": value})
    if name == "title":
        return Command("document", value, {"action": action, "title": value})
    if name == "get":
        return Command(
            "document", value, {"action": action, "chunk_ids": value.split()}
        )

    # :chunks and :key both take a document id first.
    document_id, _, rest = value.partition(" ")
    rest = rest.strip()
    if name == "chunks":
        payload: dict[str, Any] = {"action": action, "document_ids": [document_id]}
        if rest:
            # A bare label such as "Điều 5" — compiled to a jsonpath predicate
            # that matches at any depth, so it works whether or not the
            # document is organised into chapters.
            payload["label"] = rest
        return Command("document", value, payload)
    if not rest:
        return Command("error", ":key cần cả DOC_ID và từ khoá, ví dụ :key 181834 88/2025/TT-BTC")
    return Command(
        "document",
        value,
        {
            "action": action,
            "document_ids": [document_id],
            "keyword": rest,
            "affected_document_id": document_id,
        },
    )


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
            if command.kind == "document":
                result = await ask_document(
                    command.payload,
                    document_store,
                    limit=state.top_k,
                    progress=progress,
                )
            else:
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

        if result.evidence.document_chunks:
            write(render_results(result, full_text=state.full_text))
        else:
            write(render_documents(result))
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
        top_k=FINAL_TOP_K, min_score=None, doc_ids=None, reranker=None,
        progress=None,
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

            if reranker is not None:
                reporter.start("rerank")
                candidates = await rerank_candidates(
                    question,
                    candidates,
                    evidence.document_chunks,
                    reranker,
                    titles=doc_titles(evidence),
                    contexts=await parent_context_map(evidence, document_store),
                )
                ordered = chunk_ids_in_rank_order(candidates)
                evidence = await retrieve_documents(
                    DocumentRetrievalRequest(
                        action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
                        chunk_ids=ordered,
                    ),
                    document_store,
                )
                reporter.done("rerank", f"{len(ordered)} ứng viên xếp lại")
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

    # Kênh thứ hai. Thiếu chỉ mục thì hệ chạy một kênh — kém hơn, không hỏng.
    # Đường --agent chưa đi qua đây: agent gọi thẳng kho vector qua tool.
    lexical_store = None
    if not args.no_bm25 and not args.agent:
        from vnlegalagent.infrastructure.lexical import Bm25LexicalStore

        candidate_store = Bm25LexicalStore()
        if candidate_store.available():
            lexical_store = candidate_store
            base_lexical = ask_fn

            async def ask_fn(question, *args_, **kwargs):  # noqa: F811
                return await base_lexical(
                    question, *args_, lexical_store=lexical_store, **kwargs
                )

    # Tắt theo mặc định: cross-encoder chiếm 98% thời gian một câu hỏi
    # (~2,9 giây cho 200 cặp trên GPU của lần đo). Bật lên thì R@1 đi từ
    # 0,303 lên 0,491 trên 1.000 câu, mà không phải nhúng lại gì.
    reranker = None
    if args.rerank:
        from vnlegalagent.infrastructure.reranker import CrossEncoderReranker

        reranker = CrossEncoderReranker()
        base_ask = ask_fn

        async def ask_fn(question, *args_, **kwargs):  # noqa: F811
            return await base_ask(question, *args_, reranker=reranker, **kwargs)

    try:
        # Loaded once for the whole session; only the first question would
        # otherwise pay for ~2 GB of weights.
        # First run downloads ~4.5 GB of BGE-M3 weights from HuggingFace and
        # prints its own progress bars.
        startup.start("model", noisy=True)
        await embedder.warmup()
        startup.done("model", embedder.model_name)

        if reranker is not None:
            # Nạp luôn, vì không nạp thì câu hỏi đầu tiên gánh toàn bộ
            # thời gian tải và trông y như một request bị treo.
            startup.start("reranker", noisy=True)
            from vnlegalagent.infrastructure import reranker as _rr

            await _rr.model_registry.warmup(_rr.DEFAULT_MODEL)
            startup.done("reranker", _rr.DEFAULT_MODEL)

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
    parser.add_argument(
        "--top-k", type=int, default=FINAL_TOP_K,
        help=f"Số điều khoản trả về (mặc định {FINAL_TOP_K})",
    )
    parser.add_argument("--min-score", type=float, default=None, help="Ngưỡng cosine")
    parser.add_argument(
        "--doc-id", action="append", default=[], help="Giới hạn trong văn bản này"
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Chấm lại 200 ứng viên đầu bằng cross-encoder "
             "(R@1 0,303 -> 0,491; ~3,0 giây/câu)",
    )
    parser.add_argument(
        "--no-bm25",
        action="store_true",
        help="Tắt kênh BM25 kể cả khi có chỉ mục. Một kênh thì trần "
             "lấy được@200 là 0,775 thay vì 0,904.",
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
    reconfigure_stdout()
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
