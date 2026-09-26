"""Ask a question from the terminal and watch both lanes run.

    python -m vnlegalagent.retrieval.cli "quy định về xử phạt vi phạm giao thông"

Runs the deterministic pipeline — embed the question, search Qdrant, fetch the
authoritative provisions from PostgreSQL — and prints a timing breakdown for
each stage. No LLM is involved: the model only ever decides *which tool to
call with which arguments*, so leaving it out shows the same provisions while
making the measurement clean.

Pass ``--agent`` to route the question through the real agents instead. That
needs a LangChain chat model; see ``--help`` for what must be installed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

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


@dataclass
class Timings:
    """Wall-clock cost of each stage, in milliseconds."""

    stages: dict[str, float] = field(default_factory=dict)

    @asynccontextmanager
    async def measure(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] = (time.perf_counter() - started) * 1000

    @property
    def total(self) -> float:
        return sum(self.stages.values())


@dataclass
class AskResult:
    question: str
    candidates: SemanticCandidates
    evidence: DocumentEvidence
    timings: Timings


async def ask(
    question: str,
    embedder: Any,
    semantic_store: Any,
    document_store: Any,
    *,
    top_k: int = 5,
    min_score: float | None = None,
    doc_ids: list[str] | None = None,
) -> AskResult:
    """Run semantic retrieval, then fetch the authoritative text.

    Stores are passed in rather than constructed here so the same function can
    be driven by fakes in a unit test.
    """
    timings = Timings()

    async with timings.measure("semantic"):
        candidates = await retrieve_semantic_candidates(
            SemanticRetrievalRequest(
                query=question, top_k=top_k, min_score=min_score, doc_ids=doc_ids
            ),
            embedder,
            semantic_store,
        )

    ordered = chunk_ids_in_rank_order(candidates)
    if not ordered:
        return AskResult(question, candidates, DocumentEvidence(
            documents=[], document_chunks=[]
        ), timings)

    async with timings.measure("postgres"):
        evidence = await retrieve_documents(
            DocumentRetrievalRequest(
                action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
                chunk_ids=ordered,
            ),
            document_store,
        )

    return AskResult(question, candidates, evidence, timings)


# -- rendering --------------------------------------------------------------


def render(result: AskResult, *, full_text: bool = False) -> str:
    """Format the result for a terminal."""
    lines: list[str] = []
    add = lines.append

    add("")
    add(f"  Câu hỏi: {result.question}")
    add("  " + "─" * 76)

    if not result.evidence.document_chunks:
        add("  Không tìm thấy điều khoản nào khớp.")
        add("")
        add(_render_timings(result.timings))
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
        body = chunk.content_text if full_text else _shorten(
            chunk.content_text, PREVIEW_CHARS
        )
        for line in body.splitlines() or [""]:
            add(f"      {line}")

    add("")
    add("  " + "─" * 76)
    add(_render_timings(result.timings))
    return "\n".join(lines)


def _render_timings(timings: Timings) -> str:
    labels = {
        "model": "Nạp model embedding",
        "connect": "Kết nối PostgreSQL + Qdrant",
        "semantic": "Embed câu hỏi + tìm Qdrant",
        "postgres": "Lấy nguyên văn từ PostgreSQL",
        "agent": "Agent (LLM chọn tool)",
    }
    rows = [
        f"  {labels.get(name, name):<32} {value:>9.1f} ms"
        for name, value in timings.stages.items()
    ]
    rows.append(f"  {'TỔNG':<32} {timings.total:>9.1f} ms")
    return "\n".join(rows)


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
            "timings_ms": {k: round(v, 1) for k, v in result.timings.stages.items()},
            "total_ms": round(result.timings.total, 1),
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


# -- wiring -----------------------------------------------------------------


def _build_chat_model(settings):
    """Create a LangChain chat model for --agent, with a useful failure.

    The agents take a LangChain ``BaseChatModel``; they do not go through the
    ``LLMProvider`` port, which is a separate piece of work.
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
            "và Ollama đang chạy với model đã pull:\n"
            f"    ollama pull {settings.model}"
        ) from None
    return ChatOllama(
        model=settings.model,
        base_url=settings.base_url,
        temperature=0,
    )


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

    timings = Timings()

    async with timings.measure("connect"):
        pool = await create_connection_pool(PostgresSettings.from_env())
        qdrant_settings = QdrantSettings.from_env()
        client = create_qdrant_client(qdrant_settings)
        document_store = PostgresDocumentStore(pool)
        semantic_store = QdrantSemanticStore(client, qdrant_settings.collection_name)

    embedder = DocumentChunkEmbeddingProvider()
    try:
        async with timings.measure("model"):
            # Loading ~2.2 GB of weights dominates the first run; warming up
            # here keeps it out of the per-question measurement.
            await embedder.warmup()

        for question in args.question:
            if args.agent:
                result = await _ask_via_agent(
                    question, embedder, semantic_store, document_store,
                    LLMSettings.from_env(), args,
                )
            else:
                result = await ask(
                    question,
                    embedder,
                    semantic_store,
                    document_store,
                    top_k=args.top_k,
                    min_score=args.min_score,
                    doc_ids=args.doc_id or None,
                )
            result.timings.stages = {**timings.stages, **result.timings.stages}
            print(as_json(result) if args.json else render(result, full_text=args.full))
    finally:
        await pool.close()
        await client.close()
    return 0


async def _ask_via_agent(
    question, embedder, semantic_store, document_store, settings, args
) -> AskResult:
    """Let the LLM choose the tools, then fetch text the same way."""
    from vnlegalagent.retrieval.semantic.agent import SemanticRetrievalAgent

    model = _build_chat_model(settings)
    timings = Timings()
    agent = SemanticRetrievalAgent(model, embedder, semantic_store)

    async with timings.measure("agent"):
        candidates = await agent.run(
            SemanticRetrievalRequest(
                query=question, top_k=args.top_k, min_score=args.min_score
            )
        )

    ordered = chunk_ids_in_rank_order(candidates)
    evidence = DocumentEvidence(documents=[], document_chunks=[])
    if ordered:
        async with timings.measure("postgres"):
            evidence = await retrieve_documents(
                DocumentRetrievalRequest(
                    action=DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
                    chunk_ids=ordered,
                ),
                document_store,
            )
    return AskResult(question, candidates, evidence, timings)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vnlegalagent.retrieval.cli",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("question", nargs="+", help="Một hoặc nhiều câu hỏi")
    parser.add_argument("--top-k", type=int, default=5, help="Số ứng viên (mặc định 5)")
    parser.add_argument("--min-score", type=float, default=None, help="Ngưỡng cosine")
    parser.add_argument(
        "--doc-id", action="append", default=[], help="Giới hạn trong văn bản này"
    )
    parser.add_argument("--full", action="store_true", help="In nguyên văn, không cắt")
    parser.add_argument("--json", action="store_true", help="Xuất JSON")
    parser.add_argument(
        "--agent",
        action="store_true",
        help="Cho LLM chọn truy vấn (cần langchain-ollama + Ollama đang chạy)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
