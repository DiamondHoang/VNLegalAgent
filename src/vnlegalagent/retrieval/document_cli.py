"""Probe the document lane from the terminal.

Interactive session (the default)::

    python -m vnlegalagent.retrieval.document_cli

One-shot::

    python -m vnlegalagent.retrieval.document_cli "88/2025/TT-BTC"

This is the *exact-match* lane. Nothing here is embedded and Qdrant is never
contacted: every lookup is a parameterised SQL statement against PostgreSQL.
A document number has to match character for character, so this CLI exists
partly to make that behaviour easy to feel rather than read about.

Typing plain text runs whichever lookup fits what you typed, and the chosen
action is printed so the guess is never silent. Use the explicit commands when
you want to force one.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

from vnlegalagent.contracts import (
    DocumentEvidence,
    DocumentRetrievalAction,
    DocumentRetrievalRequest,
)
from vnlegalagent.retrieval.console import (
    QUIT_WORDS,
    NullProgress,
    Progress,
    reconfigure_stdout,
    render_chunks,
    render_documents,
    render_footer,
)
from vnlegalagent.retrieval.document.collector import hierarchy_labels
from vnlegalagent.retrieval.document.service import retrieve_documents

#: ``<doc_id>_<6 digits>_<12 hex>`` — the shape make_chunk() produces.
CHUNK_ID = re.compile(r"^\S+_\d{6}_[0-9a-f]{12}$")

#: Vietnamese document numbers always carry a slash: 88/2025/TT-BTC.
SO_KY_HIEU = re.compile(r"^'?[\w.\-]+/[\w./\-]+$")

#: Bare identifiers: numeric ids, UUIDs, and the crawler's prefixed ids.
DOCUMENT_ID = re.compile(r"^(?:\d+|[0-9a-f]{8}-[0-9a-f-]{20,}|[a-z]+_\d+)$", re.I)

NOT_FOUND_HINT = (
    "  Không có văn bản nào khớp.\n"
    "  Lane này khớp CHÍNH XÁC: sai một ký tự trong số ký hiệu là trượt.\n"
    "  Câu hỏi bằng ngôn ngữ tự nhiên thuộc lane semantic — dùng\n"
    "  python -m vnlegalagent.retrieval.cli"
)


@dataclass
class Lookup:
    """One resolved document-lane request."""

    action: DocumentRetrievalAction
    arguments: dict[str, Any]
    #: Why this action was chosen, shown to the user.
    reason: str
    #: A bare hierarchy label such as "Điều 5", applied by the adapter.
    label: str | None = None


def detect(text: str) -> Lookup:
    """Choose a lookup from what the user typed.

    Ordered most specific first. The reason travels with the result so the
    CLI can print what it decided instead of guessing silently.
    """
    value = text.strip()
    if CHUNK_ID.match(value):
        return Lookup(
            DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
            {"chunk_ids": [value]},
            "nhận dạng chunk_id",
        )
    if " " not in value and SO_KY_HIEU.match(value):
        return Lookup(
            DocumentRetrievalAction.FIND_DOCUMENTS,
            {"so_ky_hieu": value},
            "nhận dạng số ký hiệu (khớp chính xác)",
        )
    if " " not in value and DOCUMENT_ID.match(value):
        return Lookup(
            DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
            {"document_ids": [value]},
            "nhận dạng document id",
        )
    return Lookup(
        DocumentRetrievalAction.FIND_DOCUMENTS,
        {"title": value},
        "tìm trong tiêu đề (chứa chuỗi, không phân biệt hoa thường)",
    )


@dataclass
class DocumentResult:
    lookup: Lookup
    evidence: DocumentEvidence
    progress: Progress


async def run_lookup(
    lookup: Lookup,
    store: Any,
    *,
    limit: int | None = None,
    offset: int = 0,
    progress: Progress | None = None,
) -> DocumentResult:
    """Execute one lookup against the document store."""
    reporter = progress or NullProgress()
    reporter.start("document")

    if lookup.label is not None:
        # The adapter takes a compiled predicate; the request contract carries
        # a nested dict, so a bare label goes directly to the store.
        from vnlegalagent.infrastructure.postgres.hierarchy import compile_hierarchy

        chunks = await store.get_chunks_by_document(
            lookup.arguments["document_ids"],
            hierarchy=compile_hierarchy(dieu=lookup.label),
            limit=limit,
            offset=offset,
        )
        documents = (
            await store.get_documents_by_ids(
                list(dict.fromkeys(chunk.doc_id for chunk in chunks))
            )
            if chunks
            else []
        )
        evidence = DocumentEvidence(documents=documents, document_chunks=chunks)
    else:
        request = DocumentRetrievalRequest(
            action=lookup.action, **lookup.arguments
        )
        evidence = await retrieve_documents(request, store)

    reporter.done(
        "document",
        f"{lookup.action.value} · {len(evidence.documents)} văn bản, "
        f"{len(evidence.document_chunks)} điều khoản",
    )
    return DocumentResult(lookup, evidence, reporter)


def render(result: DocumentResult, *, full_text: bool = False) -> str:
    """Show provisions when there are any, otherwise document metadata."""
    if result.evidence.document_chunks:
        return render_chunks(
            result.evidence.document_chunks,
            result.evidence.documents,
            full_text=full_text,
            empty_message=NOT_FOUND_HINT,
        )
    return render_documents(result.evidence.documents, empty_message=NOT_FOUND_HINT)


def as_json(result: DocumentResult) -> str:
    return json.dumps(
        {
            "action": result.lookup.action.value,
            "reason": result.lookup.reason,
            "arguments": result.lookup.arguments,
            "timings_ms": {k: round(v, 1) for k, v in result.progress.stages.items()},
            "documents": [
                {
                    "id": d.id,
                    "so_ky_hieu": d.so_ky_hieu,
                    "title": d.title,
                    "loai_van_ban": d.loai_van_ban,
                    "tinh_trang_hieu_luc": d.tinh_trang_hieu_luc,
                    "has_relationship": d.has_relationship,
                }
                for d in result.evidence.documents
            ],
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "labels": hierarchy_labels(c.hierarchy_path),
                    "content_length": len(c.content_text),
                    "content_text": c.content_text,
                }
                for c in result.evidence.document_chunks
            ],
        },
        ensure_ascii=False,
        indent=2,
    )


# -- interactive session ----------------------------------------------------


@dataclass
class SessionState:
    limit: int = 20
    offset: int = 0
    full_text: bool = False
    asked: int = 0
    total_ms: float = 0.0

    @property
    def average_ms(self) -> float:
        return self.total_ms / self.asked if self.asked else 0.0


@dataclass
class Command:
    kind: str  # quit | lookup | settings | help | noop | error
    text: str = ""
    lookup: Lookup | None = None


HELP = """\
  Gõ thẳng số ký hiệu, document id, chunk_id hoặc một mẩu tiêu đề — CLI tự
  chọn truy vấn và in ra nó đã chọn gì.

  Ép một truy vấn cụ thể:

    :find SỐ_KÝ_HIỆU        khớp chính xác so_ky_hieu
    :title CHUỖI            tiêu đề chứa chuỗi này
    :ids ID [ID ...]        lấy metadata theo document id
    :chunks DOC_ID [nhãn]   điều khoản của văn bản, ví dụ :chunks 181834 Điều 5
    :get CHUNK_ID [...]     nguyên văn theo chunk_id
    :key DOC_ID TỪ_KHOÁ     tìm từ khoá trong điều khoản của văn bản đó

  Cấu hình:

    :limit N     số dòng tối đa (đang dùng: {limit})
    :offset N    bỏ qua N dòng đầu, để phân trang
    :full        bật/tắt in nguyên văn đầy đủ
    :set         xem cấu hình

    q, quit      kết thúc phiên\
"""


def parse_command(line: str, state: SessionState) -> Command:
    """Interpret one line at the prompt. Pure, so it is easy to test."""
    text = line.strip()
    if not text:
        return Command("noop")
    if text.casefold() in QUIT_WORDS:
        return Command("quit")
    if not text.startswith(":"):
        return Command("lookup", text, detect(text))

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
    if name in ("limit", "offset"):
        try:
            number = int(value)
        except ValueError:
            return Command("error", f":{name} cần một số nguyên, nhận được {value!r}")
        if name == "limit":
            state.limit = max(1, min(number, 500))
            return Command("settings", f"limit = {state.limit}")
        state.offset = max(0, number)
        return Command("settings", f"offset = {state.offset}")

    if not value:
        return Command("error", f":{name} cần tham số. Gõ :help để xem cú pháp.")

    if name == "find":
        return Command("lookup", value, Lookup(
            DocumentRetrievalAction.FIND_DOCUMENTS,
            {"so_ky_hieu": value},
            "ép khớp chính xác số ký hiệu",
        ))
    if name == "title":
        return Command("lookup", value, Lookup(
            DocumentRetrievalAction.FIND_DOCUMENTS,
            {"title": value},
            "ép tìm theo tiêu đề",
        ))
    if name == "ids":
        return Command("lookup", value, Lookup(
            DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
            {"document_ids": value.split()},
            "ép lấy metadata theo id",
        ))
    if name == "get":
        return Command("lookup", value, Lookup(
            DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
            {"chunk_ids": value.split()},
            "ép lấy nguyên văn theo chunk_id",
        ))
    if name == "chunks":
        document_id, _, label = value.partition(" ")
        label = label.strip()
        return Command("lookup", value, Lookup(
            DocumentRetrievalAction.GET_CHUNKS_BY_DOCUMENT,
            {"document_ids": [document_id]},
            "ép liệt kê điều khoản" + (f" tại {label}" if label else ""),
            label=label or None,
        ))
    if name == "key":
        document_id, _, keyword = value.partition(" ")
        keyword = keyword.strip()
        if not keyword:
            return Command(
                "error",
                ":key cần cả DOC_ID và từ khoá, ví dụ :key 187566 38/2025/TT-BCT",
            )
        return Command("lookup", value, Lookup(
            DocumentRetrievalAction.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            {
                "document_ids": [document_id],
                "keyword": keyword,
                "affected_document_id": document_id,
            },
            "ép tìm từ khoá trong phạm vi văn bản",
        ))
    return Command("error", f"Lệnh không rõ: :{name}. Gõ :help để xem danh sách.")


def describe_settings(state: SessionState) -> str:
    return (
        f"  limit={state.limit}  offset={state.offset}"
        f"  nguyên_văn={'bật' if state.full_text else 'tắt'}"
    )


async def chat_loop(
    store: Any,
    state: SessionState,
    *,
    read_line: Callable[[], str] | None = None,
    write: Callable[[str], None] = print,
    progress_factory: Callable[[], Progress] | None = None,
) -> SessionState:
    """Run the lookup session until the user quits."""
    reader = read_line or (lambda: input("\ndoc ❯ "))
    make_progress = progress_factory or Progress

    write("")
    write("  Lane DOCUMENT — PostgreSQL, khớp chính xác, không embedding.")
    write("  Gõ :help để xem lệnh, q để thoát.")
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
            write(HELP.format(limit=state.limit))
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
        write(f"  ⌕ {command.lookup.reason}")
        progress = make_progress()
        try:
            result = await run_lookup(
                command.lookup,
                store,
                limit=state.limit,
                offset=state.offset,
                progress=progress,
            )
        except Exception as error:  # keep the session alive on a failed lookup
            write(f"  Lỗi khi truy vấn: {error}")
            continue

        write(render(result, full_text=state.full_text))
        write("")
        write(render_footer(progress))
        state.asked += 1
        state.total_ms += progress.total

    write("")
    if state.asked:
        write(
            f"  Kết thúc phiên: {state.asked} truy vấn, "
            f"trung bình {state.average_ms:,.1f} ms/truy vấn."
        )
    else:
        write("  Kết thúc phiên.")
    return state


# -- wiring -----------------------------------------------------------------


async def _run(args: argparse.Namespace) -> int:
    from vnlegalagent.infrastructure.postgres.connection import (
        PostgresSettings,
        create_connection_pool,
    )
    from vnlegalagent.infrastructure.postgres.document_store import (
        PostgresDocumentStore,
    )

    startup = Progress(live=not args.json)
    startup.start("connect_postgres")
    pool = await create_connection_pool(PostgresSettings.from_env())
    store = PostgresDocumentStore(pool)
    startup.done("connect_postgres")

    try:
        state = SessionState(limit=args.limit, offset=args.offset, full_text=args.full)

        if args.query:
            for query in args.query:
                lookup = detect(query)
                progress = Progress(live=not args.json)
                result = await run_lookup(
                    lookup, store, limit=state.limit, offset=state.offset,
                    progress=progress,
                )
                if args.json:
                    print(as_json(result))
                else:
                    print(f"  ⌕ {lookup.reason}")
                    print(render(result, full_text=state.full_text))
                    print("")
                    print(render_footer(progress))
            return 0

        await chat_loop(store, state)
        return 0
    finally:
        await pool.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vnlegalagent.retrieval.document_cli",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Số ký hiệu, document id, chunk_id hoặc mẩu tiêu đề. "
             "Bỏ trống để vào phiên tương tác.",
    )
    parser.add_argument("--limit", type=int, default=20, help="Số dòng tối đa")
    parser.add_argument("--offset", type=int, default=0, help="Bỏ qua N dòng đầu")
    parser.add_argument("--full", action="store_true", help="In nguyên văn, không cắt")
    parser.add_argument("--json", action="store_true", help="Xuất JSON (chỉ one-shot)")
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
