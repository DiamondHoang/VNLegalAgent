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


def render_agent_run(run: Any, *, full_text: bool = False) -> str:
    """In kết quả một lượt agent: nó gọi gì, nó nói gì, rồi mới tới bằng chứng.

    Thứ tự này là chủ ý. Giá trị của chế độ agent không nằm ở danh sách điều
    khoản — chế độ tất định cũng cho ra danh sách — mà ở chỗ thấy được nó đã
    chọn tool nào. Đặt dấu vết lên trước thì khi nó chọn sai, cái sai đập vào
    mắt trước khi người đọc kịp tin vào phần bằng chứng bên dưới.
    """
    lines: list[str] = []
    steps = getattr(run, "trace", None) or []
    if steps:
        lines.append("  Agent đã gọi:")
        for index, step in enumerate(steps, start=1):
            lines.append(f"    {index}. {step.describe()}")
    elif run.tool_calls:
        lines.append("  Agent đã gọi: " + ", ".join(run.tool_calls))
    else:
        lines.append("  Agent không gọi tool nào.")
    if run.reasoning:
        lines.append(f"  Lý do : {run.reasoning}")
    if run.note:
        lines.append(f"  Lưu ý : {run.note}")
    lines.append("")

    evidence = run.evidence
    if evidence.document_chunks:
        lines.append(render_chunks(
            evidence.document_chunks, evidence.documents,
            full_text=full_text, empty_message=NOT_FOUND_HINT,
        ))
    else:
        lines.append(render_documents(evidence.documents, empty_message=NOT_FOUND_HINT))
    return "\n".join(lines)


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


def agent_run_as_json(question: str, run: Any, progress: Progress) -> str:
    """Cùng hình dạng với as_json, cộng thêm dấu vết quyết định.

    `tool_calls`, `reasoning` và `note` có mặt để chấm bằng script: câu hỏi
    nào agent chọn sai tool thì đọc thẳng từ đây, không phải đọc màn hình.
    """
    return json.dumps(
        {
            "question": question,
            "mode": "agent",
            "tool_calls": run.tool_calls,
            "trace": [
                {
                    "tool": step.name,
                    "arguments": step.arguments,
                    "rows": step.rows,
                    "refused": step.refused,
                }
                for step in (getattr(run, "trace", None) or [])
            ],
            "reasoning": run.reasoning,
            "note": run.note,
            "timings_ms": {k: round(v, 1) for k, v in progress.stages.items()},
            "documents": [
                {
                    "id": d.id,
                    "so_ky_hieu": d.so_ky_hieu,
                    "title": d.title,
                    "loai_van_ban": d.loai_van_ban,
                    "tinh_trang_hieu_luc": d.tinh_trang_hieu_luc,
                    "has_relationship": d.has_relationship,
                }
                for d in run.evidence.documents
            ],
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "labels": hierarchy_labels(c.hierarchy_path),
                    "content_length": len(c.content_text),
                    "content_text": c.content_text,
                }
                for c in run.evidence.document_chunks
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
    #: Bật thì câu hỏi đi qua LLM, LLM tự chọn tool. Tắt thì detect() đoán
    #: bằng regex rồi chạy thẳng SQL. Bật/tắt được NGAY TRONG PHIÊN là chủ ý:
    #: hỏi cùng một câu hai kiểu liền nhau mới so được, khởi động lại thì mất
    #: mạch và mất cả kết nối đang mở.
    agent: bool = False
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
    #: True khi người dùng gõ một lệnh ":" ép sẵn tool. Những lệnh đó KHÔNG
    #: đi qua agent kể cả khi agent đang bật: chúng là đường đối chứng, luôn
    #: phải cho ra cùng một kết quả để còn biết agent đúng hay sai.
    forced: bool = False


HELP = """\
  Gõ thẳng số ký hiệu, document id, chunk_id hoặc một mẩu tiêu đề — CLI tự
  chọn truy vấn và in ra nó đã chọn gì.

  Ép một truy vấn cụ thể:

    :find SỐ_KÝ_HIỆU        khớp so_ky_hieu (bỏ qua dấu nháy đầu)
    :title CHUỖI            tiêu đề chứa chuỗi này
    :ids ID [ID ...]        lấy metadata theo document id
    :chunks DOC_ID [nhãn]   điều khoản của văn bản, ví dụ :chunks 181834 Điều 5
    :get CHUNK_ID [...]     nguyên văn theo chunk_id
    :key DOC_ID TỪ_KHOÁ     tìm từ khoá trong điều khoản của văn bản đó

    :agent on    để LLM tự chọn tool trong 5 tool (chậm hơn nhiều)
    :agent off   quay lại đoán bằng regex rồi chạy SQL thẳng (mặc định)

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
    if name == "agent":
        choice = value.casefold()
        if choice in ("on", "bật", "bat", "1", "true"):
            state.agent = True
        elif choice in ("off", "tắt", "tat", "0", "false"):
            state.agent = False
        else:
            return Command("error", ":agent cần on hoặc off")
        return Command("settings", f"agent = {'bật' if state.agent else 'tắt'}")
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
        return Command("lookup", value, forced=True, lookup=Lookup(
            DocumentRetrievalAction.FIND_DOCUMENTS,
            {"so_ky_hieu": value},
            "ép khớp chính xác số ký hiệu",
        ))
    if name == "title":
        return Command("lookup", value, forced=True, lookup=Lookup(
            DocumentRetrievalAction.FIND_DOCUMENTS,
            {"title": value},
            "ép tìm theo tiêu đề",
        ))
    if name == "ids":
        return Command("lookup", value, forced=True, lookup=Lookup(
            DocumentRetrievalAction.GET_DOCUMENTS_BY_IDS,
            {"document_ids": value.split()},
            "ép lấy metadata theo id",
        ))
    if name == "get":
        return Command("lookup", value, forced=True, lookup=Lookup(
            DocumentRetrievalAction.GET_CHUNKS_BY_IDS,
            {"chunk_ids": value.split()},
            "ép lấy nguyên văn theo chunk_id",
        ))
    if name == "chunks":
        document_id, _, label = value.partition(" ")
        label = label.strip()
        return Command("lookup", value, forced=True, lookup=Lookup(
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
        return Command("lookup", value, forced=True, lookup=Lookup(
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
        f"  agent={'bật' if state.agent else 'tắt'}"
    )


async def chat_loop(
    store: Any,
    state: SessionState,
    *,
    read_line: Callable[[], str] | None = None,
    write: Callable[[str], None] = print,
    progress_factory: Callable[[], Progress] | None = None,
    agent_factory: Callable[[], Any] | None = None,
) -> SessionState:
    """Run the lookup session until the user quits.

    ``agent_factory`` được gọi LƯỜI, chỉ khi agent thật sự được dùng lần đầu.
    Dựng model ngay lúc khởi động sẽ biến phiên 25 ms thành phiên vài giây,
    kể cả khi người dùng không bật agent lần nào.
    """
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

        use_agent = state.agent and not command.forced and agent_factory is not None
        write("")
        if use_agent:
            write("  ⌕ agent tự chọn tool")
        else:
            write(f"  ⌕ {command.lookup.reason}")
        progress = make_progress()
        try:
            if use_agent:
                agent = agent_factory()
                progress.start("agent")
                run = await agent.run_question(command.text)
                progress.done(
                    "agent",
                    f"{len(run.tool_calls)} lần gọi tool · "
                    f"{len(run.evidence.documents)} văn bản, "
                    f"{len(run.evidence.document_chunks)} điều khoản",
                )
                rendered = render_agent_run(run, full_text=state.full_text)
            else:
                result = await run_lookup(
                    command.lookup,
                    store,
                    limit=state.limit,
                    offset=state.offset,
                    progress=progress,
                )
                rendered = render(result, full_text=state.full_text)
        except Exception as error:  # keep the session alive on a failed lookup
            write(f"  Lỗi khi truy vấn: {error}")
            continue

        write(rendered)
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

    # Dựng model LƯỜI. Khởi động của lane này là ~25 ms; nạp LLM ngay lúc
    # mở sẽ xoá mất chính cái làm nên giá trị của chế độ tất định, kể cả
    # trong phiên mà người dùng không bật agent lần nào.
    cached: dict[str, Any] = {}

    def make_agent() -> Any:
        if "agent" not in cached:
            from vnlegalagent.config import LLMSettings
            from vnlegalagent.retrieval.cli import _build_chat_model
            from vnlegalagent.retrieval.document.agent import (
                LegalDocumentRetrievalAgent,
            )

            settings = LLMSettings.from_env()
            if not args.json:
                print(f"  … nạp LLM {settings.model} ({settings.base_url})")
            cached["agent"] = LegalDocumentRetrievalAgent(
                _build_chat_model(settings), store
            )
        return cached["agent"]

    try:
        state = SessionState(
            limit=args.limit, offset=args.offset, full_text=args.full,
            agent=args.agent,
        )

        if args.query:
            for query in args.query:
                progress = Progress(live=not args.json)
                if state.agent:
                    agent = make_agent()
                    progress.start("agent")
                    run = await agent.run_question(query)
                    progress.done(
                        "agent",
                        f"{len(run.tool_calls)} lần gọi tool · "
                        f"{len(run.evidence.documents)} văn bản, "
                        f"{len(run.evidence.document_chunks)} điều khoản",
                    )
                    if args.json:
                        print(agent_run_as_json(query, run, progress))
                    else:
                        print("  ⌕ agent tự chọn tool")
                        print(render_agent_run(run, full_text=state.full_text))
                        print("")
                        print(render_footer(progress))
                    continue

                lookup = detect(query)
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

        await chat_loop(store, state, agent_factory=make_agent)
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
    parser.add_argument(
        "--agent",
        action="store_true",
        help="Để LLM tự chọn tool. Bật/tắt được trong phiên bằng :agent on|off.",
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
