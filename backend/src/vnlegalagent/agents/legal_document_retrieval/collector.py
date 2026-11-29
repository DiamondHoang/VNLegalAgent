"""Keep verbatim legal text out of the model's reach (member A).

The trap this exists to avoid: setting ``response_format=DocumentEvidence`` and
letting the LLM retype ``content_text`` into its structured output. Median
chunk length is 187 characters, which looks harmless — but p99 is 9.415 and
the dataset's largest chunk is 12.647.010 characters. A model asked to echo
that will truncate it, normalise its diacritics, or invent a plausible middle,
and the result is no longer evidence.

So tools return a *summary* to the model and register the real row here. The
agent then asks the model only which IDs it selected, and the evidence is
rebuilt from this collector. The model chooses; it never transcribes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vnlegalagent.contracts.agents import DocumentChunk, DocumentEvidence, DocumentMetadata

#: Characters of ``content_text`` shown to the model in a tool result.
SUMMARY_PREVIEW_CHARS = 200

#: Longest level title (``tiêu_đề``) shown to the model. Median is ~50
#: characters, but a few chapter titles run to 468 and would be repeated on
#: every chunk of that chapter.
POSITION_TITLE_CHARS = 160

#: Chunks longer than this are flagged so the orchestration owner knows which
#: evidence may overflow the answering agent's context.
LARGE_CHUNK_THRESHOLD = 20_000


@dataclass
class ToolCall:
    """Một lần gọi tool, đủ để đọc lại quyết định của model.

    Chỉ ghi tên tool là không đủ. Một lượt chạy thật cho ra bốn dòng
    "find_documents" giống hệt nhau, và không cách nào biết model đang thử
    bốn cụm từ khác nhau hay đang lặp lại một truy vấn vô vọng — mà hai thứ
    đó đòi hai cách sửa trái ngược: nới trần, hay sửa prompt.
    """

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    #: Số dòng tool trả về. None khi lần gọi bị trần từ chối.
    rows: int | None = None
    refused: bool = False
    #: Thông tin tool muốn nói thêm về CÁCH nó ra kết quả, không phải kết quả.
    #: Hiện dùng cho nấc của thang tìm tiêu đề: 42 dòng từ nấc EXACT và 42
    #: dòng từ nấc SIMILARITY là hai chuyện hoàn toàn khác nhau, và nếu dấu
    #: vết không phân biệt được thì người đọc sẽ tin kết quả gần đúng như
    #: kết quả chính xác.
    notes: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.arguments.items())
        head = f"{self.name}({args})"
        if self.refused:
            return f"{head}  -> bị trần từ chối"
        if self.rows is None:
            return head
        tail = f"{self.rows} dòng"
        strategy = self.notes.get("title_strategy")
        if strategy and strategy != "EXACT":
            tail += f", nấc {strategy} — GẦN ĐÚNG"
        elif strategy:
            tail += ", nấc EXACT"
        if self.notes.get("title_search_degraded"):
            tail += " [chưa chạy migration, thang không hoạt động]"
        return f"{head}  -> {tail}"


@dataclass(slots=True)
class EvidenceCollector:
    """Accumulate verbatim rows seen during one agent run.

    Insertion order is preserved, which matters because for the semantic lane
    that order carries the ranking.
    """

    documents: dict[str, DocumentMetadata] = field(default_factory=dict)
    chunks: dict[str, DocumentChunk] = field(default_factory=dict)
    document_order: list[str] = field(default_factory=list)
    chunk_order: list[str] = field(default_factory=list)
    oversized_chunk_ids: list[str] = field(default_factory=list)
    #: Names of the tools that ran, in call order. Lets the agent tell "a tool
    #: ran and found nothing" apart from "the model never reached the store".
    tool_calls: list[str] = field(default_factory=list)
    #: Cùng các lần gọi đó nhưng đủ chi tiết để đọc: tham số và số dòng trả
    #: về. ``tool_calls`` giữ nguyên kiểu list[str] vì chỗ khác đang dùng nó.
    trace: list[ToolCall] = field(default_factory=list)
    #: Văn bản đã được xác định CHẮC CHẮN trước khi model nói câu nào:
    #: lần tra sẵn bằng nguyên văn câu hỏi trả về đúng một dòng ở nấc
    #: EXACT hoặc FOLDED.
    #:
    #: Đo được: 28 câu rơi vào trường hợp này, model dùng luôn 14 lần thì
    #: đúng 14/14, còn 14 lần nó đi tìm lại thì chỉ đúng 11/14 — cả ba câu
    #: sai của nhóm đều nằm ở đây. Nên đây không còn là gợi ý để model cân
    #: nhắc; tool phải chặn một lượt tìm theo tiêu đề khác.
    settled_documents: list[DocumentMetadata] = field(default_factory=list)
    settled_strategy: str | None = None
    #: Mã ngắn model nhìn thấy (D1, D2… / C1, C2…) -> id thật. Model chỉ phải
    #: chép lại mã ngắn, không phải UUID 36 ký tự hay số hiệu: đo được nó
    #: chép nhầm số hiệu vào chỗ id và bịa cả id số ("182875").
    doc_refs: dict[str, str] = field(default_factory=dict)
    chunk_refs: dict[str, str] = field(default_factory=dict)
    _ref_of: dict[str, str] = field(default_factory=dict)

    def _assign_ref(self, prefix: str, refs: dict[str, str], real_id: str) -> str:
        ref = self._ref_of.get(real_id)
        if ref is None:
            ref = f"{prefix}{len(refs) + 1}"
            refs[ref] = real_id
            self._ref_of[real_id] = ref
        return ref

    def ref_of(self, real_id: str) -> str:
        return self._ref_of.get(real_id, real_id)

    def resolve_document_ids(self, values: list[str]) -> list[str]:
        """Mã ngắn -> id thật. Id thật đã thấy đi qua nguyên vẹn; số hiệu
        khớp đúng một văn bản đã thấy cũng được đổi về id. Còn lại giữ
        nguyên để chỗ gọi báo là lạ."""
        by_number: dict[str, list[str]] = {}
        for doc_id, doc in self.documents.items():
            if doc.so_ky_hieu:
                by_number.setdefault(doc.so_ky_hieu.strip().lower(), []).append(doc_id)
        out: list[str] = []
        for value in values:
            key = value.strip()
            if key.upper() in self.doc_refs:
                out.append(self.doc_refs[key.upper()])
            elif key in self.documents:
                out.append(key)
            elif len(hits := by_number.get(key.lower(), [])) == 1:
                out.append(hits[0])
            else:
                out.append(value)
        return out

    def resolve_chunk_ids(self, values: list[str]) -> list[str]:
        out: list[str] = []
        for value in values:
            key = value.strip()
            out.append(self.chunk_refs.get(key.upper(), value))
        return out

    def record_call(self, tool_name: str, **arguments: Any) -> ToolCall:
        """Ghi một lần gọi, trả về mục vừa ghi để người gọi điền ``rows``.

        Tham số None bị bỏ: chữ ký của get_chunks_by_document có bảy tham số
        tuỳ chọn, in hết ra thì dấu vết không ai đọc nổi. ``no_hierarchy=False``
        cũng bỏ vì đó là "không bật cờ này".

        So sánh bằng ``is``, không bằng ``in (None, False)``: trong Python
        ``0 == False``, nên phép kiểm tra bằng giá trị sẽ âm thầm nuốt mất mọi
        tham số bằng 0 — kể cả ``limit=0``, thứ làm thay đổi hẳn kết quả. Một
        dấu vết giấu đi tham số đã quyết định kết quả thì còn tệ hơn không có
        dấu vết, vì nó trông như đã đầy đủ.
        """
        entry = ToolCall(
            name=tool_name,
            arguments={
                k: v for k, v in arguments.items() if v is not None and v is not False
            },
        )
        self.tool_calls.append(tool_name)
        self.trace.append(entry)
        return entry

    def record_refusal(self, tool_name: str, **arguments: Any) -> None:
        """Ghi một lần gọi bị trần chặn.

        KHÔNG thêm vào ``tool_calls``: bộ đếm đó là thứ quyết định trần, nên
        tính cả lần bị từ chối sẽ để một model cố chấp tự đẩy bộ đếm lên mãi.
        Nhưng vẫn phải hiện trong dấu vết, vì "model muốn gọi tiếp nhưng bị
        chặn" là một sự thật khác hẳn "model tự thấy đủ và dừng".
        """
        self.trace.append(
            ToolCall(
                name=tool_name,
                arguments={
                    k: v for k, v in arguments.items()
                    if v is not None and v is not False
                },
                refused=True,
            )
        )

    def record_prefetch(self, tool_name: str, **arguments: Any) -> ToolCall:
        """Ghi một lần tra do HỆ THỐNG tự chạy, không phải model gọi.

        Cùng lý do với :meth:`record_refusal`, KHÔNG thêm vào
        ``tool_calls``: bộ đếm đó vừa là trần của model vừa là thứ dùng để
        phát hiện "model trả lời mà không tra cứu gì". Tính cả lần tra tự
        động vào đó là tự tay xoá mất phép kiểm ấy, và cho model một lượt
        gọi miễn phí mà nó không hề dùng.
        """
        entry = ToolCall(
            name=tool_name,
            arguments={
                k: v for k, v in arguments.items()
                if v is not None and v is not False
            },
            notes={"prefetch": True},
        )
        self.trace.append(entry)
        return entry

    def add_documents(self, documents: list[DocumentMetadata]) -> None:
        for document in documents:
            if document.id not in self.documents:
                self.document_order.append(document.id)
            self.documents[document.id] = document
            self._assign_ref("D", self.doc_refs, document.id)

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        for chunk in chunks:
            if chunk.chunk_id not in self.chunks:
                self.chunk_order.append(chunk.chunk_id)
            self.chunks[chunk.chunk_id] = chunk
            self._assign_ref("C", self.chunk_refs, chunk.chunk_id)
            if (
                len(chunk.content_text) > LARGE_CHUNK_THRESHOLD
                and chunk.chunk_id not in self.oversized_chunk_ids
            ):
                self.oversized_chunk_ids.append(chunk.chunk_id)

    def build(
        self,
        document_ids: list[str] | None = None,
        chunk_ids: list[str] | None = None,
    ) -> DocumentEvidence:
        """Assemble evidence from collected rows.

        With no selection, everything collected is returned in the order it
        arrived. With a selection, unknown IDs are skipped silently — a model
        naming an ID it never saw must not be able to fabricate a row, and
        must not crash the run either.
        """
        if document_ids is None:
            selected_documents = [self.documents[key] for key in self.document_order]
        else:
            selected_documents = [
                self.documents[key] for key in document_ids if key in self.documents
            ]
        if chunk_ids is None:
            selected_chunks = [self.chunks[key] for key in self.chunk_order]
        else:
            selected_chunks = [
                self.chunks[key] for key in chunk_ids if key in self.chunks
            ]
        return DocumentEvidence(
            documents=selected_documents,
            document_chunks=selected_chunks,
        )

    # -- summaries handed to the model -------------------------------------

    def summarise_document(self, document: DocumentMetadata) -> dict[str, object]:
        """Return metadata for filtering, identification and disambiguation."""
        data = document.model_dump(mode="json")
        data.pop("id", None)  # model chỉ thấy mã ngắn, không thấy UUID
        return {"ref": self.ref_of(document.id), **data}

    def summarise_chunk(
        self,
        chunk: DocumentChunk,
        preview: str | None = None,
    ) -> dict[str, object]:
        """A chunk without its full text.

        ``preview`` lets the keyword tool substitute the window around the
        match, which is what the model actually needs to read, instead of the
        opening characters of the provision.
        """
        text = chunk.content_text
        body = preview if preview is not None else text[:SUMMARY_PREVIEW_CHARS]
        truncated = preview is None and len(text) > SUMMARY_PREVIEW_CHARS
        return {
            "ref": self.ref_of(chunk.chunk_id),
            "doc_ref": self.ref_of(chunk.doc_id),
            "chunk_type": chunk.chunk_type,
            "labels": hierarchy_labels(chunk.hierarchy_path),
            "position": hierarchy_positions(
                chunk.hierarchy_path, max_title_chars=POSITION_TITLE_CHARS
            ),
            "content_length": len(text),
            "preview": body + ("…" if truncated else ""),
            "preview_is_truncated": truncated or preview is not None,
        }


def hierarchy_labels(hierarchy_path: dict[str, object]) -> list[str]:
    """Flatten a nested ``hierarchy_path`` into its ordered labels.

    Produces ``["Chương I", "Điều 1", "Khoản 2"]`` so the model can cite a
    position without being shown — or asked to reproduce — the nested
    Vietnamese-keyed object.
    """
    labels: list[str] = []
    _walk_labels(hierarchy_path, labels)
    return labels


def hierarchy_positions(
    hierarchy_path: dict[str, object],
    *,
    max_title_chars: int | None = None,
) -> list[str]:
    """Like :func:`hierarchy_labels`, with each level's title appended.

    Produces ``["Chương II. XỬ PHẠT …", "Điều 21. Điều khoản chuyển tiếp",
    "Khoản 1"]``. Chapters, sections and articles usually carry a
    ``tiêu_đề``; clauses and points do not. This is for reading and citing
    only — tool arguments such as ``dieu`` still take the bare label.
    """
    positions: list[str] = []
    _walk_positions(hierarchy_path, positions, max_title_chars)
    return positions


def _walk_positions(node: object, out: list[str], limit: int | None) -> None:
    if not isinstance(node, dict):
        return
    label = node.get("nhãn")
    title = node.get("tiêu_đề")
    label = label.strip() if isinstance(label, str) else ""
    title = " ".join(title.split()) if isinstance(title, str) else ""
    if title and limit is not None and len(title) > limit:
        title = title[:limit].rstrip() + "…"
    if label and title:
        out.append(f"{label}. {title}")
    elif label or title:
        out.append(label or title)
    for key, value in node.items():
        if key in ("nhãn", "tiêu_đề"):
            continue
        _walk_positions(value, out, limit)


def _walk_labels(node: object, out: list[str]) -> None:
    if not isinstance(node, dict):
        return
    label = node.get("nhãn")
    if isinstance(label, str) and label:
        out.append(label)
    for key, value in node.items():
        if key in ("nhãn", "tiêu_đề"):
            continue
        _walk_labels(value, out)


__all__ = [
    "LARGE_CHUNK_THRESHOLD",
    "POSITION_TITLE_CHARS",
    "SUMMARY_PREVIEW_CHARS",
    "EvidenceCollector",
    "ToolCall",
    "hierarchy_labels",
    "hierarchy_positions",
]
