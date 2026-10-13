"""Fake dependencies for member A's unit tests.

These fakes only simulate I/O: they record the calls they receive and return
rows that were loaded from the real dataset fixtures. They never synthesise
document IDs, metadata, provision text or relationships — that rule comes from
docs/TASKS.md and it is what keeps these tests meaningful.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vnlegalagent.contracts import (
    DocumentChunk,
    DocumentMetadata,
    SemanticCandidate,
    SemanticCandidates,
)
from vnlegalagent.infrastructure.postgres.errors import (
    TitleSearchUnavailable,
    UnknownMetadataField,
)
from vnlegalagent.infrastructure.postgres.keyword import normalise_so_ky_hieu
from vnlegalagent.infrastructure.postgres.queries import ALLOWED_METADATA_COLUMNS
from vnlegalagent.infrastructure.postgres.title_search import clamp_similarity, fold

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures"


def load_fixture(name: str) -> Any:
    with (FIXTURE_DIR / name).open(encoding="utf-8") as stream:
        return json.load(stream)


def load_documents(name: str = "member_a_documents.json") -> list[DocumentMetadata]:
    return [DocumentMetadata.model_validate(row) for row in load_fixture(name)]


def load_chunks(name: str = "member_a_chunks.json") -> list[DocumentChunk]:
    """Load chunk fixtures, dropping the extraction script's annotations.

    ``extract_member_a.py`` records ``_truncated_from_chars`` on the one
    provision it had to shorten (12.647.010 characters in the real dataset).
    The contract sets ``extra="forbid"``, so the annotation is stripped here
    rather than weakening the contract.
    """
    return [
        DocumentChunk.model_validate(
            {key: value for key, value in row.items() if not key.startswith("_")}
        )
        for row in load_fixture(name)
    ]


def truncated_chunk_lengths(
    name: str = "member_a_chunks.json",
) -> dict[str, int]:
    """Original character counts of provisions the extractor shortened."""
    return {
        row["chunk_id"]: row["_truncated_from_chars"]
        for row in load_fixture(name)
        if "_truncated_from_chars" in row
    }


@dataclass
class RecordedCall:
    name: str
    kwargs: dict[str, Any]


def _trigrams(value: str) -> set[str]:
    padded = f"  {value.strip()} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def word_similarity(needle: str, haystack: str) -> float:
    """Approximate PostgreSQL's ``word_similarity(needle, haystack)``.

    Shared trigrams as a share of the needle's trigrams. PostgreSQL searches
    for the best-scoring extent of the haystack, so this is an upper bound
    rather than an exact reproduction, and it is used only to drive ordering
    and threshold behaviour in unit tests.

    The real function's agreement with this one is not assumed: that is what
    tests/integration/postgres/test_title_search.py is for. A unit test must
    never be the only thing standing behind a claim about SQL semantics.
    """
    left, right = _trigrams(needle), _trigrams(haystack)
    if not left:
        return 0.0
    return len(left & right) / len(left)


@dataclass
class FakeDocumentStore:
    """In-memory stand-in for :class:`PostgresDocumentStore`.

    Implements the same ordering guarantees as the real adapter, because
    several tests exist specifically to assert that ordering survives.
    """

    documents: list[DocumentMetadata] = field(default_factory=list)
    chunks: list[DocumentChunk] = field(default_factory=list)
    calls: list[RecordedCall] = field(default_factory=list)

    def _record(self, name: str, **kwargs: Any) -> None:
        self.calls.append(RecordedCall(name=name, kwargs=kwargs))

    @property
    def call_names(self) -> list[str]:
        return [call.name for call in self.calls]

    async def find_documents(
        self,
        *,
        so_ky_hieu: str | None = None,
        title: str | None = None,
        metadata_filters: dict[str, Any] | None = None,
        limit: int | None = None,
    ) -> list[DocumentMetadata]:
        self._record(
            "find_documents",
            so_ky_hieu=so_ky_hieu,
            title=title,
            metadata_filters=metadata_filters,
            limit=limit,
        )
        # Adapter thật từ chối khoá lạ qua queries.build(); fake này trước đây
        # nhận tất. Một fake dễ dãi hơn thực tế làm mọi unit test dựa vào nó
        # kiểm một thế giới rộng hơn thế giới chạy thật — và đúng nhánh lỗi
        # cần kiểm thì không bao giờ chạm tới được. Dùng chung hằng số với
        # adapter để hai bên không thể lệch nhau.
        for key in (metadata_filters or {}):
            if key not in ALLOWED_METADATA_COLUMNS:
                raise UnknownMetadataField(key, ALLOWED_METADATA_COLUMNS)

        results = list(self.documents)
        if so_ky_hieu is not None:
            # 587/11.337 so_ky_hieu trong CSDL mo dau bang dau nhay don do
            # xuat tu Excel. FIND_DOCUMENTS_BASE chuan hoa ca hai ve; fake
            # dung chung ham normalise_so_ky_hieu de khong the lech.
            needle_skh = normalise_so_ky_hieu(so_ky_hieu) or ""
            results = [
                d
                for d in results
                if (normalise_so_ky_hieu(d.so_ky_hieu) or "") == needle_skh
            ]
        if title is not None:
            needle = title.casefold()
            results = [
                d for d in results if d.title and needle in d.title.casefold()
            ]
        for key, value in (metadata_filters or {}).items():
            results = [d for d in results if getattr(d, key, None) == value]
        results.sort(
            key=lambda d: (d.ngay_ban_hanh is not None, d.ngay_ban_hanh),
            reverse=True,
        )
        # Adapter thật cắt theo limit; fake này trước đây trả hết. Giờ đã
        # có mã dựa vào "chạm trần nghĩa là bị cắt" để báo bão hoà, nên
        # một fake không cắt sẽ không bao giờ chạm trần và nhánh ấy không
        # bao giờ được kiểm.
        return results[: limit or len(results)]

    #: When True, the two widened title methods raise
    #: :class:`TitleSearchUnavailable`, reproducing a database on which
    #: migrations/001_title_search.sql has not been applied.
    title_search_migrated: bool = True

    async def find_documents_by_folded_title(
        self, title: str, *, limit: int | None = None
    ) -> list[DocumentMetadata]:
        self._record("find_documents_by_folded_title", title=title, limit=limit)
        if not self.title_search_migrated:
            raise TitleSearchUnavailable("vnlegal_fold() does not exist")
        needle = fold(title)
        results = [d for d in self.documents if d.title and needle in fold(d.title)]
        results.sort(
            key=lambda d: (d.ngay_ban_hanh is not None, d.ngay_ban_hanh), reverse=True
        )
        return results[: limit or len(results)]

    async def find_documents_by_title_similarity(
        self,
        title: str,
        *,
        min_similarity: float | None = None,
        limit: int | None = None,
    ) -> list[DocumentMetadata]:
        self._record(
            "find_documents_by_title_similarity",
            title=title,
            min_similarity=min_similarity,
            limit=limit,
        )
        if not self.title_search_migrated:
            raise TitleSearchUnavailable("vnlegal_fold() does not exist")
        threshold = clamp_similarity(min_similarity)
        scored = [
            (word_similarity(fold(title), fold(d.title)), d)
            for d in self.documents
            if d.title
        ]
        hits = [(s, d) for s, d in scored if s >= threshold]
        hits.sort(key=lambda pair: (-pair[0], pair[1].id))
        return [d for _, d in hits][: limit or len(hits)]

    async def get_documents_by_ids(
        self, document_ids: list[str]
    ) -> list[DocumentMetadata]:
        self._record("get_documents_by_ids", document_ids=list(document_ids))
        by_id = {d.id: d for d in self.documents}
        return [by_id[i] for i in document_ids if i in by_id]

    async def get_chunks_by_document(
        self,
        document_ids: list[str],
        *,
        hierarchy_path: Any = None,
        hierarchy: Any = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[DocumentChunk]:
        self._record(
            "get_chunks_by_document",
            document_ids=list(document_ids),
            hierarchy_path=hierarchy_path,
            hierarchy=hierarchy,
            limit=limit,
            offset=offset,
        )
        wanted = set(document_ids)
        results = [c for c in self.chunks if c.doc_id in wanted]
        end = None if limit is None else offset + limit
        return results[offset:end]

    async def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[DocumentChunk]:
        self._record("get_chunks_by_ids", chunk_ids=list(chunk_ids))
        by_id = {c.chunk_id: c for c in self.chunks}
        return [by_id[i] for i in chunk_ids if i in by_id]

    async def search_chunks_by_document_keyword(
        self,
        document_ids: list[str],
        *,
        keyword: str,
        title: str | None = None,
        include_title_fallback: bool = False,
        limit: int | None = None,
    ) -> list[DocumentChunk]:
        self._record(
            "search_chunks_by_document_keyword",
            document_ids=list(document_ids),
            keyword=keyword,
            title=title,
            include_title_fallback=include_title_fallback,
            limit=limit,
        )
        # Mirrors the real predicate: doc_id scope first, then containment.
        from vnlegalagent.infrastructure.postgres.keyword import keyword_variants

        variants = keyword_variants(
            keyword, title=title, include_title_fallback=include_title_fallback
        )
        if not variants:
            return []
        wanted = set(document_ids)
        folded = [v.casefold() for v in variants]
        results = [
            chunk
            for chunk in self.chunks
            if chunk.doc_id in wanted
            and any(v in chunk.content_text.casefold() for v in folded)
        ]
        return results if limit is None else results[:limit]


@dataclass
class FakeSemanticStore:
    """Return a fixed candidate list and record the filter it was given."""

    candidates: list[SemanticCandidate] = field(default_factory=list)
    calls: list[RecordedCall] = field(default_factory=list)

    async def search(
        self,
        query_vector,
        *,
        doc_ids: list[str] | None = None,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> SemanticCandidates:
        self.calls.append(
            RecordedCall(
                name="search",
                kwargs={
                    "dimensions": len(list(query_vector)),
                    "doc_ids": doc_ids,
                    "top_k": top_k,
                    "min_score": min_score,
                },
            )
        )
        matches = list(self.candidates)
        if doc_ids is not None:
            if not doc_ids:
                return SemanticCandidates(matches=[])
            wanted = set(doc_ids)
            matches = [m for m in matches if m.doc_id in wanted]
        if min_score is not None:
            matches = [m for m in matches if m.score >= min_score]
        return SemanticCandidates(matches=matches[:top_k])


@dataclass
class FakeEmbeddingProvider:
    """Emit a deterministic unit vector without loading a model."""

    dimensions: int = 1024
    calls: list[str] = field(default_factory=list)

    async def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        vector = [0.0] * self.dimensions
        vector[0] = 1.0
        return vector


__all__ = [
    "truncated_chunk_lengths",
    "FIXTURE_DIR",
    "FakeDocumentStore",
    "FakeEmbeddingProvider",
    "FakeSemanticStore",
    "RecordedCall",
    "load_chunks",
    "load_documents",
    "load_fixture",
]


# --- fake chat model -------------------------------------------------------

from langchain_core.callbacks import CallbackManagerForLLMRun  # noqa: E402
from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import AIMessage, BaseMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402


class ScriptedChatModel(BaseChatModel):
    """Emit a fixed sequence of tool calls, then a final message.

    Lets the agent tests run with no network and no model server while still
    exercising the real LangChain tool-calling path — including the case where
    the model asks for a tool that is not in its allow-list.
    """

    script: list[dict] = []
    calls: list[list[BaseMessage]] = []
    step: int = 0
    bound_tool_names: list[str] = []
    tool_choices: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        """Accept tools and ignore ``tool_choice``, exactly like ``ChatOllama``.

        ``create_agent`` asks for ``tool_choice="any"`` to force the structured
        output tool; Ollama cannot honour it, so neither does this fake. The
        requested value is recorded so tests can show it was asked for.
        """
        self.bound_tool_names = [
            getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))
            for tool in tools
        ]
        self.tool_choices.append(tool_choice)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs,
    ) -> ChatResult:
        self.calls.append(list(messages))
        index = self.step
        self.step += 1
        if index < len(self.script):
            entry = self.script[index]
            message = AIMessage(
                content=entry.get("content", ""),
                tool_calls=[
                    {
                        "name": call["name"],
                        "args": call.get("args", {}),
                        "id": call.get("id", f"call_{index}_{position}"),
                    }
                    for position, call in enumerate(entry.get("tool_calls", []))
                ],
            )
        else:
            message = AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=message)])


__all__ += ["ScriptedChatModel"]
