"""Legal Document Retrieval (hàm thuần trên DocumentStore) - T022."""

import pytest

from fakes import FakeDocumentStore, make_chunk, make_doc
from vnlegalagent.agents.legal_document_retrieval import retrieve_documents
from vnlegalagent.contracts.agents import DocumentRetrievalAction as A
from vnlegalagent.contracts.agents import DocumentRetrievalRequest


def _store() -> FakeDocumentStore:
    docs = [
        make_doc("1", "01/2020", "Bộ A"),
        make_doc("2", "01/2020", "Tỉnh B"),
        make_doc("3", "05/2021", "Bộ A"),
        make_doc("4", "09/2022", "Bộ A"),
    ]
    chunks = [
        make_chunk("c1", "3", "Thời hạn mười ngày"),
        make_chunk("c2", "3", "Thời hạn bảy ngày"),
        make_chunk("c3", "4", "Sửa mười ngày thành bảy ngày"),
    ]
    return FakeDocumentStore(docs, chunks)


async def test_find_unique_so_ky_hieu() -> None:
    res = await retrieve_documents(
        DocumentRetrievalRequest(action=A.FIND_DOCUMENTS, so_ky_hieu="05/2021"), _store()
    )
    assert [d.id for d in res.evidence.documents] == ["3"]
    assert not res.ambiguous and res.candidates == []


async def test_so_ky_hieu_is_normalized_but_not_rewritten_in_results() -> None:
    store = _store()
    res = await retrieve_documents(
        DocumentRetrievalRequest(action=A.FIND_DOCUMENTS, so_ky_hieu="  '05/2021 "), store
    )
    assert store.calls[0] == ("find_documents", {"so_ky_hieu": "05/2021", "title": None})
    assert res.evidence.documents[0].so_ky_hieu == "05/2021"


async def test_duplicate_so_ky_hieu_is_ambiguous_with_candidates() -> None:
    res = await retrieve_documents(
        DocumentRetrievalRequest(action=A.FIND_DOCUMENTS, so_ky_hieu="01/2020"), _store()
    )
    assert res.ambiguous
    assert {d.id for d in res.candidates} == {"1", "2"}  # cho needs_clarification, không chọn bừa


async def test_metadata_filter_disambiguates() -> None:
    res = await retrieve_documents(
        DocumentRetrievalRequest(
            action=A.FIND_DOCUMENTS,
            so_ky_hieu="01/2020",
            metadata_filters={"co_quan_ban_hanh": "Tỉnh B"},
        ),
        _store(),
    )
    assert [d.id for d in res.evidence.documents] == ["2"] and not res.ambiguous


async def test_find_with_no_match_is_valid_empty_not_error() -> None:
    res = await retrieve_documents(
        DocumentRetrievalRequest(action=A.FIND_DOCUMENTS, so_ky_hieu="999/9999"), _store()
    )
    assert res.evidence.documents == [] and res.evidence.document_chunks == [] and not res.ambiguous


async def test_get_documents_by_ids_reports_missing() -> None:
    res = await retrieve_documents(
        DocumentRetrievalRequest(action=A.GET_DOCUMENTS_BY_IDS, document_ids=["3", "nope"]),
        _store(),
    )
    assert [d.id for d in res.evidence.documents] == ["3"]
    assert res.missing_ids == ["nope"]
    assert res.evidence.document_chunks == []  # chỉ metadata


async def test_get_chunks_by_ids_keeps_order_and_hydrates_documents() -> None:
    res = await retrieve_documents(
        DocumentRetrievalRequest(action=A.GET_CHUNKS_BY_IDS, chunk_ids=["c3", "c1", "ghost"]),
        _store(),
    )
    assert [c.chunk_id for c in res.evidence.document_chunks] == ["c3", "c1"]
    assert {d.id for d in res.evidence.documents} == {"3", "4"}
    assert res.missing_ids == ["ghost"]


async def test_get_chunks_by_document() -> None:
    res = await retrieve_documents(
        DocumentRetrievalRequest(action=A.GET_CHUNKS_BY_DOCUMENT, document_ids=["3"]), _store()
    )
    assert [c.chunk_id for c in res.evidence.document_chunks] == ["c1", "c2"]
    assert [d.id for d in res.evidence.documents] == ["3"]


async def test_keyword_search_only_in_affecting_documents() -> None:
    res = await retrieve_documents(
        DocumentRetrievalRequest(
            action=A.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD, document_ids=["4"],
            affected_document_id="3", keyword="mười ngày",
        ),
        _store(),
    )  # fmt: skip
    assert [c.chunk_id for c in res.evidence.document_chunks] == [
        "c3"
    ]  # c1 thuộc văn bản 3, không phải nguồn tác động


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"action": A.GET_DOCUMENTS_BY_IDS, "document_ids": []},
        {"action": A.GET_CHUNKS_BY_IDS, "chunk_ids": []},
        {"action": A.GET_CHUNKS_BY_DOCUMENT, "document_ids": []},
        {"action": A.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD, "document_ids": ["4"], "keyword": "x"},
        {
            "action": A.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            "affected_document_id": "3",
            "keyword": "x",
        },
        {
            "action": A.SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD,
            "document_ids": ["4"],
            "affected_document_id": "3",
        },
        {"action": A.FIND_DOCUMENTS},
    ],
)
async def test_bad_parameters_are_value_errors_not_empty_results(
    request_kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        await retrieve_documents(DocumentRetrievalRequest(**request_kwargs), _store())  # type: ignore[arg-type]


def test_sanitize_metadata_filters_drops_invented_fields_and_non_scalars() -> None:
    from vnlegalagent.agents.legal_document_retrieval import (
        FILTERABLE_FIELDS,
        sanitize_metadata_filters,
    )
    from vnlegalagent.infrastructure.postgres.store import _FILTERABLE

    assert FILTERABLE_FIELDS == _FILTERABLE  # hai danh sách phải khớp
    got = sanitize_metadata_filters(
        {
            "co_quan_ban_hanh": "Chính phủ",
            "document_type": "Nghị định",
            "so_ky_hieu": ["1/2020"],
            "nganh": "",
        }
    )
    assert got == {"co_quan_ban_hanh": "Chính phủ"}
    assert sanitize_metadata_filters(None) == {}
