"""Điều phối nạp ba kho bằng kho giả (T019)."""

from typing import Any

from vnlegalagent.contracts.agents import DocumentChunk, DocumentMetadata, RelationshipType
from vnlegalagent.contracts.ids import qdrant_id_for
from vnlegalagent.datasets.corpus import load_corpus
from vnlegalagent.datasets.source import parse_metadata_row


class FakePg:
    def __init__(self) -> None:
        self.docs: list[DocumentMetadata] = []
        self.chunks: list[DocumentChunk] = []

    async def upsert_documents(self, docs: list[DocumentMetadata]) -> None:
        self.docs += docs

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        self.chunks += chunks


class FakeQdrant:
    def __init__(self) -> None:
        self.items: list[tuple[str, str, list[float], str]] = []

    async def upsert(self, items: list[tuple[str, str, list[float], str]]) -> None:
        self.items += items


class FakeGraph:
    def __init__(self) -> None:
        self.docs: list[DocumentMetadata] = []
        self.edges: list[tuple[str, RelationshipType, str]] = []

    async def upsert_documents(self, docs: list[DocumentMetadata]) -> None:
        self.docs += docs

    async def upsert_edges(self, edges: list[tuple[str, RelationshipType, str]]) -> None:
        self.edges += edges


def _doc(i: str) -> DocumentMetadata:
    return parse_metadata_row(
        {"id": i, "title": i, "so_ky_hieu": None, "ngay_ban_hanh": None, "loai_van_ban": None,
         "ngay_co_hieu_luc": None, "ngay_het_hieu_luc": None, "nganh": None, "linh_vuc": None,
         "co_quan_ban_hanh": None, "chuc_danh": None, "nguoi_ky": None, "pham_vi": None,
         "tinh_trang_hieu_luc": None}
    )  # fmt: skip


def _chunk(cid: str, did: str) -> tuple[DocumentChunk, list[float]]:
    c = DocumentChunk(
        id=0, qdrant_id=qdrant_id_for(cid), chunk_id=cid, doc_id=did, chunk_type=None,
        hierarchy_path={}, content_text="x",
    )  # fmt: skip
    return c, [1.0, 0.0]


async def test_load_writes_same_ids_to_all_three_stores_and_flags_relationships() -> None:
    pg, qd, gr = FakePg(), FakeQdrant(), FakeGraph()
    S = RelationshipType.SUA_DOI_BO_SUNG
    report = await load_corpus(
        docs=[_doc("A"), _doc("B"), _doc("C")],
        edges=[("B", S, "A")],
        chunks=iter([_chunk("A_0", "A"), _chunk("B_0", "B")]),
        pg=pg, qdrant=qd, graph=gr, batch_size=1,
    )  # fmt: skip
    assert [c.chunk_id for c in pg.chunks] == [i[0] for i in qd.items] == ["A_0", "B_0"]
    assert [d.id for d in gr.docs] == ["A", "B", "C"]
    flags: dict[str, Any] = {d.id: d.has_relationship for d in pg.docs}
    assert flags == {
        "A": True,
        "B": True,
        "C": False,
    }  # has_relationship = xuất hiện ở một đầu cạnh
    assert (report.documents, report.chunks, report.edges) == (3, 2, 1)


async def test_chunks_of_unselected_documents_are_dropped_and_counted() -> None:
    pg, qd, gr = FakePg(), FakeQdrant(), FakeGraph()
    report = await load_corpus(
        docs=[_doc("A")], edges=[], chunks=iter([_chunk("A_0", "A"), _chunk("Z_0", "Z")]),
        pg=pg, qdrant=qd, graph=gr,
    )  # fmt: skip
    assert [c.chunk_id for c in pg.chunks] == ["A_0"]
    assert report.skipped_chunks == 1


async def test_edges_with_endpoint_outside_selection_are_dropped_and_counted() -> None:
    pg, qd, gr = FakePg(), FakeQdrant(), FakeGraph()
    S = RelationshipType.SUA_DOI_BO_SUNG
    report = await load_corpus(
        docs=[_doc("A")], edges=[("B", S, "A")], chunks=iter([]), pg=pg, qdrant=qd, graph=gr
    )
    assert gr.edges == [] and report.skipped_edges == 1
