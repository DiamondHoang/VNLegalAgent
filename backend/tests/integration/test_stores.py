"""Ba kho thật (viết trước T012-T014; phải thất bại trước khi có adapter) - T020."""

from __future__ import annotations

from datetime import UTC, date, datetime
from uuid import uuid4

import pytest
from neo4j import AsyncGraphDatabase
from qdrant_client import AsyncQdrantClient

from vnlegalagent.contracts.agents import DocumentChunk, DocumentMetadata, RelationshipType
from vnlegalagent.contracts.ids import qdrant_id_for
from vnlegalagent.contracts.runs import RunSummary
from vnlegalagent.contracts.trace import RunStarted
from vnlegalagent.infrastructure.neo4j import Neo4jStore
from vnlegalagent.infrastructure.postgres import PostgresStore, create_pool, migrate
from vnlegalagent.infrastructure.qdrant import QdrantStore

pytestmark = pytest.mark.integration

SUA = RelationshipType.SUA_DOI_BO_SUNG
REF = RelationshipType.DAN_CHIEU
REPLACE = RelationshipType.THAY_THE


def _doc(doc_id: str, so: str | None = None, agency: str | None = None) -> DocumentMetadata:
    return DocumentMetadata(
        id=doc_id,
        title=f"Văn bản {doc_id}",
        so_ky_hieu=so,
        ngay_ban_hanh=date(2020, 1, 1),
        loai_van_ban="Nghị định",
        ngay_co_hieu_luc=date(2020, 2, 1),
        ngay_het_hieu_luc=None,
        nganh=None,
        linh_vuc="Lao động",
        co_quan_ban_hanh=agency,
        chuc_danh=None,
        nguoi_ky=None,
        pham_vi="Trung ương",
        tinh_trang_hieu_luc="Còn hiệu lực",
        has_relationship=False,
    )


def _chunk(chunk_id: str, doc_id: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        id=0,
        qdrant_id=qdrant_id_for(chunk_id),
        chunk_id=chunk_id,
        doc_id=doc_id,
        chunk_type="dieu",
        hierarchy_path={"dieu": "1"},
        content_text=text,
    )


# ------------------------------------------------------------------ PostgreSQL
@pytest.fixture
async def pg(postgres_dsn: str):  # type: ignore[no-untyped-def]
    pool = await create_pool(postgres_dsn)
    await migrate(pool)
    async with pool.acquire() as conn:
        await conn.execute("TRUNCATE documents, document_chunks, query_runs, trace_events")
    yield PostgresStore(pool)
    await pool.close()


async def test_pg_duplicate_so_ky_hieu_returns_all_candidates(pg: PostgresStore) -> None:
    await pg.upsert_documents([_doc("1", "01/2020", "Bộ A"), _doc("2", "01/2020", "Tỉnh B")])
    assert {d.id for d in await pg.find_documents(so_ky_hieu="01/2020")} == {"1", "2"}
    only = await pg.find_documents(
        so_ky_hieu="01/2020", metadata_filters={"co_quan_ban_hanh": "Tỉnh B"}
    )
    assert [d.id for d in only] == ["2"]


async def test_pg_metadata_filter_rejects_unknown_field(pg: PostgresStore) -> None:
    with pytest.raises(ValueError):
        await pg.find_documents(metadata_filters={"id; DROP TABLE documents": "x"})


async def test_pg_chunks_keep_requested_order_and_keyword(pg: PostgresStore) -> None:
    await pg.upsert_documents([_doc("1")])
    await pg.upsert_chunks([_chunk("c1", "1", "mười ngày"), _chunk("c2", "1", "bảy ngày")])
    assert [c.chunk_id for c in await pg.get_chunks_by_ids(["c2", "c1"])] == ["c2", "c1"]
    assert [c.chunk_id for c in await pg.search_chunks_by_keyword("1", "bảy")] == ["c2"]
    assert len(await pg.get_chunks_by_document("1")) == 2


async def test_pg_upsert_is_idempotent(pg: PostgresStore) -> None:
    await pg.upsert_documents([_doc("1")])
    await pg.upsert_documents([_doc("1")])
    assert len(await pg.get_documents_by_ids(["1"])) == 1


async def test_pg_run_store_roundtrip_and_event_order(pg: PostgresStore) -> None:
    run_id = uuid4()
    now = datetime.now(UTC)
    await pg.save_run(
        RunSummary(
            run_id=run_id,
            query="q",
            as_of_date=date(2026, 1, 1),
            date_source="user",
            status="running",
            created_at=now,
        )
    )
    for seq in (3, 1, 2):
        await pg.append_event(
            RunStarted(
                seq=seq,
                run_id=run_id,
                ts=now,
                query="q",
                as_of_date=date(2026, 1, 1),
                date_source="user",
                limits={},
            )
        )
    assert [e.seq for e in await pg.list_events(run_id, after_seq=1)] == [2, 3]
    run = await pg.get_run(run_id)
    assert run is not None and run.status == "running"
    assert [r.run_id for r in await pg.list_runs(limit=10)] == [run_id]


# ------------------------------------------------------------------ Qdrant
async def test_qdrant_dense_sparse_and_doc_filter(qdrant_url: str) -> None:
    store = QdrantStore(AsyncQdrantClient(url=qdrant_url), collection=f"t_{uuid4().hex[:8]}", dim=4)
    await store.ensure_collection()
    await store.upsert(
        [
            ("c1", "d1", [1, 0, 0, 0], "thời hạn mười ngày làm việc"),
            ("c2", "d2", [0, 1, 0, 0], "mức phạt vi phạm hành chính"),
        ]
    )
    dense = await store.dense_search([1, 0, 0, 0], doc_ids=None, limit=5)
    assert dense[0].chunk_id == "c1" and dense[0].rank == 1
    assert dense[0].qdrant_id == qdrant_id_for("c1")
    sparse = await store.sparse_search("phạt hành chính", doc_ids=None, limit=5)
    assert sparse[0].chunk_id == "c2"
    scoped = await store.dense_search([1, 0, 0, 0], doc_ids=["d2"], limit=5)
    assert {c.doc_id for c in scoped} == {"d2"}


# ------------------------------------------------------------------ Neo4j
@pytest.fixture
async def graph(neo4j_conn: tuple[str, str, str]):  # type: ignore[no-untyped-def]
    uri, user, pw = neo4j_conn
    driver = AsyncGraphDatabase.driver(uri, auth=(user, pw))
    store = Neo4jStore(driver)
    await store.ensure_schema()
    await store.clear()
    await store.upsert_documents([_doc(x, f"{x}/2020") for x in "ABCD"])
    yield store
    await driver.close()


async def test_neo4j_chain_direction_and_depth(graph: Neo4jStore) -> None:
    await graph.upsert_edges([("B", SUA, "A"), ("C", SUA, "B")])  # C sửa B, B sửa A
    (tree,) = await graph.get_relationship_trees(["A"], list(RelationshipType), 5)
    assert tree.document_id == "A"
    (b,) = tree.affected_by
    assert b.document_id == "B" and b.changes_document and b.category == "LEGAL_EFFECT"
    assert [n.document_id for n in b.affected_by] == ["C"]
    (shallow,) = await graph.get_relationship_trees(["A"], list(RelationshipType), 1)
    assert shallow.affected_by[0].affected_by == []


async def test_neo4j_type_filter_cycle_and_parallel_edges(graph: Neo4jStore) -> None:
    await graph.upsert_edges([("B", SUA, "A"), ("D", REF, "A"), ("A", SUA, "B")])  # vòng A<->B
    (only_ref,) = await graph.get_relationship_trees(["A"], [REF], 5)
    assert [n.document_id for n in only_ref.affected_by] == ["D"]
    assert only_ref.affected_by[0].category == "INFORMATIONAL"
    (cyc,) = await graph.get_relationship_trees(["A"], [SUA], 5)
    assert [n.document_id for n in cyc.affected_by] == ["B"]
    assert cyc.affected_by[0].affected_by == []  # không quay lại A
    await graph.upsert_edges([("B", REPLACE, "A")])
    (par,) = await graph.get_relationship_trees(["A"], [SUA, REPLACE], 1)
    assert sorted(n.relationship for n in par.affected_by) == sorted([SUA, REPLACE])


async def test_neo4j_unknown_document_gives_empty_tree(graph: Neo4jStore) -> None:
    (tree,) = await graph.get_relationship_trees(["ZZZ"], list(RelationshipType), 5)
    assert tree.document_id == "ZZZ" and tree.affected_by == []


# ------------------------------------------------------------------ nạp + kiểm tra nhất quán
async def test_load_then_check_on_real_stores(
    postgres_dsn: str, qdrant_url: str, neo4j_conn: tuple[str, str, str]
) -> None:
    from vnlegalagent.datasets.corpus import check_corpus, load_corpus, snapshot_from_stores

    pool = await create_pool(postgres_dsn)
    await migrate(pool)
    async with pool.acquire() as conn:
        await conn.execute("TRUNCATE documents, document_chunks")
    pg = PostgresStore(pool)
    qd = QdrantStore(AsyncQdrantClient(url=qdrant_url), collection=f"c_{uuid4().hex[:8]}", dim=4)
    await qd.ensure_collection()
    uri, user, pw = neo4j_conn
    driver = AsyncGraphDatabase.driver(uri, auth=(user, pw))
    gr = Neo4jStore(driver)
    await gr.ensure_schema()
    await gr.clear()

    chunks = [(_chunk("c1", "A", "x"), [1.0, 0, 0, 0]), (_chunk("c2", "B", "y"), [0, 1.0, 0, 0])]
    report = await load_corpus(
        docs=[_doc("A"), _doc("B")], edges=[("B", SUA, "A")], chunks=iter(chunks),
        pg=pg, qdrant=qd, graph=gr,
    )  # fmt: skip
    assert (report.documents, report.chunks, report.edges) == (2, 2, 1)
    assert check_corpus(await snapshot_from_stores(pg, qd, gr)).ok

    async with pool.acquire() as conn:  # làm lệch cố ý: chunk mồ côi ở Postgres
        await conn.execute(
            "INSERT INTO document_chunks (qdrant_id, chunk_id, doc_id, content_text)"
            " VALUES ($1::uuid, 'orphan', 'ghost', 'z')", qdrant_id_for("orphan"),
        )  # fmt: skip
    codes = {i.code for i in check_corpus(await snapshot_from_stores(pg, qd, gr)).issues}
    assert {"orphan_chunk", "missing_vector"} <= codes
    await driver.close()
    await pool.close()


async def test_pg_run_detail_and_tool_payload_roundtrip(pg: PostgresStore) -> None:
    from vnlegalagent.contracts.agents import GroundedLegalAnswer
    from vnlegalagent.contracts.runs import Diagnostic, RunDetail

    run_id = uuid4()
    now = datetime.now(UTC)
    detail = RunDetail(
        run_id=run_id,
        query="q",
        as_of_date=date(2026, 1, 1),
        date_source="user",
        status="succeeded",
        created_at=now,
        finished_at=now,
        duration_ms=12,
        limits={"max_documents": 50},
        answer=GroundedLegalAnswer(
            answer="a",
            as_of_date=date(2026, 1, 1),
            supported_claims=[],
            citations=[],
            rejected_claims=[],
        ),
        confidence="low",
        diagnostics=[Diagnostic(code="c", stage="s", detail="d", blocking=False)],
    )
    await pg.save_detail(detail)
    got = await pg.get_detail(run_id)
    assert got is not None
    assert got.answer is not None and got.answer.answer == "a" and got.confidence == "low"
    assert got.limits == {"max_documents": 50} and got.duration_ms == 12
    assert got.diagnostics[0].code == "c"
    assert (await pg.get_run(run_id)).status == "succeeded"  # type: ignore[union-attr]

    await pg.save_tool_payload(run_id, "call-1", {"args": {"a": 1}, "result": {"records": 2}})
    assert await pg.get_tool_payload(run_id, "call-1") == {
        "args": {"a": 1},
        "result": {"records": 2},
    }
    assert await pg.get_tool_payload(run_id, "call-9") is None


async def test_neo4j_full_traversal_cycle_weak_and_diamond(graph: Neo4jStore) -> None:
    # (nguồn, loại, đích) = nguồn tác động lên đích. A là gốc; C quay lại tác động lên A (vòng);
    # D chỉ dẫn chiếu A nhưng E sửa D (đi tiếp qua cạnh yếu); F sửa cả B và C (hình thoi).
    await graph.upsert_edges(
        [
            ("B", SUA, "A"),
            ("C", SUA, "B"),
            ("A", SUA, "C"),
            ("D", REF, "A"),
            ("E", SUA, "D"),
            ("F", SUA, "B"),
            ("F", SUA, "C"),
        ]
    )
    (t,) = await graph.get_relationship_trees(["A"], list(RelationshipType), 5, full_traversal=True)
    top = {n.document_id: n for n in t.affected_by}
    assert set(top) == {"B", "D"}
    assert {n.document_id for n in top["D"].affected_by} == {"E"}  # đi tiếp qua cạnh yếu D->A
    assert {n.document_id for n in top["B"].affected_by} == {"C", "F"}
    c = next(n for n in top["B"].affected_by if n.document_id == "C")
    assert {n.document_id for n in c.affected_by} == {
        "A",
        "F",
    }  # cạnh quay về gốc và cạnh thứ hai của hình thoi vẫn có mặt
    assert all(
        n.affected_by == [] for n in c.affected_by
    )  # lần xuất hiện lặp là lá, không lặp vô hạn
    (legacy,) = await graph.get_relationship_trees(["A"], list(RelationshipType), 5)
    assert all(
        n.document_id != "A" for n in legacy.affected_by[0].affected_by
    )  # mặc định giữ hành vi cũ
