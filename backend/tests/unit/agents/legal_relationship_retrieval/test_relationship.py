"""Legal Relationship Retrieval: giới hạn độ sâu/số văn bản, vòng, cạnh song song - T028a."""

from fakes import FakeRelationshipStore
from vnlegalagent.agents.legal_relationship_retrieval import retrieve_relationships
from vnlegalagent.contracts.agents import (
    RelationshipNode,
    RelationshipRetrievalRequest,
    RelationshipTree,
    RelationshipType,
)

SUA, THAY, REF = (
    RelationshipType.SUA_DOI_BO_SUNG,
    RelationshipType.THAY_THE,
    RelationshipType.DAN_CHIEU,
)


def node(
    doc: str, rel: RelationshipType = SUA, children: list[RelationshipNode] | None = None
) -> RelationshipNode:
    return RelationshipNode(
        document_id=doc,
        relationship=rel,
        name=rel.value,
        changes_document=rel != REF,
        category="INFORMATIONAL" if rel == REF else "LEGAL_EFFECT",
        affected_by=children or [],
    )  # type: ignore[arg-type]


def count(nodes: list[RelationshipNode]) -> int:
    return sum(1 + count(n.affected_by) for n in nodes)


async def test_depth_is_clamped_to_configured_limit_and_default_types_are_all_15() -> None:
    store = FakeRelationshipStore({})
    await retrieve_relationships(
        RelationshipRetrievalRequest(document_ids=["A"], max_depth=50), store,
        max_depth_limit=5, max_documents=100,
    )  # fmt: skip
    ids, types, depth = store.calls[0]
    assert ids == ["A"] and depth == 5 and set(types) == set(RelationshipType) and len(types) == 15


async def test_requested_types_are_passed_through() -> None:
    store = FakeRelationshipStore({})
    await retrieve_relationships(
        RelationshipRetrievalRequest(document_ids=["A"], relationship_types=[SUA], max_depth=2), store,
        max_depth_limit=5, max_documents=100,
    )  # fmt: skip
    assert store.calls[0][1:] == ([SUA], 2)


async def test_document_without_edges_returns_root_with_empty_children() -> None:
    res = await retrieve_relationships(
        RelationshipRetrievalRequest(document_ids=["Z"]), FakeRelationshipStore({}),
        max_depth_limit=5, max_documents=100,
    )  # fmt: skip
    (tree,) = res.relationships.documents
    assert tree.document_id == "Z" and tree.affected_by == [] and not res.truncated


async def test_cycle_recorded_but_finite_and_does_not_hang() -> None:
    # A <- B <- A (vòng): ghi nhận cạnh vòng nhưng không mở rộng lặp
    tree = RelationshipTree(document_id="A", affected_by=[node("B", SUA, [node("A", SUA)])])
    res = await retrieve_relationships(
        RelationshipRetrievalRequest(document_ids=["A"]), FakeRelationshipStore({"A": tree}),
        max_depth_limit=5, max_documents=100,
    )  # fmt: skip
    assert count(res.relationships.documents[0].affected_by) == 2 and not res.truncated


async def test_parallel_edges_are_not_merged() -> None:
    tree = RelationshipTree(document_id="A", affected_by=[node("B", SUA), node("B", THAY)])
    res = await retrieve_relationships(
        RelationshipRetrievalRequest(document_ids=["A"]), FakeRelationshipStore({"A": tree}),
        max_depth_limit=5, max_documents=100,
    )  # fmt: skip
    kids = res.relationships.documents[0].affected_by
    assert [(k.document_id, k.relationship) for k in kids] == [("B", SUA), ("B", THAY)]


async def test_document_budget_truncates_breadth_first_and_flags_it() -> None:
    tree = RelationshipTree(
        document_id="A",
        affected_by=[
            node("B", SUA, [node("B1"), node("B2")]),
            node("C", SUA, [node("C1")]),
            node("D"),
        ],
    )
    res = await retrieve_relationships(
        RelationshipRetrievalRequest(document_ids=["A"]), FakeRelationshipStore({"A": tree}),
        max_depth_limit=5, max_documents=4,
    )  # fmt: skip
    assert res.truncated
    kept = res.relationships.documents[0].affected_by
    assert count(kept) == 4
    assert [k.document_id for k in kept] == ["B", "C", "D"]  # theo bề rộng: cấp 1 giữ trước
    assert any("cắt" in d.detail.lower() or "truncat" in d.detail.lower() for d in res.diagnostics)


async def test_budget_is_shared_across_roots() -> None:
    trees = {
        "A": RelationshipTree(document_id="A", affected_by=[node("B"), node("C")]),
        "X": RelationshipTree(document_id="X", affected_by=[node("Y"), node("Z")]),
    }
    res = await retrieve_relationships(
        RelationshipRetrievalRequest(document_ids=["A", "X"]), FakeRelationshipStore(trees),
        max_depth_limit=5, max_documents=3,
    )  # fmt: skip
    total = sum(count(t.affected_by) for t in res.relationships.documents)
    assert total == 3 and res.truncated


async def test_default_has_no_document_cap_across_roots() -> None:
    trees = {
        root: RelationshipTree(
            document_id=root, affected_by=[node(f"{root}-{i}") for i in range(80)]
        )
        for root in ("A", "X")
    }
    result = await retrieve_relationships(
        RelationshipRetrievalRequest(document_ids=["A", "X"]),
        FakeRelationshipStore(trees),
        max_depth_limit=3,
        full_traversal=True,
    )
    assert sum(count(t.affected_by) for t in result.relationships.documents) == 160
    assert not result.truncated
    assert not any(d.code == "relationship_truncated" for d in result.diagnostics)
