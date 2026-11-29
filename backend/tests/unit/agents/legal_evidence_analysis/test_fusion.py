"""Evidence Fusion (mã xác định): nối ID, loại trùng, kiểm nguồn, ghi xung đột - T024."""

from fakes import cand, make_chunk, make_doc
from vnlegalagent.agents.legal_evidence_analysis.fusion import fuse_evidence
from vnlegalagent.contracts.agents import (
    DocumentEvidence,
    EvidenceFusionRequest,
    LegalRelationships,
    RelationshipNode,
    RelationshipTree,
    RelationshipType,
    SemanticCandidates,
)


def _rel(doc: str, child: str) -> LegalRelationships:
    node = RelationshipNode(
        document_id=child,
        relationship=RelationshipType.SUA_DOI_BO_SUNG,
        name="Sửa đổi, bổ sung",
        category="LEGAL_EFFECT",
        changes_document=True,
        affected_by=[],
    )  # type: ignore[arg-type]
    return LegalRelationships(documents=[RelationshipTree(document_id=doc, affected_by=[node])])


def test_documents_and_chunks_are_deduplicated_in_first_seen_order() -> None:
    ev1 = DocumentEvidence(documents=[make_doc("A")], document_chunks=[make_chunk("c1", "A", "x")])
    ev2 = DocumentEvidence(
        documents=[make_doc("A"), make_doc("B")],
        document_chunks=[make_chunk("c1", "A", "x"), make_chunk("c2", "B", "y")],
    )
    res = fuse_evidence(EvidenceFusionRequest(document_evidence=[ev1, ev2]))
    assert [d.id for d in res.context.documents] == ["A", "B"]
    assert [c.chunk_id for c in res.context.document_chunks] == ["c1", "c2"]
    assert res.diagnostics == []


def test_semantic_score_is_attached_by_chunk_id_keeping_best_and_none_otherwise() -> None:
    ev = DocumentEvidence(
        documents=[make_doc("A")],
        document_chunks=[make_chunk("c1", "A", "x"), make_chunk("c2", "A", "y")],
    )
    sem = [
        SemanticCandidates(matches=[cand("c1", "A", 1, 0.6)]),
        SemanticCandidates(matches=[cand("c1", "A", 1, 0.8)]),
    ]
    res = fuse_evidence(EvidenceFusionRequest(document_evidence=[ev], semantic_candidates=sem))
    scores = {c.chunk_id: c.semantic_score for c in res.context.document_chunks}
    assert scores == {"c1": 0.8, "c2": None}


def test_candidate_without_official_chunk_is_a_missing_pointer_not_evidence() -> None:
    ev = DocumentEvidence(documents=[make_doc("A")], document_chunks=[make_chunk("c1", "A", "x")])
    sem = [SemanticCandidates(matches=[cand("ghost", "A", 1, 0.9)])]
    res = fuse_evidence(EvidenceFusionRequest(document_evidence=[ev], semantic_candidates=sem))
    assert [c.chunk_id for c in res.context.document_chunks] == ["c1"]
    (diag,) = res.diagnostics
    assert diag.code == "missing_pointer" and diag.source_ids == ["ghost"] and not diag.blocking


def test_chunk_whose_document_has_no_metadata_is_flagged() -> None:
    ev = DocumentEvidence(documents=[], document_chunks=[make_chunk("c1", "A", "x")])
    res = fuse_evidence(EvidenceFusionRequest(document_evidence=[ev]))
    assert [c.chunk_id for c in res.context.document_chunks] == ["c1"]
    assert [d.code for d in res.diagnostics] == ["missing_document"]


def test_same_id_with_different_content_is_a_conflict_and_first_is_kept() -> None:
    a = DocumentEvidence(
        documents=[make_doc("A")], document_chunks=[make_chunk("c1", "A", "mười ngày")]
    )
    b = DocumentEvidence(
        documents=[make_doc("A")], document_chunks=[make_chunk("c1", "A", "bảy ngày")]
    )
    res = fuse_evidence(EvidenceFusionRequest(document_evidence=[a, b]))
    assert [c.content_text for c in res.context.document_chunks] == [
        "mười ngày"
    ]  # không chọn theo "mới nhất"
    assert [d.code for d in res.diagnostics] == ["content_conflict"]
    assert res.diagnostics[0].source_ids == ["c1"]


def test_same_document_id_with_different_metadata_is_a_conflict() -> None:
    a = DocumentEvidence(documents=[make_doc("A", title="Tiêu đề 1")], document_chunks=[])
    b = DocumentEvidence(documents=[make_doc("A", title="Tiêu đề 2")], document_chunks=[])
    res = fuse_evidence(EvidenceFusionRequest(document_evidence=[a, b]))
    assert [d.title for d in res.context.documents] == ["Tiêu đề 1"]
    assert [d.code for d in res.diagnostics] == ["metadata_conflict"]


def test_relationship_trees_merge_by_root_and_dedupe_identical() -> None:
    res = fuse_evidence(
        EvidenceFusionRequest(legal_relationships=[_rel("A", "B"), _rel("A", "B"), _rel("X", "Y")])
    )
    assert [t.document_id for t in res.context.relationship_trees] == ["A", "X"]
    assert [n.document_id for n in res.context.relationship_trees[0].affected_by] == ["B"]


def test_empty_request_gives_empty_context() -> None:
    res = fuse_evidence(EvidenceFusionRequest())
    assert (
        res.context.documents == [] and res.context.document_chunks == [] and res.diagnostics == []
    )
