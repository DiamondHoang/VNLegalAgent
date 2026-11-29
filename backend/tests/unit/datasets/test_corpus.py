"""`corpus check`: chunk mồ côi, cạnh trỏ văn bản không có, lệch giữa ba kho (T019a)."""

from vnlegalagent.datasets.corpus import CorpusSnapshot, check_corpus


def _good() -> CorpusSnapshot:
    return CorpusSnapshot(
        document_ids={"d1", "d2"},
        chunks={"c1": "d1", "c2": "d1", "c3": "d2"},
        vector_chunk_ids={"c1", "c2", "c3"},
        graph_document_ids={"d1", "d2"},
        edges=[("d1", "AMENDS", "d2")],
    )


def test_consistent_corpus_has_no_issues() -> None:
    assert check_corpus(_good()).ok


def test_orphan_chunk_detected() -> None:
    snap = _good()
    snap.chunks["c9"] = "ghost"
    snap.vector_chunk_ids.add("c9")
    report = check_corpus(snap)
    assert not report.ok
    assert [i.code for i in report.issues] == ["orphan_chunk"]
    assert report.issues[0].ids == ["c9"]


def test_edge_to_missing_document_detected() -> None:
    snap = _good()
    snap.edges.append(("d1", "REPLACES", "nope"))
    report = check_corpus(snap)
    assert {i.code for i in report.issues} == {"dangling_edge"}


def test_store_mismatch_detected_both_directions() -> None:
    snap = _good()
    snap.vector_chunk_ids.discard("c2")  # thiếu trong Qdrant
    snap.vector_chunk_ids.add("c77")  # thừa trong Qdrant
    snap.graph_document_ids.discard("d2")  # thiếu trong Neo4j
    codes = {i.code for i in check_corpus(snap).issues}
    assert codes == {"missing_vector", "extra_vector", "missing_graph_node"}
