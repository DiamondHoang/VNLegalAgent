"""Change Extraction: LLM chỉ trích xuất; mã dựng cây, kiểm nguồn, không quyết hiệu lực (T036)."""

from __future__ import annotations

from typing import Any

from fakes import ScriptedLlm, make_chunk, make_doc
from vnlegalagent.agents.legal_evidence_analysis import (
    ExtractedChange,
    ExtractedChanges,
    analyze_evidence,
)
from vnlegalagent.contracts.agents import (
    ChangeAction,
    RelationshipNode,
    RelationshipTree,
    RelationshipType,
    RetrievalContext,
    ScoredDocumentChunk,
)

A_TEXT = "Thời hạn xử lý hồ sơ là 10 ngày làm việc."
B_TEXT = "Thay khoản 1 Điều 5 của A bằng: Thời hạn xử lý hồ sơ là 7 ngày làm việc."
A_PATH = {"điều": {"nhãn": "Điều 5", "khoản": {"nhãn": "Khoản 1"}}}


def _scored(
    cid: str, did: str, text: str, path: dict[str, Any] | None = None
) -> ScoredDocumentChunk:
    return ScoredDocumentChunk(**make_chunk(cid, did, text, path).model_dump(), semantic_score=None)


def _node(
    doc: str, rel: RelationshipType, children: list[RelationshipNode] | None = None
) -> RelationshipNode:
    legal = rel not in (RelationshipType.DAN_CHIEU, RelationshipType.CAN_CU)
    return RelationshipNode(
        document_id=doc, relationship=rel, name=rel.value,
        category="LEGAL_EFFECT" if legal else "INFORMATIONAL", changes_document=legal,
        affected_by=children or [],
    )  # type: ignore[arg-type]  # fmt: skip


def _context(trees: list[RelationshipTree], chunks: list[ScoredDocumentChunk]) -> RetrievalContext:
    docs = [
        make_doc(d) for d in sorted({c.doc_id for c in chunks} | {t.document_id for t in trees})
    ]
    return RetrievalContext(documents=docs, document_chunks=chunks, relationship_trees=trees)


def _change(**kw: Any) -> ExtractedChange:
    base: dict[str, Any] = {
        "source_doc_id": "B", "target_doc_id": "A", "action": ChangeAction.SUA_DOI_BO_SUNG,
        "target_hierarchy_path": A_PATH, "old_text": A_TEXT,
        "new_text": "Thời hạn xử lý hồ sơ là 7 ngày làm việc.", "source_chunk_ids": ["cA", "cB"],
    }  # fmt: skip
    return ExtractedChange(**(base | kw))


SUA = RelationshipType.SUA_DOI_BO_SUNG
TREES = [RelationshipTree(document_id="A", affected_by=[_node("B", SUA)])]
CHUNKS = [_scored("cA", "A", A_TEXT, A_PATH), _scored("cB", "B", B_TEXT)]


async def test_valid_change_is_kept_with_tree_skeleton_and_sources() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[_change()]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    (tree,) = out.changes.document_change_trees
    (b,) = tree.affected_by
    assert tree.document_id == "A" and b.document_id == "B" and b.changes_document
    (change,) = b.changes
    assert change.action == ChangeAction.SUA_DOI_BO_SUNG and change.source_chunk_ids == ["cA", "cB"]
    assert change.old_text == A_TEXT and out.diagnostics == []


async def test_node_without_extracted_change_is_kept_with_empty_changes() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    (b,) = out.changes.document_change_trees[0].affected_by
    assert b.document_id == "B" and b.changes == []


async def test_informational_nodes_are_never_sent_to_llm_and_get_no_changes() -> None:
    trees = [
        RelationshipTree(document_id="A", affected_by=[_node("D", RelationshipType.DAN_CHIEU)])
    ]
    llm = ScriptedLlm()
    out = await analyze_evidence(
        _context(trees, [_scored("cA", "A", A_TEXT), _scored("cD", "D", "Dẫn chiếu A")]), llm
    )
    assert llm.prompts == []  # không có cạnh hiệu lực pháp lý nào để hỏi
    (d,) = out.changes.document_change_trees[0].affected_by
    assert d.changes == [] and d.category.value == "INFORMATIONAL"


async def test_llm_change_for_informational_edge_is_dropped() -> None:
    trees = [
        RelationshipTree(
            document_id="A", affected_by=[_node("B", SUA), _node("D", RelationshipType.DAN_CHIEU)]
        )
    ]
    chunks = CHUNKS + [_scored("cD", "D", "Dẫn chiếu A")]
    llm = ScriptedLlm(
        ExtractedChanges(
            changes=[
                _change(source_doc_id="D", source_chunk_ids=["cD"], new_text=None, old_text=None)
            ]
        )
    )
    out = await analyze_evidence(_context(trees, chunks), llm)
    d = next(n for n in out.changes.document_change_trees[0].affected_by if n.document_id == "D")
    assert d.changes == [] and [x.code for x in out.diagnostics] == ["unknown_pair"]


async def test_hallucinated_pair_is_dropped_with_diagnostic() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(source_doc_id="Z", target_doc_id="Y")]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    assert out.changes.document_change_trees[0].affected_by[0].changes == []
    assert [d.code for d in out.diagnostics] == ["unknown_pair"]


async def test_swapped_pair_is_repaired_when_it_matches_a_single_known_pair() -> None:
    """LLM đảo chiều B->A thành A->B: sửa lại, các kiểm tra bám nguồn vẫn áp dụng."""
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(source_doc_id="A", target_doc_id="B")]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    (b,) = out.changes.document_change_trees[0].affected_by
    assert len(b.changes) == 1 and out.diagnostics == []


async def test_pair_ids_with_case_and_spacing_noise_are_repaired() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(source_doc_id=" b ", target_doc_id="a")]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    (b,) = out.changes.document_change_trees[0].affected_by
    assert len(b.changes) == 1 and out.diagnostics == []


async def test_swapped_pair_with_wrong_action_is_not_repaired() -> None:
    llm = ScriptedLlm(
        ExtractedChanges(
            changes=[_change(source_doc_id="A", target_doc_id="B", action=ChangeAction.BAI_BO)]
        )
    )
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    assert out.changes.document_change_trees[0].affected_by[0].changes == []
    assert [d.code for d in out.diagnostics] == ["unknown_pair"]


LONG_TREES = [RelationshipTree(document_id="185254", affected_by=[_node("186426", SUA)])]
LONG_CHUNKS = [
    _scored("185254_000001", "185254", A_TEXT, A_PATH),
    _scored("186426_000001", "186426", B_TEXT),
]


async def _run_long(**kw: Any) -> list[Any]:
    base: dict[str, Any] = {
        "source_chunk_ids": ["185254_000001", "186426_000001"],
        "source_doc_id": "186426",
        "target_doc_id": "185254",
    }
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(**(base | kw))]))
    out = await analyze_evidence(_context(LONG_TREES, LONG_CHUNKS), llm)
    return [out.changes.document_change_trees[0].affected_by[0].changes, out.diagnostics]  # fmt: skip


async def test_chunk_id_given_as_document_id_is_resolved() -> None:
    changes, diags = await _run_long(source_doc_id="186426_000001")
    assert len(changes) == 1 and diags == []


async def test_document_id_with_typo_or_noise_is_resolved() -> None:
    for src, tgt in [("186426", "15254"), ("186426", "Article 185254"), ("18646", "185254")]:
        changes, diags = await _run_long(source_doc_id=src, target_doc_id=tgt)
        assert len(changes) == 1 and diags == [], (src, tgt)


async def test_placeholder_on_one_side_is_completed_from_the_single_matching_pair() -> None:
    changes, diags = await _run_long(target_doc_id="target_doc_id_placeholder")
    assert len(changes) == 1 and diags == []


async def test_both_sides_unrecognisable_is_still_dropped() -> None:
    changes, diags = await _run_long(source_doc_id="???", target_doc_id="id_not_found_in_text")
    assert changes == [] and [d.code for d in diags] == ["unknown_pair"]


async def test_action_must_match_relationship_type() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(action=ChangeAction.BAI_BO)]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    assert out.changes.document_change_trees[0].affected_by[0].changes == []
    assert [d.code for d in out.diagnostics] == ["action_mismatch"]


async def test_unknown_source_chunk_is_dropped() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(source_chunk_ids=["cB", "ghost"])]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    assert out.changes.document_change_trees[0].affected_by[0].changes == []
    assert [d.code for d in out.diagnostics] == ["unknown_chunk"]


async def test_source_chunks_must_include_one_from_the_amending_document() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(source_chunk_ids=["cA"])]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    assert out.changes.document_change_trees[0].affected_by[0].changes == []
    assert [d.code for d in out.diagnostics] == ["source_not_in_amending_document"]


async def test_text_not_found_in_cited_sources_is_dropped_but_change_is_kept() -> None:
    """Văn bản bịa không bao giờ vào kết quả, nhưng cặp/hành động/vị trí hợp lệ thì thay đổi vẫn được giữ."""
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(new_text="Thời hạn là 99 ngày.")]))
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    (change,) = out.changes.document_change_trees[0].affected_by[0].changes
    assert change.new_text is None  # phần bịa bị bỏ
    assert change.old_text == A_TEXT  # old_text điền lại từ điều khoản thật của văn bản bị sửa
    assert [d.code for d in out.diagnostics] == ["text_dropped"]


async def test_repeal_without_texts_is_valid() -> None:
    trees = [RelationshipTree(document_id="A", affected_by=[_node("B", RelationshipType.BAI_BO)])]
    llm = ScriptedLlm(
        ExtractedChanges(
            changes=[
                _change(
                    action=ChangeAction.BAI_BO,
                    old_text=None,
                    new_text=None,
                    source_chunk_ids=["cB"],
                )
            ]
        )
    )
    out = await analyze_evidence(_context(trees, CHUNKS), llm)
    (change,) = out.changes.document_change_trees[0].affected_by[0].changes
    assert change.action == ChangeAction.BAI_BO and change.new_text is None


async def test_source_document_without_chunks_is_reported_and_llm_not_called() -> None:
    llm = ScriptedLlm()
    out = await analyze_evidence(_context(TREES, [_scored("cA", "A", A_TEXT)]), llm)
    assert llm.prompts == []
    assert out.changes.document_change_trees[0].affected_by[0].changes == []
    assert [d.code for d in out.diagnostics] == ["source_not_hydrated"]


async def test_nested_tree_is_preserved_and_pairs_use_parent_as_target() -> None:
    trees = [RelationshipTree(document_id="A", affected_by=[_node("B", SUA, [_node("C", SUA)])])]
    chunks = CHUNKS + [
        _scored(
            "cC",
            "C",
            "Trong khoản 1 Điều 1 của B, thay cụm từ 7 ngày làm việc bằng 5 ngày làm việc",
        )
    ]
    c_change = _change(source_doc_id="C", target_doc_id="B", old_text="7 ngày làm việc", new_text="5 ngày làm việc",
                       target_hierarchy_path=None, source_chunk_ids=["cB", "cC"])  # fmt: skip
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(), c_change]))
    out = await analyze_evidence(_context(trees, chunks), llm)
    b = out.changes.document_change_trees[0].affected_by[0]
    assert [c.new_text for c in b.changes] == ["Thời hạn xử lý hồ sơ là 7 ngày làm việc."]
    (c,) = b.affected_by
    assert c.document_id == "C" and c.changes[0].new_text == "5 ngày làm việc"


async def test_prompt_lists_only_pairs_and_chunks_from_context() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[]))
    await analyze_evidence(_context(TREES, CHUNKS), llm)
    prompt = llm.prompts[0]
    assert "cA" in prompt and "cB" in prompt and "Thay khoản 1 Điều 5" in prompt
    assert (
        "B" in prompt and "A" in prompt and "ngày áp dụng" not in prompt.lower()
    )  # LLM không quyết hiệu lực


async def test_prompt_includes_every_chunk_without_truncation() -> None:
    """Không cắt ngữ cảnh: mọi đoạn (kể cả đoạn rất dài) đều vào prompt nguyên vẹn."""
    chunks = [
        _scored("cA", "A", "x" * 20_000),
        _scored("cB", "B", B_TEXT),
        _scored("cC", "B", "y" * 20_000),
    ]
    llm = ScriptedLlm(ExtractedChanges(changes=[]))
    out = await analyze_evidence(_context(TREES, chunks), llm)
    assert len(llm.prompts) == 1
    assert (
        "x" * 20_000 in llm.prompts[0]
        and "y" * 20_000 in llm.prompts[0]
        and B_TEXT in llm.prompts[0]
    )
    assert not any(d.code == "context_truncated" for d in out.diagnostics)


async def test_explicit_repeal_list_expands_to_each_article() -> None:
    trees = [RelationshipTree(document_id="A", affected_by=[_node("B", RelationshipType.BAI_BO)])]
    chunks = [_scored("cB", "B", "Bãi bỏ Điều 3, Điều 4 và Điều 5 của A.")]
    llm = ScriptedLlm(
        ExtractedChanges(
            changes=[
                _change(
                    action=ChangeAction.BAI_BO,
                    source_chunk_ids=["cB"],
                    old_text=None,
                    new_text=None,
                )
            ]
        )
    )
    result = await analyze_evidence(_context(trees, chunks), llm)
    changes = result.changes.document_change_trees[0].affected_by[0].changes
    assert [c.target_hierarchy_path for c in changes] == [
        {"điều": {"nhãn": f"Điều {number}"}} for number in (3, 4, 5)
    ]


async def test_unparsable_llm_output_degrades_to_no_changes() -> None:
    """Đầu ra LLM sai schema (ValueError) không làm hỏng cả lượt: ghi diagnostic, không có thay đổi."""

    def boom(_: str) -> ExtractedChanges:
        raise ValueError("đầu ra không khớp schema")

    llm = ScriptedLlm(boom)
    out = await analyze_evidence(_context(TREES, CHUNKS), llm)
    assert any(d.code == "extraction_unparsable" for d in out.diagnostics)
    assert all(not n.changes for t in out.changes.document_change_trees for n in t.affected_by)


def test_truncated_trailing_item_is_dropped_but_complete_items_are_kept() -> None:
    parsed = ExtractedChanges.model_validate(
        {
            "changes": [
                {"source_doc_id": "B", "target_doc_id": "A", "action": "SUA_DOI_BO_SUNG"},
                {"source_doc_id": "187601"},  # phần tử cụt do LLM bỏ dở
            ]
        }
    )
    assert [c.source_doc_id for c in parsed.changes] == ["B"]


async def test_evidence_chunk_comes_first_and_preamble_is_not_evidence() -> None:
    """Đoạn căn cứ ban hành không được chiếm chỗ đoạn có hành động sửa đổi thật."""
    chunks = [
        _scored("cB0", "B", "Căn cứ Luật số 1/2020 được sửa đổi, bổ sung bởi Luật số 2/2021;"),
        _scored("cB1", "B", "Luật này quy định về phạm vi điều chỉnh."),
        _scored("cB2", "B", "Bãi bỏ khoản 2 Điều 3 của văn bản A."),
        _scored("cA", "A", A_TEXT),
    ]
    llm = ScriptedLlm(ExtractedChanges(changes=[]))
    await analyze_evidence(
        _context([RelationshipTree(document_id="A", affected_by=[_node("B", SUA)])], chunks), llm
    )
    prompt = llm.prompts[0]
    assert prompt.index("[cB2]") < prompt.index("[cB0]") < prompt.index("[cA]")


async def test_pair_without_evidence_is_not_asked_when_another_pair_has_evidence() -> None:
    trees = [RelationshipTree(document_id="A", affected_by=[_node("B", SUA), _node("C", SUA)])]
    chunks = [
        _scored("cB", "B", B_TEXT),
        _scored("cC", "C", "Quy định chung về tổ chức."),
        _scored("cA", "A", A_TEXT),
    ]
    llm = ScriptedLlm(ExtractedChanges(changes=[]))
    out = await analyze_evidence(_context(trees, chunks), llm)
    assert "- B -> A" in llm.prompts[0] and "- C -> A" not in llm.prompts[0]
    assert any(d.code == "pair_without_evidence" for d in out.diagnostics)


async def test_outgoing_node_means_parent_acts_on_node() -> None:
    """Nút `outgoing` (cạnh đi từ gốc ra): văn bản cha tác động lên nút, nên cặp là (cha -> nút)."""
    trees = [
        RelationshipTree(
            document_id="A",
            affected_by=[_node("B", SUA).model_copy(update={"direction": "outgoing"})],
        )
    ]
    llm = ScriptedLlm(
        ExtractedChanges(
            changes=[
                _change(
                    source_doc_id="A",
                    target_doc_id="B",
                    source_chunk_ids=["cA"],
                    new_text=None,
                    old_text=None,
                )
            ]
        )
    )
    # Văn bản tác động (A) phải có đoạn nêu hành động thay đổi, nếu không thay đổi bị loại (chỉ dẫn chiếu).
    chunks = [
        _scored("cA", "A", "Sửa đổi khoản 1 Điều 5 của văn bản B như sau: 7 ngày làm việc."),
        CHUNKS[1],
    ]
    out = await analyze_evidence(_context(trees, chunks), llm)
    assert "- A -> B" in llm.prompts[0]
    (change,) = out.changes.document_change_trees[0].affected_by[0].changes
    assert change.action == ChangeAction.SUA_DOI_BO_SUNG


async def test_missing_old_text_is_hydrated_from_unique_target_provision() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(old_text=None, source_chunk_ids=["cB"])]))
    result = await analyze_evidence(_context(TREES, CHUNKS), llm)
    change = result.changes.document_change_trees[0].affected_by[0].changes[0]
    assert change.old_text == A_TEXT
    assert change.source_chunk_ids == ["cB", "cA"]


async def test_new_text_duplicated_as_old_is_replaced_with_actual_target_text() -> None:
    new = "Thời hạn xử lý hồ sơ là 7 ngày làm việc."
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(old_text=new, source_chunk_ids=["cB"])]))
    result = await analyze_evidence(_context(TREES, CHUNKS), llm)
    change = result.changes.document_change_trees[0].affected_by[0].changes[0]
    assert change.old_text == A_TEXT and change.new_text == new


def test_only_a_unique_explicit_substitution_supplies_old_and_new() -> None:
    from vnlegalagent.agents.legal_evidence_analysis.source_spans import substitution_text

    chunk = _scored("new", "B", "Thay cụm từ “15 ngày” bằng cụm từ “20 ngày” tại khoản 2 Điều 7.")
    assert substitution_text(chunk) == ("15 ngày", "20 ngày")
    multiple = chunk.model_copy(
        update={"content_text": chunk.content_text + " Thay từ “A” bằng từ “B”."}
    )
    assert substitution_text(multiple) is None


async def test_ambiguous_target_chunks_are_not_used_to_guess_old_text() -> None:
    chunks = CHUNKS + [_scored("cA2", "A", "An alternative version.", A_PATH)]
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(old_text=None, source_chunk_ids=["cB"])]))
    result = await analyze_evidence(_context(TREES, chunks), llm)
    change = result.changes.document_change_trees[0].affected_by[0].changes[0]
    assert change.old_text is None and change.source_chunk_ids == ["cB"]


async def test_new_text_cannot_be_copied_from_target_only() -> None:
    llm = ScriptedLlm(ExtractedChanges(changes=[_change(new_text=A_TEXT)]))
    result = await analyze_evidence(_context(TREES, CHUNKS), llm)
    (change,) = result.changes.document_change_trees[0].affected_by[0].changes
    assert (
        change.new_text is None
    )  # new_text chỉ lấy từ văn bản tác động, không sao chép từ văn bản bị sửa
    assert any(d.code == "text_dropped" for d in result.diagnostics)


def test_amendment_heading_and_prefix_beat_citations_in_new_text() -> None:
    from vnlegalagent.agents.legal_evidence_analysis.source_spans import (
        directive_path,
        replacement_text,
    )

    chunk = _scored(
        "new",
        "B",
        "Sửa đổi điểm c khoản 1 như sau:\n“c) Áp dụng Điều 9 Nghị định 12/2020/NĐ-CP.”",
        {"điều": {"nhãn": "Điều 4", "tiêu_đề": "Sửa đổi, bổ sung Điều 3 của văn bản A"}},
    )
    assert directive_path(chunk) == {
        "điều": {"nhãn": "Điều 3", "khoản": {"nhãn": "Khoản 1", "điểm": {"nhãn": "Điểm c"}}}
    }
    assert replacement_text(chunk) == "c) Áp dụng Điều 9 Nghị định 12/2020/NĐ-CP."


def test_multi_provision_directive_is_not_collapsed_into_one_guessed_path() -> None:
    from vnlegalagent.agents.legal_evidence_analysis.source_spans import directive_path

    assert directive_path(_scored("new", "B", "Bãi bỏ Điều 3 và Điều 4 của A.")) is None


def test_article_heading_does_not_erase_compatible_specific_location() -> None:
    from vnlegalagent.agents.legal_evidence_analysis.analyze import _complete_from_sources

    chunk = _scored(
        "cB",
        "B",
        "Nội dung của khoản sửa đổi.",
        {"điều": {"nhãn": "Điều 1", "tiêu_đề": "Sửa đổi Điều 5 của văn bản A"}},
    )
    completed = _complete_from_sources(_change(source_chunk_ids=["cB"]), {"cB": chunk})
    assert completed.target_hierarchy_path == A_PATH


async def test_prompt_includes_original_hierarchy_and_preserves_chunk_id() -> None:
    chunk = _scored("new", "B", "x" * 8000 + B_TEXT + "y" * 8000, A_PATH)
    llm = ScriptedLlm(ExtractedChanges())
    await analyze_evidence(_context(TREES, [chunk]), llm)
    assert "[new]" in llm.prompts[0] and "hierarchy=" in llm.prompts[0]
    assert "Điều 5" in llm.prompts[0] and B_TEXT in llm.prompts[0]


def test_explicit_substitution_uses_location_after_quoted_payload() -> None:
    from vnlegalagent.agents.legal_evidence_analysis.source_spans import directive_path

    chunk = _scored("new", "B", "Thay cụm từ “Điều 4” bằng cụm từ “Điều 9” tại khoản 2 Điều 7.")
    assert directive_path(chunk) == {"điều": {"nhãn": "Điều 7", "khoản": {"nhãn": "Khoản 2"}}}


async def test_explicit_replacement_preserves_opening_words_missing_from_model_excerpt() -> None:
    full = "1. Thời hạn xử lý hồ sơ là 7 ngày làm việc."
    source = _scored("cB", "B", f"Sửa đổi khoản 1 Điều 5 như sau:\n“{full}”")
    llm = ScriptedLlm(
        ExtractedChanges(changes=[_change(new_text=full[3:], source_chunk_ids=["cB"])])
    )
    result = await analyze_evidence(_context(TREES, [CHUNKS[0], source]), llm)
    (change,) = result.changes.document_change_trees[0].affected_by[0].changes
    assert change.new_text == full
