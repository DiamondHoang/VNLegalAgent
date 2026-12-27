"""Grounded Answer: LLM chỉ diễn đạt; trích dẫn phải trỏ tới đoạn có thật (SC-002) - T025."""

from datetime import date

from fakes import ScriptedLlm, make_chunk, make_doc
from vnlegalagent.agents.grounded_answer import AnswerDraft, DraftClaim, answer_question
from vnlegalagent.contracts.agents import (
    DocumentChangeResult,
    GroundedAnswerRequest,
    RetrievalContext,
    ScoredDocumentChunk,
    ValidityDecision,
)

AS_OF = date(2026, 11, 18)
TEXT = "Thời gian thử việc tối đa là 60 ngày đối với công việc có chức danh cần trình độ cao đẳng."


def _request(chunks: list[tuple[str, str, str]]) -> GroundedAnswerRequest:
    scored = [
        ScoredDocumentChunk(**make_chunk(cid, did, text).model_dump(), semantic_score=0.5)
        for cid, did, text in chunks
    ]
    docs = [make_doc(did) for did in {c[1] for c in chunks}]
    return GroundedAnswerRequest(
        query="Thử việc tối đa bao lâu?", as_of_date=AS_OF,
        retrieval_context=RetrievalContext(documents=docs, document_chunks=scored, relationship_trees=[]),
        document_changes=DocumentChangeResult(document_change_trees=[]),
        validity_decision=ValidityDecision(
            as_of_date=AS_OF, document_results=[], hierarchy_results=[], conflicts=[], missing_effective_dates=[]
        ),
    )  # fmt: skip


def _draft(*claims: DraftClaim, answer: str = "Tối đa 60 ngày.") -> AnswerDraft:
    return AnswerDraft(answer=answer, claims=list(claims))


async def test_supported_claim_gets_citation_with_real_doc_and_chunk() -> None:
    llm = ScriptedLlm(
        _draft(
            DraftClaim(
                claim_id="k1",
                claim="Thử việc tối đa 60 ngày",
                chunk_ids=["c1"],
                quote="tối đa là 60 ngày",
            )
        )
    )
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert out.answer == "Tối đa 60 ngày." and out.as_of_date == AS_OF
    (claim,) = out.supported_claims
    assert claim.source_chunk_ids == ["c1"] and claim.doc_ids == ["D1"]
    (cit,) = out.citations
    assert (cit.doc_id, cit.chunk_id, cit.quote) == ("D1", "c1", "tối đa là 60 ngày")
    assert out.rejected_claims == []


async def test_quote_match_ignores_case_and_whitespace_differences() -> None:
    llm = ScriptedLlm(
        _draft(
            DraftClaim(
                claim_id="k1", claim="x", chunk_ids=["c1"], quote="THỜI GIAN  thử việc\ntối đa"
            )
        )
    )
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert len(out.supported_claims) == 1


async def test_claim_citing_unknown_chunk_is_rejected() -> None:
    llm = ScriptedLlm(
        _draft(
            DraftClaim(claim_id="k1", claim="ok", chunk_ids=["c1"], quote="60 ngày"),
            DraftClaim(claim_id="k2", claim="bịa", chunk_ids=["zzz"], quote="60 ngày"),
        )
    )
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert [c.claim_id for c in out.supported_claims] == ["k1"]
    (rej,) = out.rejected_claims
    assert rej.claim_id == "k2" and "unknown_chunk" in rej.reason
    assert all(c.chunk_id != "zzz" for c in out.citations)


async def test_quote_not_in_chunk_is_rejected() -> None:
    llm = ScriptedLlm(
        _draft(
            DraftClaim(claim_id="k1", claim="ok", chunk_ids=["c1"], quote="60 ngày"),
            DraftClaim(claim_id="k2", claim="sai", chunk_ids=["c1"], quote="90 ngày liên tục"),
        )
    )
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert [r.reason for r in out.rejected_claims] == ["quote_not_found"]


async def test_claim_without_source_is_rejected() -> None:
    bad = _draft(DraftClaim(claim_id="k1", claim="không nguồn", chunk_ids=[], quote=""))
    llm = ScriptedLlm(bad, bad)  # bản nháp không dùng được được hỏi lại một lần
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert out.rejected_claims[0].reason == "no_source"


async def test_all_claims_rejected_means_no_answer_text() -> None:
    bad = _draft(DraftClaim(claim_id="k1", claim="bịa", chunk_ids=["zzz"], quote="x"))
    llm = ScriptedLlm(bad, bad)
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert out.answer is None and out.supported_claims == [] and out.citations == []


async def test_unusable_draft_is_asked_again_once_and_recovers() -> None:
    """Mô hình đôi khi sinh claim hỏng (không nguồn, văn bản méo): hỏi lại một lần cùng bối cảnh."""
    bad = _draft(DraftClaim(claim_id="k1", claim="Chậm nhất 1.1.1.1.1", chunk_ids=[], quote=""))
    good = _draft(
        DraftClaim(
            claim_id="k1", claim="Tối đa 60 ngày.", chunk_ids=["c1"], quote="tối đa là 60 ngày"
        )
    )
    llm = ScriptedLlm(bad, good)
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert len(llm.prompts) == 2 and len(out.supported_claims) == 1 and out.answer


async def test_retry_uses_a_shorter_prompt_because_temperature_is_zero() -> None:
    """Nhiệt độ 0: hỏi lại nguyên prompt ra cùng kết quả hỏng, nên lần hai phải gọn hơn."""
    long_text = TEXT + " " + "Quy định bổ sung. " * 2_000
    bad = _draft(DraftClaim(claim_id="k1", claim="x", chunk_ids=[], quote=""))
    llm = ScriptedLlm(bad, bad)
    await answer_question(_request([("c1", "D1", long_text)]), llm)
    assert len(llm.prompts) == 2 and len(llm.prompts[1]) < len(llm.prompts[0])


async def test_unusable_draft_is_not_retried_more_than_once() -> None:
    bad = _draft(DraftClaim(claim_id="k1", claim="x", chunk_ids=[], quote=""))
    llm = ScriptedLlm(bad, bad, bad)
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert len(llm.prompts) == 2 and out.answer is None


async def test_good_draft_is_not_retried() -> None:
    good = _draft(
        DraftClaim(
            claim_id="k1", claim="Tối đa 60 ngày.", chunk_ids=["c1"], quote="tối đa là 60 ngày"
        )
    )
    llm = ScriptedLlm(good)
    await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert len(llm.prompts) == 1


async def test_no_evidence_does_not_call_llm_and_returns_no_answer() -> None:
    llm = ScriptedLlm()
    out = await answer_question(_request([]), llm)
    assert out.answer is None and llm.prompts == []


async def test_prompt_contains_only_context_chunks_and_date() -> None:
    llm = ScriptedLlm(
        _draft(DraftClaim(claim_id="k1", claim="x", chunk_ids=["c1"], quote="60 ngày"))
    )
    await answer_question(_request([("c1", "D1", TEXT)]), llm)
    prompt = llm.prompts[0]
    assert "c1" in prompt and "60 ngày" in prompt and "2026-11-18" in prompt
    assert "Thử việc tối đa bao lâu?" in prompt


async def test_total_prompt_stays_within_the_token_ceiling_with_many_long_chunks() -> None:
    """Hồi quy: phần cố định của prompt cũng tính vào trần, không chỉ phần đoạn trích."""
    long_text = "Quy định rất dài về bồi thường, hỗ trợ và tái định cư. " * 40
    chunks = [(f"c{i}", "D1", long_text) for i in range(12)]
    llm = ScriptedLlm(
        _draft(), _draft()
    )  # bản nháp có câu trả lời mà không claim -> hỏi lại một lần
    await answer_question(_request(chunks), llm)
    # ước lượng của LLM client: len // 3 + 1 phải không vượt 2000 token
    assert len(llm.prompts[0]) // 3 + 1 <= 6000


async def test_quote_with_wrong_tail_is_repaired_to_its_verbatim_part() -> None:
    wrong_tail = (
        "Thời gian thử việc tối đa là 60 ngày đối với công việc, trừ trường hợp bịa đặt khác"
    )
    llm = ScriptedLlm(
        _draft(DraftClaim(claim_id="k1", claim="x", chunk_ids=["c1"], quote=wrong_tail))
    )
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert out.rejected_claims == []
    (cit,) = out.citations
    assert cit.quote == "Thời gian thử việc tối đa là 60 ngày đối với công việc"
    assert cit.quote in TEXT  # trích dẫn lưu lại luôn là nguyên văn trong nguồn


async def test_quote_with_mostly_fabricated_content_is_still_rejected() -> None:
    fabricated = (
        "Thử việc tối đa 90 ngày liên tục và không được gia hạn trong bất kỳ trường hợp nào"
    )
    bad = _draft(DraftClaim(claim_id="k1", claim="x", chunk_ids=["c1"], quote=fabricated))
    llm = ScriptedLlm(bad, bad)
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert [r.reason for r in out.rejected_claims] == ["quote_not_found"]
    assert out.citations == []


async def test_quote_that_is_a_system_label_is_not_repaired() -> None:
    bad = _draft(
        DraftClaim(claim_id="k1", claim="x", chunk_ids=["c1"], quote="HET_HIEU_LUC_TOAN_BO")
    )
    llm = ScriptedLlm(bad, bad)
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert [r.reason for r in out.rejected_claims] == ["quote_not_found"]


async def test_quote_redrawn_from_html_table_with_pipes_still_matches() -> None:
    table = "<table><tr><td>Vùng II</td><td>4.730.000</td><td>22.700</td></tr></table>"
    llm = ScriptedLlm(
        _draft(
            DraftClaim(
                claim_id="k1", claim="x", chunk_ids=["c1"], quote="Vùng II | 4.730.000 | 22.700"
            )
        )
    )
    out = await answer_question(_request([("c1", "D1", table)]), llm)
    assert len(out.supported_claims) == 1 and out.rejected_claims == []


def _raise_output_error(_prompt: str) -> AnswerDraft:
    from vnlegalagent.ports.llm import LlmOutputError

    raise LlmOutputError("đầu ra cụt")


async def test_truncated_output_is_retried_with_note_instead_of_failing_the_case() -> None:
    good = _draft(
        DraftClaim(
            claim_id="k1", claim="x", chunk_ids=["c1"], quote="Thời gian thử việc tối đa là 60 ngày"
        )
    )
    llm = ScriptedLlm(_raise_output_error, good)
    out = await answer_question(_request([("c1", "D1", TEXT)]), llm)
    assert out.answer is not None and len(llm.prompts) == 2
    assert "KHÔNG lặp lại" in llm.prompts[1]


async def test_claim_citing_document_id_or_bracketed_chunk_id_is_resolved() -> None:
    by_doc = _draft(
        DraftClaim(
            claim_id="k1", claim="x", chunk_ids=["D1"], quote="Thời gian thử việc tối đa là 60 ngày"
        )
    )
    bracketed = _draft(
        DraftClaim(
            claim_id="k1",
            claim="x",
            chunk_ids=["[c1]"],
            quote="Thời gian thử việc tối đa là 60 ngày",
        )
    )
    for draft in (by_doc, bracketed):
        out = await answer_question(_request([("c1", "D1", TEXT)]), ScriptedLlm(draft))
        assert out.rejected_claims == [] and out.citations[0].chunk_id == "c1"


def test_chunk_ids_given_as_a_string_are_split_into_a_list() -> None:
    assert DraftClaim(claim_id="k", claim="x", chunk_ids="[a_1, b_2]").chunk_ids == ["a_1", "b_2"]  # type: ignore[arg-type]


def _validity_request(query: str, status: str) -> GroundedAnswerRequest:
    from vnlegalagent.contracts.agents import DocumentValidityResult

    chunks = [
        ("a_000001_x", "a", "Luật mới quy định A."),
        ("b_000001_x", "b", "Luật cũ quy định B."),
    ]
    scored = [
        ScoredDocumentChunk(**make_chunk(c, d, t).model_dump(), semantic_score=0.5)
        for c, d, t in chunks
    ]
    docs = [make_doc("a", so="24/2026/QH16"), make_doc("b", so="143/2025/QH15")]
    return GroundedAnswerRequest(
        query=query, as_of_date=AS_OF,
        retrieval_context=RetrievalContext(documents=docs, document_chunks=scored, relationship_trees=[]),
        document_changes=DocumentChangeResult(document_change_trees=[]),
        validity_decision=ValidityDecision(
            as_of_date=AS_OF,
            document_results=[DocumentValidityResult(doc_id="a", status=status), DocumentValidityResult(doc_id="b", status="CON_HIEU_LUC")],
            hierarchy_results=[], conflicts=[], missing_effective_dates=[],
        ),
    )  # fmt: skip


def test_not_yet_effective_document_named_in_query_keeps_its_chunks() -> None:
    from vnlegalagent.agents.grounded_answer.answer import _in_force_chunks

    req = _validity_request("Luật số 24/2026/QH16 sửa đổi quy định nào?", "CHUA_CO_HIEU_LUC")
    assert {c.doc_id for c in _in_force_chunks(req)} == {"a", "b"}


def test_not_yet_effective_document_not_named_in_query_is_still_dropped() -> None:
    from vnlegalagent.agents.grounded_answer.answer import _in_force_chunks

    req = _validity_request("Thử việc tối đa bao lâu?", "CHUA_CO_HIEU_LUC")
    assert {c.doc_id for c in _in_force_chunks(req)} == {"b"}


def test_expired_document_named_in_query_is_still_dropped() -> None:
    from vnlegalagent.agents.grounded_answer.answer import _in_force_chunks

    req = _validity_request("Luật số 24/2026/QH16 sửa đổi quy định nào?", "HET_HIEU_LUC_TOAN_BO")
    assert {c.doc_id for c in _in_force_chunks(req)} == {"b"}


def _changes_request() -> GroundedAnswerRequest:
    from vnlegalagent.contracts.agents import (
        Change,
        ChangeNode,
        DocumentChangeTree,
        DocumentValidityResult,
    )

    chunks = [("a_000001_x", "a", "Quy định mới."), ("b_000001_x", "b", "Quy định cũ.")]
    scored = [
        ScoredDocumentChunk(**make_chunk(c, d, t).model_dump(), semantic_score=0.5)
        for c, d, t in chunks
    ]
    docs = [
        make_doc(
            "a",
            so="02/2026/NĐ-CP",
            ngay_ban_hanh=date(2026, 3, 1),
            ngay_co_hieu_luc=date(2026, 4, 15),
        ),
        make_doc(
            "b",
            so="01/2025/NĐ-CP",
            ngay_ban_hanh=date(2025, 1, 1),
            ngay_co_hieu_luc=date(2025, 2, 1),
        ),
    ]
    node = ChangeNode(
        document_id="a", relationship="SUA_DOI_BO_SUNG", name="SUA_DOI_BO_SUNG", category="LEGAL_EFFECT",
        changes_document=True, affected_by=[],
        changes=[Change(action="SUA_DOI_BO_SUNG", target_hierarchy_path={"điều": {"nhãn": "Điều 12", "khoản": {"nhãn": "Khoản 2"}}},
                        old_text=None, new_text=None, source_chunk_ids=["a_000001_x"])],
    )  # fmt: skip
    info = ChangeNode(
        document_id="c", relationship="CAN_CU", name="CAN_CU", category="INFORMATIONAL",
        changes_document=False, affected_by=[], changes=[],
    )  # fmt: skip
    return GroundedAnswerRequest(
        query="NĐ 01/2025 bị văn bản nào sửa đổi?", as_of_date=AS_OF,
        retrieval_context=RetrievalContext(documents=docs, document_chunks=scored, relationship_trees=[]),
        document_changes=DocumentChangeResult(document_change_trees=[DocumentChangeTree(document_id="b", affected_by=[node, info])]),
        validity_decision=ValidityDecision(
            as_of_date=AS_OF,
            document_results=[DocumentValidityResult(doc_id="a", status="CON_HIEU_LUC"), DocumentValidityResult(doc_id="b", status="HET_HIEU_LUC_MOT_PHAN")],
            hierarchy_results=[], conflicts=[], missing_effective_dates=[],
        ),
    )  # fmt: skip


def test_doc_info_lists_effective_date_separately_from_issue_date_and_status() -> None:
    from vnlegalagent.agents.grounded_answer.answer import _render_doc_info

    text = _render_doc_info(_changes_request())
    assert "02/2026/NĐ-CP: ban hành 01/03/2026; CÓ HIỆU LỰC TỪ 15/04/2026; còn hiệu lực" in text
    assert "01/2025/NĐ-CP" in text and "hết hiệu lực một phần" in text


def test_changes_block_lists_actor_action_target_and_effective_date_but_skips_informational() -> (
    None
):
    from vnlegalagent.agents.grounded_answer.answer import _render_changes

    text = _render_changes(_changes_request())
    assert (
        text
        == "- 02/2026/NĐ-CP (có hiệu lực từ 15/04/2026) sửa đổi, bổ sung 01/2025/NĐ-CP: Điều 12 > Khoản 2"
    )


def test_changes_block_says_none_found_without_trees() -> None:
    from vnlegalagent.agents.grounded_answer.answer import _render_changes

    req = _request([("c1", "d1", TEXT)])
    assert _render_changes(req) == "không tìm thấy văn bản tác động"


async def test_prompt_contains_doc_info_and_changes_blocks() -> None:
    req = _changes_request()
    llm = ScriptedLlm(
        _draft(DraftClaim(claim_id="1", claim="x", chunk_ids=["a_000001_x"], quote="Quy định mới."))
    )
    await answer_question(req, llm)
    prompt = llm.prompts[0]
    assert "CÓ HIỆU LỰC TỪ 15/04/2026" in prompt and "sửa đổi, bổ sung 01/2025/NĐ-CP" in prompt


async def _cite(ref: str, quote: str):
    request = _request([("c1", "D1", TEXT), ("c2", "D2", "Nội dung khác.")])
    for d in request.retrieval_context.documents:
        d.so_ky_hieu = {"D1": "10/2025/NĐ-CP", "D2": "20/2025/NĐ-CP"}[d.id]
    claim = DraftClaim(claim_id="k1", claim="x", chunk_ids=[ref], quote=quote)
    return await answer_question(request, ScriptedLlm(_draft(claim), _draft(claim)))


async def test_source_written_as_document_number_is_resolved_when_quote_is_there() -> None:
    for ref in ("10/2025/NĐ-CP", "id D1; vị trí: Điều 8 > Khoản 5"):
        out = await _cite(ref, "tối đa là 60 ngày")
        assert [c.chunk_id for c in out.citations] == ["c1"]


async def test_source_written_as_document_number_is_rejected_without_the_quote() -> None:
    out = await _cite("20/2025/NĐ-CP", "tối đa là 60 ngày")
    assert out.answer is None and out.citations == []


async def test_quote_without_diacritics_is_replaced_by_source_text() -> None:
    out = await _cite("c1", "Thoi gian thu viec toi da la 60 ngay doi voi cong viec")
    assert out.citations[0].quote == "Thời gian thử việc tối đa là 60 ngày đối với công việc"
