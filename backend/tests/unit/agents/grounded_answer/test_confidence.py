"""Mức chắc chắn do mã xác định (FR-009) - dùng chung cho US1 và US2."""

from datetime import date

from vnlegalagent.agents.grounded_answer.confidence import compute_confidence
from vnlegalagent.contracts.agents import (
    DocumentValidityResult,
    GroundedLegalAnswer,
    MissingEffectiveDate,
    RejectedClaim,
    ValidityConflict,
    ValidityDecision,
    ValidityStatus,
)

D = date(2026, 1, 1)


def _answer(text: str | None = "ok", rejected: int = 0) -> GroundedLegalAnswer:
    rej = [
        RejectedClaim(
            claim_id=f"r{i}", claim="x", reason="unknown_chunk", doc_ids=[], source_chunk_ids=[]
        )
        for i in range(rejected)
    ]
    return GroundedLegalAnswer(
        answer=text, as_of_date=D, supported_claims=[], citations=[], rejected_claims=rej
    )


def _validity(*statuses: ValidityStatus, conflicts: int = 0, missing: int = 0) -> ValidityDecision:
    return ValidityDecision(
        as_of_date=D,
        document_results=[
            DocumentValidityResult(doc_id=f"d{i}", status=s) for i, s in enumerate(statuses)
        ],
        hierarchy_results=[],
        conflicts=[
            ValidityConflict(doc_id="d", hierarchy_path=None, source_chunk_ids=[], reason="x")
        ]
        * conflicts,
        missing_effective_dates=[
            MissingEffectiveDate(doc_id="d", source_chunk_ids=[], missing_fields=["x"], reason="x")
        ]
        * missing,
    )


def test_no_answer_text_has_no_confidence() -> None:
    assert compute_confidence(_answer(None), _validity(ValidityStatus.CON_HIEU_LUC)) is None


def test_high_when_validity_determined_and_all_claims_sourced() -> None:
    assert compute_confidence(_answer(), _validity(ValidityStatus.CON_HIEU_LUC)) == "high"
    assert compute_confidence(_answer(), _validity(ValidityStatus.HET_HIEU_LUC_TOAN_BO)) == "high"


def test_medium_when_temporary_validity_or_some_claims_rejected() -> None:
    assert compute_confidence(_answer(), _validity(ValidityStatus.TAM_NGUNG_HIEU_LUC)) == "medium"
    assert (
        compute_confidence(_answer(), _validity(ValidityStatus.HET_HIEU_LUC_MOT_PHAN)) == "medium"
    )
    assert (
        compute_confidence(_answer(rejected=1), _validity(ValidityStatus.CON_HIEU_LUC)) == "medium"
    )


def test_low_when_undetermined_conflicting_or_not_evaluated() -> None:
    assert compute_confidence(_answer(), _validity(ValidityStatus.KHONG_XAC_DINH)) == "low"
    assert (
        compute_confidence(_answer(), _validity(ValidityStatus.CON_HIEU_LUC, conflicts=1)) == "low"
    )
    assert compute_confidence(_answer(), _validity(ValidityStatus.CON_HIEU_LUC, missing=1)) == "low"
    assert compute_confidence(_answer(), _validity()) == "low"  # chưa đánh giá hiệu lực


def test_low_beats_medium() -> None:
    assert (
        compute_confidence(_answer(rejected=1), _validity(ValidityStatus.KHONG_XAC_DINH)) == "low"
    )


def test_partially_lapsed_document_with_determined_provisions_stays_high() -> None:
    from vnlegalagent.contracts.agents import HierarchyValidityResult

    validity = ValidityDecision(
        as_of_date=D,
        document_results=[DocumentValidityResult(doc_id="A", status=ValidityStatus.HET_HIEU_LUC_MOT_PHAN)],
        hierarchy_results=[
            HierarchyValidityResult(
                doc_id="A", hierarchy_path={}, status=ValidityStatus.CON_HIEU_LUC, effective_text="x",
                valid_from=D, valid_to=None, applied_source_chunk_ids=[],
            )
        ],
        conflicts=[], missing_effective_dates=[],
    )  # fmt: skip
    assert compute_confidence(_answer(), validity) == "high"
    undecided = validity.model_copy(update={"hierarchy_results": []})
    assert compute_confidence(_answer(), undecided) == "medium"


def test_legal_effect_edge_without_verified_change_forces_low() -> None:
    """Có cạnh sửa đổi nhưng chưa trích xuất/kiểm chứng được thay đổi: hiệu lực chưa xác định."""
    ok = _validity(ValidityStatus.CON_HIEU_LUC)
    assert compute_confidence(_answer(), ok, unverified_legal_edges=0) == "high"
    assert compute_confidence(_answer(), ok, unverified_legal_edges=1) == "low"
    assert compute_confidence(_answer(None), ok, unverified_legal_edges=1) is None
