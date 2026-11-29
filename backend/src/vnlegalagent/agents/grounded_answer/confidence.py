"""Mức chắc chắn high|medium|low do mã xác định, không do LLM gán (FR-009)."""

from vnlegalagent.contracts.agents import GroundedLegalAnswer, ValidityDecision, ValidityStatus
from vnlegalagent.contracts.runs import Confidence

_DETERMINED = {
    ValidityStatus.CON_HIEU_LUC,
    ValidityStatus.HET_HIEU_LUC_TOAN_BO,
    ValidityStatus.CHUA_CO_HIEU_LUC,
}
_TEMPORARY = {ValidityStatus.TAM_NGUNG_HIEU_LUC, ValidityStatus.HET_HIEU_LUC_MOT_PHAN}


def compute_confidence(
    answer: GroundedLegalAnswer,
    validity: ValidityDecision,
    *,
    unverified_legal_edges: int = 0,
) -> Confidence | None:
    if answer.answer is None:
        return None  # không có câu trả lời thì không có mức chắc chắn
    by_doc: dict[str, list[ValidityStatus]] = {}
    for h in validity.hierarchy_results:
        by_doc.setdefault(h.doc_id, []).append(h.status)
    statuses = [s for ss in by_doc.values() for s in ss]
    for r in validity.document_results:
        decided = by_doc.get(r.doc_id)
        # Văn bản bị sửa một phần mà các đơn vị bị sửa đều đã xác định rõ thì không kéo mức xuống.
        if (
            r.status == ValidityStatus.HET_HIEU_LUC_MOT_PHAN
            and decided
            and all(s in _DETERMINED for s in decided)
        ):
            continue
        statuses.append(r.status)
    if (
        unverified_legal_edges > 0  # có cạnh hiệu lực pháp lý mà chưa kiểm chứng được thay đổi
        or not statuses
        or validity.conflicts
        or validity.missing_effective_dates
        or any(s not in _DETERMINED | _TEMPORARY for s in statuses)
    ):
        return "low"  # hiệu lực chưa xác định, xung đột hoặc chưa được đánh giá
    if any(s in _TEMPORARY for s in statuses) or answer.rejected_claims:
        return "medium"
    return "high"
