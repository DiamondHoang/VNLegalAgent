"""Mối nối giữa làn semantic và làn document — thành viên A.

Hai hàm ở đây là thứ phải gọi NGAY TRƯỚC bước chấm lại. Chúng không truy vấn
gì thêm ngoài những gì bước lấy nguyên văn đã nạp sẵn, nên gọi chúng gần như
miễn phí; bỏ chúng đi thì hệ vẫn chạy, chỉ là R@1 tụt từ 0,491 về khoảng
0,303 mà không có lỗi nào bật ra.

Trước đây hai hàm này nằm trong ``retrieval/cli.py``. Chúng được chuyển ra
đây vì chúng thuộc về HỢP ĐỒNG giữa hai làn, không phải chi tiết của giao
diện dòng lệnh: ``experiments/fullscale/verify_src.py`` và khâu tổng hợp câu
trả lời đều cần chúng, và không ai nên phải import từ một module CLI để lấy.

Xem ``docs/retrieval-handoff.md`` cho thứ tự gọi đầy đủ.
"""

from __future__ import annotations

from vnlegalagent.contracts import DocumentEvidence

from .parent_context import ClauseReader, parent_contexts


async def parent_context_map(
    evidence: DocumentEvidence, document_store: object
) -> dict[str, str]:
    """Ngữ cảnh khoản đầu của Điều cho những ứng viên quá ngắn.

    Kho nào không đọc được khoản anh em thì bỏ qua lặng lẽ — mất ngữ cảnh làm
    kết quả kém đi chứ không làm nó sai, nên đây không phải chỗ để ném lỗi.
    """
    if not isinstance(document_store, ClauseReader):
        return {}
    return await parent_contexts(evidence.document_chunks, document_store)


def doc_titles(evidence: DocumentEvidence) -> dict[str, str]:
    """``doc_id`` -> tên văn bản, lấy từ thứ bước PostgreSQL vừa trả về.

    Cross-encoder cần tên văn bản để phân biệt 125.640 chunk trùng nội dung
    nhau; lấy nó ở đây là miễn phí vì ``GET_CHUNKS_BY_IDS`` đã nạp sẵn danh
    sách văn bản đi kèm.
    """
    return {
        document.id: document.title
        for document in evidence.documents
        if document.title
    }


__all__ = ["doc_titles", "parent_context_map"]
