"""Port cho tìm kiếm theo TỪ — kênh thứ hai bên cạnh vector.

Vì sao cần kênh này, nói bằng số: BM25 dựng trên **tên văn bản + nội dung**
đưa trần lấy được@200 từ 0,775 lên 0,904. Cũng BM25 ấy nhưng **chỉ nội dung**
cho 0,782 — đúng bằng dense thuần. Nghĩa là lợi ích không đến từ "thêm một
kênh từ vựng", nó đến từ việc **tên văn bản lần đầu tiên có mặt trong một
khâu quyết định thứ hạng**; vector thì không mang tên văn bản.

Port trả về ``SemanticCandidates`` — cùng kiểu với kênh vector, vì cả hai
đều là *con trỏ có thứ hạng*, không phải bằng chứng. Khác biệt duy nhất:
ứng viên của kênh này có ``qdrant_id`` rỗng, vì kho từ vựng không biết gì về
Qdrant.
"""

from typing import Protocol, runtime_checkable

from vnlegalagent.contracts import SemanticCandidates


@runtime_checkable
class LexicalStore(Protocol):
    """Xếp hạng điều khoản theo khớp chữ, không trả nguyên văn."""

    async def search(
        self,
        query: str,
        *,
        doc_ids: list[str] | None = None,
        top_k: int = 200,
    ) -> SemanticCandidates: ...
