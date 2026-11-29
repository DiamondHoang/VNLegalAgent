from __future__ import annotations

from collections import deque
from datetime import date

from pydantic import BaseModel, Field

from vnlegalagent.contracts.agents import (
    LegalRelationships,
    RelationshipCategory,
    RelationshipNode,
    RelationshipRetrievalRequest,
    RelationshipTree,
    RelationshipType,
)
from vnlegalagent.contracts.runs import Diagnostic
from vnlegalagent.ports.relationship_store import CitationResolver, RelationshipStore

# Cạnh "mạnh": ảnh hưởng hiệu lực hoặc hướng dẫn/giải thích. CAN_CU/DAN_CHIEU chỉ là dẫn chiếu nên
# thường là nhiễu (đo trên dataset: 43 cạnh thừa so với 5 cạnh trúng).
STRONG_RELATIONSHIPS: frozenset[RelationshipType] = frozenset(
    {
        RelationshipType.SUA_DOI_BO_SUNG, RelationshipType.THAY_THE, RelationshipType.BAI_BO,
        RelationshipType.BO_SUNG, RelationshipType.DINH_CHINH, RelationshipType.DINH_CHI_THI_HANH,
        RelationshipType.TAM_NGUNG_HIEU_LUC, RelationshipType.HOP_NHAT, RelationshipType.BAN_DICH,
        RelationshipType.QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH,
        RelationshipType.HUONG_DAN_AP_DUNG, RelationshipType.GIAI_THICH,
    }
)  # fmt: skip


def _prefer_strong(trees: list[RelationshipTree]) -> list[RelationshipTree]:
    """Với mỗi văn bản gốc: có cạnh mạnh thì bỏ cạnh yếu (kèm cây con); không có thì giữ nguyên."""
    out = []
    for t in trees:
        strong = [n for n in t.affected_by if n.relationship in STRONG_RELATIONSHIPS]
        out.append(t.model_copy(update={"affected_by": strong}) if strong else t)
    return out


async def _add_citations(
    trees: list[RelationshipTree], resolver: CitationResolver, as_of: date | None
) -> list[RelationshipTree]:
    """Thêm văn bản được dẫn số hiệu trong nội dung gốc mà đồ thị chưa có (cạnh dẫn chiếu đi ra)."""
    cited = await resolver.resolve_citations([t.document_id for t in trees], as_of)
    out = []
    for t in trees:
        have = {n.document_id for n in t.affected_by}
        extra = [
            RelationshipNode(
                document_id=d,
                relationship=RelationshipType.DAN_CHIEU,
                name="dẫn số hiệu trong nội dung",
                category=RelationshipCategory.INFORMATIONAL,
                changes_document=False,
                direction="outgoing",
                affected_by=[],
            )
            for d in cited.get(t.document_id, [])
            if d not in have
        ]
        out.append(t.model_copy(update={"affected_by": [*t.affected_by, *extra]}) if extra else t)
    return out


class RelationshipResult(BaseModel):
    relationships: LegalRelationships
    truncated: bool = False
    diagnostics: list[Diagnostic] = Field(default_factory=list)


def _prune(
    trees: list[RelationshipTree], budget: int, *, unique: bool = False
) -> tuple[list[RelationshipTree], bool]:
    """Giữ tối đa `budget` node con theo bề rộng (cấp nông trước, dùng chung cho mọi gốc).

    `unique`: mỗi văn bản chỉ tính một lần vào ngân sách (lần xuất hiện lặp - cạnh vòng, hình thoi - là lá, được giữ miễn phí).
    """
    seen: set[str] = (
        {t.document_id for t in trees} if unique else set()
    )  # gốc đã có mặt: cạnh quay về gốc là miễn phí
    roots = [t.model_copy(update={"affected_by": []}) for t in trees]
    queue: deque[tuple[RelationshipNode, list[RelationshipNode]]] = deque()
    for src, dst in zip(trees, roots, strict=True):
        queue.extend((child, dst.affected_by) for child in src.affected_by)
    truncated = False
    while queue:
        node, target = queue.popleft()
        repeat = unique and node.document_id in seen
        if budget <= 0 and not repeat:
            truncated = True
            continue
        if not repeat:
            budget -= 1
            seen.add(node.document_id)
        copy = node.model_copy(update={"affected_by": []})
        target.append(copy)
        queue.extend((child, copy.affected_by) for child in node.affected_by)
    return roots, truncated


async def retrieve_relationships(
    request: RelationshipRetrievalRequest,
    store: RelationshipStore,
    *,
    max_depth_limit: int,
    max_documents: int | None = None,
    prefer_strong: bool = False,
    citations: CitationResolver | None = None,
    as_of: date | None = None,
    full_traversal: bool = False,
) -> RelationshipResult:
    types = request.relationship_types or list(RelationshipType)
    depth = min(request.max_depth, max_depth_limit)
    extra: dict[str, bool] = {"include_outgoing": True} if request.include_outgoing else {}
    if (
        full_traversal
    ):  # duyệt BFS đầy đủ: cạnh yếu ở mọi độ sâu + cạnh quay về node đã gặp (mặc định tắt)
        extra["full_traversal"] = True
    trees = await store.get_relationship_trees(request.document_ids, types, depth, **extra)
    if prefer_strong:
        trees = _prefer_strong(trees)
    if citations is not None:
        trees = await _add_citations(trees, citations, as_of)
    pruned, truncated = (
        (trees, False)
        if max_documents is None
        else _prune(trees, max_documents, unique=full_traversal)
    )
    diagnostics: list[Diagnostic] = []
    if request.max_depth > max_depth_limit:
        diagnostics.append(
            Diagnostic(
                code="depth_clamped",
                stage="legal_relationship_retrieval",
                detail=f"độ sâu {request.max_depth} bị giới hạn xuống {max_depth_limit}",
                blocking=False,
            )
        )
    if truncated:
        diagnostics.append(
            Diagnostic(
                code="relationship_truncated",
                stage="legal_relationship_retrieval",
                source_ids=request.document_ids,
                detail=f"đã cắt cây quan hệ ở {max_documents} văn bản (giới hạn cấu hình)",
                blocking=False,
            )
        )
    return RelationshipResult(
        relationships=LegalRelationships(documents=pruned),
        truncated=truncated,
        diagnostics=diagnostics,
    )
