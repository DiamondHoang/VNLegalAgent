"""Định danh dùng chung giữa các kho: Qdrant point id = UUIDv5(chunk_id) (design.tex)."""

from uuid import UUID, uuid5

# Namespace cố định cho toàn dự án; đổi giá trị này sẽ làm lệch PostgreSQL và Qdrant.
CHUNK_NAMESPACE = UUID("6f1d3c52-8a0e-5b7e-9c41-2d6a0b9f7e13")


def qdrant_id_for(chunk_id: str) -> str:
    return str(uuid5(CHUNK_NAMESPACE, chunk_id))
