"""Recursive legal relationship tree contracts."""

from .common import ContractModel
from .enums import RelationshipCategory, RelationshipType


class RelationshipDocumentMetadata(ContractModel):
    title: str | None = None
    so_ky_hieu: str | None = None
    ngay_ban_hanh: str | None = None
    loai_van_ban: str | None = None
    ngay_co_hieu_luc: str | None = None
    ngay_het_hieu_luc: str | None = None
    nganh: str | None = None
    linh_vuc: str | None = None
    co_quan_ban_hanh: str | None = None
    chuc_danh: str | None = None
    nguoi_ky: str | None = None
    pham_vi: str | None = None
    tinh_trang_hieu_luc: str | None = None
    has_relationship: bool | None = None


class RelationshipNode(ContractModel):
    document_id: str
    metadata: RelationshipDocumentMetadata | None = None
    relationship: RelationshipType
    name: str
    category: RelationshipCategory
    changes_document: bool
    affected_by: list["RelationshipNode"]


class RelationshipTree(ContractModel):
    document_id: str
    metadata: RelationshipDocumentMetadata | None = None
    affected_by: list[RelationshipNode]


class LegalRelationships(ContractModel):
    documents: list[RelationshipTree]
