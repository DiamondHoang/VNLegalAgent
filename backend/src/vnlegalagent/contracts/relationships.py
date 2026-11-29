"""Phân loại quan hệ: chỉ nhóm có hiệu lực pháp lý mới sinh thay đổi nội dung/hiệu lực (FR-007)."""

from vnlegalagent.contracts.agents import RelationshipType

LEGAL_EFFECT_RELATIONSHIPS: tuple[RelationshipType, ...] = (
    RelationshipType.BAI_BO,
    RelationshipType.DINH_CHI_THI_HANH,
    RelationshipType.DINH_CHINH,
    RelationshipType.SUA_DOI_BO_SUNG,
    RelationshipType.TAM_NGUNG_HIEU_LUC,
    RelationshipType.THAY_THE,
    RelationshipType.BO_SUNG,
)

# Cạnh dẫn chiếu yếu: chỉ lấy ở bước đầu tiên từ văn bản gốc. Đi tiếp qua chúng làm số đường đi bùng nổ quanh các văn bản
# "trung tâm" (hàng chục nghìn đường) và kéo vào các văn bản không liên quan; chuỗi thay đổi đi qua cạnh mạnh.
WEAK_RELATIONSHIPS: tuple[RelationshipType, ...] = (
    RelationshipType.CAN_CU,
    RelationshipType.DAN_CHIEU,
)
