# contracts

Mô hình dữ liệu qua ranh giới (Pydantic v2): input/output các agent, sự kiện trace, bản ghi test, quyết định chọn phương án, mẫu dataset, ngân sách.

**Ranh giới**: Không import module khác của gói. Nguồn chuẩn là `docs/architecture_examples/contracts.schema.json` và `specs/001-legal-qa-multiagent/contracts/`; thay đổi ở đây phải khớp snapshot trong `tests/contract/`.
