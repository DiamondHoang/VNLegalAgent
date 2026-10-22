# Test fixtures

Thư mục này chỉ chứa các file được trích từ dữ liệu thật trong `data/` để phục vụ
contract test, unit test và integration test.

Không sử dụng dữ liệu nghiệp vụ tự tạo trong thư mục này. Các fixture cần có kích
thước nhỏ để test không phải đọc trực tiếp toàn bộ dataset.

## Member B fixtures

Sources:
- `data/export/metadata.json`
- `data/cleaned/relationships.parquet`
- `data/processed/document_chunks.json`

Selection:
- Documents: `179420`, `179962`, `180152`, `187584`.
- Preserve complete metadata records in `member_b_metadata.json`.
- Preserve these source relationship rows in `member_b_relationships.json`:
  - `179962 → 179420`: Căn cứ
  - `187584 → 179420`: Sửa đổi, bổ sung
  - `180152 → 179962`: Căn cứ
- Preserve the first chunk encountered for each selected document
  in `member_b_chunks.json`, without changing its fields.

Purpose:
- Test incoming traversal, branching, depth limits, and metadata mapping.
- These three edges are a selected subgraph, not all incoming edges.
- The first chunks support structural tests; they have not been
  reviewed as evidence for extracted legal changes.
- No validity decisions or expected legal changes are asserted here.

Known limitation:
- The live Neo4j graph contains additional edges absent from the current
  source Parquet. Integration tests require a synchronized test graph.