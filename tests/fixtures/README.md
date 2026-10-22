# Test fixtures

Thư mục này chỉ chứa các file được trích từ dữ liệu thật trong `data/` để phục vụ
contract test, unit test và integration test.

Không sử dụng dữ liệu nghiệp vụ tự tạo trong thư mục này. Các fixture cần có kích
thước nhỏ để test không phải đọc trực tiếp toàn bộ dataset.

## Fixture của thành viên A

| File | Nội dung |
|---|---|
| `extract_member_a.py` | Script trích. Chỉ dùng thư viện chuẩn, đọc `document_chunks.json` theo dòng. |
| `member_a_documents.json` | 10 bản ghi `documents` nguyên vẹn. |
| `member_a_chunks.json` | 143 chunk nguyên vẹn, giữ nguyên `content_text` và `hierarchy_path`. |
| `member_a_relationship_pairs.json` | 3 cặp quan hệ có thật, dạng bảng phẳng — **không phải cây quan hệ**. |
| `member_a_provenance.json` | Nguồn, ngày trích và các con số đối chiếu. |

### Cách trích lại

```powershell
python tests/fixtures/extract_member_a.py
```

Script đọc ba file dưới đây và ghi đè bốn file fixture ở trên. Mất khoảng 15 giây.

```text
data/export/metadata.json
data/export/relationships.json
data/processed/document_chunks.json
```

### Phiên bản dữ liệu — đọc trước khi dùng

Fixture hiện tại trích từ **bản dữ liệu sinh ngày 2026-09-24**, tại commit
repo có `processing/chunk_documents.py` *chưa* được chạy lại sau `5cad8cb`.

| Số đối chiếu | Giá trị |
|---|---|
| documents | 11.337 |
| chunks | 672.614 |
| relationship edges | 103.725 |
| documents có `has_relationship` | 11.143 |

**Nếu có ai chạy lại `processing/chunk_documents.py`, toàn bộ fixture này hết
hiệu lực.** `chunk_id` được băm từ `doc_id + index + nội dung` và được đánh số
lại sau khi cắt, nên cắt một chunk làm dịch `index` của mọi chunk phía sau
trong cùng văn bản. `qdrant_id = uuid5(chunk_id)` cũng đổi theo, và Qdrant
phải import lại.

Cách nhận biết: chạy `chunk_documents.py` rồi so số `chunks=` nó in ra với
672.614 ở bảng trên. Khác nhau thì phải trích lại fixture và nạp lại cả hai
database. Integration test `tests/integration/postgres/test_document_store.py`
cũng khẳng định đúng con số này nên sẽ đỏ ngay.

### Hai giá trị được tính lại, không sao chép

`has_relationship`
: `metadata.json` không có field này. `02-load-documents.sql` bật cờ cho mọi
  văn bản xuất hiện ở **một trong hai đầu** của **bất kỳ** cạnh quan hệ nào.
  Script trích tính lại đúng như vậy để fixture khớp với giá trị PostgreSQL
  sinh ra. Lưu ý định nghĩa này đã đổi ở `5cad8cb` và hiện bật cờ cho 98,3%
  văn bản — xem mục §11 trong kế hoạch của thành viên A.

`qdrant_id`
: `document_chunks.json` không có field này. Loader tính
  `uuid_generate_v5(NAMESPACE, chunk_id)` với namespace
  `5b46dbca-5694-51d5-a9bc-6400b9144c27`; script trích tính lại bằng
  `uuid.uuid5`. `test_metadata_mapping.py` khẳng định hai bên khớp nhau.

### Vai trò của từng mẫu

Script chọn mỗi vai trò một văn bản, ghi lại trong `member_a_provenance.json`:

- `chuong_dieu_khoan` — hierarchy lồng `chương → điều → khoản`
- `dieu_root` — hierarchy gốc là `điều`, không có `chương` phía trên
- `empty_hierarchy` — có chunk `hierarchy_path = {}` và `chunk_type = null`
- `duplicated_so_ky_hieu` — số ký hiệu bị trùng với văn bản khác
- `null_metadata` — thiếu `ngay_co_hieu_luc` hoặc `nganh`
- `no_chunks` — văn bản không sinh ra chunk nào
- `has_relationship_false` / `has_relationship_true` — cả hai nhánh của cờ
- `large_chunk` — chunk lớn nhất corpus

### Chunk bị cắt trong fixture

Chunk lớn nhất của dataset dài **12.647.010 ký tự**. Fixture chỉ giữ 500 ký tự
đầu và ghi độ dài thật vào field `_truncated_from_chars`.

Field đó **không thuộc contract** — `DocumentChunk` đặt `extra="forbid"`. Test
loader trong `tests/unit/retrieval/fakes.py` lọc bỏ mọi khoá bắt đầu bằng `_`
trước khi validate, và đọc độ dài thật qua `truncated_chunk_lengths()`.

### `member_a_relationship_pairs.json`

Ba cặp `(văn bản bị tác động, văn bản gây tác động)` trích thẳng từ
`relationships.json`, chỉ gồm 7 loại quan hệ legal-effect và chỉ những cặp có
cả hai đầu nằm trong corpus (972 cặp trên toàn bộ dataset).

| Vai trò | Quan hệ | Bị tác động → Gây tác động |
|---|---|---|
| `chain_a_from_b` | Sửa đổi, bổ sung | `38/2025/TT-BCT` → `15/2026/TT-BCT` |
| `chain_b_from_c` | Bãi bỏ | `15/2026/TT-BCT` → `26/2026/TT-BCT` |
| `apostrophe_so_ky_hieu` | Bãi bỏ | `'59/2025/NQ-HĐND` → `28/2026/NQ-HĐND` |

Hai cặp đầu tạo thành chuỗi A←B←C mà `docs/TASKS.md` yêu cầu test. Cặp thứ ba
có số ký hiệu bắt đầu bằng dấu nháy đơn — tàn tích Excel có ở 587/11.337 văn
bản — và tồn tại để chứng minh bước chuẩn hoá keyword là cần thiết.

Đây là **dữ liệu phẳng, không phải cây quan hệ**. Thành viên A không duyệt
Neo4j; các cặp này đóng vai trò đầu vào đã có sẵn.

## Fixture dùng chung

`real_document_evidence.json` và `real_legal_relationships.json` phục vụ
contract test trong `tests/contract/`.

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