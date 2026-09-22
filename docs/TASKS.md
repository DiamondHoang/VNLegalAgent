# Kế hoạch triển khai song song cho 3 thành viên

## Mục tiêu chung

Triển khai kiến trúc trong `docs/architecture.md` theo ba luồng độc lập. Mỗi thành
viên phải tự trích fixture nhỏ từ dataset thật để phát triển và kiểm thử trước khi
kết nối implementation thật ở giai đoạn integration.

Không sử dụng document ID, chunk ID, metadata, nội dung hoặc relationship tự bịa.
Unit test được phép dùng fake dependency để cô lập module, nhưng fake dependency
phải trả fixture được trích từ dataset thật. Những output không tồn tại trực tiếp
trong dataset, như semantic score, legal change đã trích xuất, validity decision
hoặc grounded answer, phải được ghi rõ là `derived expected output` và phải tham
chiếu document/chunk thật.

Các contract và port dùng chung đã được định nghĩa tại:

- `src/vnlegalagent/contracts/`
- `src/vnlegalagent/ports/`

Không thành viên nào tự ý thay đổi contract hoặc port trong branch tính năng. Khi
phát hiện thiếu hoặc sai contract, cần tạo đề xuất, thống nhất với cả nhóm và merge
thay đổi contract trước khi tiếp tục implementation.

## Thành viên A — Document và Semantic Retrieval

### Phạm vi sở hữu

```text
src/vnlegalagent/retrieval/document/
src/vnlegalagent/retrieval/semantic/
src/vnlegalagent/infrastructure/postgres/
src/vnlegalagent/infrastructure/qdrant/
src/vnlegalagent/infrastructure/embedding/
tests/unit/retrieval/document/
tests/unit/retrieval/semantic/
tests/integration/postgres/
tests/integration/qdrant/
```

### Công việc

1. Implement `PostgresDocumentStore` theo `DocumentStore` port.
2. Implement `LegalDocumentRetrievalAgent`.
3. Implement embedding provider tương thích vector Qdrant `float16[1024]`.
4. Implement `QdrantSemanticStore` theo `SemanticStore` port.
5. Implement `SemanticRetrievalAgent`.
6. Bảo đảm kết quả semantic luôn được lấy lại nguyên văn qua document retrieval.

### Chức năng bắt buộc

- Tìm document theo ID, số ký hiệu, title và metadata.
- Lấy metadata theo danh sách document ID.
- Lấy chunk theo document ID và hierarchy path.
- Lấy chunk chính thức theo danh sách chunk ID.
- Semantic search có hoặc không có filter `doc_ids`.
- Hỗ trợ `top_k` và `min_score`.
- Qdrant không được dùng làm nguồn nội dung evidence chính thức.
- SQL phải có tham số, không nối trực tiếp dữ liệu người dùng vào câu SQL.

### Output bàn giao

```text
DocumentRetrievalRequest → DocumentEvidence
SemanticRetrievalRequest → SemanticCandidates
```

### Dữ liệu test bắt buộc

Thành viên A tự tạo fixture nhỏ từ:

```text
data/export/metadata.json
data/processed/document_chunks.json
data/processed/document_chunk_embeddings.jsonl
```

Fixture phải giữ nguyên `doc_id`, `chunk_id`, metadata, hierarchy và content. Không
commit vector 1024 chiều hoặc file dữ liệu lớn nếu test không thực sự cần toàn bộ
vector; có thể lấy một tập vector nhỏ riêng cho integration test.

### Test bắt buộc

- Unit test bốn `DocumentRetrievalAction` bằng adapter cô lập trả fixture thật.
- Test mapping đầy đủ metadata và chunk.
- Test semantic ranking, threshold và filter `doc_ids`.
- Test semantic output không chứa `content_text`.
- Integration test với PostgreSQL và Qdrant.
- Test luồng `SemanticCandidates.chunk_id` → PostgreSQL → `DocumentEvidence`.

### Branch đề xuất

```text
feature/document-semantic-retrieval
```

## Thành viên B — Relationship và Deterministic Reasoning

### Phạm vi sở hữu

```text
src/vnlegalagent/retrieval/relationship/
src/vnlegalagent/reasoning/fusion/
src/vnlegalagent/reasoning/temporal/
src/vnlegalagent/infrastructure/neo4j/
tests/unit/retrieval/relationship/
tests/unit/reasoning/fusion/
tests/unit/reasoning/temporal/
tests/integration/neo4j/
```

### Công việc

1. Implement `Neo4jRelationshipStore` theo `RelationshipStore` port.
2. Implement `LegalRelationshipAgent`.
3. Implement `EvidenceFusionAgent` bằng code deterministic.
4. Implement `TemporalValidityAgent` bằng rule engine deterministic.

### Chức năng bắt buộc

- Chỉ duyệt incoming relationship.
- Chỉ chấp nhận bảy giá trị trong `RelationshipType`.
- Giới hạn traversal bằng `max_depth`.
- Chống cycle theo từng nhánh nhưng vẫn giữ node lặp cuối cùng.
- Fusion loại trùng document theo `id` và chunk theo `chunk_id`.
- Giữ semantic score cao nhất cho mỗi chunk.
- Merge relationship tree đệ quy theo `(document_id, relationship)`.
- Sắp xếp và áp dụng thay đổi theo thời gian.
- Trả `KHONG_XAC_DINH` khi thiếu dữ liệu hoặc có xung đột chưa giải quyết.
- LLM không được can thiệp vào quyết định của temporal rule engine.

### Output bàn giao

```text
RelationshipRetrievalRequest → LegalRelationships
EvidenceFusionRequest → RetrievalContext
TemporalValidityRequest → ValidityDecision
```

### Dữ liệu test bắt buộc

Thành viên B tự tạo fixture nhỏ từ:

```text
data/cleaned/relationships.parquet
data/export/metadata.json
data/processed/document_chunks.json
```

Relationship tree phải được dựng từ edge thật trong Parquet. Các expected change,
conflict và validity decision do test định nghĩa phải tham chiếu đúng document và
source chunk thật, đồng thời được ghi chú là `derived expected output`.

### Test bắt buộc

- Test incoming traversal với cây nhiều nhánh.
- Test cycle và `max_depth`.
- Test cùng hai document có nhiều relationship khác nhau.
- Test fusion nhiều lần document retrieval.
- Test chunk có nhiều semantic score.
- Test thay đổi chưa có hiệu lực, đang có hiệu lực và hết hiệu lực.
- Test hiệu lực một phần, toàn bộ, tạm ngưng và không xác định.
- Test `ValidityConflict` và `MissingEffectiveDate` giữ được source chunk.
- Integration test với Neo4j.

### Branch đề xuất

```text
feature/relationship-deterministic-reasoning
```

## Thành viên C — LLM, Orchestration và Integration

### Phạm vi sở hữu

```text
src/vnlegalagent/reasoning/change_extraction/
src/vnlegalagent/reasoning/answering/
src/vnlegalagent/orchestration/
src/vnlegalagent/infrastructure/llm/
tests/unit/reasoning/change_extraction/
tests/unit/reasoning/answering/
tests/unit/orchestration/
tests/integration/workflow/
```

Thành viên C đồng thời là integration owner cho application entry point, dependency
configuration và end-to-end test.

### Công việc

1. Implement LLM provider theo `LLMProvider` port.
2. Implement capability catalog.
3. Implement `QueryPlanningAgent`.
4. Implement retrieval workflow executor/state machine.
5. Implement `LegalChangeExtractionAgent`.
6. Implement `GroundedAnswerAgent`.
7. Kết nối toàn bộ pipeline và viết end-to-end tests.

### Chức năng bắt buộc

- Initial plan chỉ chọn một trong hai entry agent:
  `LEGAL_DOCUMENT_RETRIEVAL` hoặc `SEMANTIC_RETRIEVAL`.
- Semantic retrieval luôn được nối với document retrieval để lấy evidence chính thức.
- Chỉ nối relationship retrieval khi `has_relationship = true`.
- Sau relationship retrieval phải lấy metadata và content cho các document liên quan.
- Structured LLM output phải validate bằng Pydantic contract.
- Change extraction không được tạo relationship ngoài input tree.
- Mỗi thay đổi phải truy vết được tới `source_chunk_ids`.
- Mỗi accepted claim phải có document và chunk evidence.
- Claim mâu thuẫn temporal decision phải bị loại.
- Citation cuối cùng chỉ lấy từ chunk PostgreSQL chính thức.
- Có timeout, error mapping và trace cho từng workflow step.

### Output bàn giao

```text
QueryPlanningRequest → RetrievalPlan
ChangeExtractionRequest → DocumentChangeResult
GroundedAnswerRequest → GroundedLegalAnswer
```

Ngoài ra bàn giao workflow hoàn chỉnh:

```text
User query
→ Query Planning
→ Retrieval executor
→ Evidence Fusion
→ Change Extraction
→ Temporal Validity
→ Grounded Answer
```

### Dữ liệu test bắt buộc

Thành viên C dùng fixture thật do A và B bàn giao. Nếu cần thêm trường hợp, thành
viên C phải tự truy ngược về các file trong `data/` để lấy document, chunk và
relationship tương ứng. Prompt response, extracted change, rejected claim và final
answer là `derived expected output`; chúng không được ghi là dữ liệu gốc và luôn
phải có ID nguồn thật để audit.

### Test bắt buộc

- Planner không chọn đồng thời hai entry agent.
- Planner không đưa relationship agent vào initial plan.
- Test từng nhánh mở rộng retrieval bằng agent cô lập trả fixture thật.
- Test structured LLM output sai schema bị từ chối.
- Test extraction chỉ dùng relationship và chunk đã cung cấp.
- Test accepted/rejected claims và citations.
- End-to-end contract test bằng adapter cô lập trả fixture thật trước.
- End-to-end test với adapter thật sau khi merge công việc của A và B.

### Branch đề xuất

```text
feature/llm-orchestration-integration
```

## Quy tắc làm việc chung

### File dùng chung

Các file sau chỉ do integration owner sửa sau khi nhóm thống nhất:

```text
src/vnlegalagent/contracts/
src/vnlegalagent/ports/
requirements.txt
docker-compose.yml
application entry point
```

Không sử dụng `git add .`. Mỗi commit chỉ chứa file thuộc phạm vi công việc của
thành viên đó.

### Quy ước implementation

- Application agent chỉ phụ thuộc vào port, không import database SDK trực tiếp.
- Infrastructure adapter implement port và không chứa orchestration logic.
- Agent input/output phải là Pydantic contract đã định nghĩa.
- Unit test không được yêu cầu database, model server hoặc Internet.
- Mọi metadata, content, ID và relationship trong test phải đến từ dataset thật.
- Mỗi fixture phải ghi file nguồn và cách trích xuất trong `tests/fixtures/README.md`.
- Fixture phải là snapshot nhỏ, ổn định; test không đọc file dữ liệu hàng GB mỗi lần.
- Fake dependency chỉ giả hành vi I/O, không được trả dữ liệu nghiệp vụ tự bịa.
- Output suy luận không có trong dataset phải ghi rõ là `derived expected output`.
- Integration test phải được đánh dấu và tách khỏi unit test.
- Không dùng Qdrant payload làm evidence chính thức.
- Không để LLM quyết định hiệu lực pháp lý.

