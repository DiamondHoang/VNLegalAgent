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

Tất cả application agent dùng LangChain `create_agent` và có allow-list tool riêng
được khai báo bằng `@tool`. LangGraph chịu trách nhiệm giữ workflow state và định
tuyến giữa các agent. Database adapter, evidence fusion và temporal rule engine
vẫn là các thành phần deterministic nằm phía sau tool; LLM không được gọi SDK hạ
tầng trực tiếp.

Tool được nhắc đến trong tài liệu này là **gợi ý implementation**, không phải
danh sách bắt buộc. Member sở hữu agent tự quyết định số lượng, tên, argument
schema và cách gộp/tách tool. Member phải giữ đúng agent boundary, Pydantic
input/output contract, port abstraction và các safety invariant chung. Thay đổi
ảnh hưởng contract hoặc LangGraph state/routing phải được thống nhất với
integration owner.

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
2. Thiết kế các document `@tool` phù hợp và implement
   `LegalDocumentRetrievalAgent` dùng LLM để chọn tool.
3. Implement embedding provider tương thích vector Qdrant `float16[1024]`.
4. Implement `QdrantSemanticStore` theo `SemanticStore` port.
5. Thiết kế semantic tool phù hợp và implement `SemanticRetrievalAgent` dùng LLM
   để chọn query, filter và tham số tìm kiếm. `semantic_search` là tên gợi ý.
6. Bảo đảm kết quả semantic luôn được lấy lại nguyên văn qua document retrieval.

### Chức năng bắt buộc

- Tìm document theo ID, số ký hiệu, title và metadata.
- Lấy metadata theo danh sách document ID.
- Sau relationship retrieval, lấy lại `documents` của từng văn bản gây tác động
  theo ID; tìm `document_chunks` thuộc văn bản đó bằng tiêu đề hoặc số ký hiệu
  của văn bản bị tác động lấy từ metadata node Neo4j.
- Hỗ trợ action `SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD`: lọc chunk theo
  `document_chunks.doc_id` của văn bản gây tác động và tìm keyword trong
  `content_text` bằng SQL có tham số.
- Trả document và chunk khớp ở lượt tìm quan hệ kể cả khi chúng đã có trong lượt
  semantic; không khử trùng lặp giữa các lượt tại document agent.
- Lấy chunk theo document ID và hierarchy path.
- Lấy chunk chính thức theo danh sách chunk ID.
- Semantic search có hoặc không có filter `doc_ids`.
- Hỗ trợ `top_k` và `min_score`.
- Qdrant không được dùng làm nguồn nội dung evidence chính thức.
- SQL phải có tham số, không nối trực tiếp dữ liệu người dùng vào câu SQL.
- LLM không sinh SQL/Cypher tùy ý; agent chỉ gọi tool có schema đã định nghĩa.
- Document agent không được nhìn thấy semantic, relationship hoặc reasoning tool.
- Semantic agent không được nhìn thấy PostgreSQL hoặc Neo4j tool.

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

- Unit test năm `DocumentRetrievalAction` bằng adapter cô lập trả fixture thật.
- Test mapping đầy đủ metadata và chunk.
- Test semantic ranking, threshold và filter `doc_ids`.
- Test semantic output không chứa `content_text`.
- Integration test với PostgreSQL và Qdrant.
- Test luồng `SemanticCandidates.chunk_id` → PostgreSQL → `DocumentEvidence`.
- Test luồng A bị B và C tác động: lấy document B, C, tìm chunk trong B và C
  theo số ký hiệu hoặc tiêu đề A; B bị C tác động thì tìm chunk trong C theo B.
- Test keyword search luôn giới hạn theo `doc_id` của văn bản gây tác động và
  không trả chunk trùng tên văn bản nhưng thuộc document khác.
- Test model chọn đúng tool và arguments bằng fake chat model/tool-call fixture.
- Test lời gọi tool ngoài allow-list bị từ chối.

### Branch đề xuất

```text
feature/document-semantic-retrieval
```

## Thành viên B — Relationship và Reasoning Tools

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
2. Thiết kế relationship `@tool` phù hợp và implement
   `LegalRelationshipAgent` dùng LLM để chọn root, loại relationship và
   `max_depth`.
3. Implement `EvidenceFusionAgent`; member quyết định toolset, còn
   merge/deduplicate phải được thực hiện bằng code deterministic.
4. Implement `TemporalValidityAgent`; member quyết định toolset, còn quyết định
   hiệu lực phải được thực hiện bằng rule engine deterministic.

### Chức năng bắt buộc

- Chỉ duyệt incoming relationship.
- Trả một root riêng cho từng document đầu vào có `has_relationship=true`, kể
  cả khi các document đó cũng xuất hiện trong nhánh của root khác.
- Trả đầy đủ metadata của mọi node root và node gây tác động, đặc biệt là
  `title` và `so_ky_hieu` để bước tìm chunk trong PostgreSQL sử dụng.
- Chấp nhận đủ 15 giá trị trong `RelationshipType`.
- Giữ nguyên `name`, `category` và `changes_document` của mỗi edge Neo4j trong
  cây relationship và cây change.
- Giữ nguyên các quan hệ informational trong cây.
- Giới hạn traversal bằng `max_depth`.
- Chống cycle theo từng nhánh nhưng vẫn giữ node lặp cuối cùng.
- Fusion loại trùng document theo `id` và chunk theo `chunk_id`.
- Khi step 3 và step 5 cùng trả B, C hoặc cùng chunk sửa A, fusion giữ một bản
  và giữ semantic score từ lượt Qdrant; chunk chỉ có ở step 5 có score `null`.
- Giữ semantic score cao nhất cho mỗi chunk.
- Merge relationship tree đệ quy theo `(document_id, relationship)`.
- Sắp xếp và áp dụng thay đổi theo thời gian.
- Trả `KHONG_XAC_DINH` khi thiếu dữ liệu hoặc có xung đột chưa giải quyết.
- LLM không được can thiệp vào quyết định của temporal rule engine.
- Fusion và temporal agent chỉ được thấy allow-list tool của chính nó.
- Kết quả từ deterministic tool phải được giữ nguyên khi tạo structured output.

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
- Test metadata đầy đủ của mọi node và kết quả riêng cho từng root đầu vào.
- Test cycle và `max_depth`.
- Test cùng hai document có nhiều relationship khác nhau.
- Test fusion nhiều lần document retrieval.
- Test hai lượt retrieval trả trùng document/chunk và fusion khử trùng đúng ID,
  không làm mất semantic score.
- Test chunk có nhiều semantic score.
- Test thay đổi chưa có hiệu lực, đang có hiệu lực và hết hiệu lực.
- Test hiệu lực một phần, toàn bộ, tạm ngưng và không xác định.
- Test `ValidityConflict` và `MissingEffectiveDate` giữ được source chunk.
- Integration test với Neo4j.
- Test relationship agent chọn đúng tool và arguments.
- Test fusion agent bắt buộc gọi fusion tool.
- Test temporal agent bắt buộc gọi rule-engine tool và không sửa kết quả tool.

### Branch đề xuất

```text
feature/relationship-reasoning-tools
```

## Thành viên C — Shared LLM Runtime, LangGraph và Integration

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

1. Implement LangChain chat-model factory cho provider được cấu hình.
2. Implement runtime dùng chung `create_agent(model, tools,
   response_format=...)` và chuẩn hóa lỗi tool/model.
3. Implement capability catalog, toolset do member thiết kế và
   `QueryPlanningAgent`.
4. Implement typed LangGraph state, node và conditional edge cho toàn workflow.
5. Thiết kế toolset và implement `LegalChangeExtractionAgent`.
6. Thiết kế toolset và implement `GroundedAnswerAgent`.
7. Kết nối toolset của A/B vào graph và viết end-to-end tests.

### Chức năng bắt buộc

- Quyết định định tuyến ban đầu chỉ chọn một trong hai entry agent:
  `LEGAL_DOCUMENT_RETRIEVAL` hoặc `SEMANTIC_RETRIEVAL`.
- Semantic retrieval luôn được nối với document retrieval để lấy evidence chính thức.
- Chỉ nối relationship retrieval khi `has_relationship = true`.
- Sau relationship retrieval, dùng từng cặp văn bản bị tác động và văn bản gây
  tác động: lấy lại document của văn bản gây tác động từ PostgreSQL, rồi tìm
  chunk thuộc văn bản đó theo title hoặc số ký hiệu của văn bản bị tác động.
- Khi nhiều cạnh cùng trỏ đến một văn bản gây tác động, chỉ cần lấy metadata
  PostgreSQL của văn bản đó một lần, nhưng vẫn tìm chunk riêng cho từng cặp.
- Structured LLM output phải validate bằng Pydantic contract.
- Mỗi node chỉ bind allow-list tool của agent tương ứng.
- Tool name, docstring và argument schema do member quyết định, phải được kiểm thử
  sau khi chốt trong implementation.
- LangGraph quyết định agent/node nào được chạy; LLM chỉ chọn tool bên trong node.
- Change extraction không được tạo relationship ngoài input tree.
- Quan hệ informational phải đi qua Change Extraction với `changes=[]`.
- Temporal đánh giá hiệu lực cơ sở cho mọi document, kể cả node có `changes=[]`.
- Phần tử trong `changes` chỉ bổ sung sự kiện thay đổi vào timeline.
- Mỗi thay đổi phải truy vết được tới `source_chunk_ids`.
- Mỗi accepted claim phải có document và chunk evidence.
- Claim mâu thuẫn temporal decision phải bị loại.
- Citation cuối cùng chỉ lấy từ chunk PostgreSQL chính thức.
- Có timeout, error mapping và trace cho từng workflow step.
- Có giới hạn số vòng tool call để tránh agent loop vô hạn.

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
- Planner không chọn relationship agent làm entry agent.
- Test từng nhánh mở rộng retrieval bằng agent cô lập trả fixture thật.
- Test structured LLM output sai schema bị từ chối.
- Test tool call sai schema, tool không thuộc allow-list và vượt giới hạn vòng lặp.
- Test conditional edge của LangGraph cho mọi retrieval branch.
- Test bước 4 trả metadata của từng root và node gây tác động, bước 5 tạo đúng
  truy vấn keyword có giới hạn `doc_id` cho từng cặp quan hệ.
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
- Mọi agent đều nhận một LangChain `BaseChatModel` và tool allow-list giới hạn.
- Tool được khai báo bằng `@tool`; tool gọi port/service, không chứa orchestration.
- LangGraph node không truy cập database SDK trực tiếp.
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
- Không expose tool của agent này cho agent khác nếu architecture không chỉ định.
