# Kiến trúc Multi-Agent cho VNLegalAgent

## Tổng quan dữ liệu trong ba database

### PostgreSQL

#### Bảng `documents`

| Field | Kiểu dữ liệu |
|---|---|
| `id` | `text`, primary key |
| `title` | `text` |
| `so_ky_hieu` | `text` |
| `ngay_ban_hanh` | `date` |
| `loai_van_ban` | `text` |
| `ngay_co_hieu_luc` | `date` |
| `ngay_het_hieu_luc` | `date` |
| `nganh` | `text` |
| `linh_vuc` | `text` |
| `co_quan_ban_hanh` | `text` |
| `chuc_danh` | `text` |
| `nguoi_ky` | `text` |
| `pham_vi` | `text` |
| `tinh_trang_hieu_luc` | `text` |
| `has_relationship` | `boolean`, not null, default `false` |

#### Bảng `document_chunks`

| Field | Kiểu dữ liệu |
|---|---|
| `id` | `bigint`, identity, primary key |
| `qdrant_id` | `uuid`, unique, not null |
| `chunk_id` | `text`, unique, not null |
| `doc_id` | `text`, not null |
| `chunk_type` | `text` |
| `hierarchy_path` | `jsonb`, not null, default `{}` |
| `content_text` | `text`, not null |

### Qdrant

#### Collection `document_chunks`

| Field | Kiểu dữ liệu |
|---|---|
| `id` | UUID v5 sinh từ `chunk_id` |
| `vector` | `float16[1024]`, cosine distance |
| `payload.chunk_id` | `string` |
| `payload.doc_id` | `keyword` |

### Neo4j

#### Node `Document`

| Property | Kiểu dữ liệu |
|---|---|
| `id` | `string`, unique |
| `title` | `string` |
| `so_ky_hieu` | `string` |
| `ngay_ban_hanh` | `string` |
| `loai_van_ban` | `string` |
| `ngay_co_hieu_luc` | `string` |
| `ngay_het_hieu_luc` | `string` |
| `nganh` | `string` |
| `linh_vuc` | `string` |
| `co_quan_ban_hanh` | `string` |
| `chuc_danh` | `string` |
| `nguoi_ky` | `string` |
| `pham_vi` | `string` |
| `tinh_trang_hieu_luc` | `string` |
| `has_relationship` | `boolean` |

#### Relationship

| Thành phần | Giá trị |
|---|---|
| Node nguồn | `Document {id: doc_id}` |
| Node đích | `Document {id: other_doc_id}` |
| Property | `name` |
| Property | `category`: `LEGAL_EFFECT` hoặc `INFORMATIONAL` |
| Property | `changes_document`: `boolean` |
| Type | `BAI_BO` |
| Type | `BAN_DICH` |
| Type | `CAN_CU` |
| Type | `DAN_CHIEU` |
| Type | `DINH_CHI_THI_HANH` |
| Type | `DINH_CHINH` |
| Type | `HOP_NHAT` |
| Type | `HUONG_DAN_AP_DUNG` |
| Type | `QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH` |
| Type | `SUA_DOI_BO_SUNG` |
| Type | `TAM_NGUNG_HIEU_LUC` |
| Type | `THAY_THE` |
| Type | `BO_SUNG` |
| Type | `GIAI_THICH` |
| Type | `CONG_BO` |

`name`, `category` và `changes_document` là properties của relationship trong
Neo4j và được giữ nguyên trên mỗi node `affected_by` trong cây contract. Chúng
không phải là trạng thái của document: `category` phân biệt cạnh có hiệu lực
pháp lý với cạnh thông tin, còn `changes_document` cho biết cạnh có làm thay đổi
văn bản đích hay không.

## Các agent trong hệ thống

Tên agent thể hiện năng lực nghiệp vụ, không gắn agent với một công nghệ lưu trữ
cụ thể. Database là dependency nội bộ và có thể được thay thế mà không làm thay
đổi vai trò của agent.

Mọi agent trong hệ thống đều là **LLM tool-calling agent**. Mỗi agent gồm bốn
thành phần: system prompt, chat model, allow-list các LangChain tool và Pydantic
contract cho structured output. Tool được khai báo bằng `@tool`; LLM chỉ được
chọn trong allow-list của agent hiện tại. LangGraph quản lý state, thứ tự node và
conditional edge giữa các agent. Member sở hữu agent quyết định số lượng, tên,
schema và cách chia tool của agent đó.

Agent không import database SDK và không thực thi trực tiếp quy tắc nghiệp vụ.
Tool gọi application service thông qua port; infrastructure adapter mới truy cập
PostgreSQL, Qdrant hoặc Neo4j. Với các bước cần tính quyết định chính xác, LLM chỉ
chọn tool và chuẩn bị input, còn kết quả do code deterministic tạo ra:

```text
User request
  → LangGraph node
  → LLM tool-calling agent
  → @tool allow-list của agent
  → port/service deterministic
  → infrastructure adapter
  → Pydantic structured output
```

| Agent | Trách nhiệm của LLM | Tool gợi ý (không bắt buộc) |
|---|---|---|
| **Query Planning Agent** | Chọn đúng một entry agent cho bước truy xuất đầu tiên | `list_retrieval_capabilities` |
| **Legal Document Retrieval Agent** | Chọn action và tham số tra cứu chính xác | `find_documents`, `get_documents_by_ids`, `get_chunks_by_document`, `get_chunks_by_ids`, `search_chunks_by_document_keyword` → PostgreSQL port |
| **Semantic Retrieval Agent** | Chọn semantic query, filter, `top_k` và threshold | `semantic_search` → embedding provider + Qdrant port |
| **Legal Relationship Agent** | Chọn root document, loại relationship và độ sâu | `get_incoming_legal_relationships` → Neo4j port |
| **Evidence Fusion Agent** | Chuyển đúng retrieval outputs vào fusion tool | `merge_and_deduplicate_evidence` → deterministic fusion service |
| **Legal Change Extraction Agent** | Đọc evidence được giới hạn và trích xuất thay đổi có cấu trúc | `inspect_change_source_evidence` |
| **Temporal Validity Agent** | Chuẩn bị input và gọi bộ máy xác định hiệu lực | `run_temporal_rule_engine` → deterministic rule engine |
| **Grounded Answer Agent** | Kiểm chứng claim và tổng hợp câu trả lời có trích dẫn | `inspect_answer_evidence` |

Tool name và docstring là một phần của contract với model. Không agent nào được
nhìn thấy hoặc gọi tool thuộc allow-list của agent khác. Structured response sau
mỗi agent phải validate bằng output contract tương ứng trước khi LangGraph cập
nhật workflow state.

Các tool trong bảng chỉ minh họa một cách phân rã hợp lý, không phải public
contract bắt buộc. Member có thể gộp, tách, đổi tên hoặc bổ sung tool khi
implementation, miễn là:

- Agent không vượt quá phạm vi nghiệp vụ và quyền truy cập được giao.
- Input/output cấp agent vẫn tuân theo Pydantic contract dùng chung.
- Tool truy cập hạ tầng thông qua port/service, không đặt database SDK trong agent.
- Qdrant không trở thành nguồn evidence chính thức.
- Quyết định hiệu lực cuối cùng vẫn do temporal rule engine deterministic tạo ra.
- Thay đổi tool ảnh hưởng graph hoặc contract dùng chung phải được integration
  owner và các member liên quan thống nhất.

### Query Planning Agent

Query Planning Agent không điều phối toàn bộ pipeline. Agent chỉ chọn đúng một
trong hai agent làm điểm bắt đầu:

- Legal Document Retrieval Agent.
- Semantic Retrieval Agent.

Legal Relationship Agent không được chọn làm entry agent vì tại thời điểm này hệ
thống chưa biết văn bản có relationship hay không.

Agent không truy cập database trực tiếp. Nó nhận một capability catalog chỉ mô
tả hai entry agent Document Retrieval và Semantic Retrieval:

- Dữ liệu agent có thể truy xuất.
- Các action được hỗ trợ.
- Input bắt buộc và tùy chọn.
- Structured output trả về.
- Điều kiện và chi phí thực thi.

Từ câu hỏi người dùng và capability catalog, Query Planning Agent trả một quyết
định định tuyến theo một trong hai dạng:

- Chỉ Legal Document Retrieval.
- Chỉ Semantic Retrieval.

Nếu agent được chọn là Semantic Retrieval, toàn bộ `chunk_id` hoặc `doc_id` trong
danh sách top-k đạt threshold phải được chuyển sang Legal Document Retrieval để
lấy dữ liệu chính thức.
Hai agent không được chọn đồng thời để chạy độc lập.

Sau mỗi lần Legal Document Retrieval hoàn tất, conditional edge của LangGraph đọc
`documents[].has_relationship`:

- Nếu tất cả đều là `false`, không chạy Legal Relationship Agent.
- Nếu có ít nhất một document là `true`, gọi Legal Relationship Agent với các
  document ID tương ứng.
- Legal Relationship Agent trả metadata đầy đủ của từng node gốc và node trong
  `affected_by`. Với mỗi cặp văn bản bị tác động và văn bản gây tác động, nối thêm
  Legal Document Retrieval: lấy bản ghi `documents` của văn bản gây tác động từ
  PostgreSQL, rồi tìm trong `document_chunks` của văn bản đó bằng tiêu đề hoặc
  số ký hiệu của văn bản bị tác động lấy từ node Neo4j.

Vì vậy, pipeline hoàn chỉnh có thể được mở rộng động thành:

- Legal Document Retrieval → Legal Relationship → Legal Document Retrieval.
- Semantic Retrieval → Legal Document Retrieval.
- Semantic Retrieval → Legal Document Retrieval → Legal Relationship → Legal
  Document Retrieval.

Sau mỗi bước, LangGraph executor đọc structured output để quyết định:

- Kết thúc retrieval.
- Chạy bước tiếp theo do conditional edge xác định.
- Bổ sung Legal Document Retrieval sau Semantic Retrieval.
- Bổ sung Legal Relationship và lần Legal Document Retrieval tiếp theo khi
  `has_relationship = true`.

#### Output fields: `RetrievalPlan`

```json
{
  "query": null,
  "selected_agent": null
}
```

| JSON field | Kiểu | Ý nghĩa |
|---|---|---|
| `query` | `string` | Câu hỏi gốc của người dùng. |
| `selected_agent` | `AgentName` | Entry agent; chỉ được là `LEGAL_DOCUMENT_RETRIEVAL` hoặc `SEMANTIC_RETRIEVAL`. |

Query Planning Agent chỉ chịu trách nhiệm chọn entry agent. Nó
không điều phối Evidence Fusion Agent, Legal Change Extraction Agent, Temporal
Validity Agent hoặc Grounded Answer Agent.

### Legal Document Retrieval Agent

Legal Document Retrieval Agent truy cập PostgreSQL để lấy dữ liệu có cấu trúc và
nguyên văn pháp lý. Agent hỗ trợ các nhóm truy vấn:

- Tìm văn bản bằng `id`, `so_ky_hieu`, tiêu đề hoặc metadata liên quan.
- Lấy chunk theo `doc_id` và `hierarchy_path`.
- Lấy lại chunk chính thức bằng `chunk_id` do Semantic Retrieval Agent trả về.
- Lấy lại bản ghi `documents` trong PostgreSQL cho các văn bản gây tác động do
  Legal Relationship Agent trả về.
- Tìm `document_chunks` của từng văn bản gây tác động bằng tiêu đề hoặc số ký
  hiệu của văn bản bị tác động từ metadata Neo4j; đối chiếu đoạn tìm được với
  loại quan hệ trước khi đưa vào evidence.
- Trả đầy đủ các document và chunk khớp ở lượt này, kể cả khi cùng ID đã được
  trả ở lượt truy xuất semantic; bước truy xuất không khử trùng lặp với lượt trước.
- Đọc `has_relationship` để conditional edge của LangGraph quyết định có cần
  truy vấn graph.

LLM chọn document tool phù hợp và truyền input đã validate. PostgreSQL adapter
sinh truy vấn SQL có tham số; agent không được sinh hoặc thực thi SQL tùy ý.
Agent trả structured output gồm:

- Danh sách văn bản khớp và metadata của chúng.
- Danh sách chunk cùng `content_text` và `hierarchy_path`.
- Trạng thái `has_relationship` của từng văn bản.

#### Output fields: `DocumentEvidence`

```json
{
  "documents": [
    {
      "id": null,
      "title": null,
      "so_ky_hieu": null,
      "ngay_ban_hanh": null,
      "loai_van_ban": null,
      "ngay_co_hieu_luc": null,
      "ngay_het_hieu_luc": null,
      "nganh": null,
      "linh_vuc": null,
      "co_quan_ban_hanh": null,
      "chuc_danh": null,
      "nguoi_ky": null,
      "pham_vi": null,
      "tinh_trang_hieu_luc": null,
      "has_relationship": null
    }
  ],
  "document_chunks": [
    {
      "id": null,
      "qdrant_id": null,
      "chunk_id": null,
      "doc_id": null,
      "chunk_type": null,
      "hierarchy_path": {},
      "content_text": null
    }
  ]
}
```

| JSON field | Kiểu | Ý nghĩa |
|---|---|---|
| `documents` | `array<object>` | Các văn bản khớp với điều kiện truy vấn. |
| `documents[].id` | `string` | ID văn bản. |
| `documents[].title` | `string \| null` | Tên văn bản. |
| `documents[].so_ky_hieu` | `string \| null` | Số ký hiệu văn bản. |
| `documents[].ngay_ban_hanh` | `date \| null` | Ngày ban hành văn bản. |
| `documents[].loai_van_ban` | `string \| null` | Loại văn bản. |
| `documents[].ngay_co_hieu_luc` | `date \| null` | Ngày văn bản bắt đầu có hiệu lực. |
| `documents[].ngay_het_hieu_luc` | `date \| null` | Ngày văn bản hết hiệu lực. |
| `documents[].nganh` | `string \| null` | Ngành của văn bản. |
| `documents[].linh_vuc` | `string \| null` | Lĩnh vực của văn bản. |
| `documents[].co_quan_ban_hanh` | `string \| null` | Cơ quan ban hành văn bản. |
| `documents[].chuc_danh` | `string \| null` | Chức danh người ký. |
| `documents[].nguoi_ky` | `string \| null` | Người ký văn bản. |
| `documents[].pham_vi` | `string \| null` | Phạm vi áp dụng. |
| `documents[].tinh_trang_hieu_luc` | `string \| null` | Trạng thái hiệu lực trong metadata. |
| `documents[].has_relationship` | `boolean` | Văn bản có ít nhất một incoming relationship đã biết hay không. |
| `document_chunks` | `array<object>` | Các row từ bảng `document_chunks`. |
| `document_chunks[].id` | `integer` | Khóa chính nội bộ của row. |
| `document_chunks[].qdrant_id` | `string` | UUID liên kết với point trong Qdrant. |
| `document_chunks[].chunk_id` | `string` | ID duy nhất của chunk. |
| `document_chunks[].doc_id` | `string` | ID văn bản sở hữu chunk. |
| `document_chunks[].chunk_type` | `string \| null` | Loại cấu trúc của chunk. |
| `document_chunks[].hierarchy_path` | `object` | Đường dẫn phân cấp của chunk trong văn bản. |
| `document_chunks[].content_text` | `string` | Nội dung nguyên văn của chunk. |

Đây là nguồn nội dung chính thức của hệ thống. Agent không tìm kiếm ngữ nghĩa,
không duyệt graph và không tự đưa ra kết luận về hiệu lực pháp lý.

### Semantic Retrieval Agent

Semantic Retrieval Agent truy cập Qdrant để tìm chunk gần nghĩa với câu hỏi.
Agent nhận:

- Câu truy vấn ngữ nghĩa.
- Bộ lọc `doc_id` nếu đã xác định được phạm vi văn bản.
- `top_k` và ngưỡng điểm tối thiểu.

LLM gọi `semantic_search` với query và filter phù hợp. Tool dùng embedding
provider để tạo vector, tìm kiếm trong collection `document_chunks` và trả về:

- `qdrant_id`.
- `chunk_id`.
- `doc_id`.
- Điểm tương đồng và thứ hạng.

#### Output fields: `SemanticCandidates`

```json
{
  "matches": [
    {
      "rank": null,
      "qdrant_id": null,
      "chunk_id": null,
      "doc_id": null,
      "score": null
    }
  ]
}
```

| JSON field | Kiểu | Ý nghĩa |
|---|---|---|
| `matches` | `array<object>` | Danh sách chunk ứng viên theo thứ tự liên quan. |
| `matches[].rank` | `integer` | Thứ hạng của ứng viên. |
| `matches[].qdrant_id` | `string` | Point ID trong Qdrant. |
| `matches[].chunk_id` | `string` | ID dùng để lấy lại chunk từ PostgreSQL. |
| `matches[].doc_id` | `string` | ID văn bản chứa chunk. |
| `matches[].score` | `number` | Điểm tương đồng cosine. |

Kết quả chỉ là danh sách ứng viên. Agent không trả nội dung làm evidence chính
thức, không kết luận pháp lý và không tự mở rộng sang Neo4j. Các `chunk_id` được
chọn phải quay lại Legal Document Retrieval Agent để lấy nguyên văn.

### Legal Relationship Agent

Legal Relationship Agent truy cập Neo4j để tìm riêng cho từng văn bản đầu vào
những văn bản đang tác động đến nó. LangGraph executor nối agent vào pipeline sau
khi Legal Document Retrieval Agent trả `has_relationship = true`. Agent chỉ duyệt
theo chiều incoming và nhận:

- Một hoặc nhiều document ID gốc.
- Danh sách loại quan hệ cần lọc.
- Độ sâu tối đa.

Agent có thể truy vấn đủ 15 loại relationship được lưu trong Neo4j. Mỗi
`document_id` đầu vào có một root kết quả riêng, kể cả khi các root liên hệ với
nhau. Agent trả metadata đầy đủ của node root và các node gây tác động. Nếu cần
duyệt sâu, agent tiếp tục truy ngược tới `max_depth`; cạnh của root khác vẫn
phải được trả trong kết quả của chính root đó.

Ví dụ, nếu A bị B tác động, B bị C và E tác động, E bị F tác động thì traversal
phải biểu diễn được toàn bộ cây:

```text
B → A
C → B
E → B
F → E
```

Mỗi document chứa metadata node và danh sách `affected_by`. Mỗi phần tử trong
danh sách là một document đang tác động đến document cha, kèm metadata node,
loại quan hệ và danh sách `affected_by` của chính nó.

#### Output fields: `LegalRelationships`

```json
{
  "documents": [
    {
      "document_id": null,
      "metadata": {
        "title": null, "so_ky_hieu": null, "ngay_ban_hanh": null,
        "loai_van_ban": null, "ngay_co_hieu_luc": null,
        "ngay_het_hieu_luc": null, "nganh": null, "linh_vuc": null,
        "co_quan_ban_hanh": null, "chuc_danh": null, "nguoi_ky": null,
        "pham_vi": null, "tinh_trang_hieu_luc": null,
        "has_relationship": null
      },
      "affected_by": [
        {
          "document_id": null,
          "metadata": {
            "title": null, "so_ky_hieu": null, "ngay_ban_hanh": null,
            "loai_van_ban": null, "ngay_co_hieu_luc": null,
            "ngay_het_hieu_luc": null, "nganh": null, "linh_vuc": null,
            "co_quan_ban_hanh": null, "chuc_danh": null,
            "nguoi_ky": null, "pham_vi": null,
            "tinh_trang_hieu_luc": null, "has_relationship": null
          },
          "relationship": "THAY_THE",
          "name": "thay thế",
          "category": "LEGAL_EFFECT",
          "changes_document": true,
          "affected_by": []
        }
      ]
    }
  ]
}
```

| JSON field | Kiểu | Ý nghĩa |
|---|---|---|
| `documents` | `array<object>` | Danh sách cây quan hệ, mỗi cây tương ứng với một root document. |
| `documents[].document_id` | `string` | ID của root document. |
| `documents[].metadata` | `object` | Toàn bộ metadata có trên node Neo4j của root, gồm tiêu đề và số ký hiệu. |
| `documents[].affected_by` | `array<object>` | Các văn bản tác động trực tiếp đến document cha. |
| `affected_by[].document_id` | `string` | ID văn bản gây tác động. |
| `affected_by[].metadata` | `object` | Toàn bộ metadata có trên node Neo4j của văn bản gây tác động. |
| `affected_by[].relationship` | `RelationshipType` | Loại quan hệ từ văn bản này đến document cha. |
| `affected_by[].name` | `string` | Tên quan hệ gốc trên edge Neo4j. |
| `affected_by[].category` | `RelationshipCategory` | `LEGAL_EFFECT` hoặc `INFORMATIONAL`. |
| `affected_by[].changes_document` | `boolean` | Cờ cho biết cạnh có làm thay đổi văn bản đích. |
| `affected_by[].affected_by` | `array<object>` | Các văn bản tiếp tục tác động đến văn bản này; cấu trúc được lặp đệ quy. |

Agent không tạo relationship mới, không trích xuất nội dung thay đổi và không tự
kết luận trạng thái hiệu lực. Agent phải chống lặp khi graph có cycle; khi gặp
lại một document trong cùng nhánh, agent giữ node đó nhưng không mở rộng tiếp
`affected_by`. Agent không được duyệt quá `max_depth`. Tất cả document ID trong
cây được dùng để xác định cặp văn bản bị tác động và văn bản gây tác động. Legal
Document Retrieval Agent lấy bản ghi của văn bản gây tác động trong PostgreSQL,
sau đó tìm chunk thuộc văn bản này theo tiêu đề hoặc số ký hiệu của văn bản bị
tác động. Metadata Neo4j không thay thế nội dung chính thức từ PostgreSQL.

### Evidence Fusion Agent

Evidence Fusion Agent nhận structured output của tất cả bước đã thực sự chạy sau
khi giai đoạn retrieval hoàn tất. Agent không yêu cầu cả ba retrieval agent đều phải
có output. Agent chỉ combine và deduplicate kết quả:

Các lượt Legal Document Retrieval có thể trả lại cùng document hoặc chunk. Fusion
nhận nguyên các lượt này rồi mới loại trùng; chunk được cả semantic và keyword
search tìm thấy vẫn giữ semantic score của lượt semantic.

- Gộp `documents` từ mọi lần chạy Legal Document Retrieval Agent và loại trùng
  theo `id`.
- Gộp `document_chunks` và loại trùng theo `chunk_id`.
- Ghép `score` từ Semantic Retrieval Agent vào `document_chunks` theo `chunk_id`;
  nếu một chunk có nhiều score thì giữ score cao nhất.
- Gộp các cây từ Legal Relationship Agent theo root `document_id`.
- Giữ metadata của node root và node `affected_by` khi gộp cây; metadata này
  dùng để truy vết truy vấn keyword đã tạo, còn metadata trong `documents` là
  bản ghi PostgreSQL được dùng làm evidence chính thức.
- Trong cùng một `affected_by`, node chỉ được xem là trùng khi có cùng
  `document_id` và `relationship`; các relationship khác nhau giữa cùng hai văn
  bản vẫn được giữ lại.
- Giữ nguyên `name`, `category` và `changes_document` của edge khi merge; nếu
  cùng một edge có property mâu thuẫn thì không tự suy đoán mà phải báo lỗi dữ liệu.
- Merge `affected_by` đệ quy cho các node trùng nhau.

#### Output fields: `RetrievalContext`

```json
{
  "documents": [
    {
      "id": null,
      "title": null,
      "so_ky_hieu": null,
      "ngay_ban_hanh": null,
      "loai_van_ban": null,
      "ngay_co_hieu_luc": null,
      "ngay_het_hieu_luc": null,
      "nganh": null,
      "linh_vuc": null,
      "co_quan_ban_hanh": null,
      "chuc_danh": null,
      "nguoi_ky": null,
      "pham_vi": null,
      "tinh_trang_hieu_luc": null,
      "has_relationship": null
    }
  ],
  "document_chunks": [
    {
      "id": null,
      "qdrant_id": null,
      "chunk_id": null,
      "doc_id": null,
      "chunk_type": null,
      "hierarchy_path": {},
      "content_text": null,
      "semantic_score": null
    }
  ],
  "relationship_trees": [
    {
      "document_id": null,
      "affected_by": [
        {
          "document_id": null,
          "relationship": "THAY_THE",
          "name": "thay thế",
          "category": "LEGAL_EFFECT",
          "changes_document": true,
          "affected_by": []
        }
      ]
    }
  ]
}
```

| JSON field | Kiểu | Ý nghĩa |
|---|---|---|
| `documents` | `array<object>` | Các document đã được hợp nhất; field giữ nguyên như `DocumentEvidence.documents`. |
| `document_chunks` | `array<object>` | Các chunk chính thức đã được hợp nhất; field giữ nguyên như `DocumentEvidence.document_chunks`. |
| `document_chunks[].semantic_score` | `number \| null` | Score cao nhất được ghép từ Semantic Retrieval Agent; `null` nếu chunk không đến từ semantic search. |
| `relationship_trees` | `array<object>` | Các cây quan hệ đã hợp nhất theo root document. |
| `relationship_trees[].document_id` | `string` | ID của root document. |
| `relationship_trees[].metadata` | `object` | Metadata node Neo4j của root, được giữ để truy vết. |
| `relationship_trees[].affected_by` | `array<object>` | Các văn bản tác động trực tiếp đến document cha. |
| `affected_by[].document_id` | `string` | ID văn bản gây tác động. |
| `affected_by[].metadata` | `object` | Metadata node Neo4j của văn bản gây tác động, được giữ để truy vết. |
| `affected_by[].relationship` | `RelationshipType` | Loại quan hệ từ văn bản này đến document cha. |
| `affected_by[].name` | `string` | Tên quan hệ gốc trên edge Neo4j. |
| `affected_by[].category` | `RelationshipCategory` | Nhóm quan hệ pháp lý hoặc thông tin. |
| `affected_by[].changes_document` | `boolean` | Cờ cho biết cạnh có làm thay đổi văn bản đích. |
| `affected_by[].affected_by` | `array<object>` | Các quan hệ ở cấp tiếp theo, lặp đệ quy. |

Agent không truy cập database, không tự tạo document, chunk hoặc relationship và
không flatten cây quan hệ. LLM phải gọi `merge_and_deduplicate_evidence`; tool
deterministic là thành phần duy nhất được combine và deduplicate các retrieval
step đã chạy.

### Legal Change Extraction Agent

Legal Change Extraction Agent đọc nội dung của văn bản nguồn gây tác động để
trích xuất thay đổi cụ thể đối với văn bản đích. Agent nhận từ Evidence Fusion
Agent:

- Các cây `relationship_trees`.
- Metadata trong `documents`.
- Nội dung chính thức trong `document_chunks`.

Agent xác định:

- Hành động pháp lý như bãi bỏ, thay thế, đình chỉ, đính chính hoặc sửa đổi.
- `hierarchy_path` bị tác động.
- Nội dung cũ và nội dung mới nếu văn bản thể hiện rõ.
- Ngày bắt đầu và kết thúc hiệu lực của thay đổi nếu có.
- Chunk nguồn hỗ trợ cho từng thay đổi.
- Mức độ tin cậy của kết quả trích xuất.

#### Output fields: `DocumentChangeResult`

```json
{
  "document_change_trees": [
    {
      "document_id": null,
      "affected_by": [
        {
          "document_id": null,
          "relationship": "THAY_THE",
          "name": "thay thế",
          "category": "LEGAL_EFFECT",
          "changes_document": true,
          "changes": [
            {
              "action": null,
              "target_hierarchy_path": {},
              "old_text": null,
              "new_text": null,
              "effective_from": null,
              "effective_to": null,
              "source_chunk_ids": [],
              "confidence": null
            }
          ],
          "affected_by": []
        }
      ]
    }
  ]
}
```

| JSON field | Kiểu | Ý nghĩa |
|---|---|---|
| `document_change_trees` | `array<object>` | Các cây relationship đã được bổ sung kết quả trích xuất thay đổi. |
| `document_change_trees[].document_id` | `string` | ID của root document. |
| `document_change_trees[].affected_by` | `array<object>` | Các văn bản tác động trực tiếp đến document cha. |
| `affected_by[].document_id` | `string` | ID văn bản gây tác động; đây là source document của các `changes`. |
| `affected_by[].relationship` | `RelationshipType` | Loại quan hệ từ văn bản này đến document cha. |
| `affected_by[].name` | `string` | Tên quan hệ gốc trên edge Neo4j. |
| `affected_by[].category` | `RelationshipCategory` | Nhóm quan hệ pháp lý hoặc thông tin. |
| `affected_by[].changes_document` | `boolean` | Cờ xác nhận cạnh có làm thay đổi văn bản đích. |
| `affected_by[].changes` | `array<object>` | Các thay đổi mà văn bản này tạo ra đối với document cha. |
| `changes[].action` | `ChangeAction` | Hành động cụ thể được trích xuất từ nội dung. |
| `changes[].target_hierarchy_path` | `object \| null` | Vị trí phân cấp bị tác động. |
| `changes[].old_text` | `string \| null` | Nội dung cũ nếu xác định được. |
| `changes[].new_text` | `string \| null` | Nội dung mới nếu xác định được. |
| `changes[].effective_from` | `date \| null` | Ngày thay đổi bắt đầu có hiệu lực. |
| `changes[].effective_to` | `date \| null` | Ngày thay đổi chấm dứt hiệu lực. |
| `changes[].source_chunk_ids` | `array<string>` | Các chunk nguồn hỗ trợ thay đổi. |
| `changes[].confidence` | `number` | Mức độ tin cậy của kết quả trích xuất. |
| `affected_by[].affected_by` | `array<object>` | Các văn bản tiếp tục tác động đến văn bản này; cấu trúc lặp đệ quy. |

Trong mỗi node `affected_by`, source document là `document_id` của node và target
document là `document_id` của node cha. Agent chỉ được trích xuất thay đổi trong
phạm vi cây relationship đầu vào. Agent không được tự tạo quan hệ mới, tự suy
đoán văn bản đích hoặc quyết định nội dung nào đang có hiệu lực tại ngày người
dùng hỏi.

Change Extraction phải giữ nguyên mọi node trong cây. Agent chỉ thêm `changes`
cho bảy quan hệ legal-effect. Với quan hệ informational, hoặc khi không có bằng
chứng về thay đổi cụ thể, node vẫn được giữ và `changes=[]`.

### Temporal Validity Agent

Temporal Validity Agent dùng LLM để chọn và gọi `run_temporal_rule_engine`; rule
engine deterministic xác định trạng thái pháp lý tại thời điểm người dùng yêu
cầu. Agent nhận:

- Ngày cần đánh giá.
- Metadata hiệu lực của văn bản.
- Nội dung gốc.
- Các thay đổi đã được Legal Change Extraction Agent trích xuất.

Agent sắp xếp sự kiện theo thời gian, lọc sự kiện chưa có hiệu lực hoặc đã hết
hiệu lực và áp dụng thay đổi theo thứ tự. Agent trả về:

- Trạng thái hiệu lực của từng văn bản.
- Nội dung có hiệu lực tương ứng với từng `hierarchy_path` tại ngày được hỏi.
- Danh sách thay đổi đã áp dụng.
- Xung đột, ngày hiệu lực bị thiếu và trường hợp không thể xác định.

Temporal phải đánh giá mọi document trong `retrieval_context`, kể cả document
chỉ có quan hệ informational hoặc node có `changes=[]`. Với các document này,
rule engine vẫn xác định hiệu lực cơ sở từ metadata như `ngay_co_hieu_luc`,
`ngay_het_hieu_luc` và `tinh_trang_hieu_luc`; danh sách rỗng chỉ có nghĩa là
không có sự kiện thay đổi bổ sung để áp dụng.

#### Output fields: `ValidityDecision`

```json
{
  "as_of_date": null,
  "document_results": [
    {
      "doc_id": null,
      "status": null
    }
  ],
  "hierarchy_results": [
    {
      "doc_id": null,
      "hierarchy_path": {},
      "status": null,
      "effective_text": null,
      "valid_from": null,
      "valid_to": null,
      "applied_source_chunk_ids": []
    }
  ],
  "conflicts": [
    {
      "doc_id": null,
      "hierarchy_path": null,
      "source_chunk_ids": [],
      "reason": null
    }
  ],
  "missing_effective_dates": [
    {
      "doc_id": null,
      "source_chunk_ids": [],
      "missing_fields": [],
      "reason": null
    }
  ]
}
```

| JSON field | Kiểu | Ý nghĩa |
|---|---|---|
| `as_of_date` | `date` | Ngày được dùng để xác định hiệu lực. |
| `document_results` | `array<object>` | Kết quả hiệu lực ở cấp văn bản. |
| `document_results[].doc_id` | `string` | ID văn bản được đánh giá. |
| `document_results[].status` | `ValidityStatus` | Trạng thái của văn bản tại `as_of_date`. |
| `hierarchy_results` | `array<object>` | Kết quả hiệu lực theo từng `hierarchy_path`. |
| `hierarchy_results[].doc_id` | `string` | ID văn bản chứa hierarchy. |
| `hierarchy_results[].hierarchy_path` | `object` | Đường dẫn phân cấp được đánh giá. |
| `hierarchy_results[].status` | `ValidityStatus` | Trạng thái của nội dung tại `as_of_date`. |
| `hierarchy_results[].effective_text` | `string \| null` | Nội dung có hiệu lực tại ngày được hỏi. |
| `hierarchy_results[].valid_from` | `date \| null` | Ngày nội dung bắt đầu có hiệu lực. |
| `hierarchy_results[].valid_to` | `date \| null` | Ngày nội dung chấm dứt hiệu lực. |
| `hierarchy_results[].applied_source_chunk_ids` | `array<string>` | Các chunk nguồn của những thay đổi đã được áp dụng để tạo kết quả. |
| `conflicts` | `array<ValidityConflict>` | Các thay đổi xung đột chưa giải quyết. |
| `conflicts[].doc_id` | `string` | ID văn bản có thay đổi xung đột. |
| `conflicts[].hierarchy_path` | `object \| null` | Vị trí nội dung xảy ra xung đột; `null` nếu xung đột ở cấp văn bản. |
| `conflicts[].source_chunk_ids` | `array<string>` | Các chunk nguồn tạo ra xung đột. |
| `conflicts[].reason` | `string` | Lý do rule engine không thể tự giải quyết xung đột. |
| `missing_effective_dates` | `array<MissingEffectiveDate>` | Sự kiện thiếu dữ liệu thời gian cần thiết. |
| `missing_effective_dates[].doc_id` | `string` | ID văn bản chịu tác động của sự kiện. |
| `missing_effective_dates[].source_chunk_ids` | `array<string>` | Các chunk nguồn mô tả sự kiện. |
| `missing_effective_dates[].missing_fields` | `array<string>` | Các trường ngày bị thiếu, ví dụ `effective_from` hoặc `effective_to`. |
| `missing_effective_dates[].reason` | `string` | Giải thích vì sao dữ liệu thời gian là bắt buộc cho quyết định. |

Quyết định của rule engine không được LLM thay đổi. Khi dữ liệu thời gian không
đủ hoặc có xung đột chưa giải quyết, agent phải trả trạng thái không xác định
hoặc một phần thay vì tự suy đoán.

## LangGraph orchestration

Mỗi agent là một LangGraph node và dùng runtime chung được tạo bởi
`create_agent(model, tools, response_format=...)`. Graph giữ typed workflow state,
không chuyển trực tiếp object database client giữa các node. Conditional edge
thực hiện các ràng buộc sau:

- Initial retrieval chỉ đi vào Legal Document Retrieval hoặc Semantic Retrieval.
- Semantic Retrieval luôn quay qua Legal Document Retrieval để lấy evidence gốc.
- Legal Relationship chỉ chạy khi document evidence có `has_relationship=true`.
- Retrieval hoàn tất mới đi qua Fusion → Change Extraction → Temporal Validity →
  Grounded Answer.
- Retry, timeout và error mapping được áp dụng theo node/tool; không cho model tự
  bỏ qua lỗi validation.

Model có thể chọn tool và tham số trong phạm vi prompt, nhưng LangGraph vẫn quyết
định node nào được phép chạy. Vì vậy tool calling không thay thế các conditional
edge và invariant cấp workflow.

### Grounded Answer Agent

Grounded Answer Agent kiểm chứng evidence và tạo câu trả lời cuối. Agent nhận:

- Câu hỏi gốc và ngày cần đánh giá.
- Retrieval context đã hợp nhất.
- Kết quả trích xuất thay đổi.
- Kết quả xác định hiệu lực theo thời gian.

Agent thực hiện:

- Tách câu trả lời dự kiến thành các claim có thể kiểm chứng.
- Gắn mỗi claim với document ID và chunk nguồn.
- Loại claim không có evidence hoặc mâu thuẫn với kết quả rule engine.
- Tổng hợp câu trả lời chỉ từ các claim đã được chấp nhận.
- Gắn trích dẫn và trạng thái hiệu lực cho các claim được chấp nhận.

#### Output fields: `GroundedLegalAnswer`

```json
{
  "answer": null,
  "as_of_date": null,
  "supported_claims": [
    {
      "claim_id": null,
      "claim": null,
      "doc_ids": [],
      "source_chunk_ids": []
    }
  ],
  "citations": [
    {
      "citation_id": null,
      "doc_id": null,
      "chunk_id": null,
      "quote": null
    }
  ],
  "rejected_claims": [
    {
      "claim_id": null,
      "claim": null,
      "reason": null,
      "doc_ids": [],
      "source_chunk_ids": []
    }
  ]
}
```

| JSON field | Kiểu | Ý nghĩa |
|---|---|---|
| `answer` | `string \| null` | Câu trả lời cuối đã được kiểm chứng. |
| `as_of_date` | `date \| null` | Ngày hiệu lực được dùng trong câu trả lời. |
| `supported_claims` | `array<object>` | Các claim có đủ evidence hỗ trợ. |
| `supported_claims[].claim_id` | `string` | ID duy nhất của claim. |
| `supported_claims[].claim` | `string` | Nội dung claim đã được kiểm chứng. |
| `supported_claims[].doc_ids` | `array<string>` | Các văn bản hỗ trợ claim. |
| `supported_claims[].source_chunk_ids` | `array<string>` | Các chunk hỗ trợ claim. |
| `citations` | `array<object>` | Trích dẫn được dùng trong câu trả lời. |
| `citations[].citation_id` | `string` | ID duy nhất của trích dẫn. |
| `citations[].doc_id` | `string` | ID văn bản được trích dẫn. |
| `citations[].chunk_id` | `string` | ID chunk chứa nội dung trích dẫn. |
| `citations[].quote` | `string` | Đoạn nguyên văn hỗ trợ claim. |
| `rejected_claims` | `array<RejectedClaim>` | Claim bị loại và lý do bị loại. |
| `rejected_claims[].claim_id` | `string` | ID duy nhất của claim bị loại. |
| `rejected_claims[].claim` | `string` | Nội dung claim bị loại. |
| `rejected_claims[].reason` | `string` | Lý do claim không được đưa vào câu trả lời cuối. |
| `rejected_claims[].doc_ids` | `array<string>` | Các document đã được xem xét khi kiểm chứng claim. |
| `rejected_claims[].source_chunk_ids` | `array<string>` | Các chunk đã được xem xét khi kiểm chứng claim. |

Agent không được tạo thêm căn cứ pháp lý, relationship hoặc quyết định hiệu lực
mới. Nếu evidence không đủ, `answer` phải để `null` và claim cùng lý do bị loại
phải được ghi trong `rejected_claims`.

## Enum dùng chung

Các enum được truyền dưới dạng chuỗi JSON ổn định. Tên tiếng Việt chỉ dùng để
hiển thị; các agent không được tự tạo thêm giá trị ngoài danh sách dưới đây.

### `AgentName`

- `QUERY_PLANNING`
- `LEGAL_DOCUMENT_RETRIEVAL`
- `SEMANTIC_RETRIEVAL`
- `LEGAL_RELATIONSHIP`
- `EVIDENCE_FUSION`
- `LEGAL_CHANGE_EXTRACTION`
- `TEMPORAL_VALIDITY`
- `GROUNDED_ANSWER`

### `RelationshipType`

- `BAI_BO`
- `BAN_DICH`
- `CAN_CU`
- `DAN_CHIEU`
- `DINH_CHI_THI_HANH`
- `DINH_CHINH`
- `HOP_NHAT`
- `HUONG_DAN_AP_DUNG`
- `QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH`
- `SUA_DOI_BO_SUNG`
- `TAM_NGUNG_HIEU_LUC`
- `THAY_THE`
- `BO_SUNG`
- `GIAI_THICH`
- `CONG_BO`

### `RelationshipCategory`

- `LEGAL_EFFECT`
- `INFORMATIONAL`

### `ChangeAction`

`ChangeAction` chỉ dùng bảy mã legal-effect (`BAI_BO`, `DINH_CHI_THI_HANH`,
`DINH_CHINH`, `SUA_DOI_BO_SUNG`, `TAM_NGUNG_HIEU_LUC`, `THAY_THE`, `BO_SUNG`).
Các relationship informational không tạo `Change`.

### `ValidityStatus`

- `CHUA_CO_HIEU_LUC`
- `CON_HIEU_LUC`
- `HET_HIEU_LUC_MOT_PHAN`
- `HET_HIEU_LUC_TOAN_BO`
- `TAM_NGUNG_HIEU_LUC`
- `KHONG_XAC_DINH`

### `DocumentRetrievalAction`

- `FIND_DOCUMENTS`
- `GET_DOCUMENTS_BY_IDS`
- `GET_CHUNKS_BY_DOCUMENT`
- `GET_CHUNKS_BY_IDS`
- `SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD`

## Input contracts

### `QueryPlanningRequest`

| Field | Kiểu | Bắt buộc | Ý nghĩa |
|---|---|---|---|
| `query` | `string` | Có | Câu hỏi gốc của người dùng. |
| `capability_catalog` | `array<RetrievalCapability>` | Có | Danh mục khả năng của các retrieval agent. |

Mỗi `RetrievalCapability` gồm `agent`, `description`, `actions`,
`required_inputs`, `optional_inputs`, `output_contract`, `execution_conditions`
và `estimated_cost`. Catalog chỉ mô tả retrieval agent; planner không được dùng
nó để điều phối các agent reasoning sau retrieval.

### `DocumentRetrievalRequest`

| Field | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `action` | `DocumentRetrievalAction` | Bắt buộc | Thao tác truy xuất cần thực hiện. |
| `document_ids` | `array<string>` | `[]` | ID văn bản cần lấy. |
| `so_ky_hieu` | `string \| null` | `null` | Số ký hiệu cần tìm chính xác. |
| `title` | `string \| null` | `null` | Tiêu đề hoặc cụm tiêu đề cần tìm. |
| `metadata_filters` | `object` | `{}` | Bộ lọc metadata có cấu trúc. |
| `chunk_ids` | `array<string>` | `[]` | Chunk ID cần lấy nguyên văn. |
| `hierarchy_path` | `object \| null` | `null` | Giới hạn hierarchy trong một văn bản. |
| `affected_document_id` | `string \| null` | `null` | ID văn bản bị tác động, dùng để truy vết cặp quan hệ khi tìm chunk. |
| `keyword` | `string \| null` | `null` | Tiêu đề hoặc số ký hiệu của văn bản bị tác động lấy từ metadata Neo4j. |

Với `SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD`, `document_ids` chứa ID của văn bản gây
tác động, `affected_document_id` và `keyword` là bắt buộc. PostgreSQL adapter
lọc `document_chunks.doc_id` theo văn bản gây tác động và tìm `keyword` trong
`content_text` bằng truy vấn có tham số. Có thể thử lần lượt số ký hiệu và tiêu
đề; kết quả phải được đọc để xác nhận nội dung thể hiện quan hệ đã tìm thấy.

### `SemanticRetrievalRequest`

| Field | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `query` | `string` | Bắt buộc | Câu truy vấn dùng để tạo embedding. |
| `doc_ids` | `array<string> \| null` | `null` | Giới hạn tìm kiếm trong các văn bản đã xác định. |
| `top_k` | `integer >= 1` | `10` | Số ứng viên tối đa. |
| `min_score` | `number [-1, 1] \| null` | `null` | Ngưỡng cosine tối thiểu. |

### `RelationshipRetrievalRequest`

| Field | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `document_ids` | `array<string>` không rỗng | Bắt buộc | Các root document cần duyệt incoming. |
| `relationship_types` | `array<RelationshipType>` | Toàn bộ 15 loại | Các loại quan hệ được phép duyệt. |
| `max_depth` | `integer >= 1` | `5` | Độ sâu traversal tối đa. |

### `EvidenceFusionRequest`

| Field | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `document_evidence` | `array<DocumentEvidence>` | `[]` | Output của mọi lần chạy Legal Document Retrieval. |
| `semantic_candidates` | `array<SemanticCandidates>` | `[]` | Output của mọi lần chạy Semantic Retrieval. |
| `legal_relationships` | `array<LegalRelationships>` | `[]` | Output của mọi lần chạy Legal Relationship. |

### `ChangeExtractionRequest`

| Field | Kiểu | Bắt buộc | Ý nghĩa |
|---|---|---|---|
| `retrieval_context` | `RetrievalContext` | Có | Evidence đã hợp nhất để trích xuất thay đổi. |

### `TemporalValidityRequest`

| Field | Kiểu | Bắt buộc | Ý nghĩa |
|---|---|---|---|
| `as_of_date` | `date` | Có | Ngày cần xác định hiệu lực. |
| `retrieval_context` | `RetrievalContext` | Có | Metadata và nội dung gốc chính thức. |
| `document_changes` | `DocumentChangeResult` | Có | Các thay đổi đã được trích xuất. |

### `GroundedAnswerRequest`

| Field | Kiểu | Bắt buộc | Ý nghĩa |
|---|---|---|---|
| `query` | `string` | Có | Câu hỏi gốc của người dùng. |
| `as_of_date` | `date \| null` | Có | Ngày đánh giá hoặc `null` nếu câu hỏi không phụ thuộc thời gian. |
| `retrieval_context` | `RetrievalContext` | Có | Evidence chính thức đã hợp nhất. |
| `document_changes` | `DocumentChangeResult` | Có | Cây thay đổi pháp lý. |
| `validity_decision` | `ValidityDecision` | Có | Kết quả bắt buộc từ temporal rule engine. |
