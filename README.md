# VNLegalAgent

**Hỏi đáp pháp luật Việt Nam có truy xuất nguồn, trích dẫn điều khoản và kiểm tra hiệu lực theo thời điểm.**

Hệ thống dùng 7 agent để lập kế hoạch, tìm văn bản, truy xuất nội dung, duyệt quan hệ pháp lý, phân tích bằng chứng, kiểm tra hiệu lực và tạo câu trả lời. Các baseline BM25, Dense RAG, Hybrid RAG và Agentic RAG dùng chung kho dữ liệu để đối chiếu.

![Kiến trúc VNLegalAgent](figures/architecture.png)

| Thành phần | Vai trò |
|---|---|
| PostgreSQL | Metadata văn bản và nội dung chunk dùng làm nguồn trích dẫn |
| Qdrant | Chỉ tìm kiếm vector dày (dense) với hai phiên bản embedding V1/V2; không còn vector thưa |
| BM25 | Chỉ mục từ khóa cục bộ trong tiến trình (ma trận thưa CSR, không nằm trong Qdrant), kết hợp với vector trong Hybrid Retrieval |
| Neo4j | Quan hệ sửa đổi, bổ sung, bãi bỏ và các liên kết giữa văn bản |
| NVIDIA API | LLM phục vụ lập kế hoạch, gọi công cụ, phân tích và trả lời |
| ONNX Runtime | Chạy embedding và reranker cục bộ |

## Kết quả so sánh với baseline

| Hệ thống | Answer Correctness | Citation Accuracy | Validity Accuracy | Context Recall | Thời gian TB (giây/câu) |
|---|---|---|---|---|---|
| BM25 + LLM | 0,612 | 0,242 | 0,625 | 0,620 | 5,0 |
| Naive RAG (dense) | 0,618 | 0,221 | 0,588 | 0,610 | 4,8 |
| Hybrid RAG (BM25 + dense, không rerank) | 0,666 | 0,296 | 0,617 | 0,704 | 5,1 |
| Agentic RAG (SQL + vector, không đồ thị) | 0,636 | 0,300 | 0,604 | 0,562 | 21,5 |
| Agentic RAG + đồ thị (SQL + vector + Neo4j) | 0,557 | 0,233 | 0,683 | 0,449 | 30,0 |
| **VNLegalAgent (Multi-agent, top 20, không rerank)** | **0,703** | **0,454** | **0,933** | **0,859** | 165,3 |

Answer Correctness của VNLegalAgent được chấm lại theo cách đếm nhận định chặt hơn, còn năm baseline vẫn theo lượt chấm trước, nên cột này chưa so sánh trực tiếp được; 17 câu của VNLegalAgent chưa có câu trả lời ở lượt đầu đã được chạy lại. Định nghĩa metric, thời gian trung vị/P95, nhóm 120 câu có thay đổi nguồn và các hạn chế (nhãn do một người gán, chưa có chuyên gia pháp lý duyệt) xem [thiết kế so sánh baseline](docs/baseline-comparison.md). Cách chạy lại ở mục [Test từng agent và các baseline](#test-từng-agent-và-các-baseline).

## Tải dữ liệu và mô hình (làm trước tiên)

Corpus, embedding và mô hình ONNX không nằm trong repo. Tải về từ **<https://drive.google.com/drive/folders/1I3vzTAizTtOmZQSP6VEQRjMskaqeg14R?usp=sharing>** trước khi nạp DB, và đặt sao cho đường dẫn khớp `EMBEDDING_MODEL_DIR`, `RERANKER_MODEL_DIR`, `BM25_INDEX_DIR` trong file cấu hình môi trường. Dung lượng khoảng 30 GB, trong đó hai file embedding chiếm 28 GB (mỗi file ~14 GB); chừa thêm chỗ cho Docker volume.

### Cấu trúc thư mục `data/`

```text
data/
├── cleaned/                                   # Dữ liệu đã làm sạch
│   ├── metadata.parquet                       #   Metadata văn bản        → nạp Neo4j, PostgreSQL
│   ├── relationships.parquet                  #   Quan hệ giữa văn bản    → nạp Neo4j
│   └── content.parquet                        #   Nội dung văn bản
├── processed/                                 # Chunk và embedding (~28 GB)
│   ├── document_chunks.json                   #   Các chunk đã chia
│   ├── document_chunk_embeddings.V1.jsonl     #   Embedding V1 → Qdrant `document_chunks_full`
│   └── document_chunk_embeddings.V2.jsonl     #   Embedding V2 → Qdrant `document_chunks_full_v2`
├── models/                                    # Mô hình ONNX chạy cục bộ (~1 GB)
│   ├── bge-m3-smoke/                          #   Embedding truy vấn
│   └── bge-reranker-v2-m3/                    #   Reranker (cần GPU CUDA)
├── bm25/                                      # Chỉ mục BM25; loader dựng lại từ PostgreSQL nếu thiếu
├── raw/                                       # Dữ liệu thô từ crawler (chỉ cần để chạy lại crawler/processing)
└── eda/                                       # Báo cáo khám phá dữ liệu (không bắt buộc)
```

Để **nạp DB và chạy truy xuất**, bắt buộc phải có `cleaned/`, `processed/` và `models/`. `raw/` và `eda/` chỉ dùng khi chạy lại pipeline trong `crawler/` và `processing/`.

## Cài đặt

 Chạy các lệnh dưới đây bằng **PowerShell tại thư mục gốc dự án**, trừ khi có hướng dẫn chuyển thư mục.

> **Bắt buộc cài Python 3.12**. Python 3.11 trở xuống hoặc 3.13 trở lên không cài được backend. Có thể cài 3.12 song song với bản khác và chọn bằng `py -3.12` (Windows) hoặc `python3.12` (Linux/macOS). Kiểm tra bằng `py -3.12 --version`.

### Môi trường CPU

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e ./backend
Copy-Item .env.example .env
```

Lệnh cài editable (`-e ./backend`) giúp các script import được `vnlegalagent` từ mọi thư mục. `--no-deps` dùng lại các thư viện đã cài từ requirements.

Trên Linux/macOS, tạo môi trường bằng `python3.12 -m venv .venv`, thay đường dẫn Python bằng `.venv/bin/python` và dùng `cp .env.example .env`.

### Cần cài những gói nào?

| File | Nội dung |
|---|---|
| `requirements.txt` | Bộ cài CPU: common + backend + `onnxruntime` |
| `requirements-common.txt` | Crawler và xử lý dữ liệu: Scrapy, PyArrow, lxml, NumPy, tokenizers, Hugging Face Hub |
| `requirements-backend.txt` | LangChain/LangGraph, `langchain-openai`, HTTPX, Pydantic, driver DB, SciPy và công cụ test/lint |
| `requirements-gpu.txt` | Common + backend + ONNX Runtime GPU |

**Sau khi cài `requirements.txt`, không cần cài riêng `langchain-openai`, `httpx` hay `pytest`.** Các gói này đã nằm trong danh sách phụ thuộc. `langchain-openai` phục vụ agent gọi công cụ qua API NVIDIA tương thích OpenAI; HTTPX phục vụ LLM client.

Kiểm tra môi trường:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import vnlegalagent, langchain_openai, httpx, asyncpg, qdrant_client, neo4j, onnxruntime; print('Dependencies OK')"
```

### Môi trường GPU NVIDIA (optional)

Trong môi trường ảo mới, dùng lệnh sau **thay cho** bước cài `requirements.txt`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e ./backend
.\.venv\Scripts\python.exe -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

Cần driver NVIDIA phù hợp; trên Windows cần Microsoft Visual C++ Runtime. Không cài đồng thời `onnxruntime` và `onnxruntime-gpu` trong cùng môi trường. GPU hoạt động khi danh sách provider có `CUDAExecutionProvider`. PyTorch không bắt buộc cho pipeline ONNX; runner Transformers trong `notebooks/kaggle/` có bộ phụ thuộc riêng.

### Công cụ test và lint

Không cần cài thêm: `pytest`, `ruff`, `mypy` và các gói test khác đã nằm trong `requirements-backend.txt`, nên có sẵn sau khi cài `requirements.txt` hoặc `requirements-gpu.txt`. Kiểm tra nhanh:

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest tests/unit
cd ..
```

## Cấu hình `.env`

Tạo `.env` từ file mẫu rồi điền giá trị, và khởi động lại script hoặc `docker compose up -d` sau mỗi lần sửa:

```powershell
Copy-Item .env.example .env
```

**Bắt buộc tự điền** (file mẫu để trống, các biến còn lại đã có giá trị dùng được): `NVIDIA_API_KEY` (lấy từ tài khoản NVIDIA), `POSTGRES_PASSWORD` và `NEO4J_PASSWORD` (tự đặt, Docker dùng chính các giá trị này để tạo DB).

| Nhóm | Biến (mặc định) | Ý nghĩa |
|---|---|---|
| Kết nối DB | `POSTGRES_HOST` (`localhost`), `POSTGRES_PORT` (`5432`), `POSTGRES_USER` (`vnla`), `POSTGRES_DB` (`vnla_full`), `QDRANT_URL` (`http://localhost:6333`), `NEO4J_URI` (`bolt://localhost:7687`), `NEO4J_USER` (`neo4j`) | Khớp `docker-compose.yml`, thường không cần đổi |
| LLM | `NVIDIA_MODEL` (`nvidia/nemotron-3.5-lightning-30b-a3b`), `NVIDIA_BASE_URL` (`https://integrate.api.nvidia.com/v1`), `NVIDIA_REASONING_EFFORT` (`off`) | Mô hình, endpoint tương thích OpenAI và mức suy luận |
| Tốc độ và retry | `NVIDIA_REQUESTS_PER_MINUTE` (`35`), `NVIDIA_TIMEOUT_SECONDS` (`120`), `NVIDIA_MAX_ATTEMPTS` (`8`), `NVIDIA_RETRY_INITIAL/MAX/JITTER_SECONDS` (`30`/`120`/`10`), `NVIDIA_MAX_OUTPUT_TOKENS` (`12288`), `NVIDIA_AGENT_TIMEOUT_SECONDS` (`5`) | Giới hạn request/phút, timeout, số lần thử và thời gian chờ giữa các lần thử lại, số token đầu ra tối đa |
| Mô hình cục bộ | `EMBEDDING_MODEL_DIR` (`data/models/bge-m3-smoke`), `RERANKER_MODEL_DIR` (`data/models/bge-reranker-v2-m3`), `BM25_INDEX_DIR` (`data/bm25`) | Đường dẫn tính từ gốc repo, trỏ vào dữ liệu đã tải |
| Embedding | `EMBEDDING_VERSION` (`v2`) | Chọn bộ embedding (và collection Qdrant tương ứng) dùng khi chạy e2e và truy xuất: `v1` là `document_chunks_full`, `v2` là `document_chunks_full_v2`. Cả hai đã nạp sẵn, đổi giá trị này là đổi bộ embedding chạy |

### Cấu hình tốt nhất cho e2e

Workflow e2e đọc các biến này. Script test riêng của 4 agent có nhiều biến thể (Query Planning, Legal Document Retrieval, Hybrid Retrieval, Legal Relationship Retrieval) chạy **tất cả** biến thể rồi ghi bảng so sánh; bảng dưới là biến thể tốt nhất đã chọn. Ba agent còn lại chỉ có một cấu hình.

| Biến | Mặc định | Giá trị chọn được |
|---|---|---|
| `QUERY_PLANNING_PROMPT` | `zero_shot_rules` | `zero_shot_description`, `zero_shot_rules`, `few_shot` |
| `LEGAL_DOCUMENT_RETRIEVAL_MODE` | `agent` | `deterministic`, `ladder`, `agent` |
| `HYBRID_RETRIEVAL_RERANK` | `true` | `true`, `false`. Chỉ có tác dụng khi có GPU CUDA, không có thì tự tắt |
| `HYBRID_RETRIEVAL_RERANK_TOP_K` | `200` | Số ứng viên sau RRF đưa vào reranker (cross-encoder) |
| `HYBRID_TOP_K` | `20` | Số chunk cuối cùng Hybrid Retrieval trả ra, cũng là số đoạn đưa vào prompt |
| `LEGAL_RELATIONSHIP_RETRIEVAL_MAX_DEPTH` | `5` | Độ sâu BFS tối đa trong Neo4j, không giới hạn số văn bản (độ sâu 5 cho recall 1.0) |
| `LEGAL_RELATIONSHIP_RETRIEVAL_TEST_DEPTHS` | `[1,2,3,5]` | Các độ sâu script test so sánh; mốc đối chiếu là độ sâu lớn nhất |

### Chạy thử và baseline

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `TEST_LIMIT` | tắt | Chỉ chạy N câu đầu; bỏ `#` để bật, ví dụ `TEST_LIMIT=5` |
| `TEST_CONCURRENCY` | `3` | Test từng agent: số câu chạy song song |
| `E2E_CONCURRENCY` | `3` | e2e: số câu song song (`1` là tuần tự); mọi lần gọi LLM dùng chung hạn mức `NVIDIA_REQUESTS_PER_MINUTE` |
| `E2E_DATASET` | `dataset/e2e/e2e_240.jsonl` | Tập câu hỏi cho e2e và baseline |
| `RAG_MODE` / `RAG_TOP_K` | `bm25` / `20` | `baseline_rag.py`: `bm25`, `dense` hoặc `hybrid`; số đoạn đưa vào prompt |
| `AGENTIC_MAX_STEPS` / `AGENTIC_GRAPH` | `8` / `0` | `baseline_agentic_rag.py`: số bước tối đa; `1` thêm công cụ `get_relationships` (Neo4j) |

Các biến chạy thử và baseline đang để chú thích trong `.env.example`; bỏ `#` để dùng. Kết quả ghi vào `results/agent-tests/<agent>/<model>/run_N/` và `results/e2e/<tập>/<model>/run_N/`; run dở của cùng model tự chạy tiếp, run đã đủ thì mở run mới.

**Lần đầu:** đặt `TEST_LIMIT=5` và `E2E_CONCURRENCY=1` để thử. Gặp HTTP 429 thì giảm `NVIDIA_REQUESTS_PER_MINUTE` và tăng thời gian chờ retry. Muốn chạy đủ dataset thì bỏ `TEST_LIMIT` ở cả `.env` lẫn terminal.

## Dựng và nạp cơ sở dữ liệu

Từ thư mục gốc, khởi động Docker rồi chạy:

```powershell
docker compose up -d --build
docker compose logs -f loader
```

Service `loader` chạy một lần rồi thoát. Khi các bước đã hoàn tất, loader ở trạng thái exited là bình thường. Script hỗ trợ bỏ qua phần đã nạp đủ và tiếp tục phần còn dở.

| Bước | Đích | Nguồn |
|---|---|---|
| 1 | Neo4j: văn bản và cạnh quan hệ | `metadata.parquet`, `relationships.parquet` |
| 2 | PostgreSQL + Qdrant `document_chunks_full` | Embedding V1 |
| 3 | Qdrant `document_chunks_full_v2` | Embedding V2 |
| 4 | Chỉ mục BM25 cục bộ (`data/bm25`) | Nội dung từ PostgreSQL, không dùng Qdrant |

Kiểm tra dịch vụ và hai collection:

```powershell
docker compose ps
Invoke-RestMethod http://localhost:6333/collections
.\.venv\Scripts\python.exe -m vnlegalagent.cli health
```

Cổng mặc định: PostgreSQL `5432`, pgAdmin `5050`, Qdrant `6333`, Neo4j HTTP `7474` và Bolt `7687`.

### Giao diện web của các DB

| DB | Link | Đăng nhập |
|---|---|---|
| Qdrant | http://localhost:6333/dashboard | Không cần đăng nhập. |
| Neo4j | http://localhost:7474 | Connect URL `bolt://localhost:7687`, user `neo4j`, mật khẩu là `NEO4J_PASSWORD` trong `.env`. |
| PostgreSQL (qua pgAdmin) | http://localhost:5050 | Xem hướng dẫn bên dưới. |

PostgreSQL không có web riêng nên dùng pgAdmin, đã được dựng sẵn cùng `docker compose up -d`.

1. **Đăng nhập pgAdmin:** email `admin@example.com`, mật khẩu `admin`. Muốn đổi, thêm `PGADMIN_EMAIL` và `PGADMIN_PASSWORD` vào `.env` (mẫu chú thích trong `.env.example`) trước lần chạy đầu; không thêm thì dùng mặc định.
2. **Mở server Postgres:** ở cột trái, bấm vào server `VNLegalAgent (Postgres)` (đã khai báo sẵn trong [docker/pgadmin-servers.json](docker/pgadmin-servers.json)).
3. **Nhập mật khẩu Postgres:** pgAdmin hỏi mật khẩu, nhập `POSTGRES_PASSWORD` trong `.env` (khác mật khẩu pgAdmin ở bước 1) và tick *Save Password* để lần sau không phải nhập lại.
4. Dữ liệu nằm ở `Databases > vnla_full > Schemas > public > Tables`.

Server cấu hình sẵn chỉ được nạp khi volume `pgadmindata` còn trống. Nếu đổi `PGADMIN_EMAIL` hoặc `PGADMIN_PASSWORD` sau khi đã chạy, hãy xóa volume này (`docker compose rm -sf pgadmin`, rồi `docker volume rm <tên-project>_pgadmindata`) để áp dụng.

Để chạy lại loader khi cần:

```powershell
docker compose run --rm --build loader
```

Hoặc chỉ dựng DB rồi nạp bằng Python trên máy:

```powershell
docker compose up -d postgres qdrant neo4j
.\.venv\Scripts\python.exe backend/scripts/load_all.py
```

### Dựng lại chỉ mục BM25

BM25 không còn là vector thưa trong Qdrant mà là chỉ mục cục bộ (`data/bm25/bm25_title.*`, ma trận thưa CSR đọc vào RAM khi chạy). Loader tự dựng nếu thiếu; muốn dựng lại riêng (đổi dữ liệu, đổi tham số, hoặc chỉ mục bị hỏng) thì cần PostgreSQL đã nạp:

```powershell
.\.venv\Scripts\python.exe backend/scripts/build_bm25_index.py --out data/bm25
```

Chuỗi được lập chỉ mục là `<tên văn bản> <nguyên văn điều khoản>`, tham số chấm điểm `k1 = 0,9`, `b = 1,0`. `BM25_INDEX_DIR` trong `.env` phải trỏ đúng thư mục này, không thì baseline BM25/Hybrid, agentic và e2e báo thiếu chỉ mục. Hai collection Qdrant chỉ chứa vector dày, nên đổi BM25 không cần nạp lại Qdrant (collection cũ nào còn cấu hình vector thưa `bm25` thì bị bỏ qua, vô hại).

## Chạy thử e2e

Tập mặc định là [e2e_240.jsonl](dataset/e2e/e2e_240.jsonl), gồm 240 câu. Sau khi DB và mô hình đã sẵn sàng:

```powershell
$env:TEST_LIMIT = "5"
$env:E2E_CONCURRENCY = "1"
.\.venv\Scripts\python.exe backend/scripts/e2e/run_e2e.py
Remove-Item Env:TEST_LIMIT
Remove-Item Env:E2E_CONCURRENCY
```

Hai biến trên chỉ ghi đè cấu hình trong phiên terminal. Muốn chạy đủ dataset, bỏ `TEST_LIMIT` cả trong terminal lẫn `.env`.

Kết quả nằm ở `results/e2e/<dataset>/<model>/run_N/`: `config.json`, `run.log`, `records.jsonl` và thư mục từng câu với log các bước, `final.json`. Run chưa hoàn tất sẽ được chạy tiếp; các câu lỗi được thử lại, run hoàn tất sẽ mở số run mới.

## Test từng agent và các baseline

### Đánh giá agent

```powershell
.\.venv\Scripts\python.exe backend/scripts/agents/test_query_planning.py
.\.venv\Scripts\python.exe backend/scripts/agents/test_legal_document_retrieval.py
.\.venv\Scripts\python.exe backend/scripts/agents/test_hybrid_retrieval.py
.\.venv\Scripts\python.exe backend/scripts/agents/test_legal_relationship_retrieval.py
.\.venv\Scripts\python.exe backend/scripts/agents/test_legal_evidence_analysis.py
.\.venv\Scripts\python.exe backend/scripts/agents/test_temporal_validity_engine.py
.\.venv\Scripts\python.exe backend/scripts/agents/test_grounded_answer.py
```

Dataset ở `dataset/agent-tests/`, kết quả ở `results/agent-tests/`. Cấu hình lấy từ `.env`; xem [hướng dẫn test agent](backend/scripts/agents/README.md) để biết các biến thể và điều kiện riêng.

### Baseline

```powershell
$env:RAG_MODE = "bm25"       # bm25 | dense | hybrid
.\.venv\Scripts\python.exe -X utf8 backend/scripts/experiments/baseline_rag.py
Remove-Item Env:RAG_MODE

.\.venv\Scripts\python.exe -X utf8 backend/scripts/experiments/baseline_agentic_rag.py

$env:AGENTIC_GRAPH = "1"
.\.venv\Scripts\python.exe -X utf8 backend/scripts/experiments/baseline_agentic_rag.py
Remove-Item Env:AGENTIC_GRAPH
```

Các baseline dùng chung LLM và kho dữ liệu. Xem [thiết kế so sánh baseline](docs/baseline-comparison.md).

### Tính chỉ số

Trong `backend/`, thay `<run_dir>` bằng đường dẫn thư mục kết quả:

```powershell
cd backend
../.venv/Scripts/python.exe scripts/e2e/score_e2e.py <run_dir>
../.venv/Scripts/python.exe scripts/experiments/retrieval_metrics.py <run_dir>
../.venv/Scripts/python.exe scripts/experiments/citation_accuracy.py <run_dir>
../.venv/Scripts/python.exe scripts/experiments/validity_accuracy.py <run_dir>
../.venv/Scripts/python.exe scripts/experiments/latency.py <run_dir>
cd ..
```

Các script trên tính chỉ số từ kết quả đã lưu, không gọi LLM. `planner_accuracy.py` là một lượt đánh giá riêng **có gọi LLM**. Chấm Answer Correctness bằng `claude_grading.py` với các lệnh `status`, `emb`, `next`, `add`, `summary`; kết quả chấm được giữ ở `results/grading/claude/`.

## Kiểm thử và chất lượng mã

Chạy trong `backend/`, dùng đúng Python của môi trường đã cài:

```powershell
cd backend
../.venv/Scripts/python.exe -m pytest tests/unit -q
../.venv/Scripts/python.exe -m pytest tests/unit/infrastructure -q
../.venv/Scripts/python.exe -m ruff check .
../.venv/Scripts/python.exe -m mypy
cd ..
```

Integration test nằm trong `backend/tests/integration/`; xem fixture của từng nhóm để chuẩn bị dịch vụ cần thiết. Contract test cần các schema fixture riêng trước khi chạy `pytest tests/contract`.

## Cấu trúc dự án

```text
backend/       Mã nguồn vnlegalagent, script nạp dữ liệu, đánh giá và test
crawler/       Thu thập văn bản nguồn
processing/    Làm sạch, chia chunk, sinh embedding
notebooks/     Thí nghiệm và runner Kaggle
dataset/       Dataset đánh giá agent và e2e
data/          Corpus, model và chỉ mục cục bộ (tải riêng, xem trên)
docker/        Dockerfile cho loader
docs/          Thiết kế kiến trúc và so sánh baseline
figures/       Sơ đồ kiến trúc
results/       Kết quả chạy; giữ riêng dữ liệu chấm tay
```
