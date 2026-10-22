# Docker và thư viện — nhật ký cập nhật

Ghi lại mọi thay đổi chạm tới Docker hoặc phụ thuộc Python, kèm thứ phải chạy
tay. Cập nhật lần cuối: 2026-10-12.

Phạm vi: lane document + lane semantic (phần của thành viên A). Những file dùng
chung — `requirements.txt`, `docker-compose.yml`, `contracts/`, `ports/` — thuộc
người phụ trách tích hợp, nên ở đây **chỉ ghi nhận** chứ không tự sửa.


## 1. Docker

### 1.1 Migration mới phải chạy tay

    src/vnlegalagent/infrastructure/postgres/migrations/001_title_search.sql

Cần cho thang tìm tiêu đề nới lỏng (EXACT → FOLDED → SIMILARITY) của lane
document. Không có nó, lane vẫn chạy nhưng tụt về khớp chuỗi con như cũ và báo
`migration_required=True` — hỏng êm chứ không vỡ.

Chạy:

    docker compose exec -T postgres psql -U dev -d vnlegal \
        -f - < src/vnlegalagent/infrastructure/postgres/migrations/001_title_search.sql

Nó tạo:

| đối tượng | loại |
|---|---|
| `unaccent` | extension |
| `pg_trgm` | extension |
| `vnlegal_fold(text)` | hàm IMMUTABLE, bọc `unaccent` + `lower` |
| `documents_title_fold_trgm_idx` | index GIN trigram trên `vnlegal_fold(title)` |

**Cộng thêm và lặp lại được.** Không đụng dữ liệu, không đụng đối tượng có sẵn,
nên **không phải nạp lại 672.614 chunk**.

**Không ảnh hưởng image.** `unaccent` và `pg_trgm` là extension contrib đi kèm
sẵn trong image `postgres:16` — không phải đổi Dockerfile, không phải build lại.

**Cố ý KHÔNG đặt vào `database/postgres/init/`.** Ba script ở đó vừa tạo bảng
vừa nạp dữ liệu, nên thêm vào đó sẽ buộc đồng đội dựng lại toàn bộ cơ sở dữ
liệu chỉ để có một index. Khi nào người phụ trách tích hợp quyết định đưa vào
quy trình dựng chuẩn thì chuyển sau.

Vì sao bọc `vnlegal_fold` thay vì gọi thẳng `unaccent()`: `unaccent()` là
STABLE chứ không IMMUTABLE, nên PostgreSQL từ chối dùng nó trong biểu thức
index.

### 1.2 Không có thay đổi Docker nào khác

Các service giữ nguyên: `postgres`, `pgadmin`, `neo4j`, `neo4j-import`,
`neo4j-browser`, `qdrant`, `qdrant-import`, `qdrant-dashboard`.

### 1.3 Thay đổi đã CÂN NHẮC rồi bỏ

**Collection Qdrant thứ hai cho embedding V2** (nhúng kèm tiêu đề phân cấp).
Đã dựng sẵn `processing/embed_document_chunks_v2.py` và dự kiến nạp vào
`document_chunks_v2`. **Bỏ**, vì đo trên bộ 1.000 câu hỏi cho kết quả ngược:

| | R@1 | R@10 | MRR@10 |
|---|---|---|---|
| V0 (hiện tại) | 0,376 | 0,751 | 0,486 |
| V2 (thêm tiêu đề) | 0,352 | 0,728 | 0,470 |

V2 thua ở cả hai stratum, p=0,0037 và p=0,0028. Tiết kiệm ~4,5 giờ GPU và một
collection. Nếu sau này ai đó muốn thử lại, script vẫn còn.


## 2. Thư viện

### 2.1 `requirements.txt` đang khai báo

    Scrapy>=2.13,<3        pydantic>=2.11,<3
    pyarrow>=18,<23        langchain>=1.0,<2
    FlagEmbedding>=1.3,<2  langgraph>=1.0,<2
    neo4j>=5.28,<6
    qdrant-client>=1.15,<2

### 2.2 Gói đang import nhưng CHƯA khai báo

Quét toàn bộ `src/`, `processing/`, `database/`, `tests/` bằng AST:

| gói | dùng ở | hậu quả nếu thiếu |
|---|---|---|
| `asyncpg` | `infrastructure/postgres/connection.py` | **Cả hai CLI không chạy nổi.** Nặng nhất. |
| `langchain-ollama` | `retrieval/cli.py` → `_build_chat_model` | `--agent` không chạy. Mã có bắt `ImportError` và in hướng dẫn cài, nên hỏng rõ ràng chứ không âm thầm. |
| `langchain-core` | **13 file** trong `src/` | Hiện chạy nhờ `langchain` kéo theo. Nhưng import trực tiếp ở 13 chỗ mà không ghim phiên bản thì một bản `langchain` mới có thể đổi ngầm phiên bản `langchain-core` bên dưới. |
| `lxml` | `processing/chunk_documents.py` | Không chunk lại được văn bản. |
| `torch` | `processing/embed_document_chunks.py` | Hiện có nhờ `FlagEmbedding`, và Dockerfile cài riêng từ index CPU. Không gấp. |

Những gói này **đang có trong `.venv` trên máy đang phát triển**, nên mọi thứ
chạy bình thường. Vấn đề chỉ lộ ra khi đồng đội clone về và `pip install -r
requirements.txt`: lúc đó CLI chết ngay ở dòng `import asyncpg`.

`requirements.txt` là file dùng chung — **cần báo người phụ trách tích hợp**,
không tự thêm.

### 2.3 Thiếu công cụ test

`pytest` cũng không có trong `requirements.txt`, và dự án không có
`conftest.py` lẫn cấu hình pytest nào. Hệ quả: phải tự đặt đường dẫn mỗi lần
chạy test.

    $env:PYTHONPATH="src"; python -m pytest tests/unit/retrieval -q

Thêm một `conftest.py` ở gốc là xong, nhưng đó là quyết định của cả nhóm.

### 2.4 Không thêm phụ thuộc mới

Phần fuzzy tìm tiêu đề **không cần thư viện Python nào mới**. Toàn bộ phần
nới lỏng nằm ở PostgreSQL (`unaccent`, `pg_trgm`); phía Python chỉ có
`title_search.py` và `title_ladder.py`, cả hai chỉ dùng thư viện chuẩn.


## 3. Kiểm tra nhanh

    # gói Python
    $env:PYTHONPATH="src"; python -c "import asyncpg, langchain_ollama; print('ok')"

    # migration đã chạy chưa
    docker compose exec -T postgres psql -U dev -d vnlegal -c \
      "SELECT proname FROM pg_proc WHERE proname = 'vnlegal_fold';"

    # test
    $env:PYTHONPATH="src"; python -m pytest tests/unit/retrieval -q
