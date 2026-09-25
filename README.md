# VNLegalAgent

## Chuẩn bị dữ liệu

1. Truy cập [thư mục Google Drive của dự án](https://drive.google.com/drive/folders/1I3vzTAizTtOmZQSP6VEQRjMskaqeg14R?usp=sharing) và tải file ZIP chứa dữ liệu.
2. Giải nén file ZIP, sau đó đặt thư mục `data` trực tiếp vào thư mục gốc `VNLegalAgent`.
3. Kiểm tra cấu trúc sau khi giải nén phải có dạng `VNLegalAgent/data/...` như cây thư mục bên dưới, không để lồng thành `VNLegalAgent/data/data/...`.

> **Bắt buộc:** Phải tải và đặt dữ liệu đúng vị trí trước khi chạy Docker Compose. PostgreSQL cần `data/export/metadata.json`, `data/export/relationships.json` và `data/processed/document_chunks.json`; Neo4j cần hai file trong `data/export`; Qdrant cần `data/processed/document_chunk_embeddings.jsonl`. Nếu thiếu file, bước khởi tạo/import tương ứng ghi rõ đường dẫn lỗi vào log và giao diện web của database đó chưa được mở.

## Cấu trúc thư mục

```text
VNLegalAgent/
├── crawler/                 # Thu thập dữ liệu văn bản pháp luật
├── data/                    # Tải từ Google Drive và giải nén vào đây
│   ├── raw/                 # Dữ liệu thô
│   ├── cleaned/             # Dữ liệu đã làm sạch
│   ├── export/              # Dữ liệu import vào PostgreSQL và Neo4j
│   └── processed/           # Chunks và embeddings cho PostgreSQL/Qdrant
├── database/
│   ├── neo4j/               # Job import đồ thị
│   ├── postgres/            # SQL khởi tạo và nạp PostgreSQL
│   └── qdrant/              # Job import vector
├── docs/                    # Tài liệu kiến trúc và kế hoạch
├── processing/              # Pipeline xử lý, chunk và embedding dữ liệu
├── src/vnlegalagent/        # Mã nguồn ứng dụng
├── tests/                   # Test suite
├── docker-compose.yml       # Cấu hình dịch vụ và các job import
├── docker-compose.cpu.yml   # Cấu hình chạy bằng CPU
├── docker-compose.gpu.yml   # Cấu hình chạy bằng NVIDIA GPU
├── Dockerfile
├── requirements.txt
└── README.md
```

## Quy tắc Git bắt buộc

**Không commit trực tiếp vào branch `main`.** Mọi thay đổi phải được thực hiện
trên một branch riêng, sau đó tạo Pull Request để review và merge vào `main`.

## Quy ước commit message

Dự án sử dụng định dạng [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>: <mô tả ngắn>
```

Một số `type` thường dùng:

- `feat`: thêm tính năng mới.
- `fix`: sửa lỗi.
- `docs`: chỉ thay đổi tài liệu.
- `refactor`: tái cấu trúc code nhưng không thay đổi hành vi.
- `test`: thêm hoặc sửa kiểm thử.
- `perf`: cải thiện hiệu năng.
- `chore`: công việc bảo trì, cấu hình hoặc dependency.

Viết mô tả ngắn gọn, dùng chữ thường và không đặt dấu chấm ở cuối. Ví dụ:

```text
feat: add document detail parser
fix: preserve chunk hierarchy
docs: add commit conventions
refactor: move imports to module level
```

Với thay đổi không tương thích ngược, thêm `!` sau `type`, ví dụ:
`feat!: change document response schema`.

## Quy trình commit

1. Đồng bộ branch `main`:

   ```powershell
   git switch main
   git pull origin main
   ```

2. Tạo branch cho công việc. Dùng tên ngắn, mô tả rõ mục đích:

   ```powershell
   git switch -c feature/ten-chuc-nang
   ```

   Ví dụ:

   ```powershell
   git switch -c feature/document-chunker
   git switch -c fix/chunk-hierarchy
   ```

3. Kiểm tra các file thay đổi trước khi commit:

   ```powershell
   git status
   git diff
   ```

4. Chỉ thêm các file thuộc công việc hiện tại, rồi commit:

   ```powershell
   git add processing/chunk_documents.py
   git commit -m "feat: them document chunker"
   ```

5. Push branch lên remote:

   ```powershell
   git push -u origin feature/ten-chuc-nang
   ```

6. Tạo Pull Request từ branch của bạn vào `main`. Chỉ merge sau khi đã review.

## Trước khi tạo Pull Request

```powershell
git status
git diff main...HEAD
```

- Không đưa `.venv`, file checkpoint, embedding output hoặc dữ liệu sinh ra vào commit.
- Không dùng `git add .` nếu chưa kiểm tra `git status`.
- Không dùng `git push origin main`.

## Chạy Docker Compose với CPU hoặc GPU

Mặc định chạy với CPU:

```powershell
docker compose up -d --build
```

Để chạy với NVIDIA GPU (CUDA 12.8):

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Docker Compose hiện chỉ dựng các cơ sở dữ liệu PostgreSQL, Qdrant và Neo4j (kèm
các job import dữ liệu), chưa chạy ứng dụng/API.

> **Lưu ý:** Sau khi chạy lệnh, các database và job import cần một khoảng thời gian để nạp hết dữ liệu. Giao diện pgAdmin chỉ khởi động khi PostgreSQL đã nạp document và chunk; Qdrant Dashboard và Neo4j Browser chỉ mở cổng sau khi job import tương ứng kết thúc thành công. Hãy theo dõi log nếu giao diện chưa truy cập được.

```powershell
docker compose ps
docker compose logs -f postgres neo4j-import qdrant-import
```

Sau khi dữ liệu tương ứng đã nạp xong, có thể truy cập các giao diện web:

- PostgreSQL qua pgAdmin: `http://127.0.0.1:5050`
- Qdrant Dashboard: `http://127.0.0.1:6333/dashboard`
- Neo4j Browser: `http://127.0.0.1:7474`

Nếu thiếu dữ liệu, xem lỗi cụ thể bằng `docker compose logs postgres neo4j-import qdrant-import`. Các file khởi tạo PostgreSQL chạy lần lượt theo tên `01-create-documents.sql`, `02-load-documents.sql`, `03-create-and-load-document-chunks.sql` trên volume mới.

## PostgreSQL và Qdrant

PostgreSQL lưu metadata, hierarchy và nội dung của chunk. Qdrant lưu embedding
`Float16(1024)` và HNSW index. Hai nơi dùng chung `qdrant_id`, là UUID v5 được tạo
ổn định từ `chunk_id` với namespace của dự án.

Khi chạy Docker Compose trên volume mới:

1. PostgreSQL nạp `document_chunks.json` vào bảng `document_chunks`.
2. `qdrant-import` đọc streaming `document_chunk_embeddings.jsonl`.
3. Qdrant tạm tắt vector indexing trong khi bulk upload.
4. Sau khi upload xong, Qdrant bật HNSW indexing chạy nền.

Theo dõi quá trình upload:

```powershell
docker compose logs -f qdrant-import
```

Theo dõi Qdrant:

```powershell
docker compose logs -f qdrant
```

Qdrant HTTP API và dashboard được mở tại `http://127.0.0.1:6333`. Có thể kiểm tra
collection bằng:

```powershell
Invoke-RestMethod http://127.0.0.1:6333/collections/document_chunks
```

Kết quả vector search trả về UUID point. Ứng dụng dùng UUID đó để lấy nội dung
từ PostgreSQL:

```sql
SELECT chunk_id, doc_id, chunk_type, hierarchy_path, content_text
FROM document_chunks
WHERE qdrant_id = ANY(:qdrant_ids);
```
