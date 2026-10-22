# Nhánh truy xuất Document & Semantic — ghi chú bàn giao

Phạm vi thành viên A: `retrieval/document/`, `retrieval/semantic/`,
`infrastructure/postgres/`, `infrastructure/qdrant/`, `infrastructure/embedding/`.

## Chạy test

```powershell
# Unit test — không cần database, model server hay Internet
python -m unittest discover -s tests -t .

# Kèm integration test — cần docker compose đã chạy và nạp xong dữ liệu
$env:VNLEGAL_INTEGRATION = "1"
python -m unittest discover -s tests -t .
```

Không đặt biến môi trường thì 37 integration test tự skip.

## Cần integration owner xử lý trước khi chạy được thật

**`asyncpg` chưa có trong `requirements.txt`.** File này thuộc nhóm dùng chung
nên thành viên A không tự sửa. Dòng cần thêm:

```text
asyncpg>=0.30,<1
```

Không có nó thì unit test vẫn xanh — `asyncpg` được import lazy bên trong
`create_connection_pool()` chứ không ở module scope — nhưng integration test và
ứng dụng thật sẽ không chạy.

**`.env` được đọc bởi `infrastructure/env_file.py`.** File `.env` vốn chỉ
dành cho docker-compose; một tiến trình Python chạy từ shell không thấy biến
nào trong đó, nên `from_env()` sẽ rơi về mặc định và cố kết nối bằng user
`postgres`. Module này đọc `.env` bằng thư viện chuẩn — không thêm
dependency, vì `python-dotenv` chưa có và `requirements.txt` là file dùng
chung. Thứ tự ưu tiên: tham số truyền vào > biến môi trường thật > `.env`.

Lưu ý phạm vi: `env_file.py` nằm ở `infrastructure/` gốc chứ không trong
ba thư mục con mà `docs/TASKS.md` giao cho thành viên A, vì cả adapter
PostgreSQL lẫn Qdrant đều cần. Integration owner cứ dời chỗ nếu muốn.

## Quyết định thiết kế cần biết khi đọc code

**LLM không bao giờ chép lại nguyên văn điều khoản.** Agent tài liệu trả
structured output kiểu `SelectedEvidenceIds` — chỉ có ID — còn nguyên văn được
lắp lại từ `EvidenceCollector`. Lý do: chunk dài nhất trong dataset là
12.647.010 ký tự và p99 là 9.415; model được yêu cầu chép lại sẽ cắt bớt, sửa
dấu hoặc bịa.

**Tool phơi tham số hierarchy dạng phẳng ASCII** (`chuong`, `dieu`, `khoan`…)
chứ không phải dict lồng. `infrastructure/postgres/hierarchy.py` là nơi duy
nhất biết các khoá tiếng Việt. Vị từ dùng jsonpath đệ quy `$.**` nên một biểu
thức phủ được cả văn bản có chương lẫn không có chương — 369.588 chunk gốc
`chương` và 239.265 chunk gốc `điều`.

**`doc_ids = []` nghĩa là "không văn bản nào khớp"**, không phải "không lọc".
`None` mới là không lọc. Hai cách hiểu cho kết quả trái ngược nhau; xem
`infrastructure/qdrant/filters.py`.

**Keyword search luôn bị giới hạn bởi `doc_id`.** Vừa là yêu cầu nghiệp vụ
trong `docs/TASKS.md`, vừa là thứ khiến truy vấn rẻ: index `doc_id` thu 672.614
dòng xuống tối đa 1.884 trước khi `ILIKE` chạy, nên không cần `pg_trgm`.

**Tìm theo `so_ky_hieu`, không theo `title`.** Đo trên 60 cặp quan hệ thật: số
ký hiệu trúng 87%, toàn văn tiêu đề trúng 0%. Nhánh tiêu đề có tồn tại nhưng
mặc định tắt và được đánh dấu là có nhiễu.

**587/11.337 `so_ky_hieu` bắt đầu bằng dấu nháy đơn** (tàn tích Excel).
`infrastructure/postgres/keyword.py` chuẩn hoá trước khi ghép vào `ILIKE`;
không có bước này thì 5,2% số cặp âm thầm không khớp gì.

## Ranh giới với nhánh quan hệ

`SEARCH_CHUNKS_BY_DOCUMENT_KEYWORD` là một câu SQL trên `document_chunks`,
thuộc phạm vi A. Nhưng A **nhận** `document_ids` và `keyword` đã điền sẵn
trong request; việc duyệt Neo4j, dựng cây, chọn `max_depth`, lọc `category`
và sinh danh sách cặp thuộc thành viên B và C.

Một lưu ý cần chuyển cho B và C: hỏi về một luật nền như `72/2025/QH15` với
`max_depth=5` sinh ra cây 9.371 node, tức 9.371 lần gọi vào agent tài liệu,
99,9% là cạnh `Căn cứ` vô nghĩa cho việc trích thay đổi. Lọc
`category = LEGAL_EFFECT` kéo xuống 14 cạnh. A không sở hữu chỗ nào trong chuỗi
đó nên chỉ chặn độ dài `document_ids` như mọi action khác.

## Tool factory

Tool của A nằm ở `retrieval/document/tools.py` và `retrieval/semantic/tools.py`.
`orchestration/agent_tools.py` chỉ re-export chúng, nên sửa tool của A không
còn đụng vào file của integration owner. Chữ ký giữ nguyên, thêm tham số
`collector` tuỳ chọn.
