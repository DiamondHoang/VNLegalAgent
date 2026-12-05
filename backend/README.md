# backend

Backend multi-agent hỏi đáp pháp luật (Python 3.12, LangGraph). Không có lớp HTTP; chạy qua script (`scripts/e2e/run_e2e.py`, `scripts/agents/`, `scripts/experiments/`) và CLI `vnla` (`vnla health`, `vnla corpus check`).

## Cài đặt

Dùng venv ở thư mục gốc repo (xem README gốc, mục cài đặt):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e ./backend
```

## Kiểm tra chất lượng

```bash
cd backend
../.venv/Scripts/python.exe -m ruff check . && ../.venv/Scripts/python.exe -m ruff format --check .
../.venv/Scripts/python.exe -m mypy
../.venv/Scripts/python.exe -m pytest                                   # mặc định chỉ tests/unit (nhanh, không dùng mạng)
../.venv/Scripts/python.exe -m pytest tests/unit tests/contract         # thêm test hợp đồng (schema trong tests/contract/schemas/)
../.venv/Scripts/python.exe -m pytest tests/integration                 # cần Docker (Testcontainers); test mô hình tự bỏ qua nếu thiếu data/models
```

## Cấu trúc

`contracts/` (dữ liệu qua ranh giới) → `ports/` (giao diện trừu tượng) ← `infrastructure/` (Postgres, Qdrant
chỉ vector dày, BM25 cục bộ, Neo4j, embedding, reranker, LLM); `agents/` (7 agent) chỉ phụ thuộc `contracts`, `ports`
và `config`; `orchestration/` nối các bước (LangGraph chỉ nằm ở đây); `api/runtime.py` lắp toàn bộ pipeline cho script.
