# backend

Backend multi-agent hỏi đáp pháp luật (Python 3.12, FastAPI, LangGraph).

## Cài đặt

```bash
cd backend
uv sync --extra dev        # hoặc: pip install -e ".[dev]" (từ thư mục gốc: pip install -r requirements.txt)
```

## Kiểm tra chất lượng

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest                      # unit + contract (nhanh, không dùng mạng)
uv run pytest -m integration tests/integration   # cần Docker (Testcontainers)
```

## Cấu trúc

`contracts/` (dữ liệu qua ranh giới) → `ports/` (giao diện trừu tượng) ← `infrastructure/` (Postgres, Qdrant,
Neo4j, embedding, LLM); `retrieval/` và `reasoning/` chỉ phụ thuộc `ports`; `orchestration/` nối các bước
(LangGraph chỉ nằm ở đây). Chi tiết: `specs/001-legal-qa-multiagent/plan.md`.
