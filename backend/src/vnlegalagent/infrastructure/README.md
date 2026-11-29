# infrastructure

Cài đặt cụ thể của các port: PostgreSQL (asyncpg), Qdrant, Neo4j, ONNX embedding/reranker, NVIDIA LLM và bộ giới hạn tốc độ.

**Ranh giới**: Không import `orchestration`. Hạn mức (24 RPM, 14.000 token/phút) đọc từ `config.py`. Test tích hợp dùng Testcontainers (`tests/integration/`).
