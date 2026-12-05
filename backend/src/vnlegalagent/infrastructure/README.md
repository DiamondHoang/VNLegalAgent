# infrastructure

Cài đặt cụ thể của các port: PostgreSQL (asyncpg), Qdrant (chỉ vector dày), Neo4j, ONNX embedding/reranker, NVIDIA LLM và bộ giới hạn tốc độ. `lexical/` là chỉ mục BM25 cục bộ (`Bm25LexicalStore`, ma trận thưa nạp vào RAM, dựng bằng `scripts/build_bm25_index.py`), kênh từ khóa của Hybrid Retrieval; Protocol của nó đặt ở `agents/hybrid_retrieval/hybrid.py`.

**Ranh giới**: Không import `orchestration`. Hạn mức (mặc định 24 RPM, 16.000 token đầu vào/phút; `NVIDIA_REQUESTS_PER_MINUTE` trong `.env` ghi đè) đọc từ `config.py`. Test tích hợp dùng Testcontainers (`tests/integration/`).
