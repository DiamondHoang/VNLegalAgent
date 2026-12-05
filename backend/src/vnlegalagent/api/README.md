# api

`runtime.py`: `ProductionRuntime`, dựng các kho (Postgres, Qdrant, Neo4j), embedder, reranker, chỉ mục BM25 cục bộ và LLM, rồi nối toàn bộ pipeline cho `scripts/e2e/run_e2e.py`. Không có lớp HTTP.
