# Hybrid Retrieval Agent [v1] — kết quả test

- Thời điểm chạy: 2026-11-27T22:03:09 (357.5 giây)
- Model (theo .env): **không dùng LLM**
- Tập test: `dataset/agent-tests/hybrid_retrieval.json` (1000 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_hybrid_retrieval.py`
- Cấu hình (.env): `EMBEDDING_VERSION=v1`, `qdrant_collection=document_chunks_full`, `embedding_model=bge-m3-smoke`, `reranker_model=(tắt)`, `HYBRID_RETRIEVAL_RERANK=True (hiệu lực: False, GPU: False)`, `HYBRID_RETRIEVAL_RERANK_TOP_K=20`, `POSTGRES_DB=vnla_full`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| groups.tất cả.pre_rerank.R@1 | 0.314 |
| groups.tất cả.pre_rerank.R@5 | 0.519 |
| groups.tất cả.pre_rerank.R@10 | 0.608 |
| groups.tất cả.pre_rerank.R@20 | 0.681 |
| groups.tất cả.pre_rerank.MRR@10 | 0.4006 |
| groups.tất cả.pre_rerank.MRR@20 | 0.4056 |
| groups.tất cả.pre_rerank.rec@200 | 0.879 |
| groups.tất cả.pre_rerank.n | 1000 |
| groups.tất cả.post_rerank.R@1 | 0.314 |
| groups.tất cả.post_rerank.R@5 | 0.519 |
| groups.tất cả.post_rerank.R@10 | 0.608 |
| groups.tất cả.post_rerank.R@20 | 0.681 |
| groups.tất cả.post_rerank.MRR@10 | 0.4006 |
| groups.tất cả.post_rerank.MRR@20 | 0.4056 |
| groups.tất cả.post_rerank.rec@200 | 0.879 |
| groups.tất cả.post_rerank.n | 1000 |
| groups.tầng A.pre_rerank.R@1 | 0.1549 |
| groups.tầng A.pre_rerank.R@5 | 0.3327 |
| groups.tầng A.pre_rerank.R@10 | 0.4349 |
| groups.tầng A.pre_rerank.R@20 | 0.5229 |
| groups.tầng A.pre_rerank.MRR@10 | 0.2296 |
| groups.tầng A.pre_rerank.MRR@20 | 0.2356 |
| groups.tầng A.pre_rerank.rec@200 | 0.8028 |
| groups.tầng A.pre_rerank.n | 568 |
| groups.tầng A.post_rerank.R@1 | 0.1549 |
| groups.tầng A.post_rerank.R@5 | 0.3327 |
| groups.tầng A.post_rerank.R@10 | 0.4349 |
| groups.tầng A.post_rerank.R@20 | 0.5229 |
| groups.tầng A.post_rerank.MRR@10 | 0.2296 |
| groups.tầng A.post_rerank.MRR@20 | 0.2356 |
| groups.tầng A.post_rerank.rec@200 | 0.8028 |
| groups.tầng A.post_rerank.n | 568 |
| groups.tầng B.pre_rerank.R@1 | 0.5231 |
| groups.tầng B.pre_rerank.R@5 | 0.7639 |
| groups.tầng B.pre_rerank.R@10 | 0.8356 |
| groups.tầng B.pre_rerank.R@20 | 0.8889 |
| groups.tầng B.pre_rerank.MRR@10 | 0.6253 |
| groups.tầng B.pre_rerank.MRR@20 | 0.6291 |
| groups.tầng B.pre_rerank.rec@200 | 0.9792 |
| groups.tầng B.pre_rerank.n | 432 |
| groups.tầng B.post_rerank.R@1 | 0.5231 |
| groups.tầng B.post_rerank.R@5 | 0.7639 |
| groups.tầng B.post_rerank.R@10 | 0.8356 |
| groups.tầng B.post_rerank.R@20 | 0.8889 |
| groups.tầng B.post_rerank.MRR@10 | 0.6253 |
| groups.tầng B.post_rerank.MRR@20 | 0.6291 |
| groups.tầng B.post_rerank.rec@200 | 0.9792 |
| groups.tầng B.post_rerank.n | 432 |
| latency_ms_median | 277 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
