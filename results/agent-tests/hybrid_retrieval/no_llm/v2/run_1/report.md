# Hybrid Retrieval Agent [v2] — kết quả test

- Thời điểm chạy: 2026-11-27T22:09:09 (555.5 giây)
- Model (theo .env): **không dùng LLM**
- Tập test: `dataset/agent-tests/hybrid_retrieval.json` (1000 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_hybrid_retrieval.py`
- Cấu hình (.env): `EMBEDDING_VERSION=v2`, `qdrant_collection=document_chunks_full_v2`, `embedding_model=bge-m3-smoke`, `reranker_model=(tắt)`, `HYBRID_RETRIEVAL_RERANK=True (hiệu lực: False, GPU: False)`, `HYBRID_RETRIEVAL_RERANK_TOP_K=20`, `POSTGRES_DB=vnla_full`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| groups.tất cả.pre_rerank.R@1 | 0.279 |
| groups.tất cả.pre_rerank.R@5 | 0.501 |
| groups.tất cả.pre_rerank.R@10 | 0.597 |
| groups.tất cả.pre_rerank.R@20 | 0.686 |
| groups.tất cả.pre_rerank.MRR@10 | 0.3728 |
| groups.tất cả.pre_rerank.MRR@20 | 0.3791 |
| groups.tất cả.pre_rerank.rec@200 | 0.895 |
| groups.tất cả.pre_rerank.n | 1000 |
| groups.tất cả.post_rerank.R@1 | 0.279 |
| groups.tất cả.post_rerank.R@5 | 0.501 |
| groups.tất cả.post_rerank.R@10 | 0.597 |
| groups.tất cả.post_rerank.R@20 | 0.686 |
| groups.tất cả.post_rerank.MRR@10 | 0.3728 |
| groups.tất cả.post_rerank.MRR@20 | 0.3791 |
| groups.tất cả.post_rerank.rec@200 | 0.895 |
| groups.tất cả.post_rerank.n | 1000 |
| groups.tầng A.pre_rerank.R@1 | 0.125 |
| groups.tầng A.pre_rerank.R@5 | 0.3222 |
| groups.tầng A.pre_rerank.R@10 | 0.4349 |
| groups.tầng A.pre_rerank.R@20 | 0.5423 |
| groups.tầng A.pre_rerank.MRR@10 | 0.2078 |
| groups.tầng A.pre_rerank.MRR@20 | 0.2153 |
| groups.tầng A.pre_rerank.rec@200 | 0.831 |
| groups.tầng A.pre_rerank.n | 568 |
| groups.tầng A.post_rerank.R@1 | 0.125 |
| groups.tầng A.post_rerank.R@5 | 0.3222 |
| groups.tầng A.post_rerank.R@10 | 0.4349 |
| groups.tầng A.post_rerank.R@20 | 0.5423 |
| groups.tầng A.post_rerank.MRR@10 | 0.2078 |
| groups.tầng A.post_rerank.MRR@20 | 0.2153 |
| groups.tầng A.post_rerank.rec@200 | 0.831 |
| groups.tầng A.post_rerank.n | 568 |
| groups.tầng B.pre_rerank.R@1 | 0.4815 |
| groups.tầng B.pre_rerank.R@5 | 0.7361 |
| groups.tầng B.pre_rerank.R@10 | 0.8102 |
| groups.tầng B.pre_rerank.R@20 | 0.875 |
| groups.tầng B.pre_rerank.MRR@10 | 0.5897 |
| groups.tầng B.pre_rerank.MRR@20 | 0.5945 |
| groups.tầng B.pre_rerank.rec@200 | 0.9792 |
| groups.tầng B.pre_rerank.n | 432 |
| groups.tầng B.post_rerank.R@1 | 0.4815 |
| groups.tầng B.post_rerank.R@5 | 0.7361 |
| groups.tầng B.post_rerank.R@10 | 0.8102 |
| groups.tầng B.post_rerank.R@20 | 0.875 |
| groups.tầng B.post_rerank.MRR@10 | 0.5897 |
| groups.tầng B.post_rerank.MRR@20 | 0.5945 |
| groups.tầng B.post_rerank.rec@200 | 0.9792 |
| groups.tầng B.post_rerank.n | 432 |
| latency_ms_median | 422 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
