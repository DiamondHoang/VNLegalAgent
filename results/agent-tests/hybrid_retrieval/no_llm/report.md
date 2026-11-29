# Hybrid Retrieval Agent — so sánh các biến thể

- Model (theo .env): **không dùng LLM**
- Biến thể đã chạy: [v1](v1/run_1/report.md), [v2](v2/run_1/report.md)
- Biến thể dùng cho e2e do .env quyết định, không phải do lần test này.

| chỉ số | v1 | v2 |
|---|---|---|
| groups.tất cả.pre_rerank.R@1 | 0.314 | 0.279 |
| groups.tất cả.pre_rerank.R@5 | 0.519 | 0.501 |
| groups.tất cả.pre_rerank.R@10 | 0.608 | 0.597 |
| groups.tất cả.pre_rerank.R@20 | 0.681 | 0.686 |
| groups.tất cả.pre_rerank.MRR@10 | 0.4006 | 0.3728 |
| groups.tất cả.pre_rerank.MRR@20 | 0.4056 | 0.3791 |
| groups.tất cả.pre_rerank.rec@200 | 0.879 | 0.895 |
| groups.tất cả.pre_rerank.n | 1000 | 1000 |
| groups.tất cả.post_rerank.R@1 | 0.314 | 0.279 |
| groups.tất cả.post_rerank.R@5 | 0.519 | 0.501 |
| groups.tất cả.post_rerank.R@10 | 0.608 | 0.597 |
| groups.tất cả.post_rerank.R@20 | 0.681 | 0.686 |
| groups.tất cả.post_rerank.MRR@10 | 0.4006 | 0.3728 |
| groups.tất cả.post_rerank.MRR@20 | 0.4056 | 0.3791 |
| groups.tất cả.post_rerank.rec@200 | 0.879 | 0.895 |
| groups.tất cả.post_rerank.n | 1000 | 1000 |
| groups.tầng A.pre_rerank.R@1 | 0.1549 | 0.125 |
| groups.tầng A.pre_rerank.R@5 | 0.3327 | 0.3222 |
| groups.tầng A.pre_rerank.R@10 | 0.4349 | 0.4349 |
| groups.tầng A.pre_rerank.R@20 | 0.5229 | 0.5423 |
| groups.tầng A.pre_rerank.MRR@10 | 0.2296 | 0.2078 |
| groups.tầng A.pre_rerank.MRR@20 | 0.2356 | 0.2153 |
| groups.tầng A.pre_rerank.rec@200 | 0.8028 | 0.831 |
| groups.tầng A.pre_rerank.n | 568 | 568 |
| groups.tầng A.post_rerank.R@1 | 0.1549 | 0.125 |
| groups.tầng A.post_rerank.R@5 | 0.3327 | 0.3222 |
| groups.tầng A.post_rerank.R@10 | 0.4349 | 0.4349 |
| groups.tầng A.post_rerank.R@20 | 0.5229 | 0.5423 |
| groups.tầng A.post_rerank.MRR@10 | 0.2296 | 0.2078 |
| groups.tầng A.post_rerank.MRR@20 | 0.2356 | 0.2153 |
| groups.tầng A.post_rerank.rec@200 | 0.8028 | 0.831 |
| groups.tầng A.post_rerank.n | 568 | 568 |
| groups.tầng B.pre_rerank.R@1 | 0.5231 | 0.4815 |
| groups.tầng B.pre_rerank.R@5 | 0.7639 | 0.7361 |
| groups.tầng B.pre_rerank.R@10 | 0.8356 | 0.8102 |
| groups.tầng B.pre_rerank.R@20 | 0.8889 | 0.875 |
| groups.tầng B.pre_rerank.MRR@10 | 0.6253 | 0.5897 |
| groups.tầng B.pre_rerank.MRR@20 | 0.6291 | 0.5945 |
| groups.tầng B.pre_rerank.rec@200 | 0.9792 | 0.9792 |
| groups.tầng B.pre_rerank.n | 432 | 432 |
| groups.tầng B.post_rerank.R@1 | 0.5231 | 0.4815 |
| groups.tầng B.post_rerank.R@5 | 0.7639 | 0.7361 |
| groups.tầng B.post_rerank.R@10 | 0.8356 | 0.8102 |
| groups.tầng B.post_rerank.R@20 | 0.8889 | 0.875 |
| groups.tầng B.post_rerank.MRR@10 | 0.6253 | 0.5897 |
| groups.tầng B.post_rerank.MRR@20 | 0.6291 | 0.5945 |
| groups.tầng B.post_rerank.rec@200 | 0.9792 | 0.9792 |
| groups.tầng B.post_rerank.n | 432 | 432 |
| latency_ms_median | 277 | 422 |
