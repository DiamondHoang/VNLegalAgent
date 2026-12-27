# Query Planning Agent [zero_shot_description] — kết quả test

- Thời điểm chạy: 2026-12-26T23:50:19 (467.8 giây)
- Model (theo .env): **NVIDIA, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Tập test: `dataset/e2e/e2e_240.jsonl` (240 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_query_planning.py`
- Cấu hình (.env): `QUERY_PLANNING_PROMPT=zero_shot_description`, `TEST_CONCURRENCY=2`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| all.n | 240 |
| all.route_accuracy | 0.8542 |
| difficulty.medium.n | 80 |
| difficulty.medium.route_accuracy | 0.875 |
| difficulty.easy.n | 80 |
| difficulty.easy.route_accuracy | 0.9125 |
| difficulty.hard.n | 80 |
| difficulty.hard.route_accuracy | 0.775 |
| category.hybrid_multiple.n | 20 |
| category.hybrid_multiple.route_accuracy | 0.8 |
| category.hybrid_changed_pair.n | 40 |
| category.hybrid_changed_pair.route_accuracy | 0.875 |
| category.hybrid_multi_hard.n | 20 |
| category.hybrid_multi_hard.route_accuracy | 0.95 |
| category.hybrid_single.n | 12 |
| category.hybrid_single.route_accuracy | 0.8333 |
| category.doc_single.n | 18 |
| category.doc_single.route_accuracy | 0.8889 |
| category.doc_changed_pair.n | 37 |
| category.doc_changed_pair.route_accuracy | 1 |
| category.doc_changed.n | 3 |
| category.doc_changed.route_accuracy | 1 |
| category.doc_multiple.n | 20 |
| category.doc_multiple.route_accuracy | 0.85 |
| category.hybrid_changed_chain.n | 20 |
| category.hybrid_changed_chain.route_accuracy | 1 |
| category.doc_multi_hard.n | 20 |
| category.doc_multi_hard.route_accuracy | 0.9 |
| category.doc_changed_chain.n | 20 |
| category.doc_changed_chain.route_accuracy | 0.25 |
| category.hybrid_single_local.n | 8 |
| category.hybrid_single_local.route_accuracy | 0.875 |
| category.seed_single_provision.n | 2 |
| category.seed_single_provision.route_accuracy | 1 |
| schema_or_call_failures | 0 |
| confusion.HYBRID_RETRIEVAL->HYBRID_RETRIEVAL | 107 |
| confusion.HYBRID_RETRIEVAL->LEGAL_DOCUMENT_RETRIEVAL | 13 |
| confusion.LEGAL_DOCUMENT_RETRIEVAL->LEGAL_DOCUMENT_RETRIEVAL | 98 |
| confusion.LEGAL_DOCUMENT_RETRIEVAL->HYBRID_RETRIEVAL | 22 |
| latency_ms.p50 | 2807 |
| latency_ms.p95 | 8095 |
| avg_tokens | 401 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
