# Query Planning Agent [zero_shot_rules] — kết quả test

- Thời điểm chạy: 2026-12-26T23:58:07 (526.9 giây)
- Model (theo .env): **NVIDIA, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Tập test: `dataset/e2e/e2e_240.jsonl` (240 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_query_planning.py`
- Cấu hình (.env): `QUERY_PLANNING_PROMPT=zero_shot_rules`, `TEST_CONCURRENCY=2`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| all.n | 240 |
| all.route_accuracy | 0.9708 |
| difficulty.medium.n | 80 |
| difficulty.medium.route_accuracy | 1 |
| difficulty.easy.n | 80 |
| difficulty.easy.route_accuracy | 1 |
| difficulty.hard.n | 80 |
| difficulty.hard.route_accuracy | 0.9125 |
| category.hybrid_multiple.n | 20 |
| category.hybrid_multiple.route_accuracy | 1 |
| category.hybrid_changed_pair.n | 40 |
| category.hybrid_changed_pair.route_accuracy | 1 |
| category.hybrid_multi_hard.n | 20 |
| category.hybrid_multi_hard.route_accuracy | 0.9 |
| category.hybrid_single.n | 12 |
| category.hybrid_single.route_accuracy | 1 |
| category.doc_single.n | 18 |
| category.doc_single.route_accuracy | 1 |
| category.doc_changed_pair.n | 37 |
| category.doc_changed_pair.route_accuracy | 1 |
| category.doc_changed.n | 3 |
| category.doc_changed.route_accuracy | 1 |
| category.doc_multiple.n | 20 |
| category.doc_multiple.route_accuracy | 1 |
| category.hybrid_changed_chain.n | 20 |
| category.hybrid_changed_chain.route_accuracy | 0.9 |
| category.doc_multi_hard.n | 20 |
| category.doc_multi_hard.route_accuracy | 1 |
| category.doc_changed_chain.n | 20 |
| category.doc_changed_chain.route_accuracy | 0.85 |
| category.hybrid_single_local.n | 8 |
| category.hybrid_single_local.route_accuracy | 1 |
| category.seed_single_provision.n | 2 |
| category.seed_single_provision.route_accuracy | 1 |
| schema_or_call_failures | 0 |
| confusion.HYBRID_RETRIEVAL->HYBRID_RETRIEVAL | 116 |
| confusion.LEGAL_DOCUMENT_RETRIEVAL->LEGAL_DOCUMENT_RETRIEVAL | 117 |
| confusion.LEGAL_DOCUMENT_RETRIEVAL->HYBRID_RETRIEVAL | 3 |
| confusion.HYBRID_RETRIEVAL->LEGAL_DOCUMENT_RETRIEVAL | 4 |
| latency_ms.p50 | 2734 |
| latency_ms.p95 | 9261 |
| avg_tokens | 452 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
