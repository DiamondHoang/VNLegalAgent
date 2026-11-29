# Query Planning Agent [zero_shot_rules] — kết quả test

- Thời điểm chạy: 2026-11-27T21:02:10 (167.6 giây)
- Model (theo .env): **LLM_PROVIDER=nvidia, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Tập test: `dataset/agent-tests/query_planning.jsonl` (240 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_query_planning.py`
- Cấu hình (.env): `QUERY_PLANNING_PROMPT=zero_shot_rules`, `TEST_CONCURRENCY=2`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| all.n | 240 |
| all.route_accuracy | 0.9708 |
| difficulty.medium.n | 61 |
| difficulty.medium.route_accuracy | 0.9016 |
| difficulty.easy.n | 151 |
| difficulty.easy.route_accuracy | 0.9934 |
| difficulty.hard.n | 28 |
| difficulty.hard.route_accuracy | 1 |
| category.tinh_huong.n | 120 |
| category.tinh_huong.route_accuracy | 0.9833 |
| category.metadata.n | 120 |
| category.metadata.route_accuracy | 0.9583 |
| schema_or_call_failures | 0 |
| confusion.HYBRID_RETRIEVAL->HYBRID_RETRIEVAL | 118 |
| confusion.LEGAL_DOCUMENT_RETRIEVAL->LEGAL_DOCUMENT_RETRIEVAL | 115 |
| confusion.LEGAL_DOCUMENT_RETRIEVAL->HYBRID_RETRIEVAL | 5 |
| confusion.HYBRID_RETRIEVAL->LEGAL_DOCUMENT_RETRIEVAL | 2 |
| latency_ms.p50 | 1067 |
| latency_ms.p95 | 1498 |
| avg_tokens | 407 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
