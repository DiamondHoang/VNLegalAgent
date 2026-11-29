# Query Planning Agent [zero_shot_description] — kết quả test

- Thời điểm chạy: 2026-11-27T20:59:09 (181.6 giây)
- Model (theo .env): **LLM_PROVIDER=nvidia, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Tập test: `dataset/agent-tests/query_planning.jsonl` (240 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_query_planning.py`
- Cấu hình (.env): `QUERY_PLANNING_PROMPT=zero_shot_description`, `TEST_CONCURRENCY=2`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| all.n | 240 |
| all.route_accuracy | 0.9792 |
| difficulty.medium.n | 61 |
| difficulty.medium.route_accuracy | 0.9508 |
| difficulty.easy.n | 151 |
| difficulty.easy.route_accuracy | 0.9868 |
| difficulty.hard.n | 28 |
| difficulty.hard.route_accuracy | 1 |
| category.tinh_huong.n | 120 |
| category.tinh_huong.route_accuracy | 0.9833 |
| category.metadata.n | 120 |
| category.metadata.route_accuracy | 0.975 |
| schema_or_call_failures | 0 |
| confusion.HYBRID_RETRIEVAL->HYBRID_RETRIEVAL | 118 |
| confusion.LEGAL_DOCUMENT_RETRIEVAL->LEGAL_DOCUMENT_RETRIEVAL | 117 |
| confusion.HYBRID_RETRIEVAL->LEGAL_DOCUMENT_RETRIEVAL | 2 |
| confusion.LEGAL_DOCUMENT_RETRIEVAL->HYBRID_RETRIEVAL | 3 |
| latency_ms.p50 | 1068 |
| latency_ms.p95 | 2460 |
| avg_tokens | 358 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
