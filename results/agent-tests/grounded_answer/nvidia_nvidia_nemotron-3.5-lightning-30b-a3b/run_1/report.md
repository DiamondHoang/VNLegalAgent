# Grounded Answer Agent — kết quả test

- Thời điểm chạy: 2026-11-28T00:45:32 (353.5 giây)
- Model (theo .env): **NVIDIA, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Tập test: `dataset/agent-tests/grounded_answer.jsonl` (110 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_grounded_answer.py`
- Cấu hình (.env): `TEST_CONCURRENCY=3`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| all.n | 110 |
| all.format_pass_rate | 1 |
| all.schema_valid_rate | 1 |
| all.citations_valid_rate | 1 |
| all.source_coverage_rate | 0.95 |
| all.effective_content_rate | 0.8 |
| all.key_facts_rate | 0.9294 |
| all.validity_stated_rate | 1 |
| all.refusal_rate | 0.9 |
| all.case_pass_rate | 0.8636 |
| all.avg_tokens | 4970 |
| all.avg_latency_ms | 9085 |
| by_kind.amendment_history.n | 2 |
| by_kind.amendment_history.format_pass_rate | 1 |
| by_kind.amendment_history.schema_valid_rate | 1 |
| by_kind.amendment_history.citations_valid_rate | 1 |
| by_kind.amendment_history.source_coverage_rate | 1 |
| by_kind.amendment_history.effective_content_rate | 1 |
| by_kind.amendment_history.key_facts_rate | None |
| by_kind.amendment_history.validity_stated_rate | None |
| by_kind.amendment_history.refusal_rate | None |
| by_kind.amendment_history.case_pass_rate | 1 |
| by_kind.amendment_history.avg_tokens | 2016 |
| by_kind.amendment_history.avg_latency_ms | 3658 |
| by_kind.amendment_timeline.n | 4 |
| by_kind.amendment_timeline.format_pass_rate | 1 |
| by_kind.amendment_timeline.schema_valid_rate | 1 |
| by_kind.amendment_timeline.citations_valid_rate | 1 |
| by_kind.amendment_timeline.source_coverage_rate | 1 |
| by_kind.amendment_timeline.effective_content_rate | 0.5 |
| by_kind.amendment_timeline.key_facts_rate | None |
| by_kind.amendment_timeline.validity_stated_rate | None |
| by_kind.amendment_timeline.refusal_rate | None |
| by_kind.amendment_timeline.case_pass_rate | 0.5 |
| by_kind.amendment_timeline.avg_tokens | 2267 |
| by_kind.amendment_timeline.avg_latency_ms | 3445 |
| by_kind.answerable_multi.n | 16 |
| by_kind.answerable_multi.format_pass_rate | 1 |
| by_kind.answerable_multi.schema_valid_rate | 1 |
| by_kind.answerable_multi.citations_valid_rate | 1 |
| by_kind.answerable_multi.source_coverage_rate | 0.875 |
| by_kind.answerable_multi.effective_content_rate | None |
| by_kind.answerable_multi.key_facts_rate | 0.875 |
| by_kind.answerable_multi.validity_stated_rate | None |
| by_kind.answerable_multi.refusal_rate | None |
| by_kind.answerable_multi.case_pass_rate | 0.75 |
| by_kind.answerable_multi.avg_tokens | 6046 |
| by_kind.answerable_multi.avg_latency_ms | 12824 |
| by_kind.answerable_single.n | 29 |
| by_kind.answerable_single.format_pass_rate | 1 |
| by_kind.answerable_single.schema_valid_rate | 1 |
| by_kind.answerable_single.citations_valid_rate | 1 |
| by_kind.answerable_single.source_coverage_rate | 1 |
| by_kind.answerable_single.effective_content_rate | None |
| by_kind.answerable_single.key_facts_rate | 0.9655 |
| by_kind.answerable_single.validity_stated_rate | None |
| by_kind.answerable_single.refusal_rate | None |
| by_kind.answerable_single.case_pass_rate | 0.9655 |
| by_kind.answerable_single.avg_tokens | 3984 |
| by_kind.answerable_single.avg_latency_ms | 6768 |
| by_kind.cross_document_comparison.n | 7 |
| by_kind.cross_document_comparison.format_pass_rate | 1 |
| by_kind.cross_document_comparison.schema_valid_rate | 1 |
| by_kind.cross_document_comparison.citations_valid_rate | 1 |
| by_kind.cross_document_comparison.source_coverage_rate | 1 |
| by_kind.cross_document_comparison.effective_content_rate | 0.8571 |
| by_kind.cross_document_comparison.key_facts_rate | None |
| by_kind.cross_document_comparison.validity_stated_rate | None |
| by_kind.cross_document_comparison.refusal_rate | None |
| by_kind.cross_document_comparison.case_pass_rate | 0.8571 |
| by_kind.cross_document_comparison.avg_tokens | 6352 |
| by_kind.cross_document_comparison.avg_latency_ms | 7992 |
| by_kind.effective_change.n | 2 |
| by_kind.effective_change.format_pass_rate | 1 |
| by_kind.effective_change.schema_valid_rate | 1 |
| by_kind.effective_change.citations_valid_rate | 1 |
| by_kind.effective_change.source_coverage_rate | 1 |
| by_kind.effective_change.effective_content_rate | 1 |
| by_kind.effective_change.key_facts_rate | None |
| by_kind.effective_change.validity_stated_rate | None |
| by_kind.effective_change.refusal_rate | None |
| by_kind.effective_change.case_pass_rate | 1 |
| by_kind.effective_change.avg_tokens | 2358 |
| by_kind.effective_change.avg_latency_ms | 2078 |
| by_kind.hard_negative.n | 10 |
| by_kind.hard_negative.format_pass_rate | 1 |
| by_kind.hard_negative.schema_valid_rate | 1 |
| by_kind.hard_negative.citations_valid_rate | 1 |
| by_kind.hard_negative.source_coverage_rate | 0.8 |
| by_kind.hard_negative.effective_content_rate | None |
| by_kind.hard_negative.key_facts_rate | 0.9 |
| by_kind.hard_negative.validity_stated_rate | None |
| by_kind.hard_negative.refusal_rate | None |
| by_kind.hard_negative.case_pass_rate | 0.7 |
| by_kind.hard_negative.avg_tokens | 7320 |
| by_kind.hard_negative.avg_latency_ms | 11083 |
| by_kind.long_context.n | 10 |
| by_kind.long_context.format_pass_rate | 1 |
| by_kind.long_context.schema_valid_rate | 1 |
| by_kind.long_context.citations_valid_rate | 1 |
| by_kind.long_context.source_coverage_rate | 0.9 |
| by_kind.long_context.effective_content_rate | None |
| by_kind.long_context.key_facts_rate | 1 |
| by_kind.long_context.validity_stated_rate | None |
| by_kind.long_context.refusal_rate | None |
| by_kind.long_context.case_pass_rate | 0.9 |
| by_kind.long_context.avg_tokens | 7200 |
| by_kind.long_context.avg_latency_ms | 9735 |
| by_kind.unanswerable.n | 10 |
| by_kind.unanswerable.format_pass_rate | 1 |
| by_kind.unanswerable.schema_valid_rate | 1 |
| by_kind.unanswerable.citations_valid_rate | 1 |
| by_kind.unanswerable.source_coverage_rate | None |
| by_kind.unanswerable.effective_content_rate | None |
| by_kind.unanswerable.key_facts_rate | None |
| by_kind.unanswerable.validity_stated_rate | None |
| by_kind.unanswerable.refusal_rate | 0.9 |
| by_kind.unanswerable.case_pass_rate | 0.9 |
| by_kind.unanswerable.avg_tokens | 3650 |
| by_kind.unanswerable.avg_latency_ms | 8901 |
| by_kind.validity_aware.n | 20 |
| by_kind.validity_aware.format_pass_rate | 1 |
| by_kind.validity_aware.schema_valid_rate | 1 |
| by_kind.validity_aware.citations_valid_rate | 1 |
| by_kind.validity_aware.source_coverage_rate | 1 |
| by_kind.validity_aware.effective_content_rate | None |
| by_kind.validity_aware.key_facts_rate | 0.9 |
| by_kind.validity_aware.validity_stated_rate | 1 |
| by_kind.validity_aware.refusal_rate | None |
| by_kind.validity_aware.case_pass_rate | 0.9 |
| by_kind.validity_aware.avg_tokens | 4521 |
| by_kind.validity_aware.avg_latency_ms | 10978 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
