# Legal Evidence Analysis Agent — kết quả test

- Thời điểm chạy: 2026-11-27T23:27:10 (437.2 giây)
- Model (theo .env): **NVIDIA, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Tập test: `dataset/agent-tests/legal_evidence_analysis.jsonl` (100 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_legal_evidence_analysis.py`
- Cấu hình (.env): `TEST_CONCURRENCY=3`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| all.n_cases | 100 |
| all.pair_found_rate | 0.9697 |
| all.action_match_rate | 0.9697 |
| all.location_exact_match_rate | 0.9603 |
| all.old_text_match_rate | 0.9643 |
| all.new_text_match_rate | 0.9767 |
| all.old_text_match_given_location | 1 |
| all.new_text_match_given_location | 0.9767 |
| all.extra_pairs | 0 |
| all.negative_cases | 13 |
| all.negative_false_positive | 0 |
| all.hydration_violations | 0 |
| all.fusion_keeps_all | 1 |
| all.fusion_no_dup | 1 |
| all.fusion_diag_ok | 1 |
| all.fusion_directive_in_context | 1 |
| by_tier.bien.n_cases | 25 |
| by_tier.bien.pair_found_rate | 1 |
| by_tier.bien.action_match_rate | 1 |
| by_tier.bien.location_exact_match_rate | 0.8889 |
| by_tier.bien.extra_pairs | 0 |
| by_tier.bien.negative_false_positive | 0 |
| by_tier.de.n_cases | 25 |
| by_tier.de.pair_found_rate | 0.92 |
| by_tier.de.action_match_rate | 0.92 |
| by_tier.de.location_exact_match_rate | None |
| by_tier.de.extra_pairs | 0 |
| by_tier.de.negative_false_positive | 0 |
| by_tier.kho.n_cases | 25 |
| by_tier.kho.pair_found_rate | 0.9697 |
| by_tier.kho.action_match_rate | 0.9697 |
| by_tier.kho.location_exact_match_rate | 0.9859 |
| by_tier.kho.extra_pairs | 0 |
| by_tier.kho.negative_false_positive | 0 |
| by_tier.vua.n_cases | 25 |
| by_tier.vua.pair_found_rate | 1 |
| by_tier.vua.action_match_rate | 1 |
| by_tier.vua.location_exact_match_rate | 0.9459 |
| by_tier.vua.extra_pairs | 0 |
| by_tier.vua.negative_false_positive | 0 |
| by_kind.budget_truncation.n_cases | 7 |
| by_kind.budget_truncation.pair_found_rate | 1 |
| by_kind.budget_truncation.action_match_rate | 1 |
| by_kind.budget_truncation.location_exact_match_rate | 0.8889 |
| by_kind.budget_truncation.extra_pairs | 0 |
| by_kind.budget_truncation.negative_false_positive | 0 |
| by_kind.content_conflict.n_cases | 4 |
| by_kind.content_conflict.pair_found_rate | 1 |
| by_kind.content_conflict.action_match_rate | 1 |
| by_kind.content_conflict.location_exact_match_rate | None |
| by_kind.content_conflict.extra_pairs | 0 |
| by_kind.content_conflict.negative_false_positive | 0 |
| by_kind.dense_noise.n_cases | 2 |
| by_kind.dense_noise.pair_found_rate | 1 |
| by_kind.dense_noise.action_match_rate | 1 |
| by_kind.dense_noise.location_exact_match_rate | None |
| by_kind.dense_noise.extra_pairs | 0 |
| by_kind.dense_noise.negative_false_positive | 0 |
| by_kind.hard_negative_noise.n_cases | 5 |
| by_kind.hard_negative_noise.pair_found_rate | 1 |
| by_kind.hard_negative_noise.action_match_rate | 1 |
| by_kind.hard_negative_noise.location_exact_match_rate | None |
| by_kind.hard_negative_noise.extra_pairs | 0 |
| by_kind.hard_negative_noise.negative_false_positive | 0 |
| by_kind.informational_only.n_cases | 5 |
| by_kind.informational_only.pair_found_rate | None |
| by_kind.informational_only.action_match_rate | None |
| by_kind.informational_only.location_exact_match_rate | None |
| by_kind.informational_only.extra_pairs | 0 |
| by_kind.informational_only.negative_false_positive | 0 |
| by_kind.many_changes.n_cases | 5 |
| by_kind.many_changes.pair_found_rate | 1 |
| by_kind.many_changes.action_match_rate | 1 |
| by_kind.many_changes.location_exact_match_rate | 1 |
| by_kind.many_changes.extra_pairs | 0 |
| by_kind.many_changes.negative_false_positive | 0 |
| by_kind.multi_change.n_cases | 12 |
| by_kind.multi_change.pair_found_rate | 1 |
| by_kind.multi_change.action_match_rate | 1 |
| by_kind.multi_change.location_exact_match_rate | 0.9286 |
| by_kind.multi_change.extra_pairs | 0 |
| by_kind.multi_change.negative_false_positive | 0 |
| by_kind.multi_level_tree.n_cases | 5 |
| by_kind.multi_level_tree.pair_found_rate | 0.9167 |
| by_kind.multi_level_tree.action_match_rate | 0.9167 |
| by_kind.multi_level_tree.location_exact_match_rate | 1 |
| by_kind.multi_level_tree.extra_pairs | 0 |
| by_kind.multi_level_tree.negative_false_positive | 0 |
| by_kind.old_text_real.n_cases | 9 |
| by_kind.old_text_real.pair_found_rate | 1 |
| by_kind.old_text_real.action_match_rate | 1 |
| by_kind.old_text_real.location_exact_match_rate | 0.9762 |
| by_kind.old_text_real.extra_pairs | 0 |
| by_kind.old_text_real.negative_false_positive | 0 |
| by_kind.provision_dense_noise.n_cases | 4 |
| by_kind.provision_dense_noise.pair_found_rate | 1 |
| by_kind.provision_dense_noise.action_match_rate | 1 |
| by_kind.provision_dense_noise.location_exact_match_rate | 1 |
| by_kind.provision_dense_noise.extra_pairs | 0 |
| by_kind.provision_dense_noise.negative_false_positive | 0 |
| by_kind.provision_level.n_cases | 13 |
| by_kind.provision_level.pair_found_rate | 1 |
| by_kind.provision_level.action_match_rate | 1 |
| by_kind.provision_level.location_exact_match_rate | 0.9565 |
| by_kind.provision_level.extra_pairs | 0 |
| by_kind.provision_level.negative_false_positive | 0 |
| by_kind.single_whole_doc.n_cases | 25 |
| by_kind.single_whole_doc.pair_found_rate | 0.92 |
| by_kind.single_whole_doc.action_match_rate | 0.92 |
| by_kind.single_whole_doc.location_exact_match_rate | None |
| by_kind.single_whole_doc.extra_pairs | 0 |
| by_kind.single_whole_doc.negative_false_positive | 0 |
| by_kind.source_not_hydrated.n_cases | 4 |
| by_kind.source_not_hydrated.pair_found_rate | None |
| by_kind.source_not_hydrated.action_match_rate | None |
| by_kind.source_not_hydrated.location_exact_match_rate | None |
| by_kind.source_not_hydrated.extra_pairs | 0 |
| by_kind.source_not_hydrated.negative_false_positive | 0 |
| errors | 0 |
| latency_ms.p50 | 4232 |
| latency_ms.p95 | 160854 |
| avg_tokens | 5113 |
| diagnostics.text_dropped | 47 |
| diagnostics.no_action_in_source | 9 |
| diagnostics.unknown_chunk | 6 |
| diagnostics.historical_reference | 1 |
| diagnostics.source_not_hydrated | 4 |
| diagnostics.extraction_unparsable | 3 |
| diagnostics.source_not_in_amending_document | 2 |
| diagnostics.unknown_pair | 1 |
| diagnostics.reference_only | 4 |
| diagnostics.other_target | 1 |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
