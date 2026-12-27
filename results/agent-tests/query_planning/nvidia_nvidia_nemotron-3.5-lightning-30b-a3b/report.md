# Query Planning Agent — so sánh các biến thể

- Model (theo .env): **NVIDIA, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Tập test: `dataset/e2e/e2e_240.jsonl`
- Biến thể đã chạy: [zero_shot_description](zero_shot_description/run_1/report.md), [zero_shot_rules](zero_shot_rules/run_1/report.md), [few_shot](few_shot/run_1/report.md)
- Biến thể dùng cho e2e do .env quyết định, không phải do lần test này.

| chỉ số | zero_shot_description | zero_shot_rules | few_shot |
|---|---|---|---|
| all.n | 240 | 240 | 240 |
| all.route_accuracy | 0.8542 | 0.9708 | 0.9458 |
| difficulty.medium.n | 80 | 80 | 80 |
| difficulty.medium.route_accuracy | 0.875 | 1 | 0.975 |
| difficulty.easy.n | 80 | 80 | 80 |
| difficulty.easy.route_accuracy | 0.9125 | 1 | 0.9875 |
| difficulty.hard.n | 80 | 80 | 80 |
| difficulty.hard.route_accuracy | 0.775 | 0.9125 | 0.875 |
| category.hybrid_multiple.n | 20 | 20 | 20 |
| category.hybrid_multiple.route_accuracy | 0.8 | 1 | 1 |
| category.hybrid_changed_pair.n | 40 | 40 | 40 |
| category.hybrid_changed_pair.route_accuracy | 0.875 | 1 | 1 |
| category.hybrid_multi_hard.n | 20 | 20 | 20 |
| category.hybrid_multi_hard.route_accuracy | 0.95 | 0.9 | 1 |
| category.hybrid_single.n | 12 | 12 | 12 |
| category.hybrid_single.route_accuracy | 0.8333 | 1 | 0.9167 |
| category.doc_single.n | 18 | 18 | 18 |
| category.doc_single.route_accuracy | 0.8889 | 1 | 1 |
| category.doc_changed_pair.n | 37 | 37 | 37 |
| category.doc_changed_pair.route_accuracy | 1 | 1 | 1 |
| category.doc_changed.n | 3 | 3 | 3 |
| category.doc_changed.route_accuracy | 1 | 1 | 1 |
| category.doc_multiple.n | 20 | 20 | 20 |
| category.doc_multiple.route_accuracy | 0.85 | 1 | 0.9 |
| category.hybrid_changed_chain.n | 20 | 20 | 20 |
| category.hybrid_changed_chain.route_accuracy | 1 | 0.9 | 1 |
| category.doc_multi_hard.n | 20 | 20 | 20 |
| category.doc_multi_hard.route_accuracy | 0.9 | 1 | 1 |
| category.doc_changed_chain.n | 20 | 20 | 20 |
| category.doc_changed_chain.route_accuracy | 0.25 | 0.85 | 0.5 |
| category.hybrid_single_local.n | 8 | 8 | 8 |
| category.hybrid_single_local.route_accuracy | 0.875 | 1 | 1 |
| category.seed_single_provision.n | 2 | 2 | 2 |
| category.seed_single_provision.route_accuracy | 1 | 1 | 1 |
| schema_or_call_failures | 0 | 0 | 0 |
| latency_ms.p50 | 2807 | 2734 | 2688 |
| latency_ms.p95 | 8095 | 9261 | 8997 |
| avg_tokens | 401 | 452 | 794 |
