# Query Planning Agent — so sánh các biến thể

- Model (theo .env): **LLM_PROVIDER=nvidia, model=nvidia/nemotron-3.5-lightning-30b-a3b, reasoning=off**
- Biến thể đã chạy: [zero_shot_description](zero_shot_description/run_1/report.md), [zero_shot_rules](zero_shot_rules/run_1/report.md), [few_shot](few_shot/run_1/report.md)
- Biến thể dùng cho e2e do .env quyết định, không phải do lần test này.

| chỉ số | zero_shot_description | zero_shot_rules | few_shot |
|---|---|---|---|
| all.n | 240 | 240 | 240 |
| all.route_accuracy | 0.9792 | 0.9708 | 0.9708 |
| difficulty.medium.n | 61 | 61 | 61 |
| difficulty.medium.route_accuracy | 0.9508 | 0.9016 | 0.918 |
| difficulty.easy.n | 151 | 151 | 151 |
| difficulty.easy.route_accuracy | 0.9868 | 0.9934 | 0.9868 |
| difficulty.hard.n | 28 | 28 | 28 |
| difficulty.hard.route_accuracy | 1 | 1 | 1 |
| category.tinh_huong.n | 120 | 120 | 120 |
| category.tinh_huong.route_accuracy | 0.9833 | 0.9833 | 0.9917 |
| category.metadata.n | 120 | 120 | 120 |
| category.metadata.route_accuracy | 0.975 | 0.9583 | 0.95 |
| schema_or_call_failures | 0 | 0 | 0 |
| latency_ms.p50 | 1068 | 1067 | 1096 |
| latency_ms.p95 | 2460 | 1498 | 1585 |
| avg_tokens | 358 | 407 | 742 |
