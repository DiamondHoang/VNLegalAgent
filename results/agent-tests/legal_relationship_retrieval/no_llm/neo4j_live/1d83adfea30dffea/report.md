# Legal Relationship Retrieval Agent — so sánh các biến thể

- Model (theo .env): **không dùng LLM**
- Biến thể đã chạy: [depth_1](depth_1/run_1/report.md), [depth_2](depth_2/run_1/report.md), [depth_3](depth_3/run_1/report.md), [depth_5](depth_5/run_1/report.md)
- Biến thể dùng cho e2e do .env quyết định, không phải do lần test này.

| chỉ số | depth_1 | depth_2 | depth_3 | depth_5 |
|---|---|---|---|---|
| algorithm_accuracy.edge_precision | 1 | 1 | 1 | 1 |
| algorithm_accuracy.edge_recall | 1 | 1 | 1 | 1 |
| algorithm_accuracy.edge_f1 | 1 | 1 | 1 | 1 |
| algorithm_accuracy.exact_match | 1 | 1 | 1 | 1 |
| algorithm_accuracy.latency_ms_p95 | 102 | 165 | 79 | 97 |
| coverage_at_reference_depth.edge_precision | 1 | 1 | 1 | 1 |
| coverage_at_reference_depth.edge_recall | 0.5302 | 0.7729 | 0.8638 | 1 |
| coverage_at_reference_depth.edge_f1 | 0.6035 | 0.8219 | 0.9086 | 1 |
| coverage_at_reference_depth.exact_match | 0.2625 | 0.5375 | 0.6542 | 1 |
| coverage_at_reference_depth.latency_ms_p95 | 102 | 165 | 79 | 97 |
| dataset.total_cases | 240 | 240 | 240 | 240 |
| dataset.evaluated | 240 | 240 | 240 | 240 |
| dataset.synthetic_excluded | 0 | 0 | 0 | 0 |
| dataset.missing_roots | [] | [] | [] | [] |
