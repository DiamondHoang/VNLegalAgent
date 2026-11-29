# Legal Relationship Retrieval Agent [neo4j_live/1d83adfea30dffea/depth_1] — kết quả test

- Thời điểm chạy: 2026-11-27T22:24:11 (10.7 giây)
- Model (theo .env): **không dùng LLM**
- Tập test: `dataset/agent-tests/legal_relationship_retrieval.jsonl` (240 câu, 0 lỗi)
- Lệnh chạy: `python backend/scripts/agents/test_legal_relationship_retrieval.py`
- Cấu hình (.env): `max_depth=1`, `traversal=full_bfs`, `reference_depth=5`, `data_source=configured_neo4j_read_only`, `snapshot_sha256=5ee970f89760dfdb4cc13fd16b6979e277a538b059e9b185e736346d39c4f742`, `database_nodes=10718`, `database_edges=25665`, `dataset_sha256=e780fff3bfe07fd09e8e3f75e643e93a6ae5c7b0ce9890b00a39da19289b1eac`, `app_max_depth=5`, `relationship_max_documents=None`, `gold_source=independent_bfs_on_live_database_edges`

## Chỉ số

| chỉ số | giá trị |
|---|---|
| algorithm_accuracy.edge_precision | 1 |
| algorithm_accuracy.edge_recall | 1 |
| algorithm_accuracy.edge_f1 | 1 |
| algorithm_accuracy.exact_match | 1 |
| algorithm_accuracy.latency_ms_p95 | 102 |
| coverage_at_reference_depth.edge_precision | 1 |
| coverage_at_reference_depth.edge_recall | 0.5302 |
| coverage_at_reference_depth.edge_f1 | 0.6035 |
| coverage_at_reference_depth.exact_match | 0.2625 |
| coverage_at_reference_depth.latency_ms_p95 | 102 |
| dataset.total_cases | 240 |
| dataset.evaluated | 240 |
| dataset.synthetic_excluded | 0 |
| dataset.missing_roots | [] |

## Tệp

- `trace.jsonl`: trace từng câu (prompt, đầu ra LLM, lỗi)
- `result.json`: chỉ số + bản ghi từng câu
- `run.log`: log tiến độ
